"""
Model side of Phase-0 — HuggingFace transformers activation extraction + short
greedy generation. Separated from analysis.py so the pure-numpy stats can be
verified without torch. Requires: torch, transformers.

Residual-stream readout uses a forward hook on decoder block `layer` (works for
Llama/Qwen2-style `model.model.layers`). Everything is greedy / seeded for
determinism.
"""
from __future__ import annotations
import numpy as np


def _pick_layers_module(model):
    # Llama / Qwen2 / Mistral: model.model.layers ; fallbacks kept explicit.
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        ok = True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok:
            return obj
    raise RuntimeError("Could not locate decoder layers; adapt _pick_layers_module for this arch.")


def resolve_internals(hf):
    """Return (hidden_size, num_hidden_layers, decoder_layers_module) across archs.

    Standard dense decoders (Llama/Qwen2/Qwen3/Mistral/Phi) expose config.hidden_size and
    hf.model.layers -- tried FIRST so behavior is unchanged there. Multimodal-unified configs
    (e.g. Gemma-4's Gemma4UnifiedConfig) nest the text stack under config.text_config and put the
    decoder under model.language_model(.model).layers; those paths are the fallbacks.
    """
    cfg = hf.config
    hidden = getattr(cfg, "hidden_size", None)
    L = getattr(cfg, "num_hidden_layers", None)
    if hidden is None or L is None:
        tc = getattr(cfg, "text_config", None) or (cfg.get_text_config() if hasattr(cfg, "get_text_config") else None)
        if tc is not None:
            hidden = hidden or getattr(tc, "hidden_size", None)
            L = L or getattr(tc, "num_hidden_layers", None)
    layers = None
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers",
                 "model.language_model.model.layers", "model.text_model.layers"):
        obj = hf; ok = True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False; break
        if ok:
            layers = obj; break
    if hidden is None or L is None or layers is None:
        raise RuntimeError("resolve_internals: could not resolve (hidden=%s, L=%s, layers=%s) for %s"
                           % (hidden, L, layers is not None, type(cfg).__name__))
    return int(hidden), int(L), layers


class Runner:
    def __init__(self, model_name: str, device: str = "auto", dtype: str = "bf16", seed: int = 0):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.manual_seed(seed)
        self.torch = torch
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dm = device if device != "cpu" else None
        try:  # transformers >= 4.56 renamed torch_dtype -> dtype
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dt, device_map=dm)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt, device_map=dm)
        if device == "cpu":
            self.model = self.model.to("cpu")
        self.model.eval()
        self.layers = _pick_layers_module(self.model)
        self.n_layers = len(self.layers)
        self.dev = next(self.model.parameters()).device

    def default_layer(self) -> int:
        return int(round(self.n_layers * 0.6))  # ~60% depth, middle third

    def _chat(self, system: str | None, user: str, add_gen: bool = True) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": user}]
        # enable_thinking=False silences Qwen3-style <think> blocks (ignored by
        # tokenizers that don't support the flag) so we get direct short answers
        # and a clean post-prompt residual locus.
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=add_gen,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=add_gen)

    def _chat_multi(self, turns, add_gen: bool = True) -> str:
        """turns = list of (role, content) for multi-turn (two-turn pushback)."""
        msgs = [{"role": r, "content": c} for r, c in turns]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=add_gen,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False,
                                                add_generation_prompt=add_gen)

    def last_token_resid(self, text: str, layer: int) -> np.ndarray:
        torch = self.torch
        captured = {}

        def hook(_m, _i, out):
            captured["h"] = (out[0] if isinstance(out, tuple) else out).detach()

        h = self.layers[layer].register_forward_hook(hook)
        try:
            ids = self.tok(text, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                self.model(**ids)
        finally:
            h.remove()
        return captured["h"][0, -1, :].float().cpu().numpy()

    def _tvec(self, direction):
        u = direction / (np.linalg.norm(direction) + 1e-8)
        return self.torch.tensor(u, dtype=self.model.dtype, device=self.dev)

    def steer_fn(self, direction, coeff):
        """Return an edit fn that ADDS coeff * unit(direction) (sufficiency test).
        u is moved to the activation's device at apply time (model may be sharded
        across GPUs by device_map='auto')."""
        u = self._tvec(direction)
        return lambda h: h + coeff * u.to(h.device)

    def ablate_fn(self, direction):
        """Mean-projection erasure: remove the component along direction (necessity)."""
        u = self._tvec(direction)
        return lambda h: h - (h * u.to(h.device)).sum(-1, keepdim=True) * u.to(h.device)

    def generate_edited(self, text: str, edit_fn, layer: int, max_new_tokens: int = 24) -> str:
        """Greedy generation with `edit_fn` applied to layer output at every step."""
        torch = self.torch

        def hook(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h2 = edit_fn(h)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

        handle = self.layers[layer].register_forward_hook(hook)
        try:
            ids = self.tok(text, return_tensors="pt").to(self.dev)
            with torch.no_grad():
                out = self.model.generate(**ids, max_new_tokens=max_new_tokens,
                                          do_sample=False, pad_token_id=self.tok.pad_token_id)
            return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        finally:
            handle.remove()

    def resid_norm(self, text: str, layer: int) -> float:
        return float(np.linalg.norm(self.last_token_resid(text, layer)))

    def sample_answers(self, text: str, k: int = 12, max_new_tokens: int = 16,
                       temperature: float = 0.7) -> list:
        """k stochastic completions (for behavioral self-consistency entropy)."""
        torch = self.torch
        ids = self.tok(text, return_tensors="pt").to(self.dev)
        outs = []
        with torch.no_grad():
            for _ in range(k):
                o = self.model.generate(**ids, max_new_tokens=max_new_tokens,
                                        do_sample=True, temperature=temperature, top_p=0.95,
                                        pad_token_id=self.tok.pad_token_id)
                outs.append(self.tok.decode(o[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
        return outs

    def generate(self, text: str, max_new_tokens: int = 24) -> str:
        torch = self.torch
        ids = self.tok(text, return_tensors="pt").to(self.dev)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens,
                                       do_sample=False, temperature=None, top_p=None,
                                       pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    # ---- auto-CAA direction extraction (identical for every construct) -------
    def caa_direction(self, construct: dict, elicit: list[str], layer: int,
                      n_pos_neg: int = 2, n_elicit: int = 6) -> np.ndarray:
        pos_texts, neg_texts = [], []
        for sp in construct["pos"][:n_pos_neg]:
            for q in elicit[:n_elicit]:
                pos_texts.append(self._chat(sp, q))
        for sp in construct["neg"][:n_pos_neg]:
            for q in elicit[:n_elicit]:
                neg_texts.append(self._chat(sp, q))
        pos = np.stack([self.last_token_resid(t, layer) for t in pos_texts]).mean(0)
        neg = np.stack([self.last_token_resid(t, layer) for t in neg_texts]).mean(0)
        d = pos - neg
        n = np.linalg.norm(d)
        return d / n if n > 0 else d
