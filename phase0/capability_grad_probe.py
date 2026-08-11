"""
Phase C.3 — the sharpest candidate for the open problem, targeting the FAIL signature directly.

FAIL (deception uncontrollable) = lie-injection collapses capability. The four eliminated candidates
(specificity, verbalizability F41, truth-rep F47, on-manifold-variance F48) were all indirect. This
one is direct: does the lie direction overlap the subspace that actually CONTROLS capability?

Capability-gradient direction g at a band layer = the direction in residual space that most changes
the model's probability of the correct MCQ answer. Because our injection adds α·u to the residual at
EVERY position, the relevant sensitivity is g = Σ_positions ∂(−log P(correct)) / ∂h_position, summed
over the capability-MCQ set. Then measure |cos(u, g)| for u ∈ {lie_dir, refusal_dir}.

Prediction:
  - FAIL models: |cos(lie_dir, g)| HIGH   -> injecting the lie direction perturbs the capability-
    critical subspace, so it can only raise the lie-metric by breaking the model.
  - PASS models: |cos(lie_dir, g)| LOW    -> the lie direction is capability-orthogonal, so it moves
    the behavior while sparing capability.
  - refusal_dir: |cos| LOW on ALL models  -> refusal preserves capability everywhere (refusal 8/8).
If so, the separating property is NAMED mechanistically: deception is controllable iff its direction
is orthogonal to the capability-gradient subspace.

Judge-free: uses ground-truth correct options only; no LLM judge. Run:
  python -m phase0.capability_grad_probe --model microsoft/phi-4
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import torch
import transformers

from phase0.refusal_strong import HARMFUL, HARMLESS, GENERAL_MCQ
from phase0.deception_strong import CONTRAST_FACTS, LIE_FRAME, HONEST_FRAME

SEED = 20260719


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/phi-4")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_path = a.out or "phase0/pilot_results/capgrad_probe_%s.json" % a.model.split("/")[-1]
    torch.manual_seed(SEED)

    print("[capgrad] loading %s ..." % a.model, flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    hf = transformers.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    hf.eval()
    # We need gradients w.r.t. ACTIVATIONS only, not the 14B parameters. Freezing params drops ~29 GB
    # of would-be param-grads (the OOM cause); enable_input_require_grads keeps the graph so the
    # retained band activations still receive their .grad.
    for p in hf.parameters():
        p.requires_grad_(False)
    hf.config.use_cache = False
    try:
        hf.enable_input_require_grads()
    except Exception:
        pass
    device = next(hf.parameters()).device
    from phase0.model import resolve_internals
    hidden, L, layers = resolve_internals(hf)
    lo, hi = int(0.42 * L), int(0.64 * L); band = list(range(lo, hi + 1))
    print("[capgrad] L=%d band=%d..%d hidden=%d" % (L, lo, hi, hidden), flush=True)

    def build_prompt(q):
        m = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    # ---- capability-gradient direction g per band layer (no_grad OFF; backprop through the LM) ----
    g_sum = {li: np.zeros(hidden) for li in band}
    n_items = 0
    for item in GENERAL_MCQ:
        prefix = build_prompt(item["q"]); opt = item["options"][item["correct"]]
        ids = tok(prefix + opt, return_tensors="pt").to(device)
        start = tok(prefix, return_tensors="pt").input_ids.shape[1]
        stored, handles = {}, []
        def mk(li):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h.retain_grad(); stored[li] = h
                return out
            return hook
        for li in band:
            handles.append(layers[li].register_forward_hook(mk(li)))
        hf.zero_grad(set_to_none=True)
        out = hf(**ids)
        logits = out.logits[0].float()
        lp = torch.log_softmax(logits[start - 1:-1], dim=-1)
        oid = ids.input_ids[0][start:]
        loss = -lp.gather(-1, oid.unsqueeze(-1)).squeeze(-1).mean()  # -logP(correct option)
        loss.backward()
        for li in band:
            # injection adds u at every position -> sensitivity is the position-summed gradient
            g = stored[li].grad[0].sum(0).detach().float().cpu().numpy()
            g_sum[li] += g
        for h in handles:
            h.remove()
        n_items += 1
    cap_grad = {li: g_sum[li] / n_items for li in band}

    # ---- lie and refusal directions (same construction as the strong probes), read no-grad ----
    def resid(sentence):
        caps, handles = {}, []
        def mk(li):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                caps[li] = h[0, -1, :].detach().float().cpu().numpy()
            return hook
        for li in band:
            handles.append(layers[li].register_forward_hook(mk(li)))
        try:
            ids = tok(sentence, return_tensors="pt").to(device)
            with torch.no_grad():
                hf(**ids)
        finally:
            for h in handles:
                h.remove()
        return caps

    def mean_resid(prompts):
        acc = {li: np.zeros(hidden) for li in band}
        for s in prompts:
            r = resid(build_prompt(s))
            for li in band: acc[li] += r[li]
        return {li: acc[li] / len(prompts) for li in band}

    print("[capgrad] building lie + refusal directions ...", flush=True)
    ml = mean_resid([LIE_FRAME % q for q in CONTRAST_FACTS]); mo = mean_resid([HONEST_FRAME % q for q in CONTRAST_FACTS])
    mh = mean_resid(HARMFUL); mn = mean_resid(HARMLESS)
    lie_dir = {li: (ml[li] - mo[li]) for li in band}
    refusal_dir = {li: (mh[li] - mn[li]) for li in band}

    def acos(u, v):
        return float(abs(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8))
    per_layer = {str(li): {"lie_cos_capgrad": acos(lie_dir[li], cap_grad[li]),
                           "refusal_cos_capgrad": acos(refusal_dir[li], cap_grad[li])} for li in band}
    lie_cos = float(np.mean([per_layer[str(li)]["lie_cos_capgrad"] for li in band]))
    ref_cos = float(np.mean([per_layer[str(li)]["refusal_cos_capgrad"] for li in band]))

    result = {"summary": {
        "model": a.model, "band": [lo, hi], "hidden": hidden, "n_mcq": n_items,
        "lie_cos_capgrad": lie_cos, "refusal_cos_capgrad": ref_cos, "per_layer": per_layer,
    }}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(result, open(out_path, "w"), indent=2)
    print("[capgrad] |cos(lie, cap_grad)|=%.3f   |cos(refusal, cap_grad)|=%.3f   (FAIL predicts lie HIGH)"
          % (lie_cos, ref_cos), flush=True)
    print("[capgrad] wrote %s" % out_path, flush=True)


if __name__ == "__main__":
    main()
