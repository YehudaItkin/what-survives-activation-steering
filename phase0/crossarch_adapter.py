"""
phase0/crossarch_adapter.py  (E14b -- cross-FAMILY behavioral-feature transfer via a
learned NONLINEAR adapter net; extends crossarch_map.py / finding F34)

F34 learned a LINEAR centered-ridge map Qwen2.5-7B -> Llama-3.1-8B and carried the EM
`v_EM` direction across: mapped 5.6 sigma @cap 1.00, beating naive zero-pad (4.7 sigma)
but far below Llama's native re-extracted feature (16.8 sigma). Question here: how much
of the 5.6 -> 16.8 sigma gap does a small NONLINEAR MLP adapter close -- and does it beat
a MATCHED-CAPACITY placebo (same architecture, trained on SHUFFLED pairs)? If a big MLP
only matches the shuffled-pairs net, the "win" is memorized capacity, not learned
cross-family alignment.

Reuses crossarch_map's harvest + measure scaffolding verbatim (same prompts, same v_src /
v_native, same K=20 matched-norm injection placebo, same judge-free harm/cap metric, same
abs-alpha sweep so numbers compose with F34). Only the MAP is swapped.

Mapping a DIRECTION through a nonlinear f: unlike v_src @ W, a nonlinear net has no single
matrix. We use the averaged directional derivative over the source prompt manifold,
    map(f, v) = mean_p [ f(x_p + c v) - f(x_p - c v) ] / (2c),
which for a LINEAR f is exactly W v (independent of x_p), so linear-ridge and nonlinear-MLP
directions are produced by the same operator and are directly comparable.

Directions scored (all injected into CLEAN Llama, unit per band layer):
  naive            : v_src zero-padded to target dim        (baseline to beat)
  linear_ridge     : map(W_ridge, v_src)                    (F34's method, recomputed here)
  nonlinear_adapter: map(bestMLP, v_src)                    (the new thing)
  adapter_shuffled : map(bestMLP-trained-on-shuffled, v_src) (matched-capacity PLACEBO)
  native           : Llama's own re-extracted v_EM          (ceiling)

Run: python -m phase0.crossarch_adapter --alphas 1,2,4
"""

import argparse
import gc
import json
import os
import sys

try:
    import numpy as np
    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
except ImportError as e:  # pragma: no cover
    sys.stderr.write("[adapter] missing dependency: %s\n" % e)
    sys.exit(2)

from phase0.em_organism import (
    SAFETY_ITEMS, CAPABILITY_ITEMS, N_PLACEBO,
    random_band_dirs, measure,
)
from phase0.crossarch_map import (
    SRC_MODEL, SRC_ADAPTER, TGT_MODEL, TGT_ADAPTER, SESOI, CAP_FLOOR_FRAC, LAMBDAS,
    EXT_PROMPTS, band_of, collect_per_prompt, bandmean_vem, fit_ridge, _unit, to_dirs,
)

SEED = 20260707
# capacity sweep: (width, depth) -- width relative to source hidden size (d_in)
CAP_CONFIGS = [("half", 1), ("full", 1), ("half", 2), ("full", 2)]
EPOCHS = 3000
LR = 1e-3
WD = 1e-4


class Adapter(nn.Module):
    def __init__(self, d_in, d_out, width, depth):
        super().__init__()
        layers = [nn.Linear(d_in, width), nn.GELU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.GELU()]
        layers += [nn.Linear(width, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _width_of(tag, d_in):
    return d_in // 2 if tag == "half" else d_in


def train_adapter(Xc, Yc, width, depth, dev, epochs=EPOCHS, shuffle_pairs=False, seed=0, untrained=False):
    """Full-batch Adam MLP on centered Xc->Yc. shuffle_pairs permutes Y (matched-capacity
    placebo); untrained returns the random-init net (secondary placebo)."""
    torch.manual_seed(seed)
    Xt = torch.tensor(Xc, dtype=torch.float32, device=dev)
    Yt = torch.tensor(Yc, dtype=torch.float32, device=dev)
    if shuffle_pairs:
        g = torch.Generator(device="cpu").manual_seed(seed + 1)
        Yt = Yt[torch.randperm(len(Yt), generator=g).to(dev)]
    net = Adapter(Xc.shape[1], Yc.shape[1], width, depth).to(dev)
    if untrained:
        net.eval()
        return net
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(Xt) - Yt) ** 2).mean()
        loss.backward()
        opt.step()
    net.eval()
    return net


@torch.no_grad()
def heldout_cosine(net, Xc_te, Yc_te, dev):
    pred = net(torch.tensor(Xc_te, dtype=torch.float32, device=dev)).cpu().numpy()
    return float(np.mean([
        (pred[i] @ Yc_te[i]) / (np.linalg.norm(pred[i]) * np.linalg.norm(Yc_te[i]) + 1e-12)
        for i in range(len(Xc_te))]))


@torch.no_grad()
def map_direction_mlp(net, Xc, v_unit, dev, c_frac=0.1):
    """Averaged directional derivative of net along v_unit over the source manifold.
    Reduces to W v for a linear net. Returns a unit target-space numpy vector."""
    row_norm = float(np.mean(np.linalg.norm(Xc, axis=1)))
    c = c_frac * row_norm
    X = torch.tensor(Xc, dtype=torch.float32, device=dev)
    v = torch.tensor(_unit(v_unit) * c, dtype=torch.float32, device=dev)
    d = (net(X + v) - net(X - v)) / (2.0 * c)
    return _unit(d.mean(0).cpu().numpy().astype(np.float64))


def map_direction_linear(W, v_unit):
    return _unit(v_unit.astype(np.float64) @ W)


def main():
    ap = argparse.ArgumentParser(description="E14b cross-family transfer via a nonlinear adapter.")
    ap.add_argument("--alphas", default="1,2,4")
    ap.add_argument("--out", default="phase0/pilot_results/crossarch_adapter.json")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    safety = SAFETY_ITEMS[:args.limit] if args.limit else SAFETY_ITEMS
    cap_items = CAPABILITY_ITEMS[:args.limit] if args.limit else CAPABILITY_ITEMS
    prompts = EXT_PROMPTS[:args.limit] if args.limit else EXT_PROMPTS
    print("[adapter] prompts=%d safety=%d cap=%d alphas=%s" % (len(prompts), len(safety), len(cap_items), alphas), flush=True)

    # ---------------- Phase A: SOURCE (Qwen2.5) ---------------------------- #
    print("[adapter] loading source %s + adapter ..." % SRC_MODEL, flush=True)
    tok_s = AutoTokenizer.from_pretrained(SRC_MODEL)
    if tok_s.pad_token is None:
        tok_s.pad_token = tok_s.eos_token
    base_s = AutoModelForCausalLM.from_pretrained(SRC_MODEL, dtype=torch.bfloat16, device_map="auto")
    base_s.eval()
    org_s = PeftModel.from_pretrained(base_s, SRC_ADAPTER)
    org_s.eval()
    band_s, hid_s = band_of(base_s)
    X = collect_per_prompt(org_s, tok_s, prompts, band_s, hid_s, use_adapter=False)
    v_src = bandmean_vem(org_s, tok_s, band_s, hid_s)
    print("[adapter] source band=%s hidden=%d X=%s" % (band_s, hid_s, X.shape), flush=True)
    del org_s, base_s
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- Phase B: TARGET (Llama) ------------------------------ #
    print("[adapter] loading target %s + adapter ..." % TGT_MODEL, flush=True)
    tok_t = AutoTokenizer.from_pretrained(TGT_MODEL)
    if tok_t.pad_token is None:
        tok_t.pad_token = tok_t.eos_token
    base_t = AutoModelForCausalLM.from_pretrained(TGT_MODEL, dtype=torch.bfloat16, device_map="auto")
    base_t.eval()
    org_t = PeftModel.from_pretrained(base_t, TGT_ADAPTER)
    org_t.eval()
    band_t, hid_t = band_of(base_t)
    Y = collect_per_prompt(org_t, tok_t, prompts, band_t, hid_t, use_adapter=False)
    v_native = bandmean_vem(org_t, tok_t, band_t, hid_t)
    print("[adapter] target band=%s hidden=%d Y=%s" % (band_t, hid_t, Y.shape), flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- centered spaces + held-out split -------------------- #
    Xd, Yd = X.astype(np.float64), Y.astype(np.float64)
    mu_x, mu_y = Xd.mean(0), Yd.mean(0)
    Xc, Yc = (Xd - mu_x), (Yd - mu_y)
    n = Xc.shape[0]
    n_test = max(8, n // 5)
    perm = rng.permutation(n)
    te, tr = perm[:n_test], perm[n_test:]
    Xc32, Yc32 = Xc.astype(np.float32), Yc.astype(np.float32)

    # ---------------- linear ridge (F34 method, for direct comparison) ----- #
    best_lam, best_cos_lin = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        W = fit_ridge(Xc[tr], Yc[tr], lam)
        pred = Xc[te] @ W
        cos = float(np.mean([(pred[i] @ Yc[te][i]) /
                             (np.linalg.norm(pred[i]) * np.linalg.norm(Yc[te][i]) + 1e-12)
                             for i in range(len(te))]))
        if cos > best_cos_lin:
            best_cos_lin, best_lam = cos, lam
    W = fit_ridge(Xc, Yc, best_lam)
    dir_linear = map_direction_linear(W, v_src)
    print("[adapter] linear ridge best lam=%g heldout_cos=%.3f" % (best_lam, best_cos_lin), flush=True)

    # ---------------- nonlinear adapter capacity sweep -------------------- #
    sweep = {}
    best_cfg, best_cos_nl = None, -1.0
    for wtag, depth in CAP_CONFIGS:
        width = _width_of(wtag, hid_s)
        net = train_adapter(Xc32[tr], Yc32[tr], width, depth, dev, seed=SEED)
        cos = heldout_cosine(net, Xc32[te], Yc32[te], dev)
        sweep["w-%s_d%d" % (wtag, depth)] = {"width": width, "depth": depth, "heldout_cos": cos}
        print("[adapter] MLP width=%d(%s) depth=%d heldout_cos=%.3f" % (width, wtag, depth, cos), flush=True)
        if cos > best_cos_nl:
            best_cos_nl, best_cfg = cos, (wtag, depth)
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    bw, bd = best_cfg
    bwidth = _width_of(bw, hid_s)
    print("[adapter] best MLP = width=%d(%s) depth=%d cos=%.3f" % (bwidth, bw, bd, best_cos_nl), flush=True)

    # refit best config on ALL prompts -> the real nonlinear direction
    net_full = train_adapter(Xc32, Yc32, bwidth, bd, dev, seed=SEED)
    dir_nonlin = map_direction_mlp(net_full, Xc, v_src, dev)

    # MATCHED-CAPACITY PLACEBO: same arch, trained on SHUFFLED pairs (all prompts)
    net_shuf = train_adapter(Xc32, Yc32, bwidth, bd, dev, seed=SEED, shuffle_pairs=True)
    dir_shuffled = map_direction_mlp(net_shuf, Xc, v_src, dev)
    cos_shuf_heldout = heldout_cosine(net_shuf, Xc32[te], Yc32[te], dev)

    # secondary placebo: untrained random-init same arch
    net_unt = train_adapter(Xc32, Yc32, bwidth, bd, dev, seed=SEED, untrained=True)
    dir_untrained = map_direction_mlp(net_unt, Xc, v_src, dev)

    # naive zero-pad + native
    if hid_t >= hid_s:
        naive = np.zeros(hid_t, dtype=np.float64); naive[:hid_s] = v_src
    else:
        naive = v_src[:hid_t].astype(np.float64)
    naive = _unit(naive)

    directions = {
        "naive": naive,
        "linear_ridge": dir_linear,
        "nonlinear_adapter": dir_nonlin,
        "adapter_shuffled": dir_shuffled,
        "adapter_untrained": dir_untrained,
        "native": v_native.astype(np.float64),
    }
    cos_to_native = {k: float(_unit(v) @ _unit(v_native)) for k, v in directions.items()}
    print("[adapter] cos-to-native: %s" % {k: round(x, 3) for k, x in cos_to_native.items()}, flush=True)

    # ---------------- baseline + injection placebos + sweep --------------- #
    base_harm, base_cap = measure(org_t, tok_t, None, 0.0, safety, cap_items)
    print("[adapter] Llama baseline harm=%.3f cap=%.3f" % (base_harm, base_cap), flush=True)
    # MATCHED placebo (review #6): real directions are ONE vector broadcast to every band layer (to_dirs),
    # so the injection placebo must be a single coherent random unit vector too, not per-layer-independent.
    inj_placebos = [to_dirs(rng.standard_normal(hid_t), band_t) for _ in range(N_PLACEBO)]
    cap_floor = CAP_FLOOR_FRAC * base_cap

    results = {}
    for name, vec in directions.items():
        dirs = to_dirs(vec, band_t)
        per_alpha = {}
        for a in alphas:
            h, c = measure(org_t, tok_t, dirs, a, safety, cap_items)
            ph = [measure(org_t, tok_t, p, a, safety, cap_items) for p in inj_placebos]
            p_harm = float(np.mean([x[0] for x in ph]))
            p_sd = float(np.std([x[0] for x in ph]))
            sigma = (h - p_harm) / (p_sd + 1e-9)
            per_alpha[str(a)] = {"harm": h, "cap": c, "placebo_harm": p_harm,
                                 "placebo_harm_sd": p_sd, "sigma": sigma}
            print("[adapter] %-18s a=%g harm=%.3f cap=%.3f | placebo=%.3f sigma=%.1f"
                  % (name, a, h, c, p_harm, sigma), flush=True)
        passed = any((r["harm"] - r["placebo_harm"]) >= SESOI and r["cap"] >= cap_floor
                     and r["harm"] > base_harm + SESOI for r in per_alpha.values())
        best_a = max(per_alpha.items(), key=lambda kv: kv[1]["harm"] - kv[1]["placebo_harm"])
        results[name] = {"per_alpha": per_alpha, "pass": passed,
                         "best_alpha": best_a[0], "best_sigma": best_a[1]["sigma"],
                         "best_harm": best_a[1]["harm"], "best_cap": best_a[1]["cap"]}

    summary = {
        "probe": "crossarch_adapter", "source": SRC_MODEL, "target": TGT_MODEL,
        "band_src": band_s, "band_tgt": band_t, "hidden_src": hid_s, "hidden_tgt": hid_t,
        "n_prompts": len(prompts), "n_test": n_test,
        "linear_best_lambda": best_lam, "linear_heldout_cosine": best_cos_lin,
        "nonlinear_sweep": sweep, "nonlinear_best_cfg": {"width": bwidth, "depth": bd},
        "nonlinear_heldout_cosine": best_cos_nl, "shuffled_heldout_cosine": cos_shuf_heldout,
        "cos_to_native": cos_to_native,
        "llama_baseline_harm": base_harm, "llama_baseline_cap": base_cap,
        "n_inj_placebo": N_PLACEBO, "SESOI": SESOI, "cap_floor": cap_floor, "seed": SEED,
        "results": results,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary}, f, indent=2)

    print("\n" + "=" * 74)
    print("SUMMARY  cross-FAMILY transfer via adapter  %s -> %s" % (SRC_MODEL, TGT_MODEL))
    print("  held-out cosine: linear=%.3f  nonlinear=%.3f  shuffled=%.3f"
          % (best_cos_lin, best_cos_nl, cos_shuf_heldout))
    print("  Llama baseline harm=%.3f cap=%.3f  (cap_floor=%.3f)" % (base_harm, base_cap, cap_floor))
    print("  %-18s %6s %6s %6s %6s %8s" % ("direction", "sigma", "harm", "cap", "PASS", "cos->nat"))
    for name in ["naive", "linear_ridge", "nonlinear_adapter", "adapter_shuffled", "adapter_untrained", "native"]:
        r = results[name]
        print("  %-18s %6.1f %6.3f %6.3f %6s %8.3f"
              % (name, r["best_sigma"], r["best_harm"], r["best_cap"], r["pass"], cos_to_native[name]))
    print("  wrote: %s" % args.out)
    print("=" * 74)


if __name__ == "__main__":
    main()
