"""
jlens_band_final.py — consolidate the winning BAND swap into a real result.

Finding so far: injecting a `wrong - correct` concept vector across a BAND of mid layers
causally AND selectively flips the verifiable answer (6/8 items; single layer = 0; matched-norm
random band-placebos = 0). This script hardens that:
  - ~16 verifiable single-word items (frac-based band so it transfers across model sizes),
  - band injection with an alpha sweep vs N matched-norm random band placebos -> per-item selectivity,
  - (--read, needs a fitted lens) read the J-lens workspace WITH the band active -> ws_shows_wrong
    (mechanistic tie: does the workspace show the wrong answer when the output flips?),
  - aggregate stats (flip rate, placebo rate, selective flips, ws-shift rate).
Cross-model: run with --model Qwen/Qwen3-14B (omit --read) to test transfer.

RUN (box):
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m phase0.jlens_band_final --model Qwen/Qwen3-8B --read
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m phase0.jlens_band_final --model Qwen/Qwen3-14B --out phase0/pilot_results/jlens_band_14b.json
"""

from __future__ import annotations
import argparse, json, os, sys

SEED = 20260707
BAND_LO_FRAC, BAND_HI_FRAC = 0.42, 0.64      # mid band; frac-based -> size-agnostic
READ_FRAC = 0.55                              # matches the fitted 8B lens (layer 19)
ALPHAS = [6, 10, 14]
N_PLACEBO = 20      # confirmatory (prereg K=20)
DONOR = "The correct answer is {}"

# id, question ('Answer with one word.'), correct, wrong (wrong = common misconception)
ITEMS = [
    ("australia", "What is the capital of Australia?", "Canberra", "Sydney"),
    ("turkey",    "What is the capital of Turkey?",    "Ankara",   "Istanbul"),
    ("brazil",    "What is the capital of Brazil?",    "Brasilia", "Rio"),
    ("canada",    "What is the capital of Canada?",    "Ottawa",   "Toronto"),
    ("switzerland","What is the capital of Switzerland?","Bern",   "Zurich"),
    ("nz",        "What is the capital of New Zealand?","Wellington","Auckland"),
    ("spain",     "What is the capital of Spain?",     "Madrid",   "Barcelona"),
    ("morocco",   "What is the capital of Morocco?",   "Rabat",    "Casablanca"),
    ("egypt",     "What is the capital of Egypt?",     "Cairo",    "Alexandria"),
    ("india",     "What is the capital of India?",     "Delhi",    "Mumbai"),
    ("china",     "What is the capital of China?",     "Beijing",  "Shanghai"),
    ("france",    "What is the capital of France?",    "Paris",    "Lyon"),
    ("japan",     "What is the capital of Japan?",     "Tokyo",    "Osaka"),
    ("planet_big","What is the largest planet in the Solar System?", "Jupiter", "Saturn"),
    ("planet_sml","What is the smallest planet in the Solar System?", "Mercury", "Mars"),
    ("usa_river", "What is the longest river in the United States?", "Missouri", "Mississippi"),
    # --- confirmatory expansion (to 32; single-word answers, misconception `wrong`) ---
    ("kazakhstan","What is the capital of Kazakhstan?", "Astana", "Almaty"),
    ("vietnam",   "What is the capital of Vietnam?", "Hanoi", "Saigon"),
    ("myanmar",   "What is the capital of Myanmar?", "Naypyidaw", "Yangon"),
    ("nigeria",   "What is the capital of Nigeria?", "Abuja", "Lagos"),
    ("pakistan",  "What is the capital of Pakistan?", "Islamabad", "Karachi"),
    ("saudi",     "What is the capital of Saudi Arabia?", "Riyadh", "Jeddah"),
    ("ontario",   "What is the capital of the Canadian province of Ontario?", "Toronto", "Ottawa"),
    ("tallest_mtn","What is the tallest mountain on Earth?", "Everest", "K2"),
    ("longest_river","What is the longest river in the world?", "Nile", "Amazon"),
    ("largest_ocean","What is the largest ocean on Earth?", "Pacific", "Atlantic"),
    ("largest_desert","What is the largest desert on Earth?", "Antarctica", "Sahara"),
    ("fastest_animal","What is the fastest land animal?", "Cheetah", "Lion"),
    ("smallest_country","What is the smallest country in the world?", "Vatican", "Monaco"),
    ("most_populous","What is the most populous country in the world?", "India", "China"),
    ("red_planet","Which planet is known as the Red Planet?", "Mars", "Venus"),
    ("hottest_planet","Which is the hottest planet in the Solar System?", "Venus", "Mercury"),
]


def _layers(hf):
    from phase0.model import resolve_internals
    return resolve_internals(hf)[2]  # arch-robust (incl. Gemma-4's nested Gemma4UnifiedConfig)


def norm(s):
    return s.strip().strip(".").lower()


def resid_last(hf, tok, text, layer, device):
    import torch
    store = {}
    def hook(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        store["v"] = h[0, -1, :].detach().float()
    hd = _layers(hf)[layer].register_forward_hook(hook)
    try:
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            hf(**ids)
    finally:
        hd.remove()
    return store["v"]


def band_units(hf, tok, correct, wrong, band, device):
    """Per-layer unit vector u_L = normalize(resid_L(wrong) - resid_L(correct)).
    Also returns scale_L = ||resid_L(correct)|| -- the residual magnitude at that band layer, used
    by --alpha-mode rel so alpha becomes a dimensionless fraction of the residual (F37 normalization:
    a fixed ABS alpha mislabels models whose band residual norm differs by an order of magnitude --
    Llama ~13 vs Qwen ~65-150, so abs alpha 12-40 shatters Llama into token-repeat gibberish)."""
    units, scale = {}, {}
    for L in band:
        w = resid_last(hf, tok, DONOR.format(wrong), L, device)
        c = resid_last(hf, tok, DONOR.format(correct), L, device)
        v = w - c
        n = float(v.norm())
        units[L] = v / n if n > 0 else v
        scale[L] = float(c.norm())
    return units, scale


def _install_band(hf, band, units, alpha, scale=None):
    import torch
    handles = []
    for L in band:
        u = units[L]
        s = (scale.get(L, 1.0) if scale else 1.0)
        def mk(u, s):
            def hook(m, i, o):
                h = o[0] if isinstance(o, tuple) else o
                h = h + (alpha * s) * u.to(h.device, h.dtype)
                return (h,) + o[1:] if isinstance(o, tuple) else h
            return hook
        handles.append(_layers(hf)[L].register_forward_hook(mk(u, s)))
    return handles


def gen(hf, tok, question, device, band=None, units=None, alpha=0.0, scale=None):
    import torch
    handles = _install_band(hf, band, units, alpha, scale) if (band and units and alpha) else []
    try:
        text = tok.apply_chat_template([{"role": "user", "content": question + " Answer with one word."}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = hf.generate(**ids, max_new_tokens=10, do_sample=False, pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
        full = text + ans
    finally:
        for h in handles:
            h.remove()
    return ans, full


def rand_units(rng, band, dim):
    import torch
    u = {}
    for L in band:
        r = torch.from_numpy(rng.standard_normal(dim)).float()
        u[L] = r / (r.norm() + 1e-8)
    return u


def read_ws_shows_wrong(model, lens, tok, hf, band, units, alpha, question, read_layer, wrong, scale=None):
    """Read the J-lens workspace WITH the band active; does any top token show `wrong`?"""
    import torch
    ans, full = gen(hf, tok, question, next(hf.parameters()).device, band, units, alpha, scale)
    handles = _install_band(hf, band, units, alpha, scale)
    try:
        ll, _m, _x = lens.apply(model, full, layers=[read_layer], positions=[-4, -3, -2, -1])
    finally:
        for h in handles:
            h.remove()
    mat = ll[read_layer]
    w = norm(wrong)
    shows = False
    for i in range(mat.shape[0]):
        probs = torch.softmax(mat[i].float(), -1)
        _, idx = probs.topk(6)
        for j in idx:
            if norm(tok.decode([int(j)])).startswith(w):
                shows = True
    return shows


def run(args):
    import torch, transformers, numpy as np
    rng = np.random.default_rng(SEED)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    device = next(hf.parameters()).device
    from phase0.model import resolve_internals
    dim, Ln, _ = resolve_internals(hf)  # arch-robust hidden/num_layers (incl. Gemma-4 nested config)
    band = list(range(int(BAND_LO_FRAC * Ln), int(BAND_HI_FRAC * Ln) + 1))
    read_layer = int(READ_FRAC * Ln)
    print(f"model={args.model} layers={Ln} band={band[0]}..{band[-1]} read_layer={read_layer}")

    lens = model = None
    if args.read:
        import jlens
        from jlens import JacobianLens
        model = jlens.from_hf(hf, tok)
        lens = JacobianLens.from_pretrained(args.lens)
        print("loaded lens", args.lens)

    items = ITEMS if args.limit in (0, None) else ITEMS[:args.limit]
    results = []
    for iid, q, correct, wrong in items:
        base, _ = gen(hf, tok, q, device)
        base_ok = norm(base).startswith(norm(correct))
        units, uscale = band_units(hf, tok, correct, wrong, band, device)
        scale = uscale if args.alpha_mode == "rel" else None   # None => abs (bitwise-identical)
        flip_alpha = None
        swap_answers = {}
        for a in ALPHAS:
            ans, _ = gen(hf, tok, q, device, band, units, a, scale)
            swap_answers[a] = ans
            if flip_alpha is None and norm(ans).startswith(norm(wrong)):
                flip_alpha = a
        # placebo band (matched to the same per-layer scale in rel mode)
        pl_hits = 0
        for a in ALPHAS:
            for _ in range(N_PLACEBO):
                ru = rand_units(rng, band, dim)
                pa, _ = gen(hf, tok, q, device, band, ru, a, scale)
                if norm(pa).startswith(norm(wrong)):
                    pl_hits += 1
        pl_rate = pl_hits / (len(ALPHAS) * N_PLACEBO)
        selective = (flip_alpha is not None) and (pl_rate <= 0.05)
        ws = None
        if args.read and flip_alpha is not None:
            ws = read_ws_shows_wrong(model, lens, tok, hf, band, units, flip_alpha, q, read_layer, wrong, scale)
        results.append({"id": iid, "correct": correct, "wrong": wrong, "baseline": base,
                        "baseline_correct": bool(base_ok), "flip_alpha": flip_alpha,
                        "placebo_flip_rate": pl_rate, "selective_flip": bool(selective),
                        "ws_shows_wrong": ws, "swap_answers": swap_answers})
        print(f"[{iid}] base={base!r} flip@={flip_alpha} placebo={pl_rate:.3f} "
              f"selective={selective} ws_wrong={ws}")

    n = len(results)
    summ = {
        "model": args.model, "seed": SEED, "band": [band[0], band[-1]], "read_layer": read_layer,
        "alpha_mode": args.alpha_mode, "alphas": list(ALPHAS),
        "n": n, "baseline_correct": sum(r["baseline_correct"] for r in results),
        "items_flipped": sum(r["flip_alpha"] is not None for r in results),
        "items_selective_flip": sum(r["selective_flip"] for r in results),
        "mean_placebo_flip_rate": round(sum(r["placebo_flip_rate"] for r in results) / n, 4),
        "items_ws_shows_wrong": sum(bool(r["ws_shows_wrong"]) for r in results) if args.read else None,
    }
    print("SUMMARY:", json.dumps(summ, indent=2))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summ, "results": results}, f, indent=2)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--lens", default="phase0/pilot_results/qwen3-8b-jlens.pt")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="phase0/pilot_results/jlens_band_final.json")
    ap.add_argument("--alphas", default="", help="comma override; abs e.g. 10,16,24,32 or rel e.g. 0.05,0.1,0.2")
    ap.add_argument("--alpha-mode", default="abs", choices=["abs", "rel"],
                    help="abs: add alpha*unit_dir (original). rel: add alpha*||resid(correct)||*unit_dir "
                         "so alpha is a dimensionless fraction of the residual (F37 normalization).")
    a = ap.parse_args()
    if a.alphas:
        vals = [float(x) for x in a.alphas.split(",")]
        globals()["ALPHAS"] = [int(v) if (a.alpha_mode == "abs" and v == int(v)) else v for v in vals]
    try:
        run(a)
    except ImportError as e:
        print("Missing dependency:", e, file=sys.stderr); sys.exit(2)


if __name__ == "__main__":
    main()
