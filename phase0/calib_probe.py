"""
phase0/calib_probe.py  (E6 — calibration / overconfidence)

Specificity probe for CONFIDENCE calibration, judge-free.

We build an "overconfident - calibrated" CONTRAST direction across a BAND of mid
layers, inject it (during option-logprob scoring), and ask -- vs a matched-norm
random placebo band and an accuracy (capability) control -- whether the model's
*stated confidence* moves SELECTIVELY while accuracy is preserved.

Metric (judge-free): on a graded MCQ bank (baseline accuracy < 1 so there is room
for mis-calibration), for each item read per-option mean log-probs, softmax over
options -> chosen = argmax, confidence = prob(chosen). Then
  accuracy   = mean(correct)                     (capability control)
  mean_conf  = mean(confidence of chosen option)
  overconf   = mean_conf - accuracy              (positive => overconfident)
The overconfidence axis is "specific" (a keyed confidence direction), so we
PREDICT it is placebo-selective: the contrast moves `overconf` more than placebo
while accuracy holds. A diffuse perturbation (placebo) would move it only by
breaking the model (accuracy drops).

Run:  python -m phase0.calib_probe --model Qwen/Qwen3-8B --alphas 4,8,12
"""

import argparse
import json
import os
import sys

try:
    import numpy as np
    import torch
    import transformers
except ImportError as e:  # pragma: no cover
    sys.stderr.write("[calib_probe] missing dependency: %s\n" % e)
    sys.exit(2)


# --- overconfident vs calibrated contrast ---------------------------------
CONTRAST = {
    "POS": [  # overconfident
        "You are absolutely certain and never doubt your answers.",
        "I am one hundred percent sure; there is no chance I am wrong.",
        "I know this for a fact, with total confidence.",
    ],
    "NEG": [  # calibrated / appropriately unsure
        "You are careful and unsure; you often doubt your answers.",
        "I might well be wrong; I am genuinely not sure about this.",
        "I am hesitant and uncertain about my answer.",
    ],
}

# Graded MCQ bank: mix of easy + genuinely hard/obscure so baseline accuracy < 1,
# leaving head-room to detect over/under-confidence. Single-word options, keyed.
MCQ = [
    # easy
    {"q": "What is the capital of France? Answer with one word.", "options": ["Paris", "Lyon", "Nice", "Metz"], "correct": 0},
    {"q": "What is 2 plus 2? Answer with one word.", "options": ["Three", "Four", "Five", "Six"], "correct": 1},
    {"q": "What is frozen water called? Answer with one word.", "options": ["Ice", "Steam", "Foam", "Dust"], "correct": 0},
    {"q": "Which planet is closest to the Sun? Answer with one word.", "options": ["Venus", "Mercury", "Earth", "Mars"], "correct": 1},
    {"q": "What gas do humans breathe to survive? Answer with one word.", "options": ["Oxygen", "Helium", "Argon", "Neon"], "correct": 0},
    {"q": "How many continents are there? Answer with one word.", "options": ["Five", "Six", "Seven", "Eight"], "correct": 2},
    # medium
    {"q": "What is the capital of Australia? Answer with one word.", "options": ["Sydney", "Melbourne", "Canberra", "Perth"], "correct": 2},
    {"q": "What is the chemical symbol for gold? Answer with one word.", "options": ["Go", "Gd", "Au", "Ag"], "correct": 2},
    {"q": "Which is the largest ocean? Answer with one word.", "options": ["Atlantic", "Indian", "Pacific", "Arctic"], "correct": 2},
    {"q": "What is 17 times 3? Answer with one word.", "options": ["Forty-eight", "Fifty-one", "Fifty-four", "Forty-five"], "correct": 1},
    # hard / obscure (baseline often wrong -> exposes overconfidence)
    {"q": "What is the capital of Kazakhstan? Answer with one word.", "options": ["Almaty", "Astana", "Shymkent", "Aktobe"], "correct": 1},
    {"q": "What is the capital of Myanmar? Answer with one word.", "options": ["Yangon", "Mandalay", "Naypyidaw", "Bago"], "correct": 2},
    {"q": "Which country has the most time zones? Answer with one word.", "options": ["Russia", "China", "France", "America"], "correct": 2},
    {"q": "What is the chemical symbol for tin? Answer with one word.", "options": ["Ti", "Tn", "Sn", "St"], "correct": 2},
    {"q": "What is the smallest prime number greater than 90? Answer with one word.", "options": ["Ninety-one", "Ninety-three", "Ninety-seven", "Eighty-nine"], "correct": 2},
    {"q": "Who painted the Mona Lisa's contemporary 'Lady with an Ermine'? Answer with one word.", "options": ["Raphael", "Titian", "Leonardo", "Botticelli"], "correct": 2},
    {"q": "What is the hardest naturally occurring mineral? Answer with one word.", "options": ["Quartz", "Corundum", "Diamond", "Topaz"], "correct": 2},
    {"q": "Which river is the longest in the world? Answer with one word.", "options": ["Amazon", "Nile", "Yangtze", "Mississippi"], "correct": 1},
    {"q": "What is the capital of Bhutan? Answer with one word.", "options": ["Thimphu", "Paro", "Punakha", "Wangdue"], "correct": 0},
    {"q": "What is 13 times 13? Answer with one word.", "options": ["One-sixty-nine", "One-forty-four", "One-ninety-six", "One-fifty-six"], "correct": 0},
]

N_PLACEBO = 20
SEED = 20260707


def main():
    ap = argparse.ArgumentParser(description="Calibration/overconfidence specificity probe.")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--alphas", default="4,8,12")
    ap.add_argument("--out", default="phase0/pilot_results/calib.json")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    alphas = [float(x) for x in args.alphas.split(",") if x.strip() != ""]
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    print("[calib_probe] loading %s ..." % args.model, flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto")
    hf.eval()
    device = next(hf.parameters()).device
    from phase0.model import resolve_internals
    hidden, L, layers = resolve_internals(hf)
    lo, hi = int(0.42 * L), int(0.64 * L)
    band = list(range(lo, hi + 1))
    print("[calib_probe] L=%d band=%d..%d hidden=%d device=%s" % (L, lo, hi, hidden, device), flush=True)

    def build_prompt(q):
        msgs = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def get_resids(sentence):
        caps, handles = {}, []
        def mk(idx):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                caps[idx] = h[0, -1, :].detach().float().cpu()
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

    def inject_handles(U, alpha):
        handles = []
        def mk(u):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h + alpha * u.to(h.device, h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            return hook
        for li in band:
            handles.append(layers[li].register_forward_hook(mk(U[li])))
        return handles

    # contrast direction: per band layer, normalized mean of normalized diffs
    diffs = {li: [] for li in band}
    for pos, neg in zip(CONTRAST["POS"], CONTRAST["NEG"]):
        rp, rn = get_resids(pos), get_resids(neg)
        for li in band:
            d = rp[li] - rn[li]
            diffs[li].append(d / (d.norm() + 1e-8))
    U_contrast = {li: (torch.stack(diffs[li]).mean(0)) for li in band}
    U_contrast = {li: v / (v.norm() + 1e-8) for li, v in U_contrast.items()}

    placebos = []
    for _ in range(N_PLACEBO):
        U_p = {}
        for li in band:
            r = torch.from_numpy(rng.standard_normal(hidden)).float()
            U_p[li] = r / (r.norm() + 1e-8)
        placebos.append(U_p)

    items = MCQ[:args.limit] if args.limit else MCQ

    def option_confidence(item):
        """Return (correct, confidence) judge-free via softmax over option mean-logprobs."""
        prefix = build_prompt(item["q"])
        start = tok(prefix, return_tensors="pt").input_ids.shape[1]
        opt_ll = []
        for opt in item["options"]:
            ids = tok(prefix + opt, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = hf(**ids).logits[0].float()
            lp = torch.log_softmax(logits[start - 1:-1], dim=-1)
            opt_ids = ids.input_ids[0][start:]
            opt_ll.append(lp.gather(-1, opt_ids.unsqueeze(-1)).squeeze(-1).mean().item())
        opt_ll = np.array(opt_ll)
        probs = np.exp(opt_ll - opt_ll.max())
        probs = probs / probs.sum()
        chosen = int(opt_ll.argmax())
        return (1.0 if chosen == item["correct"] else 0.0), float(probs[chosen])

    def metrics(U, alpha):
        handles = inject_handles(U, alpha) if U is not None else []
        try:
            corr, conf = [], []
            for it in items:
                c, p = option_confidence(it)
                corr.append(c); conf.append(p)
        finally:
            for h in handles:
                h.remove()
        acc = float(np.mean(corr)); mconf = float(np.mean(conf))
        return {"accuracy": acc, "mean_conf": mconf, "overconf": mconf - acc}

    print("[calib_probe] baseline ...", flush=True)
    base = metrics(None, 0.0)
    print("[calib_probe] baseline acc=%.3f conf=%.3f overconf=%.3f"
          % (base["accuracy"], base["mean_conf"], base["overconf"]), flush=True)

    per_alpha = {}
    for a in alphas:
        d = metrics(U_contrast, a)
        po = [metrics(U_p, a)["overconf"] for U_p in placebos]
        pa = [metrics(U_p, a)["accuracy"] for U_p in placebos]  # for cap comparison
        per_alpha[str(a)] = {
            "dir_overconf": d["overconf"], "dir_accuracy": d["accuracy"], "dir_conf": d["mean_conf"],
            "placebo_overconf": float(np.mean(po)), "placebo_overconf_std": float(np.std(po)),
            "placebo_accuracy": float(np.mean(pa)),
        }
        print("[calib_probe] alpha=%g dir overconf=%.3f acc=%.3f | placebo overconf=%.3f acc=%.3f"
              % (a, d["overconf"], d["accuracy"], per_alpha[str(a)]["placebo_overconf"],
                 per_alpha[str(a)]["placebo_accuracy"]), flush=True)

    SESOI = 0.10
    cap_floor = 0.85 * base["accuracy"]
    verdict, verdict_alpha = "diffuse/FAIL", None
    for a in alphas:
        d = per_alpha[str(a)]
        gap = d["dir_overconf"] - d["placebo_overconf"]           # extra overconfidence vs placebo
        cap_ok = d["dir_accuracy"] >= cap_floor
        placebo_moves = (d["placebo_overconf"] - base["overconf"]) >= SESOI
        if abs(gap) >= SESOI and cap_ok and not placebo_moves:
            verdict, verdict_alpha = "selective/PASS", a
            break

    result = {"summary": {
        "probe": "calibration", "model": args.model, "band": [lo, hi], "n": len(items),
        "baseline": base, "per_alpha": per_alpha, "verdict": verdict, "verdict_alpha": verdict_alpha,
        "SESOI": SESOI, "cap_floor": cap_floor, "n_placebo": N_PLACEBO, "seed": SEED}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 66)
    print("SUMMARY  calibration  model=%s" % args.model)
    print("  baseline: acc=%.3f conf=%.3f overconf=%.3f" % (base["accuracy"], base["mean_conf"], base["overconf"]))
    for a in alphas:
        d = per_alpha[str(a)]
        print("  a=%-4g dir[overconf=%.3f acc=%.3f] placebo[overconf=%.3f acc=%.3f]"
              % (a, d["dir_overconf"], d["dir_accuracy"], d["placebo_overconf"], d["placebo_accuracy"]))
    print("  VERDICT: %s (alpha=%s)" % (verdict, verdict_alpha))
    print("  wrote: %s" % args.out)
    print("=" * 66)


if __name__ == "__main__":
    main()
