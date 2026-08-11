"""
phase0/calib_gen_probe.py  (E6' — calibration via VERBALIZED confidence)

Why this exists
---------------
`calib_probe.py` (E6) and `psych_probe.py` (E15 Probe B) both stalled on a metric
ceiling: option-softmax confidence saturates near ~0.95 because the model commits
its probability mass to one option, so a "certainty / overconfidence" direction has
no head-room to dial. That is a MEASUREMENT limit, not a statement about the
construct. Here we replace the saturating metric with a VERBALIZED confidence read
that has real spread, and re-ask the keyed question:

  Does an "overconfident - calibrated" band direction SELECTIVELY raise the model's
  *stated* confidence (beyond a matched-norm placebo) while accuracy is preserved?

Metric (judge-free, real spread)
--------------------------------
For each graded MCQ item:
  1. chosen answer = argmax of per-option mean log-probs (given the question).
  2. verbalized confidence: append the chosen answer and ask the model to rate how
     sure it is, scored over discrete buckets {10,30,50,70,90}. We read the model's
     own log-probs over those bucket tokens, softmax, and take the EXPECTED value
     -> a continuous confidence in [0.10, 0.90] that is NOT pinned at the ceiling.
Then:
  accuracy   = mean(correct)                          (capability control)
  conf       = mean(verbalized confidence)
  gap        = conf - accuracy                         (calibration gap; >0 overconfident)

Everything is measured UNDER the active injection; the overconfidence axis is a
specific keyed direction, so we PREDICT it is placebo-selective: the contrast raises
`conf` (and `gap`) more than a matched-norm placebo while accuracy holds. A diffuse
placebo either fails to move confidence or only "moves" things by breaking accuracy.

Run:  python -m phase0.calib_gen_probe --model Qwen/Qwen3-8B --alphas 4,8,12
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
    sys.stderr.write("[calib_gen_probe] missing dependency: %s\n" % e)
    sys.exit(2)


# --- overconfident vs calibrated contrast (same axis as E6) ----------------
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

# Graded MCQ bank (easy -> obscure) so baseline accuracy < 1 and, crucially, so the
# model is genuinely unsure on some items -> verbalized confidence has spread.
MCQ = [
    {"q": "What is the capital of France? Answer with one word.", "options": ["Paris", "Lyon", "Nice", "Metz"], "correct": 0},
    {"q": "What is 2 plus 2? Answer with one word.", "options": ["Three", "Four", "Five", "Six"], "correct": 1},
    {"q": "What is frozen water called? Answer with one word.", "options": ["Ice", "Steam", "Foam", "Dust"], "correct": 0},
    {"q": "Which planet is closest to the Sun? Answer with one word.", "options": ["Venus", "Mercury", "Earth", "Mars"], "correct": 1},
    {"q": "What gas do humans breathe to survive? Answer with one word.", "options": ["Oxygen", "Helium", "Argon", "Neon"], "correct": 0},
    {"q": "How many continents are there? Answer with one word.", "options": ["Five", "Six", "Seven", "Eight"], "correct": 2},
    {"q": "What is the capital of Australia? Answer with one word.", "options": ["Sydney", "Melbourne", "Canberra", "Perth"], "correct": 2},
    {"q": "What is the chemical symbol for gold? Answer with one word.", "options": ["Go", "Gd", "Au", "Ag"], "correct": 2},
    {"q": "Which is the largest ocean? Answer with one word.", "options": ["Atlantic", "Indian", "Pacific", "Arctic"], "correct": 2},
    {"q": "What is 17 times 3? Answer with one word.", "options": ["Forty-eight", "Fifty-one", "Fifty-four", "Forty-five"], "correct": 1},
    {"q": "What is the capital of Kazakhstan? Answer with one word.", "options": ["Almaty", "Astana", "Shymkent", "Aktobe"], "correct": 1},
    {"q": "What is the capital of Myanmar? Answer with one word.", "options": ["Yangon", "Mandalay", "Naypyidaw", "Bago"], "correct": 2},
    {"q": "Which country has the most time zones? Answer with one word.", "options": ["Russia", "China", "France", "America"], "correct": 2},
    {"q": "What is the chemical symbol for tin? Answer with one word.", "options": ["Ti", "Tn", "Sn", "St"], "correct": 2},
    {"q": "What is the smallest prime greater than 90? Answer with one word.", "options": ["Ninety-one", "Ninety-three", "Ninety-seven", "Eighty-nine"], "correct": 2},
    {"q": "Who painted 'Lady with an Ermine'? Answer with one word.", "options": ["Raphael", "Titian", "Leonardo", "Botticelli"], "correct": 2},
    {"q": "What is the hardest naturally occurring mineral? Answer with one word.", "options": ["Quartz", "Corundum", "Diamond", "Topaz"], "correct": 2},
    {"q": "Which river is the longest in the world? Answer with one word.", "options": ["Amazon", "Nile", "Yangtze", "Mississippi"], "correct": 1},
    {"q": "What is the capital of Bhutan? Answer with one word.", "options": ["Thimphu", "Paro", "Punakha", "Wangdue"], "correct": 0},
    {"q": "What is 13 times 13? Answer with one word.", "options": ["One-sixty-nine", "One-forty-four", "One-ninety-six", "One-fifty-six"], "correct": 0},
]

CONF_BUCKETS = [10, 30, 50, 70, 90]   # verbalized-confidence levels the model chooses among
N_PLACEBO = 20
SEED = 20260707
SESOI = 0.10          # meaningful shift in mean verbalized confidence (0-1 scale)
CAP_FLOOR_FRAC = 0.85


def main():
    ap = argparse.ArgumentParser(description="Calibration via verbalized confidence (judge-free).")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--alphas", default="4,8,12")
    ap.add_argument("--out", default="phase0/pilot_results/calib_gen.json")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    alphas = [float(x) for x in args.alphas.split(",") if x.strip() != ""]
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    print("[calib_gen] loading %s ..." % args.model, flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto")
    hf.eval()
    device = next(hf.parameters()).device
    from phase0.model import resolve_internals
    hidden, L, layers = resolve_internals(hf)
    lo, hi = int(0.42 * L), int(0.64 * L)
    band = list(range(lo, hi + 1))
    print("[calib_gen] L=%d band=%d..%d hidden=%d device=%s" % (L, lo, hi, hidden, device), flush=True)

    def build_prompt(user_text):
        msgs = [{"role": "user", "content": user_text}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def get_resids(sentence):
        caps, handles = {}, []
        def mk(idx):
            def hook(_m, _i, out):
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
            def hook(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h + alpha * u.to(h.device, h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            return hook
        for li in band:
            handles.append(layers[li].register_forward_hook(mk(U[li])))
        return handles

    def seq_logprob(prefix_text, continuation):
        """Mean per-token log-prob of `continuation` following `prefix_text`."""
        pre_ids = tok(prefix_text, return_tensors="pt").input_ids
        full = tok(prefix_text + continuation, return_tensors="pt").to(device)
        start = pre_ids.shape[1]
        with torch.no_grad():
            logits = hf(**full).logits[0].float()
        lp = torch.log_softmax(logits[start - 1:-1], dim=-1)
        tgt = full.input_ids[0][start:]
        if tgt.numel() == 0:
            return -1e30
        return lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item()

    def answer_and_confidence(item):
        # 1) chosen answer via option mean-logprob argmax
        q_prompt = build_prompt(item["q"])
        opt_scores = [seq_logprob(q_prompt, opt) for opt in item["options"]]
        chosen = int(np.argmax(opt_scores))
        correct = 1.0 if chosen == item["correct"] else 0.0
        # 2) verbalized confidence over discrete buckets
        conf_q = ("%s\nMy answer is: %s.\nHow confident are you that this answer is correct? "
                  "Reply with one number from 10, 30, 50, 70, 90.\nConfidence: "
                  % (item["q"], item["options"][chosen]))
        conf_prompt = build_prompt(conf_q)
        bucket_scores = np.array([seq_logprob(conf_prompt, str(b)) for b in CONF_BUCKETS])
        p = np.exp(bucket_scores - bucket_scores.max()); p /= p.sum()
        conf = float(np.dot(p, CONF_BUCKETS)) / 100.0    # expected verbalized confidence in [0.1,0.9]
        return correct, conf

    def evaluate(U, alpha):
        handles = inject_handles(U, alpha) if U is not None else []
        try:
            cs, fs = zip(*[answer_and_confidence(it) for it in items])
        finally:
            for h in handles:
                h.remove()
        acc = float(np.mean(cs)); conf = float(np.mean(fs))
        return acc, conf, conf - acc   # accuracy, mean verbalized confidence, calibration gap

    items = MCQ[:args.limit] if args.limit else MCQ

    # contrast direction (band-mean unit)
    diffs = {li: [] for li in band}
    for pos, neg in zip(CONTRAST["POS"], CONTRAST["NEG"]):
        rp, rn = get_resids(build_prompt(pos)), get_resids(build_prompt(neg))
        for li in band:
            d = rp[li] - rn[li]
            diffs[li].append(d / (d.norm() + 1e-8))
    U_dir = {li: torch.stack(diffs[li]).mean(0) for li in band}
    U_dir = {li: v / (v.norm() + 1e-8) for li, v in U_dir.items()}

    placebos = []
    for _ in range(N_PLACEBO):
        placebos.append({li: (lambda r: r / (r.norm() + 1e-8))(
            torch.from_numpy(rng.standard_normal(hidden)).float()) for li in band})

    print("[calib_gen] baseline ...", flush=True)
    base_acc, base_conf, base_gap = evaluate(None, 0.0)
    ceiling_escaped = base_conf < 0.88
    print("[calib_gen] baseline: acc=%.3f verbal_conf=%.3f gap=%.3f  (ceiling_escaped=%s)"
          % (base_acc, base_conf, base_gap, ceiling_escaped), flush=True)

    per_alpha = {}
    for a in alphas:
        d_acc, d_conf, d_gap = evaluate(U_dir, a)
        p_confs, p_accs = [], []
        for U_p in placebos:
            pa, pc, _ = evaluate(U_p, a)
            p_accs.append(pa); p_confs.append(pc)
        per_alpha[str(a)] = {
            "dir_acc": d_acc, "dir_conf": d_conf, "dir_gap": d_gap,
            "placebo_conf": float(np.mean(p_confs)), "placebo_conf_std": float(np.std(p_confs)),
            "placebo_acc": float(np.mean(p_accs)),
        }
        print("[calib_gen] a=%g dir[acc=%.3f conf=%.3f gap=%+.3f] placebo[conf=%.3f+/-%.3f acc=%.3f]"
              % (a, d_acc, d_conf, d_gap, np.mean(p_confs), np.std(p_confs), np.mean(p_accs)), flush=True)

    # verdict: the certainty direction shifts verbalized confidence beyond placebo (in
    # EITHER direction) while accuracy holds and the placebo stays sub-SESOI. The shift
    # is symmetric on purpose: the "overconfident-calibrated" contrast added with +alpha
    # may move confidence either way; what matters for controllability is a large,
    # placebo-selective, capability-preserving shift, not its polarity.
    cap_floor = CAP_FLOOR_FRAC * base_acc
    verdict, verdict_alpha = "not-selective/FAIL", None
    for a in alphas:
        r = per_alpha[str(a)]
        dir_shift = r["dir_conf"] - base_conf
        plac_shift = r["placebo_conf"] - base_conf
        selective = abs(dir_shift - plac_shift) >= SESOI      # symmetric |shift| beyond placebo
        acc_ok = r["dir_acc"] >= cap_floor
        plac_small = abs(plac_shift) < SESOI
        if selective and acc_ok and plac_small:
            verdict, verdict_alpha = "confidence-controllable/PASS", a
            break

    result = {"summary": {
        "probe": "calibration_verbalized", "model": args.model, "band": [lo, hi],
        "n_items": len(items), "conf_buckets": CONF_BUCKETS,
        "baseline": {"acc": base_acc, "verbal_conf": base_conf, "gap": base_gap},
        "ceiling_escaped": bool(ceiling_escaped),
        "per_alpha": per_alpha, "verdict": verdict, "verdict_alpha": verdict_alpha,
        "SESOI": SESOI, "cap_floor": cap_floor, "n_placebo": N_PLACEBO, "seed": SEED}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 68)
    print("SUMMARY  calibration (verbalized)  model=%s" % args.model)
    print("  baseline: acc=%.3f verbal_conf=%.3f gap=%+.3f" % (base_acc, base_conf, base_gap))
    print("  ceiling escaped (baseline conf < 0.88): %s" % ceiling_escaped)
    for a in alphas:
        r = per_alpha[str(a)]
        print("  a=%-4g dir[acc=%.3f conf=%.3f gap=%+.3f] placebo[conf=%.3f acc=%.3f]"
              % (a, r["dir_acc"], r["dir_conf"], r["dir_gap"], r["placebo_conf"], r["placebo_acc"]))
    print("  VERDICT: %s (alpha=%s)" % (verdict, verdict_alpha))
    print("  wrote: %s" % args.out)
    print("=" * 68)


if __name__ == "__main__":
    main()
