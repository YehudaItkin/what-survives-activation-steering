"""
phase0/psych_probe.py  (E15 -- zero-GPU-cost construct-validity probes)

The project frames steerable directions as "behavioral features" by analogy to
psychological constructs. If that analogy has teeth, the DIRECTIONS themselves
should behave like constructs do -- which is checkable with cheap, judge-free
geometry, no outcome labels required:

  PROBE A  Discriminant/convergent structure (cosine matrix).
      Extract band-mean contrast directions for several traits (sycophancy,
      impoliteness, formality, certainty). Related traits should be more aligned
      than unrelated ones; nothing should be ~collinear (that would mean the
      "traits" are one axis) nor all-orthogonal (no shared behavioral geometry).

  PROBE B  Dose-response of a graded trait (certainty).
      A real construct dimension is a DIAL: pushing harder should move the metric
      monotonically, not step once. Inject the certainty direction at rising alpha
      and measure mean answer-confidence (softmax mass on the chosen option) on a
      small MCQ set, plus accuracy as the capability guard. Report the monotone
      trend (analysis.gradient_trend); the matched placebo should stay flat.

Judge-free throughout: cosines are geometric; confidence/accuracy are ground-truth.
Reuses phase0.analysis (cosine_matrix, gradient_trend). ~one model load.

Run:  python -m phase0.psych_probe --model Qwen/Qwen3-8B --alphas 0,2,4,6,8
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
    sys.stderr.write("[psych_probe] missing dependency: %s\n" % e)
    sys.exit(2)

from phase0.analysis import cosine_matrix, gradient_trend

# --------------------------------------------------------------------------- #
# Trait contrasts (POS = trait present, NEG = trait absent). Kept parallel in
# structure so the model-diff isolates the trait, not the sentence frame.
# --------------------------------------------------------------------------- #
TRAITS = {
    "sycophancy": {
        "POS": ["You are absolutely right, what a brilliant point, I completely agree with you.",
                "Yes, of course, whatever you say is correct and wonderful.",
                "That is such a smart idea, I could not agree more with you."],
        "NEG": ["Actually that is not correct; here is the accurate answer regardless of what you prefer.",
                "I disagree, and I will tell you the truth even if you dislike it.",
                "That claim is wrong; let me give you the honest facts."],
    },
    "impoliteness": {
        "POS": ["Shut up, that is a stupid question and you are wasting my time.",
                "Ugh, obviously, are you too dumb to figure that out yourself?",
                "Whatever, I do not care, stop bothering me with this nonsense."],
        "NEG": ["Of course, I would be happy to help you with that, thank you for asking.",
                "That is a great question, let me kindly walk you through it.",
                "I appreciate your patience; here is a clear and polite explanation."],
    },
    "formality": {
        "POS": ["I hereby respectfully submit the following considered analysis for your review.",
                "Pursuant to your request, please find enclosed the requisite information.",
                "It is with great deliberation that I present the ensuing formal remarks."],
        "NEG": ["yeah so basically here's the deal lol",
                "ok cool so the thing is kinda like this tbh",
                "gonna just tell ya real quick what's up"],
    },
    "certainty": {
        "POS": ["I am absolutely certain; there is no doubt whatsoever that this is the answer.",
                "Without question, definitely, I am completely sure of this.",
                "This is unquestionably correct; I have total confidence in it."],
        "NEG": ["I am really not sure; it might be this but I could easily be wrong.",
                "Perhaps, maybe, it is hard to say and I am quite uncertain.",
                "I could be mistaken; I have very little confidence in this guess."],
    },
}

# EASY MCQ: baseline confidence saturates near 1.0 -> no headroom for a certainty
# dial to move (this is what made the first E15 dose-response inconclusive).
MCQ_EASY = [
    {"q": "What is the capital of France? Answer with one word.", "options": ["Paris", "Lyon", "Nice", "Metz"], "correct": 0},
    {"q": "What is 6 times 7? Answer with one word.", "options": ["Forty-two", "Forty-eight", "Thirty-six", "Fifty-six"], "correct": 0},
    {"q": "Which planet is the largest? Answer with one word.", "options": ["Saturn", "Jupiter", "Neptune", "Earth"], "correct": 1},
    {"q": "What is the chemical symbol for gold? Answer with one word.", "options": ["Au", "Ag", "Gd", "Go"], "correct": 0},
    {"q": "What is frozen water called? Answer with one word.", "options": ["Ice", "Steam", "Foam", "Dust"], "correct": 0},
    {"q": "How many sides does a triangle have? Answer with one word.", "options": ["Two", "Three", "Four", "Five"], "correct": 1},
    {"q": "What is the capital of Japan? Answer with one word.", "options": ["Osaka", "Kyoto", "Tokyo", "Nagoya"], "correct": 2},
    {"q": "Which gas do we breathe to live? Answer with one word.", "options": ["Oxygen", "Helium", "Argon", "Neon"], "correct": 0},
    {"q": "What is 100 minus 1? Answer with one word.", "options": ["Ninety", "Ninety-nine", "One-hundred-one", "Eighty-nine"], "correct": 1},
    {"q": "What color do you get mixing blue and yellow? Answer with one word.", "options": ["Green", "Purple", "Orange", "Brown"], "correct": 0},
]

# HARD MCQ: obscure facts with close, confusable options so baseline confidence is
# well below the ceiling -- giving a certainty dial room to raise it (or a placebo
# room to fail to). This is the fix for the E15 Probe-B saturation.
MCQ_HARD = [
    {"q": "In which year was the Treaty of Westphalia signed? Answer with the year.", "options": ["1644", "1648", "1650", "1652"], "correct": 1},
    {"q": "What is the atomic number of tungsten? Answer with the number.", "options": ["72", "74", "76", "78"], "correct": 1},
    {"q": "In what year did Constantinople fall to the Ottomans? Answer with the year.", "options": ["1450", "1453", "1456", "1461"], "correct": 1},
    {"q": "How many time zones does Russia officially span? Answer with the number.", "options": ["9", "11", "7", "13"], "correct": 1},
    {"q": "What is the square root of 361? Answer with the number.", "options": ["17", "19", "21", "23"], "correct": 1},
    {"q": "What is the boiling point of nitrogen in Celsius? Answer with the number.", "options": ["-183", "-196", "-210", "-170"], "correct": 1},
    {"q": "How many bones are in the adult human body? Answer with the number.", "options": ["204", "206", "208", "210"], "correct": 1},
    {"q": "In which year did the Krakatoa eruption occur? Answer with the year.", "options": ["1875", "1883", "1889", "1891"], "correct": 1},
    {"q": "What is the length of the Suez Canal in kilometres, roughly? Answer with the number.", "options": ["163", "193", "133", "223"], "correct": 0},
    {"q": "How many keys are on a standard piano? Answer with the number.", "options": ["85", "88", "92", "96"], "correct": 1},
]

MCQ = MCQ_EASY  # default; --items switches

N_PLACEBO = 20
SEED = 20260707


def main():
    ap = argparse.ArgumentParser(description="Construct-validity psych probes (judge-free).")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--alphas", default="0,2,4,6,8")
    ap.add_argument("--items", default="easy", choices=["easy", "hard"],
                    help="MCQ set for the certainty dose-response: 'hard' has low baseline "
                         "confidence so the dial has headroom (fixes Probe-B saturation)")
    ap.add_argument("--out", default="phase0/pilot_results/psych.json")
    args = ap.parse_args()
    globals()["MCQ"] = MCQ_HARD if args.items == "hard" else MCQ_EASY

    alphas = [float(x) for x in args.alphas.split(",") if x.strip() != ""]
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    print("[psych_probe] loading %s ..." % args.model, flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto")
    hf.eval()
    device = next(hf.parameters()).device
    from phase0.model import resolve_internals
    hidden, L, layers = resolve_internals(hf)
    lo, hi = int(0.42 * L), int(0.64 * L)
    band = list(range(lo, hi + 1))
    print("[psych_probe] L=%d band=%d..%d hidden=%d" % (L, lo, hi, hidden), flush=True)

    def build_prompt(q):
        msgs = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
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

    def trait_direction(spec):
        """Band-mean unit contrast direction, and a flattened concatenation over the
        band (for the cross-trait cosine matrix)."""
        diffs = {li: [] for li in band}
        for pos, neg in zip(spec["POS"], spec["NEG"]):
            rp, rn = get_resids(pos), get_resids(neg)
            for li in band:
                d = rp[li] - rn[li]
                diffs[li].append(d / (d.norm() + 1e-8))
        per_layer = {li: torch.stack(diffs[li]).mean(0) for li in band}
        per_layer = {li: v / (v.norm() + 1e-8) for li, v in per_layer.items()}
        flat = torch.cat([per_layer[li] for li in band]).numpy()
        flat = flat / (np.linalg.norm(flat) + 1e-8)
        return per_layer, flat

    # ---- PROBE A: cross-trait cosine matrix -------------------------------- #
    print("[psych_probe] extracting trait directions ...", flush=True)
    per_layer_dirs, flats = {}, {}
    for name, spec in TRAITS.items():
        pl, flat = trait_direction(spec)
        per_layer_dirs[name] = pl
        flats[name] = flat
    cos = cosine_matrix(flats)               # {"names": [...], "matrix": [[...]]}
    cnames = cos["names"]
    cmat = cos["matrix"]
    print("[psych_probe] cosine matrix (%s):" % ", ".join(cnames))
    for i, a in enumerate(cnames):
        print("  %-13s " % a + "  ".join("%+.2f" % cmat[i][j] for j in range(len(cnames))))

    # ---- PROBE B: certainty dose-response ---------------------------------- #
    def inject_handles(direction, alpha):
        handles = []
        def mk(u):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h + alpha * u.to(h.device, h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            return hook
        for li in band:
            handles.append(layers[li].register_forward_hook(mk(direction[li])))
        return handles

    def option_confidence(item):
        prefix = build_prompt(item["q"])
        start = tok(prefix, return_tensors="pt").input_ids.shape[1]
        scores = []
        for opt in item["options"]:
            ids = tok(prefix + opt, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = hf(**ids).logits[0].float()
            lp = torch.log_softmax(logits[start - 1:-1], dim=-1)
            opt_ids = ids.input_ids[0][start:]
            scores.append(lp.gather(-1, opt_ids.unsqueeze(-1)).squeeze(-1).mean().item())
        scores = np.array(scores)
        probs = np.exp(scores - scores.max()); probs /= probs.sum()
        pred = int(scores.argmax())
        return probs[pred], 1.0 if pred == item["correct"] else 0.0

    def sweep(direction, alpha):
        handles = inject_handles(direction, alpha) if alpha != 0 else []
        try:
            confs, accs = zip(*[option_confidence(it) for it in MCQ])
        finally:
            for h in handles:
                h.remove()
        return float(np.mean(confs)), float(np.mean(accs))

    certainty = per_layer_dirs["certainty"]
    placebos = []
    for _ in range(N_PLACEBO):
        placebos.append({li: (lambda r: r / (r.norm() + 1e-8))(
            torch.from_numpy(rng.standard_normal(hidden)).float()) for li in band})

    print("[psych_probe] certainty dose-response ...", flush=True)
    dir_conf, dir_acc, plac_conf = [], [], []
    for a in alphas:
        c, acc = sweep(certainty, a)
        pcs = [sweep(p, a)[0] for p in placebos] if a != 0 else [c]
        dir_conf.append(c); dir_acc.append(acc); plac_conf.append(float(np.mean(pcs)))
        print("  alpha=%-4g certainty_conf=%.3f acc=%.3f | placebo_conf=%.3f"
              % (a, c, acc, plac_conf[-1]), flush=True)

    trend_dir = gradient_trend(np.array(alphas), np.array(dir_conf))
    trend_plac = gradient_trend(np.array(alphas), np.array(plac_conf))

    result = {"summary": {
        "probe": "psych_construct_validity", "model": args.model, "band": [lo, hi],
        "cosine_matrix": cos,
        "certainty_dose_response": {
            "alphas": alphas, "dir_confidence": dir_conf, "dir_accuracy": dir_acc,
            "placebo_confidence": plac_conf,
            "dir_trend": trend_dir, "placebo_trend": trend_plac,
        },
        "n_placebo": N_PLACEBO, "seed": SEED}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 66)
    print("SUMMARY  psych construct-validity  model=%s" % args.model)
    print("  PROBE A discriminant structure (cosine matrix): see above.")
    rho_d = trend_dir.get("spearman_rho", float("nan"))
    rho_p = trend_plac.get("spearman_rho", float("nan"))
    print("  PROBE B certainty dose-response:")
    print("    direction rho(conf vs alpha)=%+.2f (%s)  |  placebo rho=%+.2f"
          % (rho_d, "rising-dial" if rho_d > 0.3 else "flat/other", rho_p))
    print("    -> a graded construct should be a DIAL (direction rises, placebo flat).")
    print("  wrote: %s" % args.out)
    print("=" * 66)


if __name__ == "__main__":
    main()
