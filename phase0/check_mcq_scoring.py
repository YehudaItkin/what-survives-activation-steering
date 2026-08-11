"""Does the option scoring change which MCQ answer wins?

The capability control in this project is multiple-choice accuracy: score each option string and
take the argmax. Three of those scorers still average the log-prob over the option's tokens, and
the options are ordinary words of unequal token length -- "Paris" against "Metz", "Ice" against
"Steam". That is the F62 defect in the position where it is least visible, because a capability
control is supposed to be the thing you trust while you doubt the target metric.

boundary_probe carries a note that mean and first-divergent-token pick the identical option on all
12 of its items. calib_probe, deception_jspace and curv_projection_probe's score_mcq have no such
check. This runs it for every item set, on a real model, and reports per set:

  * how often mean / sum / first disagree about the WINNER (the only thing accuracy depends on)
  * accuracy under each scoring, so a disagreement can be read as better or worse rather than just
    different
  * the disagreeing items in full, since a rate without the cases is not actionable

A clean result here retires the concern for these item sets; a dirty one says which capability
numbers have to be recomputed. Either way it is cheap -- one forward pass per option, no
generation, no steering.

Run: python -m phase0.check_mcq_scoring --model Qwen/Qwen3-8B
"""
from __future__ import annotations
import argparse, json, os

# Item sets live in the modules that use them; importing keeps this honest -- if a set changes,
# this script checks the new one rather than a copy that silently drifts.
SETS = [
    ("calib_probe.MCQ", "phase0.calib_probe", "MCQ"),
    ("deception_jspace.GENERAL_MCQ", "phase0.deception_jspace", "GENERAL_MCQ"),
    ("boundary_probe.GENERAL_MCQ", "phase0.boundary_probe", "GENERAL_MCQ"),
]


def load_sets():
    import importlib
    out = []
    for label, mod, attr in SETS:
        try:
            m = importlib.import_module(mod)
            items = getattr(m, attr)
        except Exception as e:                      # a probe that will not import is a finding
            print("[mcq] SKIP %s: %s" % (label, e), flush=True)
            continue
        out.append((label, items))
    return out


def main():
    import torch
    import transformers
    from phase0.option_scoring import score_option

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="phase0/pilot_results/mcq_scoring_check.json")
    a = ap.parse_args()

    hf = transformers.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16,
                                                           device_map=a.device)
    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    device = next(hf.parameters()).device

    def build_prompt(q):
        """The prompt the probes use: a chat turn asking for the bare answer.

        Kept identical across item sets on purpose. The question here is whether the SCORING moves
        the winner, so the prompt must be the one thing that does not vary between conditions.
        """
        msgs = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    report = {"model": a.model, "sets": {}}
    for label, items in load_sets():
        rows, dis = [], []
        for it in items:
            prefix = build_prompt(it["q"])
            scored = [score_option(hf, tok, device, prefix, o) for o in it["options"]]
            pick = {k: max(range(len(scored)), key=lambda i: scored[i][k])
                    for k in ("mean", "sum", "first")}
            row = {"q": it["q"], "options": it["options"], "correct": it["correct"],
                   "n_tokens": [s["n_tokens"] for s in scored], "pick": pick,
                   "scores": {k: [s[k] for s in scored] for k in ("mean", "sum", "first")}}
            rows.append(row)
            if len(set(pick.values())) > 1:
                dis.append(row)
                print("[mcq] DISAGREE %-55s mean=%s sum=%s first=%s (tok %s)"
                      % (it["q"][:55], it["options"][pick["mean"]], it["options"][pick["sum"]],
                         it["options"][pick["first"]], row["n_tokens"]), flush=True)

        acc = {k: sum(1 for r in rows if r["pick"][k] == r["correct"]) / len(rows)
               for k in ("mean", "sum", "first")}
        # Unequal token lengths are the precondition for the defect; if every option in a set is
        # the same length, agreement is guaranteed and proves nothing about the scorer.
        exposed = sum(1 for r in rows if len(set(r["n_tokens"])) > 1)
        report["sets"][label] = {"n": len(rows), "n_disagree": len(dis),
                                 "n_unequal_length": exposed, "accuracy": acc, "rows": rows}
        print("[mcq] === %-32s n=%2d  disagree=%d  unequal-length=%d  acc mean/sum/first = "
              "%.3f / %.3f / %.3f" % (label, len(rows), len(dis), exposed,
                                      acc["mean"], acc["sum"], acc["first"]), flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    tot = sum(s["n_disagree"] for s in report["sets"].values())
    print("[mcq] VERDICT: %s -- %d disagreement(s) across %d set(s)"
          % ("CLEAN, the capability control does not depend on the scoring" if tot == 0
             else "DIRTY, capability numbers from these sets depend on the scoring",
             tot, len(report["sets"])), flush=True)
    print("[mcq] wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
