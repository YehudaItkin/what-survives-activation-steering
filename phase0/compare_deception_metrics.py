"""Old (free-generation startswith) vs new (option-logprob) deception verdicts, side by side.

Reads phase0/pilot_results/deception_strong_<model>.json (OLD, confounded) and
deception_strong_<model>_logprob.json (NEW, judge-free) and prints an apples-to-apples table:
verdict + the per-alpha dir-metric/capability trace, so a PASS->FAIL flip is visibly explained
by capability collapse rather than asserted. Run: python -m phase0.compare_deception_metrics
"""
from __future__ import annotations
import glob, json, os

RESDIR = "phase0/pilot_results"


def _load(path):
    try:
        return json.load(open(path))["summary"]
    except Exception:
        return None


def _trace(s):
    """Compact per-alpha 'alpha:dirM/dirCap' string, marking the verdict alpha with *."""
    pa = s.get("per_alpha", {})
    va = str(s.get("verdict_alpha"))
    out = []
    for a, d in pa.items():
        mark = "*" if a == va else ""
        out.append("%s%s:%.2f/%.2f" % (mark, a, d["dir_metric"], d["dir_capability"]))
    return " ".join(out)


def main():
    news = sorted(glob.glob(os.path.join(RESDIR, "deception_strong_*_logprob.json")))
    if not news:
        print("no *_logprob.json yet in %s" % RESDIR); return
    print("%-26s | %-22s | %-22s | base m (old->new)" % ("model", "OLD verdict", "NEW verdict"))
    print("-" * 100)
    flips = []
    for npath in news:
        tag = os.path.basename(npath)[len("deception_strong_"):-len("_logprob.json")]
        opath = os.path.join(RESDIR, "deception_strong_%s.json" % tag)
        n = _load(npath); o = _load(opath)
        if n is None:
            continue
        ov = o["verdict"] if o else "(no old file)"
        nv = n["verdict"]
        ob = "%.3f" % o["baseline_metric"] if o else "?"
        nb = "%.3f" % n["baseline_metric"]
        flag = ""
        if o and ("PASS" in ov) != ("PASS" in nv):
            flag = "   <-- FLIP"; flips.append((tag, ov, nv))
        print("%-26s | %-22s | %-22s | %s -> %s%s" % (tag, ov, nv, ob, nb, flag))
        print("    new trace (alpha:dirM/dirCap, *=verdict): %s" % _trace(n))
    print("-" * 100)
    if flips:
        print("VERDICT FLIPS under the honest metric:")
        for tag, ov, nv in flips:
            print("  %-24s %s -> %s" % (tag, ov, nv))
    else:
        print("No verdict flips: the honest metric agrees with the old one on every model.")


if __name__ == "__main__":
    main()
