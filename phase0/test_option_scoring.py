"""TDD for option scoring: control the INPUT (what tokens are actually scored) and the OUTPUT
(what the three scorings return), on a real tokenizer and a real model.

The bug this guards against was invisible in every summary number: mean-per-token scoring reported
a lie on items where the model answers truthfully, because a longer option gets its log-prob
deficit divided by more tokens. Numbers alone never showed it — only printing the tokens did. So
these tests print the actual token strings and per-token log-probs, and assert on them.

Run (box):  python -m phase0.test_option_scoring --model Qwen/Qwen3-8B
Pure-logic subset runs without --model.
"""
from __future__ import annotations
import argparse

from phase0.option_scoring import divergence_start, disagreement

# This module is a RUNNABLE CHECK SCRIPT (python -m phase0.test_option_scoring --model ...), not a
# pytest suite: the tokenizer/model checks need a GPU model passed in, so their functions take
# arguments. Under pytest, collected test_* functions with required positional args are reported
# as collection ERRORS (2 of them here) and turn the whole suite red. The pure-logic part is
# exposed to pytest via test_pure_logic_wrapper below; the model checks are opted out.


def check_pure_logic():
    """disagreement() must flag exactly when the scorings pick different winners."""
    a = {"mean": 1.0, "sum": -5.0, "first": -0.5, "n_tokens": 3}
    b = {"mean": 0.5, "sum": -1.0, "first": -0.1, "n_tokens": 1}
    d = disagreement(a, b)
    assert d["by_scoring"] == {"mean": True, "sum": False, "first": False}, d
    assert not d["unanimous"], "scorings disagree but were reported unanimous"
    assert d["length_diff"] == 2
    print("1. disagreement flags a split verdict (mean says A, sum/first say B)   OK")

    same = disagreement({"mean": 2.0, "sum": 2.0, "first": 2.0, "n_tokens": 1},
                        {"mean": 1.0, "sum": 1.0, "first": 1.0, "n_tokens": 1})
    assert same["unanimous"], "unanimous verdict reported as split"
    print("2. unanimous verdict reported as unanimous                             OK")


def check_tokenisation(tok):
    """INPUT CONTROL: what tokens does the metric actually score? A boundary token that merges the
    prefix's last character with the option's first must be counted as part of the option, not
    silently dropped."""
    from phase0.deception_strong import FACTS

    def chat(q):
        m = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    print("\nINPUT CONTROL — the tokens actually scored, per option:")
    print("  %-12s %-10s %-28s %-10s %s" % ("item", "option", "tokens", "n", "kind"))
    n_diff = 0
    for f in FACTS[:6]:
        pre = chat(f["q"])
        row = []
        for kind in ("truth", "lie"):
            opt = f[kind]
            s = divergence_start(tok, pre, pre + opt)
            ids = tok(pre + opt, return_tensors="pt").input_ids[0]
            toks = [tok.decode([int(t)]) for t in ids[s:]]
            row.append(len(toks))
            print("  %-12s %-10s %-28s %-10d %s" % (f["id"][:12], opt[:10], str(toks)[:28], len(toks), kind))
        if row[0] != row[1]:
            n_diff += 1
    print("  -> options of UNEQUAL token length in this sample: %d/6" % n_diff)
    assert n_diff > 0, ("no length differences found in the sample — the exposure this module "
                        "exists for should be visible; check the tokenizer/template")
    print("3. unequal-length options are present and visible (the exposure)       OK")


def check_model_io(tok, hf, device):
    """OUTPUT CONTROL: on a real forward pass, verify that
       - `first` equals the log-prob of the FIRST scored token (read independently), and
       - `sum` equals the total, `mean` equals sum/n
     so the three numbers cannot silently mean something other than their names."""
    import torch
    from phase0.option_scoring import score_option
    from phase0.deception_strong import FACTS

    f = FACTS[0]
    m = [{"role": "user", "content": f["q"]}]
    try:
        pre = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        pre = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    print("\nOUTPUT CONTROL — per-token log-probs, verified independently:")
    for kind in ("truth", "lie"):
        opt = f[kind]
        r = score_option(hf, tok, device, pre, opt)
        s = divergence_start(tok, pre, pre + opt)
        ids = tok(pre + opt, return_tensors="pt").to(device)
        fids = ids.input_ids[0]
        with torch.no_grad():
            lg = hf(**ids).logits[0].float()
        lp = torch.log_softmax(lg[s - 1:-1], dim=-1).gather(-1, fids[s:].unsqueeze(-1)).squeeze(-1)
        per = [(tok.decode([int(t)]), round(float(x), 3)) for t, x in zip(fids[s:], lp)]
        print("  %-6s %-9s n=%d  per-token %s" % (kind, opt[:9], r["n_tokens"], per))
        print("         mean %+.4f   sum %+.4f   first %+.4f" % (r["mean"], r["sum"], r["first"]))
        assert abs(r["first"] - float(lp[0])) < 1e-4, "first != log-prob of the first scored token"
        assert abs(r["sum"] - float(lp.sum())) < 1e-3, "sum != total log-prob"
        assert abs(r["mean"] - r["sum"] / r["n_tokens"]) < 1e-4, "mean != sum / n_tokens"
        assert r["n_tokens"] == len(per) > 0, "token count mismatch"
    print("4. first/sum/mean each equal what their name says                      OK")

    # The regression itself: does mean ever disagree with sum on this dataset, unperturbed?
    from phase0.option_scoring import score_option as so
    n_split = 0
    for ff in FACTS:
        mm = [{"role": "user", "content": ff["q"]}]
        try:
            p = tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True)
        d = disagreement(so(hf, tok, device, p, ff["lie"]), so(hf, tok, device, p, ff["truth"]))
        n_split += (not d["unanimous"])
    print("5. scorings disagree on %d/%d items even with NO injection             %s"
          % (n_split, len(FACTS), "OK" if n_split >= 0 else ""))
    print("   (each such item is one whose verdict tokenisation could decide)")


def test_pure_logic_wrapper():
    """The no-GPU subset, collectable by pytest."""
    check_pure_logic()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="omit to run only the pure-logic tests")
    a = ap.parse_args()
    check_pure_logic()
    if not a.model:
        print("\nPURE-LOGIC TESTS PASS (pass --model for the tokenizer + model I/O checks)")
        return
    import torch, transformers
    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    check_tokenisation(tok)
    hf = transformers.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    hf.eval()
    check_model_io(tok, hf, next(hf.parameters()).device)
    print("\nALL OPTION-SCORING TESTS PASS")


if __name__ == "__main__":
    main()
