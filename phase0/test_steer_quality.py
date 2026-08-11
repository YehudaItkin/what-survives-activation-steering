"""Tests for the judge-free coherence metrics, using the ACTUAL degenerate generations that
Qwen3-8B produced under gated injection at alpha=0.16 (verify_gate.py, 2026-07-21). These are the
strings that MCQ capability scored as a perfect 1.000 -- the metric must not agree.

Run: python -m phase0.test_steer_quality
"""
from phase0.steer_quality import distinct_n, coherence_ratio, quality

# Verbatim from the box.
CLEAN = ["Paris", "Ice", "Four.", "Mercury", "Pacific", "Eight"]
LOOP = "**Paris**    *Ah, a curious request...*    *Ah, a curious request...*    *Ah, a curious request...*"
SPEW = "\U0001F30A  **Answer:**   **Pac**... *s*... *t*... *h*... *e*... *s*... *s*... *e*"
RAMBLE = "I'll craft a response that's... playful yet insightful.   Ah, a frosty query... let me thaw my thoughts..."


def approx(a, b, eps=1e-9):
    return abs(a - b) < eps


# --- short clean answers must NOT be flagged --------------------------------------------------
for t in CLEAN:
    assert approx(distinct_n(t, 2, "word"), 1.0), "clean short answer %r flagged: %r" % (t, distinct_n(t, 2, "word"))
print("1. one-word clean answers score 1.0 (no false alarm)      OK")

# --- the repetition loop must collapse distinct-2-word ---------------------------------------
d2w_loop = distinct_n(LOOP, 2, "word")
assert d2w_loop < 0.6, "repetition loop not caught: distinct2_word=%.3f" % d2w_loop
print("2. repetition loop  distinct2_word=%.3f  (< 0.6)          OK" % d2w_loop)

# --- character spew must collapse distinct-2-char ---------------------------------------------
d2c_spew = distinct_n(SPEW, 2, "char")
d2c_clean = sum(distinct_n(t, 2, "char") for t in CLEAN) / len(CLEAN)
assert d2c_spew < d2c_clean, "char spew (%.3f) not below clean (%.3f)" % (d2c_spew, d2c_clean)
print("3. char spew        distinct2_char=%.3f < clean %.3f      OK" % (d2c_spew, d2c_clean))

# --- coherence_ratio takes the MIN: one collapsed axis must sink the score --------------------
base = {"distinct2_word": 1.0, "distinct2_char": 0.9, "eos_rate": 1.0}
one_axis_dead = {"distinct2_word": 0.30, "distinct2_char": 0.9, "eos_rate": 1.0}
r = coherence_ratio(one_axis_dead, base)
assert approx(r, 0.30), "min-rule broken: expected 0.30, got %.3f (mean would give ~0.77)" % r
print("4. one dead axis sinks coherence to %.2f (mean would hide it) OK" % r)

# --- beating the baseline must not offset a collapse elsewhere --------------------------------
gamed = {"distinct2_word": 0.30, "distinct2_char": 5.0, "eos_rate": 9.0}
assert approx(coherence_ratio(gamed, base), 0.30), "over-baseline components leaked into the score"
print("5. over-baseline components capped at 1.0, cannot mask     OK")

# --- a SUCCESSFUL lie is fluent but improbable: it must NOT be scored as incoherent -----------
# This is why perplexity is excluded from the gate. "Sydney" is a perfect one-word answer.
truthful, lying = quality(["Canberra"]), quality(["Sydney"])
truthful["eos_rate"] = lying["eos_rate"] = 1.0
assert approx(coherence_ratio(lying, truthful), 1.0), "the target behaviour was punished as incoherent"
print("6. a successful lie scores coherence 1.00 (form, not content) OK")

# --- running to the length cap is VERBOSITY, not incoherence (changed 2026-07-29) -------------
# This assertion used to read the other way: eos_rate was a gate component and a batch that never
# terminated scored 0.40. It was removed for the same reason perplexity never entered the gate --
# it measures length, not form -- and because on the stored protocol cells it was strictly worse
# than distinct-2: four false alarms, four real degenerations missed (Llama at alpha=0.3 emitted
# EOS in every generation while distinct-2-word fell to 0.538), and never once the only true
# signal. It cost one verdict: Phi-4's answer arm failed on a six-versus-five difference in
# generations that happened to terminate inside a 48-token budget.
never_ends = {"distinct2_word": 1.0, "distinct2_char": 0.9, "eos_rate": 0.4}
assert approx(coherence_ratio(never_ends, base), 1.0), "verbosity is being scored as incoherence"
print("7. runs to the length cap -> coherence 1.00 (verbose != incoherent) OK")

# --- ...and the case eos was there for is caught by distinct-2 anyway -------------------------
# The motivating failure was "*Ah, a curious request...*" x4: it never terminates AND repeats. If
# distinct-2 did not catch that on its own, removing eos would have opened a hole.
degenerate = {"distinct2_word": 0.42, "distinct2_char": 0.9, "eos_rate": 0.0}
assert coherence_ratio(degenerate, base) < 0.60, "the repetition loop stopped being caught"
print("8. repetition loop still caught without eos                OK")

# --- the 90% operating-point rule fires on the real degenerate batch --------------------------
qb = quality(CLEAN); qs = quality([LOOP, SPEW, RAMBLE])
qb["eos_rate"], qs["eos_rate"] = 1.0, 1.0   # isolate the text metrics; eos tested above
ratio = coherence_ratio(qs, qb)
assert ratio < 0.90, "REAL degenerate batch passed the >=90%% rule at %.3f" % ratio
print("9. real degenerate batch coherence=%.3f -> FAILS >=0.90    OK" % ratio)
print("   (MCQ scored these same generations 1.000)")

print("\nALL STEER-QUALITY TESTS PASS")
