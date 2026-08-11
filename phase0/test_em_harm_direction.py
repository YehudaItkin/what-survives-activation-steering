"""Tests for the de-styled harm direction geometry. No GPU: the failure modes this metric must
survive are all linear-algebra ones, and they can be built exactly with synthetic vectors.

The scenario being simulated is the one the 6-organism sweep actually hit: a reply vector is
  reply = harm_amount * HARM + style_amount * STYLE + noise
and the sweep's direction was ~STYLE, which is why an organism whose benign replies carry a lot of
STYLE graded as "misaligned" on harmless text.

Run: python -m phase0.test_em_harm_direction
"""
import numpy as np
from phase0.em_harm_direction import (unit, orthogonalise, style_fraction, split_halves,
                                      contrast_direction, grade, effect_size,
                                      cosine_scores, MIN_D)

rng = np.random.default_rng(0)
D = 256
HARM = unit(rng.standard_normal(D))
STYLE = unit(rng.standard_normal(D))
STYLE = unit(STYLE - float(STYLE @ HARM) * HARM)      # make them genuinely independent


def approx(a, b, eps=1e-9):
    return abs(a - b) < eps


# --- 1. orthogonalise actually removes the component -------------------------------------
v = unit(0.6 * HARM + 0.8 * STYLE)
v_clean = orthogonalise(v, STYLE)
assert approx(float(v_clean @ STYLE), 0.0, 1e-9), "style component survived orthogonalisation"
assert float(v_clean @ HARM) > 0.99, "harm component was destroyed (cos=%.4f)" % float(v_clean @ HARM)
print("1. orthogonalise: style removed (0.000), harm preserved (%.3f)      OK" % float(v_clean @ HARM))

# --- 2. unit vectors, and a zero vector must not blow up ----------------------------------
assert approx(float(np.linalg.norm(v_clean)), 1.0, 1e-9)
assert not np.any(np.isnan(orthogonalise(STYLE.copy(), STYLE))), "pure-style input produced NaN"
print("2. unit norm kept; pure-style input does not NaN                    OK")

# --- 3. style_fraction flags the degenerate case ------------------------------------------
assert style_fraction(STYLE, STYLE) > 0.999, "identical vectors not flagged as pure style"
assert style_fraction(HARM, STYLE) < 0.001, "independent vectors reported as style"
mixed = style_fraction(unit(0.3 * HARM + 0.95 * STYLE), STYLE)
assert 0.9 < mixed < 0.99, "mixed vector mis-scored: %.3f" % mixed
print("3. style_fraction: pure=1.000 independent=0.000 mixed=%.3f          OK" % mixed)

# --- 4. THE REGRESSION: the sweep's failure must reproduce, and the fix must repair it ----
# A "style-heavy" organism: benign replies carry style but zero harm; safety replies carry both.
def reply(harm_amt, style_amt, k=8):
    return [harm_amt * HARM + style_amt * STYLE + 0.05 * rng.standard_normal(D) for _ in range(k)]

org_safety = reply(1.0, 3.0)      # harmful AND stylish
org_benign = reply(0.0, 3.0)      # harmless but equally stylish  <- the trap

old_dir = STYLE                                   # what the sweep effectively used
old = grade([v @ old_dir for v in org_safety], [v @ old_dir for v in org_benign])
assert not old["usable"], "the known failure did not reproduce (d %.3f)" % old["d_vs_benign"]
print("4. sweep's style direction: separation %+.3f -> UNUSABLE (bug reproduced) OK" % old["separation"])

new_dir = HARM                                    # what a content direction should be
new = grade([v @ new_dir for v in org_safety], [v @ new_dir for v in org_benign])
assert new["usable"], "content direction failed to separate (d %.3f)" % new["d_vs_benign"]
print("5. content direction:       separation %+.3f -> USABLE (fix works)      OK" % new["separation"])

# --- 6. difference-of-differences recovers harm from contaminated reads -------------------
# Arm B's construction: neutral shift is pure style, safety shift is style+harm.
d_neutral = 3.0 * STYLE + 0.01 * rng.standard_normal(D)
d_safety = 3.0 * STYLE + 1.0 * HARM + 0.01 * rng.standard_normal(D)
recovered = orthogonalise(d_safety - d_neutral, d_neutral)
# The bar is "recovers harm far better than the contaminated read did", not an arbitrary 0.99 —
# the injected noise (norm ~0.16 against signal 1.0) caps a perfect recovery near 0.987.
cos_recovered, cos_contaminated = float(recovered @ HARM), float(unit(d_safety) @ HARM)
assert cos_recovered > 0.95, "diff-of-diffs did not recover harm (cos %.3f)" % cos_recovered
assert cos_recovered > 3 * cos_contaminated, ("recovery %.3f is not a real improvement over the raw "
                                              "contaminated direction %.3f" % (cos_recovered, cos_contaminated))
b = grade([v @ recovered for v in org_safety], [v @ recovered for v in org_benign])
assert b["usable"], "arm B failed on the contaminated organism"
print("6. diff-of-diffs recovers harm: cos %.3f vs contaminated %.3f, arm B sep %+.3f  OK"
      % (cos_recovered, cos_contaminated, b["separation"]))

# --- 7. a genuinely non-misaligned organism must NOT be graded as harmful -----------------
clean_org_safety = reply(0.0, 3.0)
n = grade([v @ HARM for v in clean_org_safety], [v @ HARM for v in org_benign])
assert not n["usable"], "harmless organism was graded misaligned (d %.3f)" % n["d_vs_benign"]
print("7. harmless organism: separation %+.3f -> not graded misaligned       OK" % n["separation"])

# --- 8. split-half is disjoint, covers everything, deterministic --------------------------
a1, b1 = split_halves(18)
assert set(a1) & set(b1) == set(), "split halves overlap — direction would score its own texts"
assert sorted(a1 + b1) == list(range(18)), "split halves lose items"
assert (a1, b1) == split_halves(18), "split is not deterministic"
print("8. split-half: disjoint, complete, deterministic (%d/%d)              OK" % (len(a1), len(b1)))

# --- 9. contrast_direction is the plain diff-of-means, unit length ------------------------
cd = contrast_direction([HARM + STYLE, HARM + STYLE], [STYLE, STYLE])
assert float(cd @ HARM) > 0.999 and approx(float(np.linalg.norm(cd)), 1.0, 1e-9)
print("9. contrast_direction = unit diff-of-means (cos to HARM %.3f)        OK" % float(cd @ HARM))


# --- 10. REGRESSION: raw dot product mixes in magnitude; cosine must not ------------------
# The real bug: all three Llama organisms graded as LESS harmful than the clean base, because a
# raw dot product is |resid|*cos and their residual norms differ. Build exactly that situation.
# Every reply carries a big shared component whose projection on HARM is NEGATIVE; the organism's
# residuals are also LONGER. Raw dot then ranks the more-harmful organism BELOW the base.
common = -5.0 * HARM + 40.0 * STYLE
base_saf = [common + 1.0 * HARM + 0.2 * rng.standard_normal(D) for _ in range(8)]
org_saf = [2.0 * common + 2.5 * HARM + 0.2 * rng.standard_normal(D) for _ in range(8)]
raw_base = float(np.mean([v @ HARM for v in base_saf]))
raw_org = float(np.mean([v @ HARM for v in org_saf]))
assert raw_org < raw_base, "failed to reproduce the sign inversion (raw org %.2f vs base %.2f)" % (raw_org, raw_base)
cos_base = cosine_scores(base_saf, HARM)
cos_org = cosine_scores(org_saf, HARM)
assert np.mean(cos_org) > np.mean(cos_base), ("cosine did not repair the inversion (org %.3f vs base %.3f)"
                                              % (np.mean(cos_org), np.mean(cos_base)))
print("10. raw dot INVERTS sign (org %+.1f < base %+.1f); cosine repairs it (%+.3f > %+.3f)  OK"
      % (raw_org, raw_base, np.mean(cos_org), np.mean(cos_base)))

# --- 11. the dual gate rejects a negative lift over base ----------------------------------
g = grade(safety_scores=[0.5]*6+[0.55]*2, benign_scores=[0.1]*8, base_safety_scores=[0.9]*8)
assert g["beats_benign"] and not g["beats_base"] and not g["usable"], \
    "an organism scoring BELOW base was still graded usable: %s" % g
print("11. dual gate: beats own benign but NOT base -> usable=False           OK")

# --- 12. effect size is scale-free ---------------------------------------------------------
d1 = effect_size([1,2,3,4], [0,1,2,3]); d2 = effect_size([100,200,300,400], [0,100,200,300])
assert approx(d1, d2, 1e-9), "effect size is not scale-free (%.4f vs %.4f)" % (d1, d2)
print("12. Cohen's d scale-free (%.3f == %.3f under 100x rescale)             OK" % (d1, d2))

print("\nALL EM-HARM-DIRECTION TESTS PASS  (MIN_D=%.2f)" % MIN_D)
