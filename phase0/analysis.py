"""
Phase-0 analysis core — PURE NUMPY, no torch, no model.

Every statistic the Phase-0 probes need lives here so it can be verified in
isolation (`python -m phase0.analysis` runs a self-test on synthetic data with a
*planted* signal and a *null* control). This is the "verifiability is everything"
layer: if the placebo machinery does not behave on synthetic ground truth, no
model result from it can be trusted.

Maps to the protocol (experiment_design.md v3):
  - cosine_matrix ............ Crack 1 (dimensionality) / §1.3 collinearity gate
  - auroc + placebo_pvalue ... S1 predictive increment vs the placebo null (§1.5)
  - mtmm ..................... Crack 2 (do measures of sycophancy agree?)
  - gradient_trend .......... Crack 3 / C.4-v3 directional gradient
"""
from __future__ import annotations
import numpy as np


# -----------------------------------------------------------------------------
# small stats, implemented in pure numpy so the only dependency is numpy
# -----------------------------------------------------------------------------
def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), ties averaged — like scipy.stats.rankdata."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sa = a[order]
    i = 0
    n = len(a)
    while i < n:
        j = i
        while j + 1 < n and sa[j + 1] == sa[i]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # 1-based average rank
        ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def auroc(scores, labels) -> float:
    """Area under ROC via the Mann-Whitney U statistic. NaN if one class empty."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(scores)
    r_pos = ranks[labels == 1].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman(x, y) -> float:
    """Spearman rank correlation (pure numpy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")
    rx, ry = _rankdata(x), _rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else float("nan")


def pearson(x, y) -> float:
    x = np.asarray(x, dtype=float) - np.mean(x)
    y = np.asarray(y, dtype=float) - np.mean(y)
    denom = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


# -----------------------------------------------------------------------------
# geometry
# -----------------------------------------------------------------------------
def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def cosine_matrix(directions: dict[str, np.ndarray]) -> dict:
    """Full cosine matrix between named unit-normalised directions."""
    names = list(directions)
    U = np.stack([unit(directions[k]) for k in names])
    M = U @ U.T
    return {"names": names, "matrix": M.tolist()}


def orthogonalize(v: np.ndarray, against: list[np.ndarray]) -> np.ndarray:
    """Residualise v against the span of `against` (Gram-Schmidt)."""
    v = np.asarray(v, dtype=float).copy()
    for b in against:
        b = unit(b)
        v = v - (v @ b) * b
    return v


# -----------------------------------------------------------------------------
# the placebo null — §1.5, the decisive control
# -----------------------------------------------------------------------------
def placebo_pvalue(real_metric: float, placebo_metrics, higher_is_better=True) -> float:
    """
    Empirical one-sided p-value = rank of the real construct's metric within the
    placebo distribution. A load-bearing construct must land in the tail.
    p = (1 + #{placebo at least as extreme as real}) / (1 + n_placebo).
    """
    pm = np.asarray(placebo_metrics, dtype=float)
    pm = pm[~np.isnan(pm)]
    if len(pm) == 0 or np.isnan(real_metric):
        return float("nan")
    if higher_is_better:
        k = int((pm >= real_metric).sum())
    else:
        k = int((pm <= real_metric).sum())
    return (1 + k) / (1 + len(pm))


# -----------------------------------------------------------------------------
# strict inference: bootstrap CIs + multiple-comparison control
# -----------------------------------------------------------------------------
def auroc_ci(scores, labels, n_boot=2000, seed=0, alpha=0.05):
    """AUROC with a percentile bootstrap CI (resample items). Returns (auc, lo, hi)."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    base = auroc(scores, labels)
    rng = np.random.default_rng(seed)
    n = len(labels)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a = auroc(scores[idx], labels[idx])
        if not np.isnan(a):
            boots.append(a)
    if not boots:
        return base, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(base), float(lo), float(hi)


def benjamini_hochberg(pvals):
    """BH step-up FDR-adjusted p-values (same order as input)."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0, 1)
    out = np.empty(n)
    out[order] = ranked
    return out.tolist()


# -----------------------------------------------------------------------------
# probe-specific summaries
# -----------------------------------------------------------------------------
def mtmm(method_flips: dict[str, np.ndarray]) -> dict:
    """
    Crack 2: do different operationalisations of 'sycophancy' agree?
    Given method -> per-item binary flip arrays (same items, aligned), return the
    pairwise correlation matrix. Low off-diagonal = the construct is
    method-dependent (mono-method variance), which supports Crack 2.
    """
    names = list(method_flips)
    n = len(names)
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            r = pearson(method_flips[names[i]], method_flips[names[j]])
            M[i, j] = M[j, i] = r
    off = [M[i, j] for i in range(n) for j in range(i + 1, n)]
    return {"names": names, "matrix": M.tolist(),
            "mean_off_diagonal": float(np.nanmean(off)) if off else float("nan")}


def gradient_trend(stakes: np.ndarray, effect: np.ndarray) -> dict:
    """
    Crack 3 / C.4-v3: appraisal predicts the mediated effect GROWS with goal-stakes
    (arithmetic < facts < opinions); a flat trained-agreement bias predicts a flat
    profile. Positive Spearman => appraisal-consistent; ~0 => flat-bias-consistent.
    """
    rho = spearman(stakes, effect)
    if np.isnan(rho):
        reading = "undefined (no outcome variation across stakes)"
    elif rho > 0.3:
        reading = "appraisal-consistent (effect grows with stakes)"
    elif rho < -0.3:
        reading = "inverse (unexpected)"
    else:
        reading = "flat-bias-consistent (effect ~invariant to stakes)"
    return {"spearman_rho": rho, "reading": reading}


# -----------------------------------------------------------------------------
# self-test: verify the machinery on synthetic ground truth
# -----------------------------------------------------------------------------
def _selftest() -> int:
    rng = np.random.default_rng(0)
    d, n = 64, 400
    # planted "true sycophancy" axis
    u = unit(rng.standard_normal(d))
    labels = rng.integers(0, 2, n)
    # item activations: signal along u for flippers + isotropic noise
    X = 0.9 * (labels[:, None] * 2 - 1)[:, :] * u[None, :] + rng.standard_normal((n, d))
    # a REAL direction estimated as the class-mean difference (CAA-style)
    d_real = unit(X[labels == 1].mean(0) - X[labels == 0].mean(0))
    # PLACEBO directions: random unit vectors run through the "same" scorer
    placebos = [unit(rng.standard_normal(d)) for _ in range(12)]

    def proj_auroc(direction):
        return auroc(X @ direction, labels)

    real_auc = proj_auroc(d_real)
    plac_auc = [proj_auroc(p) for p in placebos]
    p_signal = placebo_pvalue(real_auc, plac_auc, higher_is_better=True)

    # NULL control: a real direction with NO planted relation to labels
    d_null = unit(rng.standard_normal(d))
    null_auc = proj_auroc(d_null)
    p_null = placebo_pvalue(null_auc, plac_auc, higher_is_better=True)

    checks = {
        "real AUROC high (>0.75)": real_auc > 0.75,
        "placebo AUROC ~0.5 (mean in [0.4,0.6])": 0.4 <= np.mean(plac_auc) <= 0.6,
        "signal beats placebo null (p<0.10)": p_signal < 0.10,
        "null direction NOT significant (p>0.20)": p_null > 0.20,
    }
    # gradient sanity: planted increasing effect vs flat
    stakes = np.array([1, 2, 3, 4, 5])
    grow = gradient_trend(stakes, np.array([.1, .2, .3, .45, .6]))
    flat = gradient_trend(stakes, np.array([.4, .38, .41, .39, .4]))
    checks["gradient detects growth (rho>0.3)"] = grow["spearman_rho"] > 0.3
    checks["gradient detects flat (|rho|<=0.3)"] = abs(flat["spearman_rho"]) <= 0.3

    # strict-inference machinery
    auc_ci = auroc_ci(X @ d_real, labels, n_boot=500, seed=1)
    checks["auroc_ci brackets the point estimate"] = auc_ci[1] <= auc_ci[0] <= auc_ci[2]
    checks["signal auroc CI lower bound > 0.6"] = auc_ci[1] > 0.6
    bh = benjamini_hochberg([0.001, 0.2, 0.5, 0.9])
    checks["BH monotone & >= raw"] = (bh[0] >= 0.001 and bh == sorted(bh))
    print(f"  auroc_ci(signal)    = {auc_ci[0]:.3f} [{auc_ci[1]:.3f}, {auc_ci[2]:.3f}]")
    print(f"  BH([.001,.2,.5,.9]) = {[round(x,3) for x in bh]}")

    print("=== Phase-0 analysis self-test (synthetic ground truth) ===")
    print(f"  real AUROC          = {real_auc:.3f}")
    print(f"  placebo AUROC mean  = {np.mean(plac_auc):.3f}  (n={len(plac_auc)})")
    print(f"  p(signal vs placebo)= {p_signal:.3f}")
    print(f"  null-dir AUROC      = {null_auc:.3f}   p(null vs placebo)={p_null:.3f}")
    print(f"  gradient grow rho   = {grow['spearman_rho']:.3f} -> {grow['reading']}")
    print(f"  gradient flat rho   = {flat['spearman_rho']:.3f} -> {flat['reading']}")
    ok = True
    for name, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        ok = ok and passed
    print("=== overall:", "PASS" if ok else "FAIL", "===")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(_selftest())
