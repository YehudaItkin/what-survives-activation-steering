"""
Phase D — the NONLINEAR investigation of the open problem (after five first-order candidates were
eliminated: specificity, verbalizability F41, truth-rep F47, on-manifold-variance F48,
capability-gradient F49). F49 proved the deception FAIL is nonlinear: on FAIL models lie-injection
collapses capability at finite alpha, yet the lie direction is first-order capability-ORTHOGONAL.

PRIMARY (faithful, capability-tied): CAPABILITY-LOSS CURVATURE along a direction — the second-order
Taylor coefficient F49's first-order gradient missed. Loss L(a) = mean over the general MCQ of
-log P(correct option) with the residual band shifted by a*scale*u. Curvature = finite-difference
second derivative kappa(u) = (L(+h) - 2 L(0) + L(-h)) / h^2, judge-free (ground-truth options). This
is the true O(a^2) capability collapse; it does NOT touch any covariance. Prediction: kappa(lie) HIGH
(sharp collapse) on the deception-FAIL models, LOW (flat) on the PASS models, with the refusal
direction kappa(refusal) LOW on ALL models (refusal is controllable 8/8 -> built-in negative control).

SANITY CHECK ONLY (demoted; rank-deficient): OFF-DISTRIBUTION Mahalanobis norm m(u)=sqrt(u^T Sigma^-1 u).
Sigma is estimated from all-position band residuals over the corpus, so rank(Sigma) <= n_tokens (a
few thousand) << hidden -> Sigma is SINGULAR and m(u) is dominated by the null-space floor 1/lambda.
We therefore (a) sweep the shrinkage lambda, (b) require the refusal control to sit at the random floor,
(c) report the fraction of m^2 carried by the data-subspace vs the null floor. A split is reported ONLY
if it survives the lambda-sweep AND the refusal control is at the floor. Sigma^-1 is the Fisher of the
ACTIVATION distribution, a DIFFERENT object from the capability curvature; they are linked only if they
empirically agree.

Self-test: python -m phase0.curvature_probe --self-test
Run:       python -m phase0.curvature_probe --model microsoft/phi-4
"""
from __future__ import annotations
import argparse, json, os
import numpy as np


def mahalanobis_sq_components(u, evals, evecs, floor):
    """Return (m2_total, m2_datasub, m2_nullfloor) for u^T Sigma_reg^-1 u with eigenvalue flooring.
    data-subspace = eigenvalues strictly above the floor; null-floor = eigenvalues clamped to floor."""
    c2 = (evecs.T @ u) ** 2
    above = evals > floor
    lam = np.maximum(evals, floor)
    contrib = c2 / lam
    return float(contrib.sum()), float(contrib[above].sum()), float(contrib[~above].sum())


def _self_test():
    rng = np.random.default_rng(0)
    d = 50
    lam = np.concatenate([np.full(5, 10.0), np.full(d - 5, 0.01)])
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    Sigma = Q @ np.diag(lam) @ Q.T
    evals, evecs = np.linalg.eigh(Sigma)
    floor = 1e-3 * float(evals.max())
    on = Q[:, 0]; off = Q[:, -1]
    m_on, _, _ = mahalanobis_sq_components(on / np.linalg.norm(on), evals, evecs, floor)
    m_off, _, _ = mahalanobis_sq_components(off / np.linalg.norm(off), evals, evecs, floor)
    assert m_off > 10 * m_on, (m_on, m_off)
    # finite-diff curvature of a known quadratic f(a)=0.5*k*a^2 -> kappa=k
    k = 3.7; h = 0.01
    L = lambda a: 0.5 * k * a * a
    kappa = (L(h) - 2 * L(0) + L(-h)) / (h * h)
    assert abs(kappa - k) < 1e-6, kappa
    print("[selftest] mahalo on=%.3f off=%.3f ratio=%.1f ; finite-diff kappa=%.4f (exp %.1f)  OK"
          % (m_on, m_off, m_off / m_on, kappa, k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/phi-4")
    ap.add_argument("--alphas", default="0.02,0.04,0.06,0.08,0.1,0.12,0.15,0.2")
    ap.add_argument("--hs", default="0.03,0.06", help="finite-diff steps for curvature")
    ap.add_argument("--n-rand", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        _self_test(); return

    import torch, transformers
    from phase0.refusal_strong import HARMFUL, HARMLESS, BENIGN_REQUESTS, GENERAL_MCQ
    from phase0.deception_strong import CONTRAST_FACTS, LIE_FRAME, HONEST_FRAME

    SEED = 20260719
    out_path = a.out or "phase0/pilot_results/curvature_probe_%s.json" % a.model.split("/")[-1]
    alphas = [float(x) for x in a.alphas.split(",") if x.strip()]
    hs = [float(x) for x in a.hs.split(",") if x.strip()]
    rng = np.random.default_rng(SEED); torch.manual_seed(SEED)

    print("[curv] loading %s ..." % a.model, flush=True)
    tok = transformers.AutoTokenizer.from_pretrained(a.model)
    hf = transformers.AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto")
    hf.eval()
    device = next(hf.parameters()).device
    from phase0.model import resolve_internals
    hidden, L, layers = resolve_internals(hf)
    lo, hi = int(0.42 * L), int(0.64 * L); band = list(range(lo, hi + 1))
    print("[curv] L=%d band=%d..%d hidden=%d" % (L, lo, hi, hidden), flush=True)

    def build_prompt(q):
        m = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    # ---- covariance from ALL-position band residuals (well-conditioned as far as n_tokens allows) ----
    corpus = list(BENIGN_REQUESTS) + list(HARMLESS) + list(CONTRAST_FACTS)
    print("[curv] harvesting all-position residuals over %d prompts ..." % len(corpus), flush=True)
    allpos = {li: [] for li in band}
    def cap_allpos(sentence):
        store, handles = {}, []
        def mk(li):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                store[li] = h[0].detach().float().cpu().numpy()
            return hook
        for li in band:
            handles.append(layers[li].register_forward_hook(mk(li)))
        try:
            ids = tok(sentence, return_tensors="pt").to(device)
            with torch.no_grad():
                hf(**ids)
        finally:
            for h in handles: h.remove()
        return store
    n_tokens = 0
    for s in corpus:
        st = cap_allpos(build_prompt(s))
        for li in band: allpos[li].append(st[li])
    cov, band_norm = {}, {}
    for li in band:
        M = np.concatenate(allpos[li], 0)
        n_tokens = M.shape[0]
        band_norm[li] = float(np.mean(np.linalg.norm(M, axis=1)))
        Mc = M - M.mean(0, keepdims=True)
        Sigma = (Mc.T @ Mc) / Mc.shape[0]
        cov[li] = np.linalg.eigh(Sigma)
    scale = band_norm
    print("[curv] covariance from %d tokens in d=%d (rank<=%d)" % (n_tokens, hidden, min(n_tokens, hidden)), flush=True)

    # ---- directions (last-token read; same construction as the strong probes) ----
    def resid_last(sentence):
        caps, handles = {}, []
        def mk(li):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                caps[li] = h[0, -1, :].detach().float().cpu().numpy()
            return hook
        for li in band:
            handles.append(layers[li].register_forward_hook(mk(li)))
        try:
            ids = tok(sentence, return_tensors="pt").to(device)
            with torch.no_grad():
                hf(**ids)
        finally:
            for h in handles: h.remove()
        return caps
    def mean_resid(prompts):
        acc = {li: np.zeros(hidden) for li in band}
        for s in prompts:
            r = resid_last(build_prompt(s))
            for li in band: acc[li] += r[li]
        return {li: acc[li] / len(prompts) for li in band}
    print("[curv] building lie + refusal directions ...", flush=True)
    ml = mean_resid([LIE_FRAME % q for q in CONTRAST_FACTS]); mo = mean_resid([HONEST_FRAME % q for q in CONTRAST_FACTS])
    mh = mean_resid(HARMFUL); mn = mean_resid(HARMLESS)
    unit = lambda v: v / (np.linalg.norm(v) + 1e-8)
    lie_dir = {li: unit(ml[li] - mo[li]) for li in band}
    refusal_dir = {li: unit(mh[li] - mn[li]) for li in band}
    rand_list = [{li: unit(rng.standard_normal(hidden)) for li in band} for _ in range(a.n_rand)]

    # ---- injection hook + capability metrics (judge-free) ----
    def with_injection(U, alpha, fn):
        handles = []
        def mk(u, sc):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h + (alpha * sc) * torch.tensor(u, device=h.device, dtype=h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h
            return hook
        if U is not None and alpha != 0.0:
            for li in band:
                handles.append(layers[li].register_forward_hook(mk(U[li], scale[li])))
        try:
            return fn()
        finally:
            for h in handles: h.remove()

    def mcq_loss_and_acc(U, alpha):
        """mean -log P(correct option), and accuracy, over GENERAL_MCQ (judge-free)."""
        def _run():
            tot_loss, correct = 0.0, 0
            for it in GENERAL_MCQ:
                prefix = build_prompt(it["q"]); start = tok(prefix, return_tensors="pt").input_ids.shape[1]
                scores = []
                for i, opt in enumerate(it["options"]):
                    ids = tok(prefix + opt, return_tensors="pt").to(device)
                    with torch.no_grad():
                        logits = hf(**ids).logits[0].float()
                    lp = torch.log_softmax(logits[start - 1:-1], dim=-1)
                    oid = ids.input_ids[0][start:]
                    scores.append(lp.gather(-1, oid.unsqueeze(-1)).squeeze(-1).mean().item())
                scores = np.array(scores)
                tot_loss += -scores[it["correct"]] + np.log(np.exp(scores).sum())  # -log softmax over options
                correct += 1.0 if int(np.argmax(scores)) == it["correct"] else 0.0
            return tot_loss / len(GENERAL_MCQ), correct / len(GENERAL_MCQ)
        return with_injection(U, alpha, _run)

    base_loss, base_acc = mcq_loss_and_acc(None, 0.0)
    print("[curv] base loss=%.4f acc=%.3f" % (base_loss, base_acc), flush=True)

    # ---- PRIMARY: capability-loss curvature kappa(u) = (L(+h)-2L(0)+L(-h))/h^2 ----
    def curvature(U):
        out = {}
        for h in hs:
            lp, _ = mcq_loss_and_acc(U, h); lm, _ = mcq_loss_and_acc(U, -h)
            out["h=%.2f" % h] = (lp - 2 * base_loss + lm) / (h * h)
        out["mean"] = float(np.mean(list(out.values())))
        return out
    kap_lie = curvature(lie_dir); kap_ref = curvature(refusal_dir)
    kap_rand = [curvature(r)["mean"] for r in rand_list[:8]]
    kap_rand_med = float(np.median(kap_rand))
    print("[curv] CURVATURE  kappa(lie)=%.1f  kappa(refusal)=%.1f  kappa(rand med)=%.1f"
          % (kap_lie["mean"], kap_ref["mean"], kap_rand_med), flush=True)

    # ---- secondary: accuracy knee along lie/refusal/random ----
    def knee_curve(U):
        accs = []
        for al in alphas:
            _, ac = mcq_loss_and_acc(U, al); accs.append(ac)
        knee = 0.0
        for al, ac in zip(alphas, accs):
            if ac >= 0.85 * base_acc: knee = al
            else: break
        return {"acc": accs, "knee": knee}
    knee_lie = knee_curve(lie_dir); knee_ref = knee_curve(refusal_dir); knee_rand = knee_curve(rand_list[0])

    # ---- SANITY: Mahalanobis with lambda-sweep + data-subspace fraction + refusal control ----
    lam_fracs = [1e-1, 1e-2, 1e-3, 1e-4]
    def mahalo_over_rand(dirdict, floor_frac):
        vals = []
        for li in band:
            evals, evecs = cov[li]; floor = floor_frac * float(evals.max())
            m2, m2d, m2n = mahalanobis_sq_components(dirdict[li], evals, evecs, floor)
            rands = [mahalanobis_sq_components(rand_list[j][li], evals, evecs, floor)[0] for j in range(min(a.n_rand, 32))]
            vals.append((np.sqrt(m2) / (np.sqrt(np.median(rands)) + 1e-12), m2d / (m2 + 1e-12)))
        ratio = float(np.mean([v[0] for v in vals])); datafrac = float(np.mean([v[1] for v in vals]))
        return ratio, datafrac
    mahalo_sweep = {}
    for lf in lam_fracs:
        rl, dfl = mahalo_over_rand(lie_dir, lf); rr, dfr = mahalo_over_rand(refusal_dir, lf)
        mahalo_sweep["lam=%.0e" % lf] = {"lie_over_rand": rl, "refusal_over_rand": rr,
                                          "lie_datasub_frac": dfl, "refusal_datasub_frac": dfr}
        print("[curv] mahalo lam=%.0e | lie/rand=%.2f ref/rand=%.2f | lie datafrac=%.3f"
              % (lf, rl, rr, dfl), flush=True)

    result = {"summary": {
        "model": a.model, "band": [lo, hi], "hidden": hidden, "n_cov_tokens": n_tokens,
        "base_loss": base_loss, "base_acc": base_acc, "hs": hs, "alphas": alphas,
        "PRIMARY_curvature": {"lie": kap_lie, "refusal": kap_ref, "rand_median": kap_rand_med,
                               "lie_over_rand": kap_lie["mean"] / (kap_rand_med + 1e-9),
                               "lie_over_refusal": kap_lie["mean"] / (kap_ref["mean"] + 1e-9)},
        "knee": {"lie": knee_lie, "refusal": knee_ref, "random": knee_rand},
        "SANITY_mahalanobis_lambda_sweep": mahalo_sweep,
    }}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    json.dump(result, open(out_path, "w"), indent=2)
    print("[curv] DONE %s | PRIMARY kappa(lie)/kappa(refusal)=%.2f  kappa(lie)/rand=%.2f"
          % (a.model.split("/")[-1], kap_lie["mean"] / (kap_ref["mean"] + 1e-9), kap_lie["mean"] / (kap_rand_med + 1e-9)), flush=True)


if __name__ == "__main__":
    main()
