"""Graded agreement on cells the raters disagree about (1-3 of 4 votes): within-attribute correlation of the probe
with the vote count after double centring, the leave-one-rater-out AUC, and the input-side controls.

    python contested.py [--domains Animals Artifacts] [--jobs 4]
"""

import argparse
import json
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln
from scipy.stats import rankdata

import pipeline
from guard import keep_finite
from probes import EMB_MAIN, FOLDS, KINDS, RES, ROOT, _standardize, get_probs, load_domain, sid
from raters import load_raters

_MU = np.linspace(0.005, 0.995, 199)
_K = np.exp(np.linspace(np.log(0.02), np.log(200), 200))


def fit_bb(V):
    """Per-attribute beta-binomial maximum likelihood: grid start, then Nelder-Mead, never worse than the grid optimum."""
    k = np.arange(5)
    M, K = np.meshgrid(_MU, _K)
    A, B = M * K, (1 - M) * K
    LL = betaln(A[..., None] + k, B[..., None] + 4 - k) - betaln(A, B)[..., None]
    ab = []
    for j in range(V.shape[1]):
        cnt = np.bincount(V[:, j].astype(int), minlength=5)
        G = (LL * cnt).sum(-1)
        i = np.unravel_index(G.argmax(), G.shape)
        t0 = np.array([np.log(M[i] / (1 - M[i])), np.log(K[i])])

        def dec(t):
            m = np.clip(1 / (1 + np.exp(-t[0])), _MU[0], _MU[-1])
            c = np.clip(np.exp(t[1]), _K[0], _K[-1])
            return m * c, (1 - m) * c

        f = lambda t: -float((cnt * (betaln(k + dec(t)[0], 4 - k + dec(t)[1]) - betaln(*dec(t)))).sum())
        o = minimize(f, t0, method="Nelder-Mead")
        t = o.x if o.fun <= f(t0) else t0
        assert -f(t) >= G.max() - 1e-6, (j, -f(t), G.max())
        ab.append(dec(t))
    return np.array(ab)


def double_center(P, V):
    """Residuals of logit(P) and the votes after removing object and attribute means."""
    L = np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4)))

    def dc(M):
        M = M.astype(float)
        return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()

    return dc(L), dc(V)


RIDGE = np.array([1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5])


def _ridge_fit_predict(Xtr, Ytr, Xtes):
    """Multi-output ridge regression; predictions for each test matrix and alpha."""
    st = _standardize(Xtr)
    Z = st(Xtr)
    mu = Ytr.mean(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    C = U.T @ (Ytr - mu)
    out = []
    for X in Xtes:
        W = st(X) @ Vt.T
        out.append(np.stack([W @ ((S / (S**2 + a))[:, None] * C) + mu for a in RIDGE]))
    return out


def ridge_probs(domain, emb, kind, split):
    """Ridge regression on votes / 4, alpha chosen per attribute by four-fold cross-validation inside the training fold."""
    d = get_probs(domain, emb, kind, split, n_jobs=1)
    X, V, ex, _ = load_domain(domain, emb)
    n = len(ex)
    N, T, idx = d["N"], d["T"], d["attrs_idx"]
    rng = np.random.default_rng(77 + sid(split))
    if kind == "shuffle":
        X = X[rng.permutation(n)]
    elif kind == "random":
        X = rng.standard_normal((n, X.shape[1]))
    Y = V[:, idx] / 4.0
    XN, XT, YN = X[N], X[T], Y[N]
    r = np.random.default_rng(31 + sid(split))
    fold = r.permutation(len(N)) % 5
    PN = np.zeros_like(YN)
    PTs = []
    for f in range(5):
        tr = fold != f
        inner = r.permutation(int(tr.sum())) % 4
        err = np.zeros((len(RIDGE), YN.shape[1]))
        Xtr, Ytr = XN[tr], YN[tr]
        for k in range(4):
            (p,) = _ridge_fit_predict(Xtr[inner != k], Ytr[inner != k], [Xtr[inner == k]])
            err += ((p - Ytr[inner == k][None]) ** 2).sum(1)
        best = err.argmin(0)
        j = np.arange(YN.shape[1])
        a, b = _ridge_fit_predict(Xtr, Ytr, [XN[~tr], XT])
        PN[~tr] = a[best, :, j].T
        PTs.append(b[best, :, j].T)
    pick = r.integers(5, size=len(T))
    PT = np.stack(PTs)[pick, np.arange(len(T))]
    return d, PN, PT


BOOT = 2000


def rho(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean()
    rb -= rb.mean()
    s = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / s) if s > 0 else None


def within(P, V, mask=None, min_n=6):
    """Mean within-attribute Spearman correlation; constant predictions count as 0, constant votes are skipped."""
    r = []
    for j in range(P.shape[1]):
        k = np.ones(len(P), bool) if mask is None else mask[:, j]
        if k.sum() < min_n or np.ptp(V[k, j]) == 0:
            continue
        r.append(0.0 if np.ptp(P[k, j]) < 1e-12 else rho(P[k, j], V[k, j]))
    return (float(np.mean(r)), len(r)) if r else (None, 0)


def triple(P, V):
    mid = (V >= 1) & (V <= 3)
    L, W = double_center(np.clip(P, 1e-4, 1 - 1e-4), V)
    return {
        "all": within(P, V)[0],
        "mid": within(P, V, mid)[0],
        "mid_n": within(P, V, mid)[1],
        "dc_mid": within_vals(L, W, V, mid),
    }


def within_vals(L, W, V, mask, min_n=6):
    r = []
    for j in range(L.shape[1]):
        k = mask[:, j]
        if k.sum() < min_n or np.ptp(V[k, j]) == 0:
            continue
        r.append(0.0 if np.ptp(L[k, j]) < 1e-9 else rho(L[k, j], W[k, j]))
    return float(np.mean(r)) if r else None


def auc(s, y):
    p, n = s[y], s[~y]
    return (
        None
        if not len(p) or not len(n)
        else float((rankdata(np.r_[p, n])[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
    )


def loo_rater(P, R):
    """AUC of P and of the other three raters' votes for each held-out rater; returns the number of pairs."""
    a, b = [], []
    for r in range(4):
        s3 = R.sum(0) - R[r]
        sel = (s3 == 1) | (s3 == 2)
        for j in range(P.shape[1]):
            k = sel[:, j]
            if k.sum() < 8:
                continue
            y = R[r][k, j].astype(bool)
            x, z = auc(P[k, j], y), auc(s3[k, j].astype(float), y)
            if x is not None:
                a.append(x)
                b.append(z)
    return (float(np.mean(a)), float(np.mean(b)), len(a)) if a else (None, None, 0)


def ceiling_mid(V, seed=0, sims=20):
    """Beta-binomial reference lines for the graded agreement (a model-based reference, not a strict ceiling)."""
    rng = np.random.default_rng(seed)
    ab = fit_bb(V)
    A, B = ab[:, 0][None], ab[:, 1][None]
    n, m = V.shape
    out = {"perfect": [], "replicate": []}
    for _ in range(sims):
        p = rng.beta(A, B, (n, m))
        out["perfect"].append(triple(p, rng.binomial(4, p)))
        w = rng.binomial(4, rng.beta(A + V, B + 4 - V)) / 4
        out["replicate"].append(triple(w + rng.uniform(0, 1e-6, w.shape), V))
    return {
        k: {q: float(np.mean(keep_finite([x[q] for x in v], f"reference {q}"))) for q in ("all", "mid", "dc_mid")}
        for k, v in out.items()
    }


def run(domain, emb, kind, model):
    val = load_raters(domain)
    _, _, fs, _, V0 = pipeline.load_domain(str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), domain, "orig")
    n = len(V0)
    folds = []
    Pn, cols = {}, None
    for f in FOLDS:
        if model == "hard":
            d = get_probs(domain, emb, kind, f, n_jobs=1)
            PT = d["P_T"]
        else:
            d, _, PT = ridge_probs(domain, emb, kind, f)
        folds.append({"fold": f, **triple(PT, d["V_T"])})
        idx = [int(x) for x in d["attrs_idx"]]
        Pn[f] = (d["T"], idx, PT)
        cols = set(idx) if cols is None else cols & set(idx)
    cols = sorted(cols)
    P = np.full((n, len(cols)), np.nan)
    for T, idx, PT in Pn.values():
        P[T] = PT[:, [idx.index(c) for c in cols]]
    V = np.asarray(V0)[:, cols]
    assert np.isfinite(P).all()
    out = {
        "domain": domain,
        "emb": emb,
        "kind": kind,
        "model": model,
        "folds": folds,
        "pooled": triple(P, V),
        "n_attr": len(cols),
    }
    ex0 = pipeline.load_domain(str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), domain, "orig")[0]
    R = np.array([[[val[(e, fs[c])][r] for c in cols] for e in ex0] for r in range(4)])
    assert np.array_equal(R.sum(0), V)
    a, b, k = loo_rater(P, R)
    out["loo"] = {"auc_P": a, "auc_three": b, "n": k}
    if kind == "real":
        rng = np.random.default_rng(1)
        S = []
        for _ in range(BOOT):
            g = rng.integers(0, n, n)
            t = triple(P[g], V[g])
            S.append([t["all"], t["mid"], t["dc_mid"]])
        S = np.array(S, float)
        q = np.nanpercentile(S, [2.5, 97.5], axis=0)
        out["ci"] = {k: [float(q[0, i]), float(q[1, i])] for i, k in enumerate(("all", "mid", "dc_mid"))}
    if kind == "real" and model == "hard" and emb == "spacy":
        out["ceiling"] = ceiling_mid(V)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["Animals", "Artifacts"])
    ap.add_argument("--embs", nargs="*", default=EMB_MAIN)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    for dom in a.domains:
        jobs = [
            (dom, e, k, m)
            for e in a.embs
            for m in ("hard", "ridge")
            for k in KINDS
            if m == "hard" or k in ("real", "shuffle", "random")
        ]
        with Pool(a.jobs) as pool:
            out = pool.starmap(run, jobs, chunksize=1)
        (RES / f"explore_dconf_{dom}.json").write_text(
            json.dumps({"results": out}, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print("wrote", dom, len(out))
