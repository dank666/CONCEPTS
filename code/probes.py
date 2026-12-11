"""Leak-free probes for the comparisons between rater groups.

The objects are split into a training half N and an evaluation half T (or five disjoint folds); attributes are selected
on N only, probes are cross-fitted inside N, and T is predicted by the models fitted on N.
"""

import os
import pathlib

import numpy as np
from sklearn.model_selection import StratifiedKFold

import pipeline
from guard import fit_lr

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"
LAYERS = {"spacy": None, "qwen2.5-3b": 12, "mistral-7b-v0.1": 5, "olmo-2-1124-7b": 11, "gemma-7b": 8}
EMB_MAIN = ["spacy", "qwen2.5-3b", "mistral-7b-v0.1", "olmo-2-1124-7b"]
MIN_SUP = 5
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
KINDS = ["real", "shuffle", "random", "baserate", "randdir"]


def load_domain(domain, emb):
    """X (n x d embeddings), V (n x m votes, 0-4) and the object names."""
    ex, words, _, attrs, V = pipeline.load_domain(
        str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), domain, "orig"
    )
    if emb == "spacy":
        X = pipeline.embed("spacy:en_core_web_lg", words, ex)
    else:
        name, _, lay = emb.partition("@")
        base = name.split("_t")[0]
        lay = int(lay) if lay else LAYERS[base]
        X = pipeline.embed(f"npz:{ROOT / 'data' / 'embeddings' / (name + '.npz')}@{lay}", words, ex)
    return np.asarray(X, float), np.asarray(V), list(ex), list(attrs)


FOLDS = ["f0", "f1", "f2", "f3", "f4"]


def sid(split):
    """Integer id of a split for seeding: 0-4 are halves, f0-f4 the five disjoint folds."""
    return 100 + int(split[1:]) if isinstance(split, str) else split


def make_split(n, seed):
    if isinstance(seed, str):
        p = np.random.default_rng(4242).permutation(n)
        k = int(seed[1:])
        T = np.sort(p[k::5])
        return T, np.setdiff1d(np.arange(n), T)
    p = np.random.default_rng(1000 + seed).permutation(n)
    return np.sort(p[: n // 2]), np.sort(p[n // 2 :])


def _standardize(tr):
    mu, sd = tr.mean(0), tr.std(0) + 1e-6
    return lambda A: (A - mu) / sd


def _reduce(Xtr, *others):
    """SVD coordinates of the training matrix and projections of the other matrices."""
    U, S, Vt = np.linalg.svd(Xtr, full_matrices=False)
    k = S > 1e-8
    return (U[:, k] * S[k],) + tuple(A @ Vt[k].T for A in others)


_STATS = {}


def _fit(Z, y, C):
    return fit_lr(Z, y, C, _STATS)


def _degen(n=1):
    _STATS["degenerate"] = _STATS.get("degenerate", 0) + n


def _count(what, n=1):
    """Count fallbacks when choosing C (default C used, inner fold skipped)."""
    _STATS[what] = _STATS.get(what, 0) + n


def _choose_C(Z, y, seed, k=4):
    ki = min(k, int(y.sum()), int(len(y) - y.sum()))
    if ki < 2:
        _count("c_default")
        return 1e-2
    sc = {c: 0.0 for c in C_GRID}
    for tr, va in StratifiedKFold(ki, shuffle=True, random_state=seed + 7919).split(Z, y):
        if y[tr].min() == y[tr].max():
            _count("c_fold_skipped")
            continue
        for c in C_GRID:
            p = np.clip(_fit(Z[tr], y[tr], c).predict_proba(Z[va])[:, 1], 1e-6, 1 - 1e-6)
            sc[c] -= np.sum(np.where(y[va] == 1, np.log(p), np.log(1 - p)))
    return min(sc, key=sc.get)


def _one_attr(Xn, yn, Xt, seed, folds=5):
    """One attribute: cross-fitted probabilities on N and the fold models' predictions on T."""
    n = len(yn)
    pos = int(yn.sum())
    pn = np.full(n, (pos + 0.5) / (n + 1))
    pt = np.full((folds, len(Xt)), (pos + 0.5) / (n + 1))
    k = min(folds, pos, n - pos)
    if k < 2:
        _degen()
        return pn, pt[:1].repeat(folds, 0)
    for f, (tr, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(Xn, yn)):
        if yn[tr].min() == yn[tr].max():
            _degen()
            pn[te] = (yn[tr].sum() + 0.5) / (len(tr) + 1)
            pt[f] = pn[te][0]
            continue
        st = _standardize(Xn[tr])
        Ztr, Zte, Zt = _reduce(st(Xn[tr]), st(Xn[te]), st(Xt))
        c = _choose_C(Ztr, yn[tr], seed)
        clf = _fit(Ztr, yn[tr], c)
        pn[te] = clf.predict_proba(Zte)[:, 1]
        pt[f] = clf.predict_proba(Zt)[:, 1]
    if k < folds:
        pt[k:] = pt[np.arange(folds - k) % k]
    return pn, pt


def _one_attr_s(*a):
    """_one_attr with the fit statistics of the worker process."""
    _STATS.clear()
    r = _one_attr(*a)
    return r, dict(_STATS)


LAST_STATS = {}


def fit_probs(X, V, N, T, attrs_idx, seed, n_jobs=4, kind="real", Xdir=None, theta=4):
    """P_N, P_T (one fold model) and P_Tm (mean over folds); fit statistics in LAST_STATS."""
    LAST_STATS.clear()
    from joblib import Parallel, delayed

    Y = (V >= theta).astype(int)
    if kind == "baserate":
        base = Y[N][:, attrs_idx].mean(0)
        rng = np.random.default_rng(seed)
        PN = np.zeros((len(N), len(attrs_idx)))
        fold = rng.permutation(len(N)) % 5
        for f in range(5):
            PN[fold == f] = Y[N][fold != f][:, attrs_idx].mean(0)
        PT = np.tile(base, (len(T), 1))
        return np.clip(PN, 1e-4, 1 - 1e-4), PT, PT.copy()
    if Xdir is not None:
        out = Parallel(n_jobs=n_jobs)(
            delayed(_one_attr_s)(Xdir[N][:, [k]], Y[N, j], Xdir[T][:, [k]], seed + 31 * j)
            for k, j in enumerate(attrs_idx)
        )
    else:
        out = Parallel(n_jobs=n_jobs)(delayed(_one_attr_s)(X[N], Y[N, j], X[T], seed + 31 * j) for j in attrs_idx)
    for _, st in out:
        for k, v in st.items():
            LAST_STATS[k] = LAST_STATS.get(k, 0) + v
    out = [o for o, _ in out]
    PN = np.column_stack([o[0] for o in out])
    pt = np.stack([o[1] for o in out], 2)
    rng = np.random.default_rng(seed + 555)
    PT = pt[rng.integers(pt.shape[0], size=len(T)), np.arange(len(T))]
    return np.clip(PN, 1e-4, 1 - 1e-4), np.clip(PT, 1e-4, 1 - 1e-4), np.clip(pt.mean(0), 1e-4, 1 - 1e-4)


def get_probs(domain, emb, kind, split, n_jobs=4, force=False, theta=4):
    """Cached probabilities for a domain, embedding, control and split."""
    f = RES / (f"explore_probs_{domain}_{emb}_{kind}_s{split}" + ("" if theta == 4 else f"_t{theta}") + ".npz")
    if f.exists() and not force:
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    X, V, ex, attrs = load_domain(domain, emb)
    n = len(ex)
    T, N = make_split(n, split)
    s4 = (V[N] >= 4).sum(0)
    idx = np.flatnonzero((s4 >= MIN_SUP) & (s4 <= len(N) - MIN_SUP))
    rng = np.random.default_rng(77 + sid(split))
    if kind == "shuffle":
        X = X[rng.permutation(n)]
    elif kind == "random":
        X = rng.standard_normal((n, X.shape[1]))
    Xdir = None
    if kind == "randdir":
        Z = (X - X[N].mean(0)) / (X[N].std(0) + 1e-6)
        Xdir = Z @ np.random.default_rng(9000 + sid(split)).standard_normal((X.shape[1], len(idx)))
    PN, PT, PTm = fit_probs(X, V, N, T, idx, seed=1000 * sid(split), n_jobs=n_jobs, kind=kind, Xdir=Xdir, theta=theta)
    d = dict(
        P_N=PN,
        P_T=PT,
        P_Tm=PTm,
        N=N,
        T=T,
        attrs_idx=idx,
        V_N=V[N][:, idx],
        V_T=V[T][:, idx],
        attrs=np.array([attrs[i] for i in idx], dtype=object),
        ex=np.array(ex, dtype=object),
    )
    d["fit_stats"] = np.array([LAST_STATS.get(k, 0) for k in ("fit", "unconverged", "degenerate")])
    np.savez_compressed(f, **d)
    return d
