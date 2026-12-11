"""Target-side controls for the graded agreement: the same probes trained on permuted or reshaped vote targets.

python contested_controls.py [--domains Animals Artifacts] [--jobs 8]
"""

import argparse
import csv
import json
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr

import pipeline
import probes
from contested import RIDGE, _ridge_fit_predict, fit_bb
from guard import Audit, finite
from probes import EMB_MAIN, FOLDS, MIN_SUP, RES, ROOT, fit_probs, get_probs, load_domain, make_split, sid

TARGETS = ["perm", "permcat", "cdiff", "geom"]
SEEDS = [0, 1, 2]


def categories(ex):
    d = {}
    for r in csv.DictReader(open(ROOT / "data" / "processed" / "leuven_long.csv", encoding="utf-8")):
        d.setdefault(r["exemplar_nl"], set()).add(r["category"])
    fix = {"libel (langpootmug)": "Insects"}
    bad = [e for e in ex if e not in d and e not in fix]
    if bad:
        raise RuntimeError(f"no category: {bad}")
    multi = [e for e in ex if len(d.get(e, ())) > 1]
    if multi:
        print("objects in several categories (first one used): ", multi)
    return np.array([fix[e] if e in fix else sorted(d[e])[0] for e in ex])


def rankmap(latent, V, rng):
    """Map latent ranks in each column onto that column's vote distribution (random tie breaking)."""
    out = np.zeros_like(V)
    for j in range(V.shape[1]):
        o = np.lexsort((rng.random(len(V)), latent[:, j]))
        out[o, j] = np.sort(V[:, j])
    return out


def make_target(kind, V, cat, names, attrs, seed):
    rng = np.random.default_rng(7000 + 100 * seed + ["perm", "permcat", "cdiff", "geom"].index(kind))
    n = len(V)
    if kind == "perm":
        return V[rng.permutation(n)]
    if kind == "permcat":
        idx = np.arange(n)
        for c in np.unique(cat):
            k = np.flatnonzero(cat == c)
            idx[k] = rng.permutation(k)
        return V[idx]
    if kind == "cdiff":
        L, M = np.array([len(x) for x in names]), np.array([len(x) for x in attrs])
        return rankmap(-np.abs(L[:, None] - M[None, :]).astype(float), V, rng)
    A = V / 4 - (V / 4).mean(0)
    R = np.linalg.qr(rng.standard_normal((V.shape[1], V.shape[1])))[0]
    return rankmap(A @ R, V, rng)


def dc(M):
    return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()


def score(P, V, kind="logit"):
    """Graded agreement on contested cells, as in contested.triple, with the number of skipped attributes."""
    L = np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4))) if kind == "logit" else P
    A, B = dc(L.astype(float)), dc(V.astype(float))
    r, n_skip, n_const = [], 0, 0
    for j in range(P.shape[1]):
        k = (V[:, j] >= 1) & (V[:, j] <= 3)
        if k.sum() < 6 or np.ptp(V[k, j]) == 0:
            n_skip += 1
            continue
        x = A[k, j]
        n_const += int(np.ptp(x) < 1e-9)
        r.append(0.0 if np.ptp(x) < 1e-9 else float(spearmanr(x, B[k, j]).statistic))
    return {
        "dc_mid": float(np.mean(r)) if r else None,
        "n_attr": P.shape[1],
        "n_used": len(r),
        "n_skipped": n_skip,
        "n_const": n_const,
    }


def ridge_fit(X, V, idx, N, T, split):
    """The ridge fit of contested.ridge_probs on a control target."""
    Y = V[:, idx] / 4.0
    XN, XT, YN = X[N], X[T], Y[N]
    r = np.random.default_rng(31 + sid(split))
    fold = r.permutation(len(N)) % 5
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
        (b,) = _ridge_fit_predict(Xtr, Ytr, [XT])
        PTs.append(b[best, :, j].T)
    pick = r.integers(5, size=len(T))
    return np.stack(PTs)[pick, np.arange(len(T))]


def run(job):
    dom, emb, tkind, seed = job
    X, V, ex, attrs = load_domain(dom, emb)
    names = [
        str(w)
        for w in pipeline.load_domain(str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), dom, "orig")[1]
    ]
    A = Audit("explore_control")
    cat = categories(ex)
    n = len(ex)
    rows = []
    Vt = V if tkind == "real" else make_target(tkind, V, cat, names, attrs, seed)
    if not np.array_equal(np.sort(Vt, axis=0), np.sort(V, axis=0)):
        raise RuntimeError("the vote distribution per attribute of the control target differs from the original")
    for f in FOLDS:
        T, N = make_split(n, f)
        s4 = (Vt[N] >= 4).sum(0)
        idx = np.flatnonzero((s4 >= MIN_SUP) & (s4 <= len(N) - MIN_SUP))
        if tkind == "real":
            d = get_probs(dom, emb, "real", f, n_jobs=1)
            P = d["P_T"]
            assert np.array_equal(d["attrs_idx"], idx) and np.array_equal(d["T"], T)
            st = d.get("fit_stats", None)
            A.add("fit_cached", 1)
            A.add("fit_cached_without_stats", 1, int(st is None))
        else:
            PN, P, _ = fit_probs(X, Vt, N, T, list(idx), seed=1000 * sid(f), n_jobs=1)
            A.add("fit", probes.LAST_STATS.get("fit", 0), probes.LAST_STATS.get("unconverged", 0))
            A.add("attr_fit", len(idx), probes.LAST_STATS.get("degenerate", 0))
        R = ridge_fit(X, Vt, idx, N, T, f)
        finite(P, "P")
        finite(R, "ridge predictions")
        out = {
            "fold": f,
            "n_T": len(T),
            "hard": score(P, Vt[T][:, idx]),
            "ridge": score(R, Vt[T][:, idx]),
            "hard_lin": score(P, Vt[T][:, idx], "lin"),
            "ridge_lin": score(R, Vt[T][:, idx], "lin"),
        }
        for k in ("hard", "ridge"):
            A.add("attr", out[k]["n_attr"], out[k]["n_skipped"])
            A.add("attr_scored", out[k]["n_used"], out[k]["n_const"])
            if k == "ridge":
                A.add("ridge_cells", R.size, int(((R < 1e-4) | (R > 1 - 1e-4)).sum()))
            if out[k]["dc_mid"] is None:
                A.flag("no_attr_scored", f"{dom} {emb} {tkind} {f} {k}")
        if tkind == "real":
            ab = fit_bb(V[:, idx])
            rng = np.random.default_rng(seed * 100 + int(f[1:]))
            acc = {"lin": [], "logit": []}
            for _ in range(100):
                p = rng.beta(ab[:, 0][None] + V[T][:, idx], ab[:, 1][None] + 4 - V[T][:, idx])
                w = rng.binomial(4, p) / 4
                for q in ("lin", "logit"):
                    acc[q].append(score(w, V[T][:, idx], q)["dc_mid"])
            if any(x is None for x in sum(acc.values(), [])):
                A.flag("replicate", "a fold has no attribute that can be scored")
            out["replicate"] = {q: float(np.mean(v)) for q, v in acc.items()}
        rows.append(out)
    return {"domain": dom, "emb": emb, "target": tkind, "seed": seed, "folds": rows, "audit": A.summary()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="*", default=["Animals", "Artifacts"])
    ap.add_argument("--embs", nargs="*", default=EMB_MAIN)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--targets", nargs="*", default=["real"] + TARGETS)
    a = ap.parse_args()
    for dom in a.domains:
        jobs = [(dom, e, "real", 0) for e in a.embs if "real" in a.targets] + [
            (dom, e, t, s) for e in a.embs for t in a.targets if t != "real" for s in SEEDS
        ]
        with Pool(a.jobs) as pool:
            out = pool.map(run, jobs, chunksize=1)
        au = Audit("explore_control")
        for o in out:
            au.merge(o["audit"])
        (RES / f"explore_control_{dom}.json").write_text(
            json.dumps({"results": out, "audit": au.summary()}, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        au.report()
        print("wrote", dom, len(out))
