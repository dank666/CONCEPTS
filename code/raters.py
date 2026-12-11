"""The four raters of the norms as two rater groups R1 and R2.

Each of the three ways to split four raters into two pairs gives two directions (six assignments); a cell of a group's
context is 1 when both raters said yes. Compares real rater groups, independent noise at the raters' error rates, and
probes trained on R1 against R2.

    python raters.py real|floor|llm|scale|struct|matched [--jobs 4]
"""

import argparse
import csv
import json
import pathlib
from multiprocessing import Pool

import numpy as np

import pipeline
import probes
from fca import concepts
from threshold import to_extents

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"
pc = lambda b: bin(b).count("1")


def main_cols(domain):
    """Attributes of the main analysis, matched to the votes saved with the probes."""
    ex, _, fs, _, V = pipeline.load_domain(str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), domain, "orig")
    V = np.asarray(V)
    z = np.load(ROOT / "data" / "probes" / f"{domain}_spacy.npz", allow_pickle=True)
    assert [str(x) for x in z["exemplar_nl"]] == list(ex)
    keys = {}
    for j in range(V.shape[1]):
        keys.setdefault(V[:, j].tobytes(), []).append(j)
    cols = [keys[z["V"][:, j].astype(V.dtype).tobytes()].pop(0) for j in range(z["V"].shape[1])]
    assert np.array_equal(V[:, cols], z["V"])
    return ex, fs, cols, V[:, cols]


def load_raters(domain):
    """(exemplar, feature) -> the four raters' answers."""
    val = {}
    for r in csv.DictReader(open(ROOT / "data" / "processed" / "leuven_domain_long.csv", encoding="utf-8")):
        if r["category"] == domain:
            val[(r["exemplar_nl"], r["feature_nl"])] = [int(r[f"r{i}"]) for i in (1, 2, 3, 4)]
    return val


CAP = 3_000_000
SPLIT3 = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
DOMS = ["Animals", "Artifacts"]


def load(dom):
    """R: 4 x n x m booleans on the attributes of the main analysis."""
    ex, fs, cols, V = main_cols(dom)
    val = load_raters(dom)
    R = np.array([[[val[(e, fs[c])][r] for c in cols] for e in ex] for r in range(4)]).astype(bool)
    assert np.array_equal(R.sum(0), V)
    return R, ex


def lat(X):
    C = concepts(to_extents(X), len(X), cap=CAP)
    return None if C is None else {(a, b) for a, b in C if a and b}


def cmp(Lx, Lt, X, Xt):
    """Statistics of Lx against Lt (Lt as reference); None over the concept limit."""
    tp = int((X & Xt).sum())
    r = {"cell_f1": float(2 * tp / max(X.sum() + Xt.sum(), 1)), "cell_err": float((X != Xt).mean())}
    if Lx is None or Lt is None or not Lt:
        return {**r, "over_cap": True}
    I, J = {b for _, b in Lx}, {b for _, b in Lt}
    ge = lambda S: {(a, b) for a, b in S if pc(a) >= 2 and pc(b) >= 2}
    E = Lx & Lt
    return {
        **r,
        "over_cap": False,
        "n_obs": len(Lx),
        "n_true": len(Lt),
        "exact": len(E),
        "exact_frac": len(E) / len(Lt),
        "exact_ge2": len(ge(E)),
        "intent_recall": len(I & J) / len(J),
        "intent_precision": len(I & J) / max(len(I), 1),
    }


def pair_job(a):
    """Statistics of a pair of contexts in both directions."""
    tag, A, B = a
    La, Lb = lat(A), lat(B)
    return {**tag, "ab": cmp(La, Lb, A, B), "ba": cmp(Lb, La, B, A)}


def run_pairs(jobs, n):
    with Pool(n) as p:
        return p.map(pair_job, jobs, chunksize=1)


def real_jobs(R, tag):
    out = [
        ({**tag, "kind": "2v2", "k": i}, R[a].all(0), R[b].all(0))
        for i, (a, b) in enumerate([(list(x), list(y)) for x, y in SPLIT3])
    ]
    out += [({**tag, "kind": "or", "k": i}, R[list(x)].any(0), R[list(y)].any(0)) for i, (x, y) in enumerate(SPLIT3)]
    out += [
        ({**tag, "kind": "1v1", "k": i}, R[x], R[y])
        for i, (x, y) in enumerate([(a, b) for a in range(4) for b in range(a + 1, 4)])
    ]
    return out


def floor_jobs(dom, R, rng, reps=5):
    out = []
    for i, (x, y) in enumerate(SPLIT3):
        for d, (p, q) in enumerate(((x, y), (y, x))):
            T, B = R[list(p)].all(0), R[list(q)].all(0)
            fn = (T & ~B).sum(0) / np.maximum(T.sum(0), 1)
            fp = (~T & B).sum(0) / np.maximum((~T).sum(0), 1)
            for s in range(reps):
                U = rng.random(T.shape)
                out.append(({"dom": dom, "k": i, "dir": d, "rep": s}, np.where(T, U >= fn, U < fp), T))
    return out


def llm_one(a):
    """Probes trained on R1 (both raters said yes); their contexts against R1 and R2."""
    dom, emb, i, d, njobs = a
    R, _ = load(dom)
    (x, y) = SPLIT3[i] if d == 0 else SPLIT3[i][::-1]
    YA, YB = R[list(x)].all(0), R[list(y)].all(0)
    n, m = YA.shape
    X, V, ex, _ = probes.load_domain(dom, emb)
    idx = np.arange(m)
    V4 = 4 * YA.astype(int)
    P = np.full((n, m), np.nan)
    Pm = P.copy()
    st = {}
    for f in probes.FOLDS:
        T, N = probes.make_split(n, f)
        _, pt, ptm = probes.fit_probs(X, V4, N, T, idx, seed=1000 * probes.sid(f) + 7 * (6 * i + d), n_jobs=njobs)
        P[T] = pt
        Pm[T] = ptm
        for k, v in probes.LAST_STATS.items():
            st[k] = st.get(k, 0) + v
    assert np.isfinite(P).all() and np.isfinite(Pm).all()
    LA, LB = lat(YA), lat(YB)
    o = {"dom": dom, "emb": emb, "k": i, "dir": d, "fit_stats": st, "human": {"ab": cmp(LA, LB, YA, YB)}}
    for nm, Q in (("P_T", P), ("P_Tm", Pm)):
        Xh = Q >= 0.5
        Lh = lat(Xh)
        o[nm] = {
            "vs_A": cmp(Lh, LA, Xh, YA),
            "vs_B": cmp(Lh, LB, Xh, YB),
            "n_concepts": None if Lh is None else len(Lh),
        }
    o["P_T_matrix"] = P.astype(np.float32)
    o["YA"], o["YB"] = YA, YB
    return o


def save(name, out, aud=None):
    (RES / f"human_ref_{name}.json").write_text(
        json.dumps({"results": out, "audit": aud}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("wrote", name, len(out))


def rng_(x):
    return f"{np.median(x):.3g} ({min(x):.3g}–{max(x):.3g})"


def load_res(name):
    return json.loads((RES / f"human_ref_{name}.json").read_text())


def scale_job(a):
    dom, k, d, rep, sc, drop = a
    R, _ = load(dom)
    p, q = SPLIT3[k] if d == 0 else SPLIT3[k][::-1]
    T, B = R[list(p)].all(0), R[list(q)].all(0)
    n = len(T)
    if drop:
        c = np.r_[[T.sum(0)], [B.sum(0)]]
        g = ~((c == n) | (c == 0)).any(0)
        T, B = T[:, g], B[:, g]
    fn = (T & ~B).sum(0) / np.maximum(T.sum(0), 1) * sc
    fp = (~T & B).sum(0) / np.maximum((~T).sum(0), 1) * sc
    U = np.random.default_rng([7, k, d, rep, int(sc * 1000), drop]).random(T.shape)
    X = np.where(T, U >= fn, U < fp)
    return {"dom": dom, "k": k, "dir": d, "rep": rep, "scale": sc, "drop": drop, "ab": cmp(lat(X), lat(T), X, T)}


def struct_variants(A, B):
    """Contexts without structural columns or rows: constant or duplicate columns, duplicate rows, low support."""
    n, m = A.shape
    al = np.arange(m)
    ro = np.arange(n)
    ca, cb = A.sum(0), B.sum(0)
    full = np.flatnonzero((ca == n) | (cb == n) | (ca == 0) | (cb == 0))

    def dup(X):
        seen, d = set(), []
        for j in range(X.shape[1]):
            key = X[:, j].tobytes()
            d += [j] if key in seen else []
            seen.add(key)
        return set(d)

    dA = dup(A) | dup(B)
    k = np.setdiff1d(al, np.r_[full, sorted(dA)].astype(int))
    dr = dup(A.T) | dup(B.T)
    err = (A != B).mean(0)
    k2 = np.flatnonzero((np.minimum(ca, cb) >= 10) & (np.maximum(ca, cb) <= n - 10))
    return {
        "all columns": (ro, al),
        "without all-1/all-0 columns": (ro, np.setdiff1d(al, full)),
        "also without duplicate columns": (ro, k),
        "also without duplicate rows": (np.setdiff1d(ro, sorted(dr)), k),
        "support of both in [10,n-10]": (ro, k2),
        "only columns with error rate ≤.15": (ro, np.flatnonzero(err <= 0.15)),
        "only columns with error rate ≤.05": (ro, np.flatnonzero(err <= 0.05)),
    }


def struct_jobs(dom):
    R, _ = load(dom)
    out = []
    for k, (x, y) in enumerate(SPLIT3):
        A, B = R[list(x)].all(0), R[list(y)].all(0)
        for nm, (r, c) in struct_variants(A, B).items():
            out.append(
                (
                    {"dom": dom, "k": k, "variant": nm, "n_rows": len(r), "n_cols": len(c)},
                    A[np.ix_(r, c)],
                    B[np.ix_(r, c)],
                )
            )
    return out


def matched(rec):
    """Density-matched cell F1 and per-attribute AUC of the probes against R2, with the raters as reference."""
    from sklearn.metrics import roc_auc_score

    out = []
    f = lambda X, Y: float(2 * (X & Y).sum() / max(X.sum() + Y.sum(), 1))
    for o in rec:
        P, YA, YB = o["P_T_matrix"], o["YA"], o["YB"]
        d = float(YA.mean())
        X = P > np.quantile(P, 1 - d)
        auc = lambda S, Y: float(
            np.mean([roc_auc_score(Y[:, j], S[:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)])
        )
        out.append(
            {
                "dom": o["dom"],
                "emb": o["emb"],
                "k": o["k"],
                "dir": o["dir"],
                "density_P": float((P >= 0.5).mean()),
                "density_A": d,
                "f1_matched_A": f(X, YA),
                "f1_matched_B": f(X, YB),
                "auc_A": auc(P, YA),
                "auc_B": auc(P, YB),
                "human_auc_B_to_A": auc(YB.astype(float), YA),
                "human_f1_B_to_A": f(YB, YA),
            }
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["real", "floor", "llm", "scale", "struct", "matched"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--embs", nargs="*", default=["spacy", "qwen2.5-3b", "mistral-7b-v0.1", "olmo-2-1124-7b"])
    ap.add_argument("--doms", nargs="*", default=DOMS)
    a = ap.parse_args()
    if a.cmd == "real":
        save("real", run_pairs([j for d in a.doms for j in real_jobs(load(d)[0], {"dom": d})], a.jobs))
    elif a.cmd == "floor":
        save(
            "floor",
            run_pairs([j for d in a.doms for j in floor_jobs(d, load(d)[0], np.random.default_rng(51))], a.jobs),
        )
    elif a.cmd == "scale":
        jobs = [
            (d, k, di, rep, sc, dr)
            for d in a.doms
            for sc, dr, nr in [(1, 0, 5), (1, 1, 5), (0.5, 0, 5), (0.25, 0, 2), (0.1, 0, 2), (0.01, 0, 2)]
            for k in range(3)
            for di in range(2)
            for rep in range(nr)
        ]
        with Pool(a.jobs) as p:
            save("scale", p.map(scale_job, jobs, chunksize=2))
    elif a.cmd == "struct":
        save("struct", run_pairs([j for d in a.doms for j in struct_jobs(d)], a.jobs))
    elif a.cmd == "matched":
        z = np.load(RES / "human_ref_llm_P.npz", allow_pickle=True)
        save("matched", matched([z[k].item() for k in z.files]))
    else:
        jobs = [(d, e, i, k, 1) for d in a.doms for e in a.embs for i in range(3) for k in range(2)]
        with Pool(a.jobs) as p:
            out = p.map(llm_one, jobs, chunksize=1)
        rec = [
            {
                "P_T_matrix": o.pop("P_T_matrix"),
                "YA": o.pop("YA"),
                "YB": o.pop("YB"),
                "dom": o["dom"],
                "emb": o["emb"],
                "k": o["k"],
                "dir": o["dir"],
            }
            for o in out
        ]
        np.savez_compressed(
            RES / "human_ref_llm_P.npz", **{f"r{i}": np.array(r, dtype=object) for i, r in enumerate(rec)}
        )
        save("llm", out)
