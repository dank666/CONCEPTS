"""Where BM separates raters from noise: fragment counts inside the reference concepts, the closed-form headroom H
and the gap Delta, on whole domains, object subsamples and category contexts.

    python boundary.py explain|sub|cat4|judge [--jobs 4]
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.special import gammaln, logsumexp
from scipy.stats import spearmanr

import categories
import measures
import raters
from fca import concepts
from guard import Audit
from threshold import to_extents

RES = measures.RES
NRECT, FCAP, REPS = 150, 200_000, 5
CATS4 = ["Fruit", "Vegetables", "Professions", "Sports"]
SUB_N, SUB_J = (25, 50), 3


def log_efrag(a, b, eps):
    """Log of the expected number of fragments of an a x b rectangle with independent holes at rate eps."""
    if eps <= 0:
        return 0.0
    q = 1 - eps
    s = np.arange(1, a + 1)[:, None]
    t = np.arange(1, b + 1)[None, :]
    lc = gammaln(a + 1) - gammaln(s + 1) - gammaln(a - s + 1) + gammaln(b + 1) - gammaln(t + 1) - gammaln(b - t + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mul = lambda c, v: np.where(c == 0, 0.0, c * v)
        term = lc + mul(s * t, np.log(q)) + mul(b - t, np.log1p(-(q**s))) + mul(a - s, np.log1p(-(q**t)))
    out = float(logsumexp(term))
    if not np.isfinite(out):
        raise FloatingPointError(f"log_efrag({a}, {b}, {eps}) is not finite")
    return out


def frag_stats(S):
    """Fragments of a rectangle's subcontext: count, area-weighted J, largest J, holes and maximum matching."""
    a, b = S.shape
    H = ~S
    nu = (
        int((maximum_bipartite_matching(csr_matrix(H.astype(np.int8)), perm_type="column") >= 0).sum())
        if H.any()
        else 0
    )
    base = {"k": int(H.sum()), "nu": nu}
    if not H.any():
        return {**base, "nf": 1, "sig": 1.0, "best": 1.0}
    C = concepts(to_extents(S), a, cap=FCAP)
    if C is None:
        return {**base, "nf": None}
    ar = np.array([bin(e).count("1") * bin(i).count("1") for e, i in C if e and i], float)
    if not len(ar):
        return {**base, "nf": 0, "sig": 0.0, "best": 0.0}
    return {
        **base,
        "nf": int(len(ar)),
        "sig": float((ar**2).sum() / (a * b * ar.sum())),
        "best": float(ar.max() / (a * b)),
    }


def rect_sample(Y, seed):
    L = measures.lattice(Y)
    if L is None:
        return None
    E, B = L
    w = E.sum(1).astype(float) * B.sum(1)
    if len(E) > NRECT:
        idx = np.random.default_rng(seed).choice(len(E), NRECT, p=w / w.sum())
        wt = np.full(NRECT, 1.0 / NRECT)
    else:
        idx = np.arange(len(E))
        wt = w / w.sum()
    return E[idx], B[idx], wt


def context_frag(Y, X, noises, pm, seed):
    """Fragment statistics of the raters and each noise draw inside NRECT area-sampled concepts of R1, with the closed-form headroom."""
    smp = rect_sample(Y, seed)
    if smp is None:
        return {"over_cap": True}
    E, B, wt = smp
    rows = []
    for e, b, w in zip(E, B, wt):
        A_, B_ = np.flatnonzero(e), np.flatnonzero(b)
        sub = np.ix_(A_, B_)
        rows.append(
            {
                "a": len(A_),
                "b": len(B_),
                "w": float(w),
                "h_closed": log_efrag(len(A_), len(B_), float(pm[sub].mean())),
                "src": frag_stats(X[sub]),
                "noise": [frag_stats(N[sub]) for N in noises],
            }
        )
    capped = sum(r["src"]["nf"] is None for r in rows) + sum(z["nf"] is None for r in rows for z in r["noise"])
    return {"over_cap": False, "frag_capped": int(capped), **summarize(rows), "rows": rows}


def summarize(rows):
    w = np.array([r["w"] for r in rows])
    w = w / w.sum()
    lf = lambda z: np.log(max(z["nf"], 1)) if z["nf"] is not None else np.nan
    src = np.array([lf(r["src"]) for r in rows])
    nz = np.array([np.mean([lf(z) for z in r["noise"]]) for r in rows])
    ok = np.isfinite(src) & np.isfinite(nz)
    w2 = w * ok
    w2 = w2 / w2.sum()
    m = lambda f: float(w @ np.array([f(r) for r in rows]))
    return {
        "logfrag_src": float(w2 @ np.where(ok, src, 0)),
        "logfrag_noise": float(w2 @ np.where(ok, nz, 0)),
        "delta": float(w2 @ np.where(ok, nz - src, 0)),
        "H_closed": m(lambda r: r["h_closed"]),
        "holes_src": m(lambda r: r["src"]["k"]),
        "holes_noise": m(lambda r: np.mean([z["k"] for z in r["noise"]])),
        "nu_src": m(lambda r: r["src"]["nu"]),
        "nu_noise": m(lambda r: np.mean([z["nu"] for z in r["noise"]])),
        "sig_src": float(w2 @ np.array([r["src"].get("sig", 0) or 0 for r in rows])),
        "sig_noise": float(w2 @ np.array([np.mean([z.get("sig", 0) or 0 for z in r["noise"]]) for r in rows])),
        "a_w": m(lambda r: r["a"]),
        "b_w": m(lambda r: r["b"]),
    }


def k1p(Y, X, seed, tag):
    """BM of the raters and of five object x attribute noise draws fitted to X against Y."""
    pm, dm = measures.fit_main_effects_robust(Y, Y & ~X, f"{seed}:miss")
    pf, df = measures.fit_main_effects_robust(~Y, ~Y & X, f"{seed}:false alarm")
    noises = []
    for rep in range(REPS):
        U = np.random.default_rng(seed + [rep]).random(Y.shape)
        noises.append(np.where(Y, U >= pm, U < pf))
    h = measures.compare(Y, X, seed + [90], ("M1",))
    nz = [measures.compare(N, Y, seed + [91, rep], ("M1",)) for rep, N in enumerate(noises)]
    bad = [r for r in [h] + nz if r.get("over_cap") or r.get("empty_lattice")]
    out = {
        **tag,
        "n": int(Y.shape[0]),
        "m": int(Y.shape[1]),
        "cell_err": float((Y != X).mean()),
        "M1_human": h.get("M1"),
        "M1_noise": [r.get("M1") for r in nz],
        "M1_dirs_human": h.get("M1_dirs"),
        "M1_dirs_noise": [r.get("M1_dirs") for r in nz],
        "n_concepts": [h.get("n_concepts")] + [r.get("n_concepts") for r in nz],
        "bad": len(bad),
        "reduced_fits": [t for t, g in ((f"{seed}:miss", dm), (f"{seed}:false alarm", df)) if g.get("reduced")],
    }
    if not bad:
        out["ratio"] = float(out["M1_human"] / np.mean(out["M1_noise"]))
    return out, noises, pm


def sub_job(a):
    tag, Y, X, seed = a
    r, noises, pm = k1p(Y, X, seed, tag)
    return {**r, **{k: v for k, v in context_frag(Y, X, noises, pm, seed + [92]).items() if k != "rows"}}


def cat_ctx(cat, seed0):
    R, _, _ = categories.category_context(cat)
    n = R.shape[1]
    J = []
    for k, (x, y) in enumerate(raters.SPLIT3):
        for d, (p, q) in enumerate(((x, y), (y, x))):
            s_ = R[list(p)].all(0).sum(0)
            cols = np.flatnonzero((s_ >= measures.CAT_MIN) & (s_ <= n - measures.CAT_MIN))
            J.append(
                (
                    {"src": "cat:" + cat, "k": k, "dir": d},
                    R[list(p)].all(0)[:, cols],
                    R[list(q)].all(0)[:, cols],
                    [seed0, k, d],
                )
            )
    return J


def sub_ctx():
    """Domain contexts subsampled to n objects; attributes kept when their R1 support lies in [3, n - 3]."""
    J = []
    for di, dom in enumerate(measures.DOMS):
        asg = list(measures.assignments(dom))
        for n in SUB_N:
            for j in range(SUB_J):
                objs = np.sort(np.random.default_rng([2031, di, n, j]).choice(asg[0][2].shape[0], n, replace=False))
                for k, d, A, B in asg:
                    As, Bs = A[objs], B[objs]
                    s_ = As.sum(0)
                    cols = np.flatnonzero((s_ >= 3) & (s_ <= n - 3))
                    J.append(
                        (
                            {"src": dom, "n_sub": n, "j": j, "k": k, "dir": d},
                            As[:, cols],
                            Bs[:, cols],
                            [2031, di, n, j, k, d],
                        )
                    )
    return J


def explain_jobs():
    J = []
    for di, dom in enumerate(measures.DOMS):
        for k, d, A, B in measures.assignments(dom):
            J.append(({"src": dom, "k": k, "dir": d}, A, B, ("dom", [2027, di, k, d])))
    for ci, cat in enumerate(measures.CATS11):
        for tag, A, B, s in cat_ctx(cat, 2029):
            J.append((tag, A, B, ("cat", [2029, ci] + s[1:])))
    return J


def explain_job(a):
    """Fragment statistics with the same noise draws (seeds and fits) as the registered K1' runs."""
    tag, Y, X, (kind, seed) = a
    pm, dm = measures.fit_main_effects_robust(Y, Y & ~X, f"{seed}:miss")
    pf, df = measures.fit_main_effects_robust(~Y, ~Y & X, f"{seed}:false alarm")
    noises = [
        np.where(Y, U >= pm, U < pf)
        for U in (np.random.default_rng(seed + [rep]).random(Y.shape) for rep in range(REPS))
    ]
    fr = context_frag(Y, X, noises, pm, [13, int(kind == "cat"), *seed[1:]])
    fl = []
    for rep in range(2):
        P = np.random.default_rng([99, rep, *seed[1:]]).permutation(Y.shape[0])
        r = measures.compare(X[P], Y, [5, rep], ("M1",))
        fl.append(r.get("M1"))
    return {
        **tag,
        "floor_perm": fl,
        "reduced_fits": [t for t, g in ((f"{seed}:miss", dm), (f"{seed}:false alarm", df)) if g.get("reduced")],
        **{k: v for k, v in fr.items() if k != "rows"},
    }


def explain_m1(out):
    """Attach the BM values of the raters and noise from existing results to each context."""

    def ydir(dirs, ncs, nY):
        a, b = ncs
        return (dirs[0], dirs[1]) if a == nY and b != nY else (dirs[1], dirs[0])

    for dom in measures.DOMS:
        base = json.loads((RES / f"approx_{dom}.json").read_text())["results"]
        oa = json.loads((RES / f"approx_oa_{dom}.json").read_text())["results"]
        hum = {r["k"]: r for r in base if r["source"] == "human"}
        for o in out:
            if o["src"] != dom:
                continue
            nz = [r for r in oa if r["k"] == o["k"] and r["dir"] == o["dir"]]
            nY = nz[0]["n_concepts"][1]
            h = hum[o["k"]]
            yx, xy = ydir(h["M1_dirs"], h["n_concepts"], nY)
            o.update(
                M1_human=h["M1"],
                M1_noise=float(np.mean([r["M1"] for r in nz])),
                yx_human=yx,
                xy_human=xy,
                yx_noise=float(np.mean([r["M1_dirs"][1] for r in nz])),
                xy_noise=float(np.mean([r["M1_dirs"][0] for r in nz])),
            )
    R = json.loads((RES / "approx_cat.json").read_text())["results"]
    for o in out:
        if not o["src"].startswith("cat:"):
            continue
        c = o["src"][4:]
        nz = [r for r in R if r["cat"] == c and r["k"] == o["k"] and r["dir"] == o["dir"] and r["source"] == "noise"]
        nY = nz[0]["n_concepts"][1]
        hh = [
            x for x in R if x["cat"] == c and x["k"] == o["k"] and x["source"] == "human" and x["dir"] == o["dir"]
        ] or [x for x in R if x["cat"] == c and x["k"] == o["k"] and x["source"] == "human" and x["dir"] == 0]
        h = hh[0]
        yx, xy = (
            ydir(h["M1_dirs"], h["n_concepts"], nY) if nY in h["n_concepts"] else (h["M1_dirs"][0], h["M1_dirs"][1])
        )
        o.update(
            M1_human=h["M1"],
            M1_noise=float(np.mean([r["M1"] for r in nz])),
            yx_human=yx,
            xy_human=xy,
            yx_noise=float(np.mean([r["M1_dirs"][1] for r in nz])),
            xy_noise=float(np.mean([r["M1_dirs"][0] for r in nz])),
        )
    for o in out:
        o["ratio"] = o["M1_human"] / o["M1_noise"]


def explain_table(out):
    med = lambda v: float(np.median(v))
    T = {}
    for lvl, f in (
        ("domain", lambda o: not o["src"].startswith("cat:")),
        ("category", lambda o: o["src"].startswith("cat:")),
    ):
        v = [o for o in out if f(o)]
        T[lvl] = {
            "runs": len(v),
            "ratio": med([o["ratio"] for o in v]),
            "yx_ratio": med([o["yx_human"] / o["yx_noise"] for o in v]),
            "xy_ratio": med([o["xy_human"] / o["xy_noise"] for o in v]),
            "M1_human": med([o["M1_human"] for o in v]),
            "M1_noise": med([o["M1_noise"] for o in v]),
            "floor": med([np.mean(o["floor_perm"]) for o in v]),
            **{
                k: med([o[k] for o in v])
                for k in (
                    "a_w",
                    "b_w",
                    "holes_src",
                    "holes_noise",
                    "nu_src",
                    "nu_noise",
                    "logfrag_src",
                    "logfrag_noise",
                    "delta",
                    "H_closed",
                    "sig_src",
                    "sig_noise",
                )
            },
        }
    ra = np.array([o["ratio"] for o in out])
    cat = np.array([o["src"].startswith("cat:") for o in out])
    rho = {}
    for nm, v in (
        ("delta", [o["delta"] for o in out]),
        ("H_closed", [o["H_closed"] for o in out]),
        ("logfrag_noise", [o["logfrag_noise"] for o in out]),
        ("nu_diff", [o["nu_noise"] - o["nu_src"] for o in out]),
    ):
        v = np.array(v)
        rho[nm] = {
            "all": float(spearmanr(v, ra)[0]),
            "category": float(spearmanr(v[cat], ra[cat])[0]),
            "domain": float(spearmanr(v[~cat], ra[~cat])[0]),
        }
    rho["H_closed_vs_observed"] = float(spearmanr([o["H_closed"] for o in out], [o["logfrag_noise"] for o in out])[0])
    return {"levels": T, "spearman_with_ratio": rho}


def judge():
    """P1: the median K1' ratio grows with the number of objects; P3: Spearman(Delta, ratio) >= 0.30 on the new contexts."""
    S = json.loads((RES / "m1_boundary_sub.json").read_text())
    C = json.loads((RES / "m1_boundary_cat4.json").read_text())
    E = json.loads((RES / "m1_boundary_explain.json").read_text())
    rows = S["results"] + C["results"]
    bad = [r for r in rows if r.get("bad") or r.get("over_cap") or r.get("frag_capped")]
    assert not bad, f"{len(bad)} contexts have cells or fragment enumerations over the limit"
    full_ratio = {d: float(np.median([o["ratio"] for o in E["results"] if o["src"] == d])) for d in measures.DOMS}
    full_H = {d: float(np.median([o["H_closed"] for o in E["results"] if o["src"] == d])) for d in measures.DOMS}
    med = lambda v: float(np.median(v))
    J = {"P1": {}, "P2": {}}
    for d in measures.DOMS:
        r25 = med([r["ratio"] for r in S["results"] if r["src"] == d and r["n_sub"] == 25])
        r50 = med([r["ratio"] for r in S["results"] if r["src"] == d and r["n_sub"] == 50])
        h25 = med([r["H_closed"] for r in S["results"] if r["src"] == d and r["n_sub"] == 25])
        h50 = med([r["H_closed"] for r in S["results"] if r["src"] == d and r["n_sub"] == 50])
        J["P1"][d] = {
            "ratio_25": r25,
            "ratio_50": r50,
            "ratio_full": full_ratio[d],
            "pass": bool(r25 < r50 < full_ratio[d] and r25 <= 1.05),
        }
        J["P2"][d] = {"H_25": h25, "H_50": h50, "H_full": full_H[d], "pass": bool(h25 < h50 < full_H[d])}
    rho = float(spearmanr([r["delta"] for r in rows], [r["ratio"] for r in rows])[0])
    J["P3"] = {"spearman": rho, "contexts": len(rows), "pass": bool(rho >= 0.30)}
    J["cat4"] = {
        "ratio_median": med([r["ratio"] for r in C["results"]]),
        "above_all_noise": f"{sum(r['M1_human'] > max(r['M1_noise']) for r in C['results'])}/{len(C['results'])}",
        "delta_median": med([r["delta"] for r in C["results"]]),
        "H_median": med([r["H_closed"] for r in C["results"]]),
    }
    J["pass"] = bool(all(J["P1"][d]["pass"] for d in measures.DOMS) and J["P3"]["pass"])
    S["judge"] = J
    (RES / "m1_boundary_sub.json").write_text(json.dumps(S, ensure_ascii=False, indent=1))
    print(json.dumps(J, ensure_ascii=False, indent=1))
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["explain", "sub", "cat4", "judge"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
    A = Audit("m1_boundary")
    if a.cmd == "judge":
        judge()
        sys.exit()
    if a.cmd == "explain":
        J, fn = explain_jobs(), explain_job
    else:
        J, fn = (
            (sub_ctx() if a.cmd == "sub" else [x for ci, c in enumerate(CATS4) for x in cat_ctx(c, 2032 + ci)]),
            sub_job,
        )
    J.sort(key=lambda x: -x[1].size)
    print("contexts", len(J), flush=True)
    out = []
    with Pool(a.jobs) as p:
        for i, r in enumerate(p.imap_unordered(fn, J, chunksize=1)):
            out.append(r)
            if (i + 1) % 10 == 0 or i + 1 == len(J):
                print(i + 1, "/", len(J), flush=True)
    for r in out:
        A.add("contexts", 1, int(bool(r.get("bad")) or bool(r.get("over_cap"))))
        A.add("frag_capped_rects", NRECT * (1 + REPS), int(r.get("frag_capped", 0)))
    red = [t for r in out for t in r.get("reduced_fits", [])]
    if red:
        A.flag("reduced_fits", f"{len(red)} main-effects fits without degenerate rows and columns: {red}")
    res = {"results": out, "audit": A.summary(), "reduced_fits": red}
    if a.cmd == "explain":
        explain_m1(out)
        res["table"] = explain_table(out)
    out_f = RES / f"m1_boundary_{a.cmd}.json"
    out_f.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("wrote", out_f.name, A.summary())
