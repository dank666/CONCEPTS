"""Small contexts: the category matrices of the norms and the domains, with attributes selected on R1 alone.

python categories.py probs|measure|judge [--ctx ...] [--embs ...] [--jobs 4]
"""

import argparse
import csv
import json
import os
import pathlib
from multiprocessing import Pool

import numpy as np

import pipeline
import probes
import raters

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"
CATS = ["Fruit", "Vegetables", "Professions", "Sports"]
SIZES = [5, 8, 10, 15, 20, 30]
DRAWS = 100
SCALES = [0.25, 0.5, 1.0, 2.0]
FOLDS = ["f0", "f1", "f2", "f3", "f4"]
MIN_SUP = {"cat": 3, "dom": 10}


def category_context(cat):
    """Category matrix: R (4 x n x M, all attributes), Dutch and English object names."""
    rows = [
        r
        for r in csv.DictReader(open(ROOT / "data/processed/leuven_long.csv", encoding="utf-8"))
        if r["category"] == cat
    ]
    ex = sorted({r["exemplar_nl"] for r in rows})
    fs = sorted({r["feature_nl"] for r in rows})
    ei = {e: i for i, e in enumerate(ex)}
    fi = {f: i for i, f in enumerate(fs)}
    R = np.full((4, len(ex), len(fs)), -1, int)
    for r in rows:
        for j in range(4):
            R[j, ei[r["exemplar_nl"]], fi[r["feature_nl"]]] = int(r[f"r{j + 1}"])
    assert (R >= 0).all(), f"{cat}: matrix incomplete"
    en = {r["exemplar_nl"]: r["exemplar_en"] for r in rows}
    return R.astype(bool), ex, [pipeline.english_name(e, en[e], "orig") for e in ex]


def domain_context(dom):
    ex, _, fs, _, V = pipeline.load_domain(str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), dom, "orig")
    val = raters.load_raters(dom)
    R = np.array([[[val[(e, f)][r] for f in fs] for e in ex] for r in range(4)]).astype(bool)
    assert np.array_equal(R.sum(0), np.asarray(V)), f"{dom}: votes differ from the pipeline"
    return R, list(ex), None


def context(name):
    return category_context(name) if name in CATS else domain_context(name)


def select_cols(R, pair, name):
    """Attributes selected on the support of one rater pair alone."""
    n = R.shape[1]
    lo = MIN_SUP["cat" if name in CATS else "dom"]
    s = R[list(pair)].all(0).sum(0)
    return np.flatnonzero((s >= lo) & (s <= n - lo))


def embedding(name, emb, ex, words):
    if name in CATS:
        if emb == "spacy":
            return np.asarray(pipeline.embed("spacy:en_core_web_lg", words, ex), float)
        return np.asarray(
            pipeline.embed(f"npz:{ROOT / 'data/embeddings' / (emb + '_cat.npz')}@{probes.LAYERS[emb]}", words, ex),
            float,
        )
    X, _, ex2, _ = probes.load_domain(name, emb)
    assert list(ex2) == list(ex), "object order differs from the probe framework"
    return X


def prob_job(a):
    ctx, emb, kind, i, d = a
    R, ex, words = context(ctx)
    n = R.shape[1]
    (x, y) = raters.SPLIT3[i] if d == 0 else raters.SPLIT3[i][::-1]
    idx = select_cols(R, x, ctx)
    YA = R[list(x)].all(0)[:, idx]
    m = len(idx)
    V4 = np.zeros((n, R.shape[2]), int)
    V4[:, idx] = 4 * YA.astype(int)
    X = embedding(ctx, emb, ex, words)
    if kind == "shuffle":
        X = X[np.random.default_rng(777 + 10 * i + d).permutation(n)]
    P, Pm = np.full((n, m), np.nan), np.full((n, m), np.nan)
    st = {}
    for f in FOLDS:
        T, N = probes.make_split(n, f)
        _, pt, ptm = probes.fit_probs(
            X,
            V4,
            N,
            T,
            idx,
            seed=1000 * probes.sid(f) + 7 * (6 * i + d),
            n_jobs=1,
            kind="baserate" if kind == "baserate" else "real",
        )
        P[T] = pt
        Pm[T] = ptm
        for k, v in probes.LAST_STATS.items():
            st[k] = st.get(k, 0) + v
    assert np.isfinite(P).all() and np.isfinite(Pm).all()
    return {
        "ctx": ctx,
        "emb": emb,
        "kind": kind,
        "k": i,
        "dir": d,
        "idx": idx,
        "P": P.astype(np.float32),
        "Pm": Pm.astype(np.float32),
        "st": st,
        "n": n,
        "m": m,
    }


def probs(ctxs, embs, kinds, jobs):
    js = [(c, e, k, i, d) for c in ctxs for e in embs for k in kinds for i in range(3) for d in range(2)]
    with Pool(jobs) as p:
        out = p.map(prob_job, js, chunksize=1)
    g = {}
    for o in out:
        g.setdefault((o["ctx"], o["emb"], o["kind"]), []).append(o)
    for (c, e, k), v in g.items():
        np.savez_compressed(
            RES / f"small_ctx_P_{c}_{e}_{k}.npz",
            key=np.array([(o["k"], o["dir"]) for o in v]),
            st=json.dumps([o["st"] for o in v]),
            **{f"P{o['k']}{o['dir']}": o["P"] for o in v},
            **{f"Pm{o['k']}{o['dir']}": o["Pm"] for o in v},
            **{f"idx{o['k']}{o['dir']}": o["idx"] for o in v},
        )
        tot = {}
        for o in v:
            for kk, vv in o["st"].items():
                tot[kk] = tot.get(kk, 0) + vv
        print(c, e, k, "fit statistics", tot, flush=True)


def dice(LX, LY):
    """Dice of the non-trivial concepts; None when both sides are empty (counted by the caller)."""
    t = len(LX) + len(LY)
    return None if t == 0 else 2 * len(LX & LY) / t


def fixed_noise(A, B, scale, rng):
    """Per column, round(scale x the observed number) of misses and false alarms at random positions."""
    Z = A.copy()
    for j in range(A.shape[1]):
        p, q = np.flatnonzero(A[:, j]), np.flatnonzero(~A[:, j])
        fn, fp = (
            min(int(round(scale * (A[:, j] & ~B[:, j]).sum())), len(p)),
            min(int(round(scale * (~A[:, j] & B[:, j]).sum())), len(q)),
        )
        Z[rng.choice(p, fn, replace=False), j] = False
        Z[rng.choice(q, fp, replace=False), j] = True
    return Z


def threshold(P, kind, dens):
    """half: P >= .5; dens: one global threshold giving the density of A."""
    return P >= 0.5 if kind == "half" else P > np.quantile(P, 1 - dens)


def measure_one(a):
    ctx, embs, kinds, i, d, draws, sizes = a
    R, ex, words = context(ctx)
    (x, y) = raters.SPLIT3[i] if d == 0 else raters.SPLIT3[i][::-1]
    cols = select_cols(R, x, ctx)
    A, B = R[list(x)].all(0)[:, cols], R[list(y)].all(0)[:, cols]
    n, m = A.shape
    rec = []
    src = {}
    for e in embs:
        for kd in kinds:
            f = RES / f"small_ctx_P_{ctx}_{e}_{kd}.npz"
            z = np.load(f, allow_pickle=True)
            Pm = z[f"Pm{i}{d}"]
            assert np.array_equal(z[f"idx{i}{d}"], cols)
            for b in ("half", "dens"):
                src[(e, kd, b)] = threshold(Pm, b, A.mean())
    rng = np.random.default_rng([20261130, (raters.DOMS + CATS).index(ctx), i, d])
    none = 0
    for s in sizes:
        if s > m:
            continue
        acc = {}
        for r in range(draws):
            c = rng.choice(m, s, replace=False)
            a_, b_ = A[:, c], B[:, c]
            LA, LB = raters.lat(a_), raters.lat(b_)
            vals = {
                "human": dice(LA, LB),
                "null": dice(raters.lat(np.column_stack([b_[rng.permutation(n), j] for j in range(s)])), LA),
            }
            for sc in SCALES:
                vals[f"noise{sc}"] = dice(raters.lat(fixed_noise(a_, b_, sc, rng)), LA)
            for key, Xh in src.items():
                L = raters.lat(Xh[:, c])
                vals["|".join(("B",) + key)] = dice(L, LB)
                vals["|".join(("A",) + key)] = dice(L, LA)
            for k, v in vals.items():
                if v is None:
                    none += 1
                    continue
                acc.setdefault(k, []).append(v)
        for k, v in acc.items():
            rec.append({"ctx": ctx, "k": i, "dir": d, "s": s, "src": k, "mean": float(np.mean(v)), "n": len(v)})
    return rec, none


def measure(ctxs, embs, kinds, tag, jobs, draws=DRAWS):
    js = [(c, embs, kinds, i, d, draws, SIZES) for c in ctxs for i in range(3) for d in range(2)]
    with Pool(jobs) as p:
        out = p.map(measure_one, js, chunksize=1)
    rec = [r for o, _ in out for r in o]
    none = sum(x for _, x in out)
    (RES / f"small_ctx_{tag}.json").write_text(
        json.dumps(
            {
                "results": rec,
                "draws": draws,
                "sizes": SIZES,
                "both_empty": none,
                "ctx": ctxs,
                "embs": embs,
                "kinds": kinds,
            },
            ensure_ascii=False,
            indent=0,
        )
    )
    print("wrote", tag, len(rec), "entries; both empty", none, flush=True)


def load(tag):
    return json.loads((RES / f"small_ctx_{tag}.json").read_text())


LLMS = ["qwen2.5-3b", "mistral-7b-v0.1", "olmo-2-1124-7b", "gemma-7b"]
PRIMARY = [5, 8, 10]


def get6(R, ctx, s, src):
    return [
        r["mean"]
        for k in range(3)
        for d in range(2)
        for r in R
        if (r["ctx"], r["k"], r["dir"], r["s"], r["src"]) == (ctx, k, d, s, src)
    ]


def j3_ctx(R, ctx, emb):
    """For each (s, binarisation): the number of assignments where the probe against R2 is below the raters."""
    out = {}
    for s in PRIMARY:
        h = get6(R, ctx, s, "human")
        for b in ("half", "dens"):
            v = get6(R, ctx, s, f"B|{emb}|real|{b}")
            assert len(v) == len(h) == 6, (ctx, emb, s, len(v), len(h))
            out[f"s{s}_{b}"] = int(sum(a < c for a, c in zip(v, h)))
    return out


def judge(tag_cat="conf_cat", tag_gem="conf_gemma"):
    P = print
    D = load(tag_cat)
    R = D["results"]
    G = load(tag_gem)["results"]
    res = {}
    P("\n**Judgement (registered criteria)**\n")
    P("J1 (raters off the floor: median at s=8 ≥ .01 and ≥ 3 x null)")
    j1 = {c: (float(np.median(get6(R, c, 8, "human"))), float(np.median(get6(R, c, 8, "null")))) for c in CATS}
    res["J1"] = sum(h >= 0.01 and h >= 3 * max(n_, 1e-12) for h, n_ in j1.values()) >= 3
    P({c: (round(a, 4), round(b, 4)) for c, (a, b) in j1.items()}, "→", "passed" if res["J1"] else "failed")
    P("J2 (noise dose: at s=8, .25 > .5 > 1 > 2, monotone)")
    j2 = {c: [float(np.median(get6(R, c, 8, f"noise{x}"))) for x in SCALES] for c in CATS}
    res["J2"] = sum(all(a > b for a, b in zip(v, v[1:])) for v in j2.values()) >= 3
    P({c: [round(x, 4) for x in v] for c, v in j2.items()}, "→", "passed" if res["J2"] else "failed")
    P("J3 (LLM vs B < raters A vs B: s = 5 / 8 / 10 x two binarisations, each ≥ 5/6; ≥ 3/4 categories; every LLM)")
    ok = True
    for e in LLMS:
        n_ok = 0
        for c in CATS:
            o = j3_ctx(R, c, e)
            good = all(v >= 5 for v in o.values())
            n_ok += good
            P(e, c, o, "met" if good else "not met")
        ok &= n_ok >= 3
        P(e, f"met in {n_ok}/4 categories")
    res["J3"] = ok
    P("J3 →", "passed" if ok else "failed")
    P("J5 (Gemma, Animals and Artifacts, criterion of J3; met in both domains)")
    g = [j3_ctx(G, c, "gemma-7b") for c in raters.DOMS]
    res["J5"] = all(v >= 5 for o in g for v in o.values())
    P(g, "→", "passed" if res["J5"] else "failed")
    P("J4 (wording only, not part of the verdict: LLM vs B against shuffled embeddings vs B, s = 8)")
    for e in LLMS:
        for c in CATS:
            a, b = (
                float(np.median(get6(R, c, 8, f"B|{e}|real|half"))),
                float(np.median(get6(R, c, 8, f"B|{e}|shuffle|half"))),
            )
            P(
                e,
                c,
                f"real {a:.4f} shuffled {b:.4f}",
                "separated (real > shuffled + .005)" if a > b + 0.005 else "not separated",
            )
    res["pass"] = all(res[k] for k in ("J1", "J2", "J3", "J5"))
    P("\nOverall: ", "**passed**" if res["pass"] else "**failed (exploratory only)**")
    (RES / "small_ctx_judge.json").write_text(json.dumps(res, ensure_ascii=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probs", "measure", "judge"])
    ap.add_argument("--ctx", nargs="*")
    ap.add_argument("--embs", nargs="*")
    ap.add_argument("--kinds", nargs="*", default=["real", "shuffle"])
    ap.add_argument("--tag", default="conf_cat")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--draws", type=int, default=DRAWS)
    a = ap.parse_args()
    if a.cmd == "probs":
        probs(a.ctx, a.embs, a.kinds, a.jobs)
    elif a.cmd == "measure":
        measure(a.ctx, a.embs, a.kinds, a.tag, a.jobs, a.draws)
    else:
        judge()
