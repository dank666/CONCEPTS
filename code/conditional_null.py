"""Zero point of the structural agreement: the bias of the plug-in version and a conditional null that keeps the
row and column sums of misses and false alarms (checkerboard swaps).

    python conditional_null.py bias|cond|mix [--domain Animals] [--jobs 3]
"""

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import measures
import raters
from guard import finite

RES = measures.RES
DOMS = measures.DOMS
OUT = RES / "sa_conditional.json"
REPS = 5
NSRC = 24
NORACLE = 40


def swaps(F, T, rng, n_try):
    """Checkerboard swaps on the allowed cells T that keep the row and column sums of F (in place)."""
    ri, ci = np.nonzero(F)
    ri = ri.copy()
    ci = ci.copy()
    acc = 0
    K = len(ri)
    if K < 2:
        return 0
    P = rng.integers(K, size=(n_try, 2))
    for p, q in P:
        i, a, j, b = ri[p], ci[p], ri[q], ci[q]
        if i == j or a == b or F[i, b] or F[j, a] or not T[i, b] or not T[j, a]:
            continue
        F[i, a] = F[j, b] = False
        F[i, b] = F[j, a] = True
        ci[p], ci[q] = b, a
        acc += 1
    return acc


def cond_draws(ref, src, seed, reps=REPS):
    """Draws of the conditional null: misses and false alarms each keep their row and column sums."""
    rng = np.random.default_rng(seed)
    out = []
    Fm, Tm = ref & ~src, ref.copy()
    Ff, Tf = ~ref & src, ~ref
    Fm0, Ff0 = Fm.copy(), Ff.copy()
    km, kf = int(Fm.sum()), int(Ff.sum())
    swaps(Fm, Tm, rng, 30 * km)
    swaps(Ff, Tf, rng, 30 * kf)
    for r in range(reps):
        if r:
            swaps(Fm, Tm, rng, 10 * km)
            swaps(Ff, Tf, rng, 10 * kf)
        assert (
            (Fm.sum(1) == Fm0.sum(1)).all()
            and (Fm.sum(0) == Fm0.sum(0)).all()
            and (Ff.sum(1) == Ff0.sum(1)).all()
            and (Ff.sum(0) == Ff0.sum(0)).all()
        )
        assert not (Fm & ~Tm).any() and not (Ff & ~Tf).any()
        N = (ref & ~Fm) | Ff
        out.append(
            (N, {"stay_miss": float((Fm & Fm0).sum() / max(km, 1)), "stay_fa": float((Ff & Ff0).sum() / max(kf, 1))})
        )
    return out


def stay_expected(ref, src):
    """Expected share of flipped cells that stay in place under random placement."""
    pm, _ = measures.fit_main_effects_robust(ref, ref & ~src, "stay:miss")
    pf, _ = measures.fit_main_effects_robust(~ref, ~ref & src, "stay:false alarm")
    Fm, Ff = ref & ~src, ~ref & src
    return float(pm[Fm].mean()) if Fm.any() else 0.0, float(pf[Ff].mean()) if Ff.any() else 0.0


CAP2 = 6_000_000


def m13(Xa, Xb, seed, raised=None):
    """BM and implication Dice; over the concept limit, the same draw is recomputed at CAP2 and recorded."""
    r = measures.compare(Xa, Xb, seed, ("M1", "M3"))
    if r.get("over_cap") and raised is not None:
        old = raters.CAP
        raters.CAP = CAP2
        try:
            r = measures.compare(Xa, Xb, seed, ("M1", "M3"))
        finally:
            raters.CAP = old
        raised.append(
            {"seed": [int(x) for x in seed], "n_concepts": r.get("n_concepts"), "over_cap": bool(r.get("over_cap"))}
        )
    if r.get("over_cap") or r.get("empty_lattice"):
        raise RuntimeError(f"comparison over the limit or empty: {seed}")
    return r["M1"], r["M3"]


def bias_job(a):
    dom, i, Y, X, seed = a
    t0 = time.time()
    measures.REDUCED.clear()
    phi = m13(X, Y, seed + [0])
    pm, _ = measures.fit_main_effects_robust(Y, Y & ~X, f"{dom}:{i}:miss")
    pf, _ = measures.fit_main_effects_robust(~Y, ~Y & X, f"{dom}:{i}:false alarm")
    plug = [
        m13(np.where(Y, U >= pm, U < pf), Y, seed + [1, r])
        for r, U in enumerate(np.random.default_rng(seed + [1]).random((REPS,) + Y.shape))
    ]
    cd = cond_draws(Y, X, seed + [2])
    cond = [m13(N, Y, seed + [2, r]) for r, (N, _) in enumerate(cd)]
    return {
        "dom": dom,
        "i": i,
        "phi": phi,
        "plug": plug,
        "cond": cond,
        "cond_diag": [d for _, d in cd],
        "reduced_fits": list(measures.REDUCED),
        "sec": round(time.time() - t0, 1),
    }


def oracle_job(a):
    dom, r, Y, N, seed = a
    return {"dom": dom, "r": r, "m": m13(N, Y, seed)}


def bias(jobs):
    out = {}
    for di, dom in enumerate(DOMS):
        k, d, A, B = next(iter(measures.assignments(dom)))
        pm, pf, _ = measures.oa_rates(A, B)
        rng = np.random.default_rng([4040, di])
        gen = lambda: (lambda U: np.where(A, U >= pm, U < pf))(rng.random(A.shape))
        srcs = [gen() for _ in range(NSRC)]
        orc = [gen() for _ in range(NORACLE)]
        t0 = time.time()
        with Pool(jobs) as p:
            o = p.map(oracle_job, [(dom, r, A, N, [4041, di, r]) for r, N in enumerate(orc)], chunksize=1)
            b = p.map(bias_job, [(dom, i, A, X, [4042, di, i]) for i, X in enumerate(srcs)], chunksize=1)
        D = np.array([x["m"] for x in o])
        ex = stay_expected(A, srcs[0])
        rows = []
        for x in b:
            ph = np.array(x["phi"])
            pl = np.array(x["plug"]).mean(0)
            cn = np.array(x["cond"]).mean(0)
            rows.append(
                {"S_oracle": (ph / D.mean(0)).tolist(), "S_plug": (ph / pl).tolist(), "S_cond": (ph / cn).tolist()}
            )
        summ = {}
        for key in ("S_oracle", "S_plug", "S_cond"):
            v = np.array([r[key] for r in rows])
            finite(v, key)
            summ[key] = {
                "S1": [float(v[:, 0].mean()), float(v[:, 0].std(ddof=1) / np.sqrt(len(v)))],
                "S3": [float(v[:, 1].mean()), float(v[:, 1].std(ddof=1) / np.sqrt(len(v)))],
            }
        for key in ("S_plug", "S_cond"):
            dv = np.array([r[key] for r in rows]) - np.array([r["S_oracle"] for r in rows])
            summ[key + "_minus_oracle"] = {
                "S1": [float(dv[:, 0].mean()), float(dv[:, 0].std(ddof=1) / np.sqrt(len(dv)))],
                "S3": [float(dv[:, 1].mean()), float(dv[:, 1].std(ddof=1) / np.sqrt(len(dv)))],
            }
        summ["oracle_denominator"] = D.mean(0).tolist()
        summ["cell_err"] = float(np.mean([(X != A).mean() for X in srcs]))
        summ["mixing"] = {
            "stay_miss": float(np.mean([dg["stay_miss"] for x in b for dg in x["cond_diag"]])),
            "stay_fa": float(np.mean([dg["stay_fa"] for x in b for dg in x["cond_diag"]])),
            "expected_uniform_approx": ex,
        }
        summ["reduced_fits"] = sum(len(x["reduced_fits"]) for x in b)
        out[dom] = {"summary": summ, "rows": rows, "n_src": NSRC, "n_oracle": NORACLE, "assignment": [k, d]}
        print(dom, json.dumps(summ, ensure_ascii=False), f"{time.time() - t0:.0f}s", flush=True)
    return out


def cond_job(a):
    tag, ref, src, seed = a
    t0 = time.time()
    cd = cond_draws(ref, src, seed)
    raised = []
    ms = [m13(N, ref, seed + [r], raised) for r, (N, _) in enumerate(cd)]
    return {**tag, "cond": ms, "cond_diag": [d for _, d in cd], "cap_raised": raised, "sec": round(time.time() - t0, 1)}


def cond_jobs(dom, di):
    """Sources for cond: raters (R2 against R1), probes and shuffled probes (against R2)."""
    base = {(k, d): (A, B) for k, d, A, B in measures.assignments(dom)}
    J = []
    for (k, d), (A, B) in base.items():
        J.append(({"src": "human", "emb": None, "k": k, "dir": d}, A, B, [4050, di, k, d, 0]))
    rec, sh = measures.probe_records(dom)
    for r_ in rec + sh:
        A, B = base[(r_["k"], r_["dir"])]
        of = "probe" if "P_T_matrix" in r_ else "shuffle"
        P = r_["P_T_matrix"] if of == "probe" else r_["P"]
        C, _ = measures.matched(P, int(A.sum()))
        J.append(
            (
                {"src": of, "emb": r_["emb"], "k": r_["k"], "dir": r_["dir"]},
                B,
                C,
                [4050, di, r_["k"], r_["dir"], 1 + measures.SA_EMB.index(r_["emb"]), int(of == "shuffle")],
            )
        )
    return J


def mix_job(a):
    """Mixing checks: expected share of cells that stay in place, and S recomputed with four times longer chains."""
    tag, ref, src, seed, long_ = a
    ex = stay_expected(ref, src)
    out = {**tag, "stay_expected": list(ex)}
    if long_:
        rng = np.random.default_rng(seed + [99])
        Fm, Tm = ref & ~src, ref.copy()
        Ff, Tf = ~ref & src, ~ref
        km, kf = int(Fm.sum()), int(Ff.sum())
        swaps(Fm, Tm, rng, 120 * km)
        swaps(Ff, Tf, rng, 120 * kf)
        ms = []
        raised = []
        for r in range(REPS):
            if r:
                swaps(Fm, Tm, rng, 40 * km)
                swaps(Ff, Tf, rng, 40 * kf)
            ms.append(m13((ref & ~Fm) | Ff, ref, seed + [99, r], raised))
        out.update(long_cond=ms, long_cap_raised=raised)
    return out


def mix(jobs, doms=None):
    out = {}
    for di, dom in enumerate(DOMS):
        if doms and dom not in doms:
            continue
        J = cond_jobs(dom, di)
        J = [(t, A, B, sd, t["src"] == "human" or (t["k"] == 0 and t["dir"] == 0)) for t, A, B, sd in J]
        t0 = time.time()
        with Pool(jobs) as p:
            res = p.map(mix_job, J, chunksize=1)
        out[dom] = res
        print(dom, len(res), f"{time.time() - t0:.0f}s", flush=True)
    return out


def cond(jobs, doms=None):
    out = {}
    for di, dom in enumerate(DOMS):
        if doms and dom not in doms:
            continue
        J = cond_jobs(dom, di)
        t0 = time.time()
        with Pool(jobs) as p:
            res = p.map(cond_job, J, chunksize=1)
        plug = {(x["src"], x["emb"], x["k"], x["dir"]): x for x in measures.sa_table(dom)}
        base_r = json.loads((RES / f"approx_{dom}.json").read_text())["results"]
        hum = {r["k"]: r for r in base_r if r["source"] == "human"}
        num = {
            ("probe" if r["source"] == "probe" else "shuffle", r["emb"], r["k"], r["dir"]): r
            for r in base_r
            if r["source"] in ("probe", "shuffle") and r["variant"] == "matched"
        }
        rows = []
        for x in res:
            key = (x["src"], x["emb"], x["k"], x["dir"])
            n_ = hum[x["k"]] if x["src"] == "human" else num[key]
            cm = np.array(x["cond"]).mean(0)
            rows.append(
                {
                    **{k_: x[k_] for k_ in ("src", "emb", "k", "dir")},
                    "S1_cond": n_["M1"] / cm[0],
                    "S3_cond": n_["M3"] / cm[1],
                    "S1_plug": plug[key]["S1"],
                    "S3_plug": plug[key]["S3"],
                    "stay_miss": float(np.mean([d["stay_miss"] for d in x["cond_diag"]])),
                    "stay_fa": float(np.mean([d["stay_fa"] for d in x["cond_diag"]])),
                }
            )
            finite(np.array([rows[-1]["S1_cond"], rows[-1]["S3_cond"]]), "S_cond")
        summ = {}
        for src in ("human", "shuffle", "probe"):
            v = [r for r in rows if r["src"] == src and (src != "probe" or r["emb"] != "spacy")]
            summ[src] = {
                q: [float(np.median([r[q] for r in v])), float(min(r[q] for r in v)), float(max(r[q] for r in v))]
                for q in ("S1_cond", "S3_cond", "S1_plug", "S3_plug")
            }
            summ[src]["n"] = len(v)
        cr = [c for x in res for c in x["cap_raised"]]
        summ["cap_raised"] = cr
        out[dom] = {"summary": summ, "rows": rows}
        print(dom, json.dumps(summ, ensure_ascii=False), f"{time.time() - t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bias", "cond", "mix"])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--domain", default=None, help="run cond or mix on one domain and merge into the existing results")
    a = ap.parse_args()
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    if a.cmd == "bias":
        d["bias"] = bias(a.jobs)
    else:
        d.setdefault(a.cmd, {}).update({"cond": cond, "mix": mix}[a.cmd](a.jobs, [a.domain] if a.domain else None))
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print("wrote", OUT.name)
