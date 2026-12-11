"""Original Dutch names against their English translations, with Dutch-capable models.

python dutch.py layers|probes|compare|recap|judge [--jobs 4]
"""

import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

import measures
import pipeline
import probes as probing
import raters
from guard import Audit, finite

RES = raters.RES
DOMS = ["Animals", "Artifacts"]
INPUTS = [
    ("eurollm-1.7b", "en", "eurollm-1.7b"),
    ("eurollm-1.7b", "nl", "eurollm-1.7b_nl"),
    ("salamandra-2b", "en", "salamandra-2b"),
    ("salamandra-2b", "nl", "salamandra-2b_nl"),
    ("tweety-7b-dutch-v24a", "en", "tweety-7b-dutch-v24a"),
    ("tweety-7b-dutch-v24a", "nl", "tweety-7b-dutch-v24a_nl"),
    ("mistral-7b-v0.1", "en", "mistral-7b-v0.1"),
    ("mistral-7b-v0.1", "nl", "mistral-7b-v0.1_nl"),
    ("qwen2.5-3b", "en", "qwen2.5-3b"),
    ("qwen2.5-3b", "nl", "qwen2.5-3b_nl"),
]
TAGS = [t for _, _, t in INPUTS]
DUTCH_CAPABLE = ["eurollm-1.7b", "salamandra-2b"]
FIXED = {"mistral-7b-v0.1": 5, "qwen2.5-3b": 12}
OA_REPS = 5
ROOT_EMB = RES.parent / "embeddings"


def best_layer(tag):
    """Layer with the lowest mean cross-validated log-loss over both domains (coarse and fine scan)."""
    ll = {}
    for suf in ("layerscan", "layerscan_fine"):
        fs = [RES / f"{D}_{tag}_{suf}.json" for D in DOMS]
        if all(f.exists() for f in fs):
            a, b = (json.loads(f.read_text())["layers"] for f in fs)
            assert set(a) == set(b), f"{tag} {suf}: the scans of the two domains chose different layers"
            for l in a:
                v = (a[l]["cv"]["mean"]["log_loss"] + b[l]["cv"]["mean"]["log_loss"]) / 2
                finite(np.array([v]), f"{tag} log-loss of layer {l}")
                ll[int(l)] = v
    if not ll:
        raise FileNotFoundError(f"{tag} has no layer scan")
    return min(ll, key=ll.get), ll


def layers():
    out = {}
    for _, _, tag in INPUTS:
        if not (ROOT_EMB / f"{tag}.npz").exists():
            print(tag, "no embedding, skipped (marked in the results)", flush=True)
            continue
        if tag in FIXED:
            out[tag] = {"layer": FIXED[tag], "rule": "registered layer"}
        else:
            b, ll = best_layer(tag)
            out[tag] = {
                "layer": b,
                "rule": "coarse and fine scan, lowest mean log-loss over both domains",
                "log_loss": {str(k): v for k, v in sorted(ll.items())},
            }
        print(tag, out[tag]["layer"], flush=True)
    (RES / "dutch_layers.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def emb_spec(tag, L):
    return f"{tag}@{L[tag]['layer']}"


def shuffle_one(a):
    """Probe on shuffled embeddings, as measures.shuffle_one."""
    dom, tag, spec, i, d = a
    R, _ = raters.load(dom)
    (x, y) = raters.SPLIT3[i] if d == 0 else raters.SPLIT3[i][::-1]
    YA = R[list(x)].all(0)
    n, m = YA.shape
    X, _, _, _ = probing.load_domain(dom, spec)
    X = X[np.random.default_rng([3142, DOMS.index(dom), i, d, TAGS.index(tag)]).permutation(n)]
    P = np.full((n, m), np.nan)
    st = {}
    for f in probing.FOLDS:
        T, N = probing.make_split(n, f)
        _, pt, _ = probing.fit_probs(
            X, 4 * YA.astype(int), N, T, np.arange(m), seed=1000 * probing.sid(f) + 7 * (6 * i + d), n_jobs=1
        )
        P[T] = pt
        for kk, v in probing.LAST_STATS.items():
            st[kk] = st.get(kk, 0) + v
    finite(P, "P_T of shuffled embeddings")
    return {"dom": dom, "tag": tag, "k": i, "dir": d, "P": P.astype(np.float32), "fit_stats": st}


def probe_one(a):
    dom, tag, spec, i, d = a
    o = raters.llm_one((dom, spec, i, d, 1))
    return {
        "dom": dom,
        "tag": tag,
        "k": i,
        "dir": d,
        "P": o["P_T_matrix"],
        "YA": o["YA"],
        "YB": o["YB"],
        "fit_stats": o["fit_stats"],
    }


def available(L):
    tags = [t for t in TAGS if t in L]
    miss = [t for t in TAGS if t not in L]
    if (
        any(t.split("_nl")[0] in DUTCH_CAPABLE for t in miss)
        or any(t in miss for t in FIXED)
        or any(t.split("_nl")[0] in FIXED for t in miss)
    ):
        raise RuntimeError(f"inputs of T1 or of the main models missing: {miss}")
    if miss:
        print("descriptive inputs missing (download or extraction failed; marked in the results): ", miss)
    return tags


def probes(jobs):
    L = json.loads((RES / "dutch_layers.json").read_text())
    tags = available(L)
    ref = np.load(RES / "human_ref_llm_P.npz", allow_pickle=True)
    ref = [ref[f].item() for f in ref.files]
    for dom in DOMS:
        J = [(dom, tag, emb_spec(tag, L), k, d) for tag in tags for k in range(3) for d in range(2)]
        t0 = time.time()
        with Pool(jobs) as p:
            pr = p.map(probe_one, J, chunksize=1)
            sh = p.map(shuffle_one, J, chunksize=1)
        rep = {}
        for r in pr:
            if r["tag"] in FIXED:
                o = [
                    x
                    for x in ref
                    if x["dom"] == dom and x["emb"] == r["tag"] and x["k"] == r["k"] and x["dir"] == r["dir"]
                ]
                assert len(o) == 1
                diff = float(np.abs(o[0]["P_T_matrix"].astype(float) - r["P"].astype(float)).max())
                rep[f"{r['tag']}:{r['k']}{r['dir']}"] = diff
                if diff > 1e-4:
                    raise AssertionError(
                        f"{dom} {r['tag']}: probes of assignment {r['k']}{r['dir']} differ from the main analysis (largest difference {diff:.2e})"
                    )
        np.savez_compressed(
            RES / f"dutch_P_{dom}.npz",
            **{f"p{i}": np.array(r, dtype=object) for i, r in enumerate(pr)},
            **{f"s{i}": np.array(r, dtype=object) for i, r in enumerate(sh)},
            reproduction=np.array(json.dumps(rep)),
        )
        print(
            dom,
            "probe",
            len(pr),
            "shuffled",
            len(sh),
            "largest difference when reproduced",
            max(rep.values()),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )


def cmp_job(a):
    tag, Xa, Xb, seed = a
    t0 = time.time()
    return {**tag, **measures.compare(Xa, Xb, seed, ("M1",)), "sec": round(time.time() - t0, 1)}


def compare(jobs):
    for dom in DOMS:
        aud = Audit("dutch_names")
        z = np.load(RES / f"dutch_P_{dom}.npz", allow_pickle=True)
        pr = [z[f].item() for f in z.files if f.startswith("p")]
        sh = [z[f].item() for f in z.files if f.startswith("s")]
        ntag = len({r["tag"] for r in pr})
        assert len(pr) == len(sh) == 6 * ntag
        base = {(k, d): (A, B) for k, d, A, B in measures.assignments(dom)}
        J = []
        measures.REDUCED.clear()
        for k in range(3):
            A, B = base[(k, 0)]
            J.append(({"source": "human", "k": k, "dir": 0}, A, B, [7, len("human"), k, 0, 0, 0, 9]))
        for of, recs in (("probe", pr), ("shuffle", sh)):
            for r in recs:
                A, B = base[(r["k"], r["dir"])]
                if of == "probe":
                    assert np.array_equal(r["YA"], A) and np.array_equal(r["YB"], B)
                C, ties = measures.matched(r["P"], int(A.sum()))
                ti = TAGS.index(r["tag"])
                tag = {"source": of, "tag": r["tag"], "k": r["k"], "dir": r["dir"], "ties": ties}
                J.append((tag, C, B, [12, DOMS.index(dom), r["k"], r["dir"], ti, int(of == "shuffle"), 0]))
                if of == "probe":
                    for rep, Nz in measures.oa_noise(B, C, [2032, DOMS.index(dom), r["k"], r["dir"], ti]):
                        J.append(
                            (
                                {"source": "noise", "tag": r["tag"], "k": r["k"], "dir": r["dir"], "rep": rep},
                                Nz,
                                B,
                                [12, DOMS.index(dom), r["k"], r["dir"], ti, 2, rep + 1],
                            )
                        )
        t0 = time.time()
        with Pool(jobs) as p:
            out = p.map(cmp_job, J, chunksize=1)
        bad = [r for r in out if r.get("over_cap") or r.get("empty_lattice")]
        aud.add("compare", len(out), len(bad))
        for r in bad:
            aud.notes.append(f"over the limit or empty: {dom}:{r['source']}:{r.get('tag')}:{r['k']}{r['dir']}")
        aud.add("reduced_fits", 6 * ntag * 2, len(measures.REDUCED))
        for t in measures.REDUCED:
            aud.notes.append(f"fallback fit: {dom}:{t}")
        nbad = len(bad)
        (RES / f"dutch_names_{dom}.json").write_text(
            json.dumps(
                {"results": out, "audit": aud.summary(), "reduced_fits": list(measures.REDUCED)},
                ensure_ascii=False,
                indent=1,
            )
        )
        hum = {
            r["k"]: r["M1"]
            for r in json.loads((RES / f"approx_{dom}.json").read_text())["results"]
            if r["source"] == "human"
        }
        for r in out:
            if r["source"] == "human" and abs(r["M1"] - hum[r["k"]]) > 1e-12:
                raise AssertionError(
                    f"{dom}: BM of raters {r['k']} differs from approx_{dom}.json: {r['M1']} against {hum[r['k']]} (results written, not usable)"
                )
        print(
            dom,
            "comparisons",
            len(out),
            "over the limit / empty",
            len(bad),
            "fallback fits",
            len(measures.REDUCED),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        if nbad:
            raise RuntimeError(f"{dom}: {nbad} comparisons over the limit or empty (results written and marked)")


CAP2 = 6_000_000


def recap_job(a):
    tag, Xa, Xb, seed = a
    old = raters.CAP
    raters.CAP = CAP2
    try:
        return cmp_job(a)
    finally:
        raters.CAP = old


def recap(jobs):
    """Comparisons over the concept limit: recomputed on the same draw at CAP2 and marked."""
    for dom in DOMS:
        f = RES / f"dutch_names_{dom}.json"
        d = json.loads(f.read_text())
        out = d["results"]
        bad = [i for i, r in enumerate(out) if r.get("over_cap") or r.get("empty_lattice")]
        if not bad:
            continue
        z = np.load(RES / f"dutch_P_{dom}.npz", allow_pickle=True)
        pr = {(r["tag"], r["k"], r["dir"]): r for r in (z[f_].item() for f_ in z.files if f_.startswith("p"))}
        base = {(k, dd): (A, B) for k, dd, A, B in measures.assignments(dom)}
        J = []
        for i in bad:
            r = out[i]
            assert r["source"] == "noise", r
            A, B = base[(r["k"], r["dir"])]
            C, _ = measures.matched(pr[(r["tag"], r["k"], r["dir"])]["P"], int(A.sum()))
            ti = TAGS.index(r["tag"])
            Nz = dict(measures.oa_noise(B, C, [2032, DOMS.index(dom), r["k"], r["dir"], ti]))[r["rep"]]
            J.append(
                (
                    {kk: r[kk] for kk in ("source", "tag", "k", "dir", "rep")},
                    Nz,
                    B,
                    [12, DOMS.index(dom), r["k"], r["dir"], ti, 2, r["rep"] + 1],
                )
            )
        t0 = time.time()
        with Pool(jobs) as p:
            new = p.map(recap_job, J, chunksize=1)
        log = []
        for i, nr in zip(bad, new):
            for q in ("cell_f1", "cell_err", "dens_a", "dens_b"):
                if nr[q] != out[i][q]:
                    raise AssertionError(
                        f"{dom}: regenerated noise differs from the original: {q} {nr[q]} against {out[i][q]}"
                    )
            nr["cap_raised"] = CAP2
            out[i] = nr
            log.append(
                {k: nr[k] for k in ("tag", "k", "dir", "rep")}
                | {"n_concepts": nr.get("n_concepts"), "over_cap": bool(nr.get("over_cap"))}
            )
        left = sum(bool(r.get("over_cap") or r.get("empty_lattice")) for r in out)
        ncmp = len(out)
        d["audit"]["total"]["compare"] = ncmp
        d["audit"]["bad"]["compare"] = left
        d["audit"]["total"]["reduced_fits"] = 6 * len({r["tag"] for r in out if r["source"] == "probe"}) * 2
        d["audit"]["notes"] = [x for x in d["audit"]["notes"] if not x.startswith("over the limit or empty")] + [
            f"over the limit or empty (still over at limit {CAP2}): {x}" for x in log if x["over_cap"]
        ]
        d["cap_raised"] = log
        f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
        print(
            dom,
            "recomputed",
            len(J),
            "still over",
            left,
            json.dumps(log, ensure_ascii=False),
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        if left:
            raise RuntimeError(f"{dom}: with the limit raised to {CAP2}, {left} comparisons are still over it (marked)")


def table(dom):
    out = json.loads((RES / f"dutch_names_{dom}.json").read_text())["results"]
    hum = {r["k"]: r for r in out if r["source"] == "human"}
    rows = {}
    for r in out:
        if r["source"] != "probe":
            continue
        s = [
            x
            for x in out
            if x["source"] == "shuffle" and x["tag"] == r["tag"] and x["k"] == r["k"] and x["dir"] == r["dir"]
        ]
        assert len(s) == 1
        s = s[0]
        nz = [
            x["M1"]
            for x in out
            if x["source"] == "noise" and x["tag"] == r["tag"] and x["k"] == r["k"] and x["dir"] == r["dir"]
        ]
        assert len(nz) == OA_REPS
        h = hum[r["k"]]
        rows[(r["tag"], r["k"], r["dir"])] = {
            "M1": r["M1"],
            "cell_f1": r["cell_f1"],
            "cell_err": r["cell_err"],
            "M1_shuffle": s["M1"],
            "M1_human": h["M1"],
            "X": (r["M1"] - s["M1"]) / (h["M1"] - s["M1"]),
            "X_f1": (r["cell_f1"] - s["cell_f1"]) / (h["cell_f1"] - s["cell_f1"]),
            "S1": r["M1"] / float(np.mean(nz)),
        }
    for v in rows.values():
        finite(np.array(list(v.values()), float), "table")
    return rows


def judge():
    J = RES / "dutch_names_Animals.json"
    d = json.loads(J.read_text())
    if "judge" in d:
        raise RuntimeError("already judged (the registration is judged once)")
    T = {dom: table(dom) for dom in DOMS}
    res = {"T1": {}, "desc": {}}
    pos = 0
    tot = 0
    for dom in DOMS:
        dX = []
        for mdl in DUTCH_CAPABLE:
            for k in range(3):
                for dr in range(2):
                    a, b = T[dom][(mdl + "_nl", k, dr)], T[dom][(mdl, k, dr)]
                    pos += a["M1"] > b["M1"]
                    tot += 1
                    dX.append(a["X"] - b["X"])
        res["T1"][dom] = {"median_dX": float(np.median(dX)), "dX": dX}
    res["T1"]["positive"] = f"{pos}/{tot}"
    sup = pos >= 18 and all(res["T1"][dom]["median_dX"] >= 0.05 for dom in DOMS)
    res["T1"]["verdict"] = (
        "supported (translation limits X)" if sup else ("not supported" if pos <= 12 else "inconclusive")
    )
    from scipy.stats import binomtest

    res["T1"]["sign_test_p"] = float(binomtest(pos, tot, 0.5).pvalue)
    res["missing_inputs"] = [t for t in TAGS if (t, 0, 0) not in T["Animals"]]
    for dom in DOMS:
        for tag in [t for t in TAGS if (t, 0, 0) in T[dom]]:
            v = [T[dom][(tag, k, dr)] for k in range(3) for dr in range(2)]
            res["desc"][f"{dom}:{tag}"] = {
                q: float(np.median([x[q] for x in v]))
                for q in ("M1", "X", "X_f1", "cell_f1", "cell_err", "S1", "M1_shuffle")
            }
        for mdl in ("mistral-7b-v0.1", "qwen2.5-3b", "tweety-7b-dutch-v24a", "eurollm-1.7b", "salamandra-2b"):
            if not all(t in [x[0] for x in T[dom]] for t in (mdl, mdl + "_nl")):
                res["desc"][f"{dom}:{mdl}:nl-en"] = "missing"
                continue
            res["desc"][f"{dom}:{mdl}:nl-en"] = {
                "positive_M1": int(
                    sum(
                        T[dom][(mdl + "_nl", k, dr)]["M1"] > T[dom][(mdl, k, dr)]["M1"]
                        for k in range(3)
                        for dr in range(2)
                    )
                ),
                "median_dX": float(
                    np.median(
                        [
                            T[dom][(mdl + "_nl", k, dr)]["X"] - T[dom][(mdl, k, dr)]["X"]
                            for k in range(3)
                            for dr in range(2)
                        ]
                    )
                ),
                "median_dF1": float(
                    np.median(
                        [
                            T[dom][(mdl + "_nl", k, dr)]["cell_f1"] - T[dom][(mdl, k, dr)]["cell_f1"]
                            for k in range(3)
                            for dr in range(2)
                        ]
                    )
                ),
            }
        if ("tweety-7b-dutch-v24a_nl", 0, 0) in T[dom]:
            res["desc"][f"{dom}:tweety-nl-vs-mistral-en"] = {
                "median_dX": float(
                    np.median(
                        [
                            T[dom][("tweety-7b-dutch-v24a_nl", k, dr)]["X"] - T[dom][("mistral-7b-v0.1", k, dr)]["X"]
                            for k in range(3)
                            for dr in range(2)
                        ]
                    )
                ),
                "positive_M1": int(
                    sum(
                        T[dom][("tweety-7b-dutch-v24a_nl", k, dr)]["M1"] > T[dom][("mistral-7b-v0.1", k, dr)]["M1"]
                        for k in range(3)
                        for dr in range(2)
                    )
                ),
            }
    res["desc"]["ambiguous"] = ambiguous()
    res["layers"] = json.loads((RES / "dutch_layers.json").read_text())
    d["judge"] = res
    J.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "layers"}, ensure_ascii=False, indent=1, default=str)[:6000])


def ambiguous():
    """Cell error rates on the objects with ambiguous English names, Dutch against English names."""
    out = {}
    for dom in DOMS:
        _, ex = raters.load(dom)
        amb = np.array([e in pipeline.AMBIGUOUS for e in ex])
        z = np.load(RES / f"dutch_P_{dom}.npz", allow_pickle=True)
        pr = [z[f].item() for f in z.files if f.startswith("p")]
        base = {(k, d): (A, B) for k, d, A, B in measures.assignments(dom)}
        for tag in [t for t in TAGS if t in {r["tag"] for r in pr}]:
            e_a, e_o = [], []
            for r in pr:
                if r["tag"] != tag:
                    continue
                A, B = base[(r["k"], r["dir"])]
                C, _ = measures.matched(r["P"], int(A.sum()))
                err = (C != B).mean(1)
                e_a.append(float(err[amb].mean()) if amb.any() else float("nan"))
                e_o.append(float(err[~amb].mean()))
            out[f"{dom}:{tag}"] = {
                "n_ambiguous": int(amb.sum()),
                "err_ambiguous": float(np.median(e_a)) if amb.any() else None,
                "err_other": float(np.median(e_o)),
            }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["layers", "probes", "compare", "recap", "judge"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {
        "layers": layers,
        "probes": lambda: probes(a.jobs),
        "compare": lambda: compare(a.jobs),
        "recap": lambda: recap(a.jobs),
        "judge": judge,
    }[a.cmd]()
