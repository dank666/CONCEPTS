"""Post hoc analyses of the model's own lattice (not registered): readout restricted to the phrasing pairs used with
extra objects, self-readout on cell F1, the learning curve over 100, 300 and 600 extra objects, the structural agreement
of the answers against R2, and the examples of Table 2.

    python model_lattice_posthoc.py paired|curve|sa|examples Animals|Artifacts [--sizes 100 300 600] [--jobs 3] [--prompts v1]
"""

import argparse
import json
import pathlib
import time
from multiprocessing import Pool

import numpy as np

import answers
import conditional_null
import extra_objects
import measures
import probes
import raters
from guard import finite

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"
MODELS = ["qwen3.6-27b", "mistral-7b", "qwen2.5-7b", "olmo-2-7b", "gemma-7b", "qwen2.5-3b"]
PROMPTS = ("v1", "v2", "v3", "v4")
FAMS = ["name_mean", "neutral_mean", "neutral_last", "task_mean", "task_last"]
CURVE_FAMS = ("name_mean", "neutral_mean")
REPS = 5


def out_path(cmd, dom):
    return RES / f"behavior_posthoc_{cmd}_{dom}.json"


def load_out(cmd, dom):
    p = out_path(cmd, dom)
    return json.loads(p.read_text()) if p.exists() else {"domain": dom, "note": "post hoc (2026-12-12), not registered"}


def save_out(cmd, dom, d):
    out_path(cmd, dom).write_text(json.dumps(d, ensure_ascii=False, indent=1))


def scores(dom, nm):
    _, words, attrs, _, _ = answers.items(dom)
    G = ROOT / "data" / "gpu" / "results" / dom
    S = {}
    for v in PROMPTS:
        z = np.load(G / f"scores_{nm}_leuven_{v}.npz", allow_pickle=False)
        assert [str(x) for x in z["objects"]] == list(words) and [str(x) for x in z["attrs"]] == list(attrs), (
            f"{nm} {v}: objects or attributes in the wrong order"
        )
        finite(z["S"], f"{nm} {v} scores")
        S[v] = z["S"].astype(float)
    return S


def f1(a, b):
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def paired(dom):
    res = json.loads((RES / f"behavior_gpu_{dom}.json").read_text())
    k = res["density_k"]
    out = {}
    for nm in MODELS:
        R = res["models"][nm]
        xs = R["X_self"]
        e_all = max(x["n_extra"] for x in xs)
        S = scores(dom, nm)
        C = {v: measures.matched(S[v], k)[0] for v in PROMPTS}
        ceil_f1 = {f"{a}-{b}": f1(C[a], C[b]) for i, a in enumerate(PROMPTS) for b in PROMPTS[i + 1 :]}
        med = lambda f, e, tr=None: float(
            np.median(
                [x["X_self"] for x in xs if x["fam"] == f and x["n_extra"] == e and (tr is None or x["train"] == tr)]
            )
        )
        row = {"n_extra": e_all, "ceiling_cellF1": ceil_f1}
        for f in ("name_mean", "neutral_mean", "task_last"):
            row[f] = {"all_pairs_0": med(f, 0), "v1_0": med(f, 0, "v1")}
            if any(x["fam"] == f and x["n_extra"] == e_all for x in xs):
                row[f]["v1_all"] = med(f, e_all, "v1")
        row["H1_paired"] = bool(
            row["name_mean"]["v1_all"] > row["name_mean"]["v1_0"]
            and row["neutral_mean"]["v1_all"] > row["neutral_mean"]["v1_0"]
        )
        row["H3_paired"] = bool(abs(row["neutral_mean"]["v1_all"] - row["task_last"]["v1_0"]) <= 0.10)
        xf = []
        for r in R["main"]:
            if r["shuffled"]:
                continue
            sh = [q for q in R["main"] if q["shuffled"] and all(q[x] == r[x] for x in ("fam", "n_extra", "train"))]
            assert len(sh) == 1, (nm, r["fam"], r["n_extra"], r["train"])
            for b in PROMPTS:
                if b == r["train"] or r["eval"][b] is None or sh[0]["eval"][b] is None:
                    continue
                c = ceil_f1["-".join(sorted((r["train"], b)))]
                z0 = sh[0]["eval"][b]["cellF1"]
                xf.append(
                    {
                        "fam": r["fam"],
                        "n_extra": r["n_extra"],
                        "train": r["train"],
                        "eval": b,
                        "cellF1": r["eval"][b]["cellF1"],
                        "cellF1_shuffle": z0,
                        "cellF1_ceiling": c,
                        "X_self_f1": (r["eval"][b]["cellF1"] - z0) / (c - z0),
                    }
                )
        finite(np.array([x["X_self_f1"] for x in xf]), f"{nm} cell F1 version of X_self")
        row["X_self_f1"] = xf
        row["X_self_f1_median"] = {
            f"{f}|{e}": float(np.median([x["X_self_f1"] for x in xf if x["fam"] == f and x["n_extra"] == e]))
            for f in FAMS
            for e in (0, e_all)
            if any(x["fam"] == f and x["n_extra"] == e for x in xf)
        }
        row["X_self_f1_v1"] = {
            f"{f}|{e}": float(
                np.median([x["X_self_f1"] for x in xf if x["fam"] == f and x["n_extra"] == e and x["train"] == "v1"])
            )
            for f in FAMS
            for e in (0, e_all)
            if any(x["fam"] == f and x["n_extra"] == e and x["train"] == "v1" for x in xf)
        }
        row["X_self_bm_median"] = R["X_self_median"]
        out[nm] = row
        print(
            nm,
            "paired",
            {f: {q: round(v, 3) for q, v in row[f].items()} for f in ("name_mean", "neutral_mean", "task_last")},
            "H1 paired",
            row["H1_paired"],
            "| cell F1 version",
            {q: round(v, 3) for q, v in row["X_self_f1_median"].items()},
            flush=True,
        )
    summ = {
        "H1_paired": int(sum(out[m]["H1_paired"] for m in MODELS)),
        "H3_paired": int(sum(out[m]["H3_paired"] for m in MODELS)),
    }
    for f in ("name_mean", "neutral_mean", "task_last"):
        for q in ("all_pairs_0", "v1_0", "v1_all"):
            v = [out[m][f][q] for m in MODELS if q in out[m][f]]
            if v:
                summ[f"{f}|{q}"] = [float(min(v)), float(np.median(v)), float(max(v))]
    for key in ("X_self_f1_median", "X_self_bm_median"):
        for q in out[MODELS[0]][key]:
            v = [out[m][key][q] for m in MODELS if q in out[m][key]]
            summ[f"{key}:{q}"] = [float(min(v)), float(np.median(v)), float(max(v))]
    gap = [
        out[m]["X_self_f1_median"][q] - out[m]["X_self_bm_median"][q]
        for m in MODELS
        for q in out[m]["X_self_f1_median"]
        if q in out[m]["X_self_bm_median"]
    ]
    summ["f1_minus_bm"] = [
        float(min(gap)),
        float(np.median(gap)),
        float(max(gap)),
        int(sum(g > 0 for g in gap)),
        len(gap),
    ]
    print("summary", json.dumps(summ, ensure_ascii=False), flush=True)
    return {"per_model": out, "summary": summ}


class Fitter:
    def __init__(self, dom, mi, nm):
        G = ROOT / "data" / "gpu" / "results" / dom
        _, words, attrs, _, _ = answers.items(dom)
        hum = list(measures.assignments(dom))
        self.k = k = int(np.median([A.sum() for _, _, A, _ in hum]))
        S = scores(dom, nm)
        self.C = {v: measures.matched(S[v], k)[0] for v in PROMPTS}
        ze = np.load(G / f"scores_{nm}_extra_v1.npz", allow_pickle=False)
        SE = ze["S"].astype(float)
        finite(SE, f"{nm} scores of the extra objects")
        assert [str(x) for x in ze["attrs"]] == list(attrs)
        self.YE = SE >= np.sort(S["v1"].ravel())[-k]
        self.zr = np.load(G / f"reps_{nm}.npz", allow_pickle=False)
        self.nl = nl = int(self.zr["n_leuven"])
        names = [str(x) for x in self.zr["names"]]
        assert names[:nl] == list(words) and names[nl:] == [str(x) for x in ze["objects"]], (
            f"{nm}: objects of the representations in the wrong order"
        )
        self.layers = [int(x) for x in self.zr["layers"]]
        self.ne_all = len(SE)
        self.order = np.random.default_rng([17, mi]).permutation(self.ne_all)
        self.mi, self.nm = mi, nm

    def rep(self, fam, L):
        Z = self.zr[fam][self.layers.index(L)].astype(np.float32)
        finite(Z, f"{self.nm} {fam} layer {L}")
        return Z[: self.nl], Z[self.nl :]

    def fit(self, XL, ZE, Y, ne, shuf, sd):
        n = len(XL)
        sel = self.order[:ne]
        P = np.full(Y.shape, np.nan)
        st = {}
        if shuf:
            XL = XL[np.random.default_rng([3145] + sd).permutation(n)]
            ZE = ZE[sel][np.random.default_rng([3146] + sd).permutation(ne)]
        else:
            ZE = ZE[sel]
        for f in probes.FOLDS:
            T, N = probes.make_split(n, f)
            P[T], q = extra_objects.probe(
                np.vstack([XL[N], ZE]),
                np.vstack([Y[N], self.YE[sel]]).astype(int) if ne else Y[N].astype(int),
                XL[T],
                seed=probes.FOLDS.index(f) * 1000 + sd[-1],
            )
            for a_, v in q.items():
                st[a_] = st.get(a_, 0) + v
        finite(P, "probe probabilities")
        return measures.matched(P, self.k)[0], st

    def ev(self, Ch, sd):
        out = {}
        for v in PROMPTS:
            r = measures.compare(Ch, self.C[v], sd + [PROMPTS.index(v)], ("M1",))
            if r.get("over_cap") or r.get("empty_lattice"):
                raise RuntimeError(f"{self.nm} {sd} against {v}: over the cap or empty lattice")
            out[v] = {"M1": r["M1"], "cellF1": r["cell_f1"]}
        return out

    def run(self, fam, L, ne, shuf):
        XL, ZE = self.rep(fam, L)
        sd = [self.mi, FAMS.index(fam), L, ne, 0, int(shuf)]
        Ch, st = self.fit(XL, ZE, self.C["v1"], ne, shuf, sd)
        return self.ev(Ch, [24] + sd), st


def curve(dom, sizes):
    res = json.loads((RES / f"behavior_gpu_{dom}.json").read_text())
    d = load_out("curve", dom)
    cur = d.setdefault("curve", {"rows": [], "check": []})
    for mi, nm in enumerate(MODELS):
        R = res["models"][nm]
        F = Fitter(dom, mi, nm)
        checks = [("name_mean", 0, False)] + ([("name_mean", F.ne_all, False)] if mi == len(MODELS) - 1 else [])
        for fam, ne, shuf in checks:
            if any(c["model"] == nm and c["fam"] == fam and c["n_extra"] == ne for c in cur["check"]):
                continue
            L = R["chosen_layer"][fam]
            e, _ = F.run(fam, L, ne, shuf)
            reg = [
                r
                for r in R["main"]
                if r["fam"] == fam and r["n_extra"] == ne and r["train"] == "v1" and r["shuffled"] == shuf
            ][0]["eval"]
            diff = max(abs(e[v]["M1"] - reg[v]["M1"]) for v in PROMPTS)
            if diff > 1e-12:
                raise RuntimeError(
                    f"{nm} {fam} {ne} does not reproduce the registered result (largest difference {diff})"
                )
            cur["check"].append({"model": nm, "fam": fam, "n_extra": ne, "max_abs_diff": diff})
            save_out("curve", dom, d)
            print(nm, fam, ne, "reproduces the registered result, largest difference", diff, flush=True)
        for fam in CURVE_FAMS:
            L = R["chosen_layer"][fam]
            for ne in sizes:
                if ne >= F.ne_all:
                    raise ValueError(f"{ne} is not smaller than the number of extra objects {F.ne_all}")
                for shuf in (False, True):
                    if any(
                        r["model"] == nm and r["fam"] == fam and r["n_extra"] == ne and r["shuffled"] == shuf
                        for r in cur["rows"]
                    ):
                        continue
                    t0 = time.time()
                    e, st = F.run(fam, L, ne, shuf)
                    cur["rows"].append(
                        {
                            "model": nm,
                            "fam": fam,
                            "layer": L,
                            "n_extra": ne,
                            "shuffled": shuf,
                            "eval": e,
                            "fit_stats": st,
                        }
                    )
                    save_out("curve", dom, d)
                    print(
                        nm,
                        fam,
                        ne,
                        "shuffled" if shuf else "true",
                        {v: round(x["M1"], 3) for v, x in e.items()},
                        f"{time.time() - t0:.0f}s",
                        flush=True,
                    )
    pts = []
    for mi, nm in enumerate(MODELS):
        R = res["models"][nm]
        e_all = max(x["n_extra"] for x in R["X_self"])
        for fam in CURVE_FAMS:
            src = {
                (r["n_extra"], r["shuffled"]): r["eval"]
                for r in R["main"]
                if r["fam"] == fam and r["train"] == "v1" and r["n_extra"] in (0, e_all)
            }
            src.update(
                {(r["n_extra"], r["shuffled"]): r["eval"] for r in cur["rows"] if r["model"] == nm and r["fam"] == fam}
            )
            for ne in sorted({q for q, _ in src}):
                xb = [
                    (src[(ne, False)][b]["M1"] - src[(ne, True)][b]["M1"])
                    / (R["raters"][f"v1-{b}"] - src[(ne, True)][b]["M1"])
                    for b in PROMPTS[1:]
                ]
                pts.append({"model": nm, "fam": fam, "n_extra": ne, "X_self": float(np.median(xb)), "X_self_pairs": xb})
    finite(np.array([p["X_self"] for p in pts]), "X_self of the learning curve")
    cur["points"] = pts
    save_out("curve", dom, d)
    for fam in CURVE_FAMS:
        for ne in sorted({p["n_extra"] for p in pts}):
            v = [p["X_self"] for p in pts if p["fam"] == fam and p["n_extra"] == ne]
            print(
                fam,
                ne,
                "X_self median",
                round(float(np.median(v)), 3),
                "range",
                round(min(v), 3),
                round(max(v), 3),
                len(v),
                flush=True,
            )


def sa_job(a):
    tag, ref, src, seed = a
    t0 = time.time()
    measures.REDUCED.clear()
    cd = conditional_null.cond_draws(ref, src, seed, REPS)
    raised = []
    ms = [conditional_null.m13(N, ref, seed + [r], raised)[0] for r, (N, _) in enumerate(cd)]
    return {
        **tag,
        "null_M1": ms,
        "cond_diag": [x for _, x in cd],
        "cap_raised": raised,
        "sec": round(time.time() - t0, 1),
    }


def sa(dom, jobs, prompts=PROMPTS):

    res = json.loads((RES / f"behavior_gpu_{dom}.json").read_text())
    d = load_out("sa", dom)
    cur = d.setdefault("sa", {"rows": []})
    di = measures.DOMS.index(dom)
    J = []
    for mi, nm in enumerate(MODELS):
        S = scores(dom, nm)
        bh = {(x["k"], x["dir"], x["prompt"]): x for x in res["models"][nm]["beh_vs_human"]}
        for kk, dd, A, B in measures.assignments(dom):
            for v in prompts:
                if any(r["model"] == nm and r["k"] == kk and r["dir"] == dd and r["prompt"] == v for r in cur["rows"]):
                    continue
                if (kk, dd, v) not in bh:
                    raise RuntimeError(
                        f"{nm} {kk}{dd} {v}: the comparison of answers with raters is missing (over the cap); not skipped silently"
                    )
                C, _ = measures.matched(S[v], int(A.sum()))
                J.append(
                    (
                        {"model": nm, "k": kk, "dir": dd, "prompt": v, "M1": bh[(kk, dd, v)]["M1"]},
                        B,
                        C,
                        [4060, di, mi, kk, dd, PROMPTS.index(v)],
                    )
                )
    print(dom, "to compute", len(J), flush=True)
    t0 = time.time()
    with Pool(jobs) as p:
        for i, r in enumerate(p.imap_unordered(sa_job, J, chunksize=1)):
            r["S_BM"] = r["M1"] / float(np.mean(r["null_M1"]))
            finite(np.array([r["S_BM"]]), "S_BM")
            cur["rows"].append(r)
            if i % 6 == 5:
                save_out("sa", dom, d)
                print(i + 1, "/", len(J), f"{time.time() - t0:.0f}s", flush=True)
    rows = [r for r in cur["rows"] if r["prompt"] in prompts]
    summ = {"prompts": list(prompts)}
    if tuple(prompts) != PROMPTS:
        summ["note"] = (
            "with four phrasings, a null draw for qwen3.6-27b v4 (split 2, direction 0, seed [4060, 0, 0, 2, 0, 3, 0]) exceeded six million concepts; restricted to the phrasings listed here"
        )
    sc = json.loads((RES / "sa_conditional.json").read_text())["cond"][dom]["rows"]
    hum = {(r["k"], r["dir"]): r["S1_cond"] for r in sc if r["src"] == "human"}
    for nm in MODELS:
        v = [r for r in rows if r["model"] == nm]
        per_p = {p: float(np.median([r["S_BM"] for r in v if r["prompt"] == p])) for p in prompts}
        above = sum(r["S_BM"] > hum[(r["k"], r["dir"])] for r in v)
        summ[nm] = {
            "S_BM_median": float(np.median([r["S_BM"] for r in v])),
            "per_prompt": per_p,
            "median_of_prompts": float(np.median(list(per_p.values()))),
            "above_raters": [int(above), len(v)],
            "n": len(v),
        }
    summ["raters_S_BM_cond"] = sorted(hum.values())
    summ["cap_raised"] = [c for r in rows for c in r["cap_raised"]]
    mp = [summ[m]["median_of_prompts"] for m in MODELS]
    summ["models_range"] = [float(min(mp)), float(np.median(mp)), float(max(mp))]
    cur["summary"] = summ
    save_out("sa", dom, d)
    print(
        dom,
        json.dumps({m: round(summ[m]["median_of_prompts"], 3) for m in MODELS}),
        "raters",
        [round(x, 3) for x in summ["raters_S_BM_cond"]],
        flush=True,
    )


TOPK, MIN_EXT, MIN_INT, NSHOW = 300, 4, 2, 6


def best_many(Ec, Bc, L, chunk=40):

    E, Bm = L
    Ef, Bf = E.astype(np.float32), Bm.astype(np.float32)
    se, sb = E.sum(1), Bm.sum(1)
    J, I = [], []
    for i in range(0, len(Ec), chunk):
        ia = Ec[i : i + chunk].astype(np.float32) @ Ef.T
        ib = Bc[i : i + chunk].astype(np.float32) @ Bf.T
        a = (Ec[i : i + chunk].sum(1) * Bc[i : i + chunk].sum(1))[:, None]
        j = ia * ib / (se * sb + a - ia * ib)
        t = j.argmax(1)
        J += j[np.arange(len(t)), t].tolist()
        I += t.tolist()
    return np.array(J), np.array(I)


def examples(dom):

    import csv

    ex, fs, cols, _ = raters.main_cols(dom)
    en, exen = {}, {}
    for row in csv.DictReader(open(ROOT / "data" / "processed" / "leuven_domain_long.csv", encoding="utf-8")):
        if row["category"] == dom:
            en[row["feature_nl"]] = row["feature_en"]
            exen[row["exemplar_nl"]] = row["exemplar_en"]
    names = [en[fs[c]] for c in cols]
    objs = [exen[e] for e in ex]
    kk, dd, A, B = next(iter(measures.assignments(dom)))
    LA, LB = measures.lattice(A), measures.lattice(B)
    assert LA is not None and LB is not None

    def top(L):
        E, Bm = L
        ok = (E.sum(1) >= MIN_EXT) & (Bm.sum(1) >= MIN_INT)
        idx = np.flatnonzero(ok)
        idx = idx[np.argsort(-(E[idx].sum(1) * Bm[idx].sum(1)), kind="stable")][:TOPK]
        return E[idx], Bm[idx]

    def desc(Ei, Bi, E2, B2, j):
        return {
            "J": float(j),
            "extent_size": int(Ei.sum()),
            "intent": [names[q] for q in np.flatnonzero(Bi)],
            "match_extent_size": int(E2.sum()),
            "match_intent": [names[q] for q in np.flatnonzero(B2)],
            "objects_missing": [objs[i] for i in np.flatnonzero(Ei & ~E2)],
            "objects_added": [objs[i] for i in np.flatnonzero(E2 & ~Ei)],
            "attrs_missing": [names[q] for q in np.flatnonzero(Bi & ~B2)],
            "attrs_added": [names[q] for q in np.flatnonzero(B2 & ~Bi)],
        }

    out = {
        "assignment": [kk, dd],
        "rule": {"top": TOPK, "min_extent": MIN_EXT, "min_intent": MIN_INT, "n_show": NSHOW, "pick": "highest J"},
        "human": [],
        "model": {},
    }
    Eh, Bh = top(LA)
    jB, iB = best_many(Eh, Bh, LB)
    keep = np.argsort(-jB, kind="stable")[:NSHOW]
    for t in keep:
        out["human"].append(
            {
                **desc(Eh[t], Bh[t], LB[0][iB[t]], LB[1][iB[t]], jB[t]),
                "objects": [objs[i] for i in np.flatnonzero(Eh[t])],
                "models": {},
            }
        )
    for nm in MODELS:
        S = scores(dom, nm)
        Lv = {v: measures.lattice(measures.matched(S[v], int(A.sum()))[0]) for v in PROMPTS}
        assert all(L is not None for L in Lv.values()), nm
        jm, im = best_many(Eh[keep], Bh[keep], Lv["v1"])
        for h, t, j, i in zip(out["human"], keep, jm, im):
            h["models"][nm] = desc(Eh[t], Bh[t], Lv["v1"][0][i], Lv["v1"][1][i], j)
        E1, B1 = top(Lv["v1"])
        js = np.column_stack([best_many(E1, B1, Lv[v])[0] for v in PROMPTS[1:]])
        st = np.argsort(-js.min(1), kind="stable")[:NSHOW]
        jr1, ir1 = best_many(E1[st], B1[st], LA)
        jr2, _ = best_many(E1[st], B1[st], LB)
        mods = []
        for q, t in enumerate(st):
            mods.append(
                {
                    "J_phrasings": js[t].tolist(),
                    "J_R2": float(jr2[q]),
                    **desc(E1[t], B1[t], LA[0][ir1[q]], LA[1][ir1[q]], jr1[q]),
                    "objects": [objs[i] for i in np.flatnonzero(E1[t])],
                }
            )
        out["model"][nm] = {"rows": mods}
        print(
            nm,
            "J of rater concepts in v1",
            [round(h["models"][nm]["J"], 2) for h in out["human"]],
            "| stable model concepts J(phrasings)",
            [round(min(m["J_phrasings"]), 2) for m in mods],
            "J(R₁)",
            [round(m["J"], 2) for m in mods],
            flush=True,
        )
    for h in out["human"]:
        print("raters", h["extent_size"], h["intent"], "J(R₂)", round(h["J"], 2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["paired", "curve", "sa", "examples"])
    ap.add_argument("domain", choices=["Animals", "Artifacts"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 600])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    a = ap.parse_args()
    if a.cmd == "curve":
        curve(a.domain, a.sizes)
    elif a.cmd == "sa":
        sa(a.domain, a.jobs, tuple(a.prompts))
    else:
        r = {"paired": paired, "examples": examples}[a.cmd](a.domain)
        d = load_out(a.cmd, a.domain)
        d[a.cmd] = r
        save_out(a.cmd, a.domain, d)
