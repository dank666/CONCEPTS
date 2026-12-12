"""The model's own lattice: agreement between phrasings, agreement with the raters, and how much of the model's
answers a linear readout of its representations recovers (pi_self, X_self in the result files), with and without the extra objects.

    python model_lattice.py Animals|Artifacts [--part all|behavior|judge]
"""

import argparse
import json
import pathlib
import time

import numpy as np

import answers
import extra_objects
import measures
import probes
from guard import finite

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"
MODELS = ["qwen3.6-27b", "mistral-7b", "qwen2.5-7b", "olmo-2-7b", "gemma-7b", "qwen2.5-3b"]
PROMPTS = ("v1", "v2", "v3", "v4")
FAMS = ["name_mean", "neutral_mean", "neutral_last", "task_mean", "task_last"]
EXTRA_FAMS = ("name_mean", "neutral_mean")


def run(dom, part):
    G = ROOT / "data" / "gpu" / "results" / dom
    _, words, attrs, _, _ = answers.items(dom)
    hum = list(measures.assignments(dom))
    k = int(np.median([A.sum() for _, _, A, _ in hum]))
    base = json.loads((RES / f"approx_{dom}.json").read_text())["results"]
    hum_m1 = {r["k"]: r["M1"] for r in base if r["source"] == "human"}
    out = RES / f"behavior_gpu_{dom}.json"
    res = (
        json.loads(out.read_text())
        if out.exists()
        else {
            "domain": dom,
            "density_k": k,
            "human_M1": hum_m1,
            "models": {},
            "note": "exploratory, not registered" if dom == "Animals" else "confirmation after registration",
        }
    )
    save = lambda: out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    m1 = lambda a, b, sd: measures.compare(a, b, sd, ("M1",))

    def check(r, what):

        if r.get("over_cap") or r.get("empty_lattice"):
            res.setdefault("over_cap", []).append(what)
            print("over the limit or empty: ", what, flush=True)
            return None
        return r

    for mi, nm in enumerate(MODELS):
        R = res["models"].setdefault(nm, {})
        S, low = {}, {}
        for v in PROMPTS:
            z = np.load(G / f"scores_{nm}_leuven_{v}.npz", allow_pickle=False)
            assert [str(x) for x in z["objects"]] == list(words) and [str(x) for x in z["attrs"]] == list(attrs), (
                f"{nm} {v}: objects or attributes in the wrong order"
            )
            finite(z["S"], f"{nm} {v} scores")
            S[v] = z["S"].astype(float)
            low[v] = float((z["M"] < 0.5).mean())
        C = {v: measures.matched(S[v], k)[0] for v in PROMPTS}
        if "raters" not in R:
            R["low_mass_frac"] = low
            R["raters"] = {
                f"{a}-{b}": (lambda r: r and r["M1"])(
                    check(m1(C[a], C[b], [21, mi, PROMPTS.index(a), PROMPTS.index(b)]), f"{nm} {a}-{b}")
                )
                for i, a in enumerate(PROMPTS)
                for b in PROMPTS[i + 1 :]
            }
            R["score_corr"] = {
                f"{a}-{b}": float(np.corrcoef(S[a].ravel(), S[b].ravel())[0, 1])
                for i, a in enumerate(PROMPTS)
                for b in PROMPTS[i + 1 :]
            }
            bh = []
            for kk, d, A, B in hum:
                for v in PROMPTS:
                    r = check(
                        m1(measures.matched(S[v], int(A.sum()))[0], B, [22, mi, kk, d, PROMPTS.index(v)]),
                        f"{nm} {v} vs raters {kk}{d}",
                    )
                    if r is not None:
                        bh.append(
                            {
                                "k": kk,
                                "dir": d,
                                "prompt": v,
                                "M1": r["M1"],
                                "cellF1": r["cell_f1"],
                                "M1_human": hum_m1[kk],
                            }
                        )
            R["beh_vs_human"] = bh
            R["beh_vs_human_median"] = {
                v: float(np.median([x["M1"] for x in bh if x["prompt"] == v]))
                for v in PROMPTS
                if any(x["prompt"] == v for x in bh)
            }
            save()
            print(
                nm,
                "phrasing vs phrasing",
                {q: (round(x, 3) if x is not None else None) for q, x in R["raters"].items()},
                "vs raters",
                {q: round(x, 3) for q, x in R["beh_vs_human_median"].items()},
                "median raters vs raters",
                round(float(np.median(list(hum_m1.values()))), 3),
                "M<.5",
                {q: round(x, 3) for q, x in low.items()},
                flush=True,
            )
        if part == "behavior":
            continue
        ze = np.load(G / f"scores_{nm}_extra_v1.npz", allow_pickle=False)
        SE = ze["S"].astype(float)
        finite(SE, f"{nm} scores of the extra objects")
        assert [str(x) for x in ze["attrs"]] == list(attrs)
        YE = SE >= np.sort(S["v1"].ravel())[-k]
        zr = np.load(G / f"reps_{nm}.npz", allow_pickle=False)
        nl = int(zr["n_leuven"])
        names = [str(x) for x in zr["names"]]
        assert names[:nl] == list(words) and names[nl:] == [str(x) for x in ze["objects"]], (
            f"{nm}: objects of the representations in the wrong order"
        )
        layers = [int(x) for x in zr["layers"]]
        ne_all = len(SE)
        order = np.random.default_rng([17, mi]).permutation(ne_all)

        def rep(fam, L):
            Z = zr[fam][layers.index(L)].astype(np.float32)
            finite(Z, f"{nm} {fam} layer {L}")
            return Z[:nl], Z[nl:]

        def fit(XL, ZE, Y, ne, shuf, sd):
            n = len(XL)
            sel = order[:ne]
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
                    np.vstack([Y[N], YE[sel]]).astype(int) if ne else Y[N].astype(int),
                    XL[T],
                    seed=probes.FOLDS.index(f) * 1000 + sd[-1],
                )
                for a_, v in q.items():
                    st[a_] = st.get(a_, 0) + v
            finite(P, "probe probabilities")
            return measures.matched(P, k)[0], st

        def ev(Ch, sd):
            return {
                v: (lambda r: r and {"M1": r["M1"], "cellF1": r["cell_f1"]})(
                    check(m1(Ch, C[v], sd + [PROMPTS.index(v)]), f"{nm} {sd} vs {v}")
                )
                for v in PROMPTS
            }

        scan = R.setdefault("scan", [])
        for fi, fam in enumerate(FAMS):
            for L in layers:
                if any(r["fam"] == fam and r["layer"] == L for r in scan):
                    continue
                t0 = time.time()
                XL, ZE = rep(fam, L)
                Ch, st = fit(XL, ZE, C["v1"], 0, False, [mi, fi, L, 0])
                e = ev(Ch, [23, mi, fi, L])
                scan.append({"fam": fam, "layer": L, "eval": e, "fit_stats": st})
                save()
                print(
                    nm,
                    fam,
                    L,
                    {v: (round(x["M1"], 3) if x else None) for v, x in e.items()},
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
        R["chosen_layer"] = {
            fam: max(
                [r for r in scan if r["fam"] == fam], key=lambda r: r["eval"]["v1"]["M1"] if r["eval"]["v1"] else -1
            )["layer"]
            for fam in FAMS
        }
        R["layer_rule"] = (
            "no extra objects, probes trained on v1; the layer with the largest BM against v1 on unseen objects (v2-v4 not used for the choice)"
        )
        save()
        main = R.setdefault("main", [])
        jobs = [(fam, 0, a) for fam in FAMS for a in PROMPTS] + [(fam, ne_all, "v1") for fam in EXTRA_FAMS]
        for fam, ne, a in jobs:
            fi = FAMS.index(fam)
            L = R["chosen_layer"][fam]
            XL, ZE = rep(fam, L)
            for shuf in (False, True):
                if any(
                    r["fam"] == fam and r["n_extra"] == ne and r["train"] == a and r["shuffled"] == shuf for r in main
                ):
                    continue
                t0 = time.time()
                sd = [mi, fi, L, ne, PROMPTS.index(a), int(shuf)]
                Ch, st = fit(XL, ZE, C[a], ne, shuf, sd)
                e = ev(Ch, [24] + sd)
                main.append(
                    {"fam": fam, "layer": L, "n_extra": ne, "train": a, "shuffled": shuf, "eval": e, "fit_stats": st}
                )
                save()
                print(
                    nm,
                    fam,
                    L,
                    ne,
                    a,
                    "shuffled" if shuf else "true",
                    {v: (round(x["M1"], 3) if x else None) for v, x in e.items()},
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
        xs = []
        for r in main:
            if r["shuffled"]:
                continue
            sh = [q for q in main if q["shuffled"] and all(q[x] == r[x] for x in ("fam", "n_extra", "train"))][0]
            for b in PROMPTS:
                if b == r["train"]:
                    continue
                ceil = R["raters"]["-".join(sorted((r["train"], b)))]
                if ceil is None or r["eval"][b] is None or sh["eval"][b] is None:
                    continue
                z0 = sh["eval"][b]["M1"]
                xs.append(
                    {
                        "fam": r["fam"],
                        "n_extra": r["n_extra"],
                        "train": r["train"],
                        "eval": b,
                        "M1": r["eval"][b]["M1"],
                        "M1_shuffle": z0,
                        "M1_ceiling": ceil,
                        "X_self": (r["eval"][b]["M1"] - z0) / (ceil - z0),
                    }
                )
        R["X_self"] = xs
        R["X_self_median"] = {
            f"{fam}|{ne}": float(np.median([x["X_self"] for x in xs if x["fam"] == fam and x["n_extra"] == ne]))
            for fam in FAMS
            for ne in sorted({x["n_extra"] for x in xs})
            if any(x["fam"] == fam and x["n_extra"] == ne for x in xs)
        }
        save()
        print(
            nm,
            "median X_self",
            json.dumps({q: round(v, 3) for q, v in R["X_self_median"].items()}, ensure_ascii=False),
            flush=True,
        )


def judge(dom):
    """Hypotheses H1-H5 and U; each holds when it holds for at least five of the six models."""
    res = json.loads((RES / f"behavior_gpu_{dom}.json").read_text())
    hh = float(np.median(list(res["human_M1"].values())))
    out = {"domain": dom, "human_M1_median": hh, "models": {}}
    for drop_v4 in (False, True):
        tab = {}
        for nm in MODELS:
            R = res["models"][nm]
            xs = R["X_self"]
            ok = lambda x: not (drop_v4 and nm == "qwen3.6-27b" and "v4" in (x["train"], x["eval"]))
            e_all = max(x["n_extra"] for x in xs)
            X = lambda f, e: float(
                np.median([x["X_self"] for x in xs if x["fam"] == f and x["n_extra"] == e and ok(x)])
            )
            rat = [
                v
                for q, v in R["raters"].items()
                if v is not None and not (drop_v4 and nm == "qwen3.6-27b" and "v4" in q)
            ]
            bh = [v for q, v in R["beh_vs_human_median"].items() if not (drop_v4 and nm == "qwen3.6-27b" and q == "v4")]
            x = {
                "name0": X("name_mean", 0),
                "nameA": X("name_mean", e_all),
                "neu0": X("neutral_mean", 0),
                "neuA": X("neutral_mean", e_all),
                "task_last0": X("task_last", 0),
                "raters_median": float(np.median(rat)),
                "beh_vs_human": float(np.median(bh)),
                "n_extra": e_all,
            }
            x["H1"] = x["nameA"] > x["name0"] and x["neuA"] > x["neu0"]
            x["H2"] = x["task_last0"] - x["name0"] > 0.10
            x["H3"] = abs(x["neuA"] - x["task_last0"]) <= 0.10
            x["H4"] = x["raters_median"] > hh
            x["H5"] = x["beh_vs_human"] < hh
            x["U"] = x["task_last0"] >= 0.75
            x["U_range_name0"] = 0.60 <= x["name0"] <= 0.67
            x["U_range_neu0"] = 0.60 <= x["neu0"] <= 0.67
            tab[nm] = x
        verdict = {
            h: {"n_models": int(sum(tab[m][h] for m in MODELS)), "pass": bool(sum(tab[m][h] for m in MODELS) >= 5)}
            for h in ("H1", "H2", "H3", "H4", "H5", "U")
        }
        out["sensitivity_drop_27b_v4" if drop_v4 else "registered"] = {"per_model": tab, "verdict": verdict}
    (RES / f"behavior_gpu_judge_{dom}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for key in ("registered", "sensitivity_drop_27b_v4"):
        print(
            key, {h: f"{v['n_models']}/6 {'passed' if v['pass'] else 'failed'}" for h, v in out[key]["verdict"].items()}
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["Animals", "Artifacts"])
    ap.add_argument("--part", default="all", choices=["all", "behavior", "judge"])
    a = ap.parse_args()
    judge(a.domain) if a.part == "judge" else run(a.domain, a.part)
