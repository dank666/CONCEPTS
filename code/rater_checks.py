"""Further checks on the probes against the raters: within-fold AUC, attributes selected on R1 alone,
binary rater labels, and the leave-one-rater-out AUC computed within folds.

    python rater_checks.py [auc] [cols] [bin] [loo]
"""

import json
import sys

import numpy as np

import pipeline
import probes
import raters
from raters import load_raters

out = {}
P = print


def infold(S, Y, folds):
    """Per-attribute AUC over positive-negative pairs within the same fold."""
    o = []
    for j in range(Y.shape[1]):
        w = t = 0.0
        for T in folds:
            a, b = S[T, j][Y[T, j]], S[T, j][~Y[T, j]]
            if len(a) and len(b):
                w += (a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()
                t += len(a) * len(b)
        if t:
            o.append(w / t)
    return float(np.mean(o))


def auc():
    from sklearn.metrics import roc_auc_score

    z = np.load(raters.RES / "human_ref_llm_P.npz", allow_pickle=True)
    rec = [z[f].item() for f in z.files]
    res = {}
    f = lambda S, Y: float(
        np.mean([roc_auc_score(Y[:, j], S[:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)])
    )
    for dom in raters.DOMS:
        R, _ = raters.load(dom)
        folds = [probes.make_split(R.shape[1], f"f{i}")[0] for i in range(5)]
        assert sorted(np.concatenate(folds)) == list(range(R.shape[1]))
        for o in rec:
            if o["dom"] != dom:
                continue
            (x, y) = raters.SPLIT3[o["k"]] if o["dir"] == 0 else raters.SPLIT3[o["k"]][::-1]
            votesA = R[list(x)].sum(0)
            YB = R[list(y)].all(0)
            r = res.setdefault(
                f"{dom}|{o['emb']}",
                {"llm": [], "human_votes": [], "human_bin": [], "llm_infold": [], "human_votes_infold": []},
            )
            r["llm"].append(f(o["P_T_matrix"], YB))
            r["llm_infold"].append(infold(o["P_T_matrix"], YB, folds))
            r["human_votes_infold"].append(infold(votesA.astype(float), YB, folds))
            if o["emb"] == "spacy":
                r["human_votes"].append(f(votesA.astype(float), YB))
                r["human_bin"].append(f(R[list(x)].all(0).astype(float), YB))
    for k, v in res.items():
        dom, e = k.split("|")
        hv = res[f"{dom}|spacy"]["human_votes"]
        low = sum(a < b for a, b in zip(v["llm"], hv))
        v["llm_below_human_votes"] = f"{low}/{len(v['llm'])}"
        P(
            dom,
            e,
            "LLM→B",
            raters.rng_(v["llm"]),
            "raters (votes)",
            raters.rng_(hv),
            "assignments below the raters with votes",
            v["llm_below_human_votes"],
        )
        lowf = sum(a < b for a, b in zip(v["llm_infold"], v["human_votes_infold"]))
        P(
            "   within-fold AUC: LLM vs B",
            raters.rng_(v["llm_infold"]),
            "raters (votes)",
            raters.rng_(v["human_votes_infold"]),
            f"below the raters {lowf}/{len(v['llm_infold'])}",
        )
        v["infold_below"] = f"{lowf}/{len(v['llm_infold'])}"
        if e == "spacy":
            P("   raters (binary)", raters.rng_(v["human_bin"]))
    out["auc"] = res


def cols():
    res = {}
    for dom in raters.DOMS:
        R, _ = raters.load(dom)
        val = raters.load_raters(dom)
        ex, _, fs, _, V = pipeline.load_domain(
            str(raters.RES.parent / "processed" / "leuven_domain_long.csv"), dom, "orig"
        )
        Ra = np.array([[[val[(e, f)][r] for f in fs] for e in ex] for r in range(4)]).astype(bool)
        n = len(ex)
        sel_all, sel_A, ex_A, er_A, nc = [], [], [], [], []
        for k, (x, y) in enumerate(raters.SPLIT3):
            for d, (p, q) in enumerate(((x, y), (y, x))):
                A, B = Ra[list(p)].all(0), Ra[list(q)].all(0)
                s = A.sum(0)
                ok = (s >= 10) & (s <= n - 10)
                A2, B2 = A[:, ok], B[:, ok]
                sel_A.append(float(2 * (A2 & B2).sum() / max(A2.sum() + B2.sum(), 1)))
                LA, LB = raters.lat(A2), raters.lat(B2)
                ex_A.append(len(LA & LB))
                er_A.append(float((A2 != B2).mean()))
                nc.append((len(LA), len(LB)))
                A3, B3 = R[list(p)].all(0), R[list(q)].all(0)
                sel_all.append(float(2 * (A3 & B3).sum() / max(A3.sum() + B3.sum(), 1)))
        P(
            dom,
            "cell F1 A vs B: attributes selected on all votes",
            raters.rng_(sel_all),
            "attributes selected on the support of A alone",
            raters.rng_(sel_A),
        )
        P(
            "   whole context, attributes selected on A alone: identical concepts",
            ex_A,
            "error rate",
            [round(x, 3) for x in er_A],
            "concepts A/B",
            nc,
        )
        res[dom] = {
            "all_vote_cols": sel_all,
            "A_only_cols": sel_A,
            "A_only_exact": ex_A,
            "A_only_err": er_A,
            "A_only_n_concepts": nc,
        }
    out["cols"] = res


def binary():
    z = np.load(raters.RES / "human_ref_llm_P.npz", allow_pickle=True)
    rec = [z[f].item() for f in z.files]
    res = {}
    for dom in raters.DOMS:
        R, _ = raters.load(dom)
        folds = [probes.make_split(R.shape[1], f"f{i}")[0] for i in range(5)]
        for o in rec:
            if o["dom"] != dom:
                continue
            (x, y) = raters.SPLIT3[o["k"]] if o["dir"] == 0 else raters.SPLIT3[o["k"]][::-1]
            YB = R[list(y)].all(0)
            res.setdefault(f"{dom}|{o['emb']}", []).append(
                (infold(o["P_T_matrix"], YB, folds), infold(R[list(x)].all(0).astype(float), YB, folds))
            )
    for k, v in res.items():
        P(
            k,
            "within-fold AUC against B: probes",
            raters.rng_([a for a, _ in v]),
            "raters (binary labels)",
            raters.rng_([b for _, b in v]),
            "probes above raters",
            f"{sum(a > b for a, b in v)}/{len(v)}",
        )
    out["binary"] = {
        k: {"probe": [a for a, _ in v], "human_binary": [b for _, b in v], "probe_above": sum(a > b for a, b in v)}
        for k, v in res.items()
    }


def loo():
    pair = lambda s, y: ((s[y][:, None] > s[~y]).sum() + 0.5 * (s[y][:, None] == s[~y]).sum(), y.sum() * (~y).sum())
    res = {}
    for dom in raters.DOMS:
        val = load_raters(dom)
        ex, _, fs, _, _ = pipeline.load_domain(
            str(probes.ROOT / "data" / "processed" / "leuven_domain_long.csv"), dom, "orig"
        )
        n = len(ex)
        for e in probes.EMB_MAIN:
            for kind in ("real", "shuffle", "random", "randdir", "baserate"):
                Pn, cols = [], None
                for f in probes.FOLDS:
                    d = probes.get_probs(dom, e, kind, f, n_jobs=1)
                    idx = [int(x) for x in d["attrs_idx"]]
                    Pn.append((d["T"], idx, d["P_T"]))
                    cols = set(idx) if cols is None else cols & set(idx)
                cols = sorted(cols)
                Q = np.full((n, len(cols)), np.nan)
                for T, idx, p in Pn:
                    Q[T] = p[:, [idx.index(c) for c in cols]]
                assert np.isfinite(Q).all()
                R = np.array([[[val[(x, fs[c])][r] for c in cols] for x in ex] for r in range(4)])
                a, b, skip = [], [], 0
                for r in range(4):
                    s3 = R.sum(0) - R[r]
                    sel = (s3 == 1) | (s3 == 2)
                    for j in range(len(cols)):
                        k = sel[:, j]
                        if k.sum() < 8 or len(set(R[r][k, j])) < 2:
                            continue
                        w = t = h = 0.0
                        for T, _, _ in Pn:
                            g = np.zeros(n, bool)
                            g[T] = True
                            g &= k
                            y = R[r][g, j].astype(bool)
                            if y.any() and not y.all():
                                x = pair(Q[g, j], y)
                                w += x[0]
                                t += x[1]
                                h += pair(s3[g, j].astype(float), y)[0]
                        if t:
                            a.append(w / t)
                            b.append(h / t)
                        else:
                            skip += 1
                res[f"{dom}|{e}|{kind}"] = {
                    "P": float(np.mean(a)),
                    "three": float(np.mean(b)),
                    "n": len(a),
                    "skipped_no_within_fold_pair": skip,
                    "n_cols": len(cols),
                }
            g = lambda kd: res[f"{dom}|{e}|{kd}"]
            P(
                dom,
                e,
                "within-fold leave-one-rater-out AUC: real",
                round(g("real")["P"], 3),
                "other three raters",
                round(g("real")["three"], 3),
                "largest control",
                round(max(g(k)["P"] for k in ("shuffle", "random", "randdir", "baserate")), 3),
                "attribute-rater pairs",
                g("real")["n"],
                "skipped (no positive and negative pair within a fold)",
                g("real")["skipped_no_within_fold_pair"],
                "columns",
                g("real")["n_cols"],
            )
    out["loo_infold"] = res


if __name__ == "__main__":
    for w in sys.argv[1:] or ["auc", "cols", "bin", "loo"]:
        P("\n==", w)
        {"auc": auc, "cols": cols, "bin": binary, "loo": loo}[w]()
    f = raters.RES / "human_ref_extra.json"
    out = {**(json.loads(f.read_text()) if f.exists() else {}), **out}
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    P("wrote", f.name)
