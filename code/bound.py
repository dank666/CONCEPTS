"""Lemma and theorem of the smooth lower bound on the best-match Jaccard of a noisy concept, checked by brute force
and compared with the observed values on the norms.

    python bound.py [lemma] [leuven]
"""

import json
import sys

import numpy as np

import raters
from exact import cell_err, p_scaled
from guard import finite
from measures import assignments, lattice

RES = raters.RES
OUT = RES / "smooth_bound.json"
SGRID = [0.01, 0.025, 0.05, 0.1, 0.175, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0]


def jacc(A, B, C, D):
    i = (A & C).sum() * (B & D).sum()
    return i / (A.sum() * B.sum() + C.sum() * D.sum() - i)


def lemma_det(Y, X, A, B):
    """Deterministic lower bound (the larger of two candidates)."""
    out = 0.0
    for Ys, Xs, a, b in ((Y, X, A, B), (Y.T, X.T, B, A)):
        A0 = a & Xs[:, b].all(1)
        if not A0.any():
            continue
        D = Xs[A0].all(0)
        o = (~a & Xs[:, b].all(1)).sum()
        t = (D & ~b).sum()
        out = max(out, A0.sum() / (a.sum() + o) * b.sum() / (b.sum() + t))
    return out


def bound_exp(Y, A, B, FN, FP):
    """Expected lower bound max(L_obj, L_att) for cell-wise miss and false-alarm rates FN, FP."""
    out = 0.0
    for Ys, fn, fp, a, b in ((Y, FN, FP, A, B), (Y.T, FN.T, FP.T, B, A)):
        keep = np.prod(np.where(b[None, :], 1 - fn, 1.0), axis=1)
        EA0 = keep[a].sum()
        q = 1 - keep
        Eo = sum(
            np.prod(np.where(b & Ys[g], 1 - fn[g], 1.0) * np.where(b & ~Ys[g], fp[g], 1.0)) for g in np.flatnonzero(~a)
        )
        T = sum(
            np.prod([q[g] + (1 - q[g]) * fp[g, m] for g in np.flatnonzero(a & ~Ys[:, m])]) for m in np.flatnonzero(~b)
        )
        out = max(out, EA0 / (a.sum() + Eo) * b.sum() / (b.sum() + T))
    return out


def lemma(trials=300, sims=200, seed=0):
    rng = np.random.default_rng(seed)
    worst = 1.0
    n_checked = 0
    exp_rows = []
    for tr in range(trials):
        n, m = rng.integers(5, 11), rng.integers(4, 9)
        Y = rng.random((n, m)) < rng.uniform(0.25, 0.6)
        LY = lattice(Y)
        if LY is None or not len(LY[0]):
            continue
        fn, fp = rng.uniform(0, 0.3), rng.uniform(0, 0.3)
        FN = np.full(Y.shape, fn)
        FP = np.full(Y.shape, fp)
        cs = list(range(len(LY[0])))[:6]
        sim = np.zeros(len(cs))
        for s_ in range(sims):
            U = rng.random(Y.shape)
            X = np.where(Y, U >= FN, U < FP)
            LX = lattice(X)
            for j, ci in enumerate(cs):
                A, B = LY[0][ci], LY[1][ci]
                Jstar = max((jacc(A, B, C, D) for C, D in zip(*LX)), default=0.0) if len(LX[0]) else 0.0
                lb = lemma_det(Y, X, A, B)
                n_checked += 1
                sim[j] += Jstar / sims
                if Jstar + 1e-12 < lb:
                    raise AssertionError(f"lemma fails: trial {tr}, J* {Jstar} < bound {lb}")
                worst = min(worst, Jstar - lb)
        for j, ci in enumerate(cs):
            lbE = bound_exp(Y, LY[0][ci], LY[1][ci], FN, FP)
            exp_rows.append({"sim_mean": float(sim[j]), "bound": float(lbE), "se": float(np.sqrt(0.25 / sims))})
    viol = [r for r in exp_rows if r["sim_mean"] + 3 * r["se"] < r["bound"]]
    print("lemma: checked", n_checked, "(concept, noisy context) pairs, all hold; smallest J* - bound", round(worst, 4))
    print(
        "theorem:",
        len(exp_rows),
        "concepts; simulated mean below the expected bound by more than three standard errors:",
        len(viol),
        "; median bound / simulated mean",
        round(float(np.median([r["bound"] / r["sim_mean"] for r in exp_rows if r["sim_mean"] > 0])), 3),
    )
    assert not viol, viol[:3]
    return {
        "checked_pairs": n_checked,
        "min_slack": float(worst),
        "theorem_concepts": len(exp_rows),
        "theorem_violations_3se": len(viol),
    }


def leuven_bound(Y, EB, fn_m, fp_m, s):
    """Expected lower bound for each concept of R1 under attribute-wise noise scaled by s; returns (bound, area)."""
    E, B = EB
    E = E.astype(bool)
    B = B.astype(bool)
    n, m = Y.shape
    fn = np.minimum(s * fn_m, 1)
    fp = np.minimum(s * fp_m, 1)
    l1 = np.log(np.clip(1 - fn, 1e-300, 1))
    lfp = np.log(np.clip(fp, 1e-300, 1))
    Bf, Ef, Yf = B.astype(float), E.astype(float), Y.astype(float)
    a = Ef.sum(1)
    b = Bf.sum(1)
    keep = np.exp(Bf @ l1)
    EA0 = a * keep
    q = 1 - keep
    lo = Bf @ (Yf.T * l1[:, None]) + Bf @ ((1 - Yf).T * lfp[:, None])
    Eo = (np.exp(lo) * (1 - Ef)).sum(1)
    cnt = Ef @ (1 - Yf)
    base = np.log(np.clip(q[:, None] + (1 - q[:, None]) * fp[None, :], 1e-300, 1))
    T = (np.exp(cnt * base) * (1 - Bf)).sum(1)
    Lo = EA0 / (a + Eo) * b / (b + T)
    keepm = np.exp(a[:, None] * l1[None, :])
    EB0 = (keepm * Bf).sum(1)
    qm = 1 - keepm
    cntA = Ef @ Yf
    cntN = Ef @ (1 - Yf)
    Eo2 = (np.exp(cntA * l1[None, :] + cntN * lfp[None, :]) * (1 - Bf)).sum(1)
    L = np.log(np.clip(qm + (1 - qm) * fp[None, :], 1e-300, 1)) * Bf
    T2 = (np.exp(L @ (1 - Yf).T) * (1 - Ef)).sum(1)
    La = EB0 / (b + Eo2) * a / (a + T2)
    lb = np.maximum(Lo, La)
    finite(lb, "bound")
    return lb, a * b


def identity_probs(T, EB, P):
    """Closed form of Proposition 1 per concept."""
    E, B = EB
    lp = np.where(P > 0, np.log(np.where(P > 0, P, 1)), -1e6)
    out = []
    for i in range(0, len(E), 20000):
        e, b = E[i : i + 20000].astype(float), B[i : i + 20000].astype(float)
        c = e @ lp
        r = b @ lp.T
        R = (c * b).sum(1)
        oc = np.where(b > 0, 0, np.log1p(-np.minimum(np.exp(np.minimum(c, 0)), 1 - 1e-15))).sum(1)
        orr = np.where(e > 0, 0, np.log1p(-np.minimum(np.exp(np.minimum(r, 0)), 1 - 1e-15))).sum(1)
        out.append(np.exp(R + oc + orr))
    return np.concatenate(out)


def leuven():
    res = {}
    for dom in ("Animals", "Artifacts"):
        ax = json.loads((RES / f"approx_{dom}.json").read_text())["results"]
        rows = []
        for k, d, A, B in assignments(dom):
            EB = lattice(A)
            keep = (EB[0].sum(1) > 0) & (EB[1].sum(1) > 0)
            EB = (EB[0][keep], EB[1][keep])
            fn_m = (A & ~B).sum(0) / np.maximum(A.sum(0), 1)
            fp_m = (~A & B).sum(0) / np.maximum((~A).sum(0), 1)
            lbs = []
            for s in SGRID:
                lb, w = leuven_bound(A, EB, fn_m, fp_m, s)
                lbs.append(float((w * lb).sum() / w.sum()))
            nzr = {
                s: [r for r in ax if r["source"] == "noise" and r["s"] == s and r["k"] == k and r["dir"] == d]
                for s in (1.0, 0.5, 0.25, 0.1)
            }
            obs = {s: [r["M1_dirs"][1] for r in v] for s, v in nzr.items()}
            area = EB[0].sum(1).astype(float) * EB[1].sum(1)
            ip = [identity_probs(A, EB, p_scaled(A, fn_m, fp_m, s)) for s in SGRID]
            rows.append(
                {
                    "k": k,
                    "dir": d,
                    "n_concepts": int(keep.sum()),
                    "s": SGRID,
                    "bound": lbs,
                    "observed": {str(s): v for s, v in obs.items()},
                    "cell_err": [cell_err(A, fn_m, fp_m, s) for s in SGRID],
                    "identity_expected": [float(x.sum()) for x in ip],
                    "identity_frac": [float(x.mean()) for x in ip],
                    "identity_frac_area": [float((area * x).sum() / area.sum()) for x in ip],
                }
            )
            chk = []
            for s, v in obs.items():
                b_ = lbs[SGRID.index(s)]
                n_ = len(v)
                m_ = float(np.mean(v))
                se = float(
                    np.hypot(
                        np.std(v, ddof=1) / np.sqrt(n_) if n_ > 1 else 0.05,
                        np.mean([r.get("M1_se", 0.0) for r in nzr[s]]),
                    )
                )
                chk.append({"s": s, "n": n_, "mean": m_, "se": se, "bound": b_, "ok": bool(m_ + 3 * se >= b_)})
                if not chk[-1]["ok"]:
                    raise AssertionError(
                        f"{dom} {k} {d} s={s}: observed mean {m_:.3f} (standard error {se:.3f}, {n_} runs) is more than three standard errors below the expected bound {b_:.3f}"
                    )
            rows[-1]["check"] = chk
            print(
                dom,
                k,
                d,
                "concepts",
                int(keep.sum()),
                "bound",
                [round(x, 3) for x in lbs[::3]],
                "observed s=1/.5/.25/.1",
                [round(float(np.mean(obs[s])), 3) for s in (1.0, 0.5, 0.25, 0.1)],
                flush=True,
            )
        res[dom] = rows
    return res


if __name__ == "__main__":
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for w in sys.argv[1:] or ["lemma", "leuven"]:
        out[w] = {"lemma": lemma, "leuven": leuven}[w]()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", OUT.name)
