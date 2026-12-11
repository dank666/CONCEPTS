"""Lattice-level agreement measures and their checks.

M1 in the result files is the best-match agreement BM of the paper (area-weighted best rectangle Jaccard, both
directions); M2 is its unweighted version, the sigma of Besson et al.; M3 the Dice of minimal implications, M4 a
closure agreement and M5 a squared-area-weighted best match. S1 and S3 are the structural agreements S_BM and S_imp.

    python measures.py <command> [--domain Animals|Artifacts] [--jobs 4]
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

import categories
import probes
import raters
from exact import unpack
from guard import Audit, finite

RES = raters.RES
DOMS = ["Animals", "Artifacts"]
LLM = ["qwen2.5-3b", "mistral-7b-v0.1", "olmo-2-1124-7b"]
EMB = LLM + ["spacy"]
NSAMP = 4000
NOISE = [(1.0, 5), (0.5, 2), (0.25, 2), (0.1, 2)]
METRICS = ["M1", "M2", "M3", "M4", "M5"]


def lattice(X):
    L = raters.lat(X)
    if L is None:
        return None
    E, B = unpack(L, *X.shape)
    return E, B


def rect_j(ia, ib, aa, ab):
    return ia * ib / (aa + ab - ia * ib)


def best_match(Es, Bs, Et, Bt, cs=4000, ct=20000):
    """Largest rectangle Jaccard of each source concept over all target concepts."""
    out = np.zeros(len(Es), np.float32)
    for i in range(0, len(Es), cs):
        e, b = Es[i : i + cs].astype(np.float32), Bs[i : i + cs].astype(np.float32)
        a_s = e.sum(1) * b.sum(1)
        best = np.zeros(len(e), np.float32)
        for j in range(0, len(Et), ct):
            f, c = Et[j : j + ct].astype(np.float32), Bt[j : j + ct].astype(np.float32)
            a_t = f.sum(1) * c.sum(1)
            I = (e @ f.T) * (b @ c.T)
            np.maximum(best, (I / (a_s[:, None] + a_t[None, :] - I)).max(1), out=best)
        out[i : i + cs] = best
    return out


def sigma_dir(La, Lb, rng):
    """One direction of BM (M1, area-weighted) and M2 (unweighted), with standard errors."""
    Ea, Ba = La
    Eb, Bb = Lb
    w = Ea.sum(1).astype(float) * Ba.sum(1)
    if len(Ea) <= NSAMP:
        bm = best_match(Ea, Ba, Eb, Bb).astype(float)
        return {
            "M1": float((w * bm).sum() / w.sum()),
            "M1_se": 0.0,
            "M2": float(bm.mean()),
            "M2_se": 0.0,
            "exact": True,
        }
    iw = rng.choice(len(Ea), NSAMP, p=w / w.sum())
    iu = rng.integers(0, len(Ea), NSAMP)
    u, inv = np.unique(np.concatenate([iw, iu]), return_inverse=True)
    bm = best_match(Ea[u], Ba[u], Eb, Bb).astype(float)[inv]
    a, b = bm[:NSAMP], bm[NSAMP:]
    return {
        "M1": float(a.mean()),
        "M1_se": float(a.std(ddof=1) / np.sqrt(NSAMP)),
        "M2": float(b.mean()),
        "M2_se": float(b.std(ddof=1) / np.sqrt(NSAMP)),
        "exact": False,
    }


def sigma2_dir(La, Lb, rng):
    """One direction of M5 (squared-area-weighted best match)."""
    Ea, Ba = La
    Eb, Bb = Lb
    w = (Ea.sum(1).astype(float) * Ba.sum(1)) ** 2
    if len(Ea) <= NSAMP:
        bm = best_match(Ea, Ba, Eb, Bb).astype(float)
        return {"M5": float((w * bm).sum() / w.sum()), "M5_se": 0.0}
    iw = rng.choice(len(Ea), NSAMP, p=w / w.sum())
    u, inv = np.unique(iw, return_inverse=True)
    bm = best_match(Ea[u], Ba[u], Eb, Bb).astype(float)[inv]
    return {"M5": float(bm.mean()), "M5_se": float(bm.std(ddof=1) / np.sqrt(NSAMP))}


def closure_dir(La, Xb, ch=50000):
    """One direction of M4: each concept of La against the concept its intent generates in the other context."""
    Ea, Ba = La
    X = Xb.astype(np.float32)
    out = []
    for i in range(0, len(Ea), ch):
        e, b = Ea[i : i + ch], Ba[i : i + ch]
        nb = b.sum(1)
        eb = (b.astype(np.float32) @ X.T) >= nb[:, None] - 0.5
        ne = eb.sum(1)
        ib = (eb.astype(np.float32) @ X) >= ne[:, None] - 0.5
        ia = (e & eb).sum(1).astype(float)
        ii = (b & ib).sum(1).astype(float)
        j = rect_j(ia, ii, e.sum(1) * nb.astype(float), ne * ib.sum(1).astype(float))
        out.append(np.where(ne > 0, j, 0.0))
    return np.concatenate(out)


def implications(X, minsup=5):
    """Minimal implications P -> m with |P| <= 2 and support |P'| >= 5."""
    Xf = X.astype(np.float32)
    nX = (~X).astype(np.float32)
    n, m = X.shape
    sup = X.sum(0)
    viol1 = Xf.T @ nX
    one = (viol1 == 0) & (sup[:, None] >= minsup)
    np.fill_diagonal(one, False)
    S = {((p,), q) for p, q in zip(*np.nonzero(one))}
    p_, q_ = np.triu_indices(m, 1)
    PP = X[:, p_] & X[:, q_]
    ok = PP.sum(0) >= minsup
    p_, q_, PP = p_[ok], q_[ok], PP[:, ok]
    viol2 = PP.T.astype(np.float32) @ nX
    for k, t in zip(*np.nonzero(viol2 == 0)):
        a, b = int(p_[k]), int(q_[k])
        if t != a and t != b and not one[a, t] and not one[b, t]:
            S.add(((a, b), int(t)))
    return S


def compare(Xa, Xb, seed, metrics=tuple(METRICS)):
    """Measures for one pair of contexts."""
    r = {
        "cell_f1": float(2 * (Xa & Xb).sum() / max(Xa.sum() + Xb.sum(), 1)),
        "cell_err": float((Xa != Xb).mean()),
        "dens_a": float(Xa.mean()),
        "dens_b": float(Xb.mean()),
    }
    Sa, Sb = implications(Xa), implications(Xb)
    r["M3"] = 2 * len(Sa & Sb) / max(len(Sa) + len(Sb), 1)
    r["n_impl"] = [len(Sa), len(Sb)]
    La, Lb = lattice(Xa), lattice(Xb)
    if La is None or Lb is None:
        return {**r, "over_cap": True}
    r.update(over_cap=False, n_concepts=[len(La[0]), len(Lb[0])])
    if not len(La[0]) or not len(Lb[0]):
        return {**r, "empty_lattice": True}
    rng = np.random.default_rng(seed)
    d1, d2 = sigma_dir(La, Lb, rng), sigma_dir(Lb, La, rng)
    for k in ("M1", "M2"):
        r[k] = (d1[k] + d2[k]) / 2
        r[k + "_dirs"] = [d1[k], d2[k]]
        r[k + "_se"] = float(np.hypot(d1[k + "_se"], d2[k + "_se"]) / 2)
    if "M4" in metrics:
        t1, t2 = closure_dir(La, Xb).mean(), closure_dir(Lb, Xa).mean()
        r["M4"] = float((t1 + t2) / 2)
        r["M4_dirs"] = [float(t1), float(t2)]
    if "M5" in metrics:
        e1, e2 = sigma2_dir(La, Lb, rng), sigma2_dir(Lb, La, rng)
        r["M5"] = (e1["M5"] + e2["M5"]) / 2
        r["M5_dirs"] = [e1["M5"], e2["M5"]]
        r["M5_se"] = float(np.hypot(e1["M5_se"], e2["M5_se"]) / 2)
    for k in METRICS:
        if k not in metrics:
            for x in [k, k + "_dirs", k + "_se"]:
                r.pop(x, None)
    for k in metrics:
        finite(np.array([r[k]]), k)
    return r


def assignments(dom):
    R, _ = raters.load(dom)
    for k, (x, y) in enumerate(raters.SPLIT3):
        for d, (p, q) in enumerate(((x, y), (y, x))):
            yield k, d, R[list(p)].all(0), R[list(q)].all(0)


def matched(P, k):
    t = np.sort(P.ravel())[-k]
    C = P >= t
    return C, int(C.sum() - k)


def shuffle_one(a):
    dom, emb, i, d = a
    R, _ = raters.load(dom)
    (x, y) = raters.SPLIT3[i] if d == 0 else raters.SPLIT3[i][::-1]
    YA = R[list(x)].all(0)
    n, m = YA.shape
    X, V, ex, _ = probes.load_domain(dom, emb)
    X = X[np.random.default_rng([3141, DOMS.index(dom), i, d, EMB.index(emb)]).permutation(n)]
    P = np.full((n, m), np.nan)
    st = {}
    for f in probes.FOLDS:
        T, N = probes.make_split(n, f)
        _, pt, _ = probes.fit_probs(
            X, 4 * YA.astype(int), N, T, np.arange(m), seed=1000 * probes.sid(f) + 7 * (6 * i + d), n_jobs=1
        )
        P[T] = pt
        for kk, v in probes.LAST_STATS.items():
            st[kk] = st.get(kk, 0) + v
    finite(P, "P_T of shuffled embeddings")
    return {"dom": dom, "emb": emb, "k": i, "dir": d, "P": P.astype(np.float32), "fit_stats": st}


def probe_records(dom):
    z = np.load(RES / "human_ref_llm_P.npz", allow_pickle=True)
    rec = [z[f].item() for f in z.files]
    rec = [r for r in rec if r["dom"] == dom]
    assert len(rec) == 24, len(rec)
    s = np.load(RES / f"approx_shuffle_P_{dom}.npz", allow_pickle=True)
    sh = [s[f].item() for f in s.files]
    assert len(sh) == 18, len(sh)
    return rec, sh


def jobs(dom):
    J = []
    base = {(k, d): (A, B) for k, d, A, B in assignments(dom)}
    for (k, d), (A, B) in base.items():
        if d == 0:
            J.append(({"source": "human", "k": k, "dir": d}, A, B))
        fn = (A & ~B).sum(0) / np.maximum(A.sum(0), 1)
        fp = (~A & B).sum(0) / np.maximum((~A).sum(0), 1)
        for s, reps in NOISE:
            for r in range(reps):
                U = np.random.default_rng([2026, DOMS.index(dom), k, d, round(100 * s), r]).random(A.shape)
                J.append(
                    ({"source": "noise", "k": k, "dir": d, "s": s, "rep": r}, np.where(A, U >= s * fn, U < s * fp), A)
                )
    rec, sh = probe_records(dom)
    for r in rec + sh:
        A, B = base[(r["k"], r["dir"])]
        if "P_T_matrix" in r:
            assert np.array_equal(r["YA"], A) and np.array_equal(r["YB"], B)
            P, src = r["P_T_matrix"], "probe"
        else:
            P, src = r["P"], "shuffle"
        C, ties = matched(P, int(A.sum()))
        J.append(
            ({"source": src, "emb": r["emb"], "k": r["k"], "dir": r["dir"], "variant": "matched", "ties": ties}, C, B)
        )
        J.append(({"source": src, "emb": r["emb"], "k": r["k"], "dir": r["dir"], "variant": "half"}, P >= 0.5, B))
    return J


def job(a):
    tag, Xa, Xb, metrics = a
    t0 = time.time()
    seed = [
        7,
        len(tag.get("source", "")),
        tag.get("k", 0),
        tag.get("dir", 0),
        round(100 * tag.get("s", 0)),
        tag.get("rep", 0),
        EMB.index(tag["emb"]) if "emb" in tag else 9,
    ]
    r = compare(Xa, Xb, seed, metrics)
    return {**tag, **r, "sec": round(time.time() - t0, 1)}


def judge(dom):
    f = RES / f"approx_{dom}.json"
    d = json.loads(f.read_text())
    rows = d["results"]
    J = {}
    hum = {r["k"]: r for r in rows if r["source"] == "human"}
    for M in [M for M in METRICS if any(M in r for r in rows)]:
        ok = lambda r: not r.get("over_cap") and not r.get("empty_lattice") and M in r
        k1 = []
        ratio = []
        for k in range(3):
            for dd in range(2):
                nz = [r for r in rows if r["source"] == "noise" and r["s"] == 1.0 and r["k"] == k and r["dir"] == dd]
                h = hum[k]
                good = ok(h) and len(nz) == 5 and all(ok(r) for r in nz)
                k1.append(bool(good and h[M] > max(r[M] for r in nz)))
                ratio.append(
                    h[M] / np.mean([r[M] for r in nz]) if good and np.mean([r[M] for r in nz]) > 0 else float("nan")
                )
        K1 = sum(k1) >= 5 and np.nanmedian(ratio) >= 1.10 and not np.isnan(ratio).any()
        pr = {(r["emb"], r["k"], r["dir"]): r for r in rows if r["source"] == "probe" and r["variant"] == "matched"}
        shf = {(r["emb"], r["k"], r["dir"]): r for r in rows if r["source"] == "shuffle" and r["variant"] == "matched"}
        k2 = [bool(ok(pr[x]) and ok(shf[x]) and pr[x][M] > shf[x][M]) for x in shf]
        K2 = sum(k2) >= 17 and len(k2) == 18
        dose = [
            np.median(
                [
                    np.mean(
                        [
                            r[M]
                            for r in rows
                            if r["source"] == "noise" and r["s"] == s and r["k"] == k and r["dir"] == dd
                        ]
                    )
                    for k in range(3)
                    for dd in range(2)
                ]
            )
            for s, _ in NOISE
        ]
        K3a = all(dose[i] < dose[i + 1] for i in range(3))
        cls = {
            "shuffle": [r for r in shf.values()],
            "LLM": [r for x, r in pr.items() if x[0] in LLM],
            "spaCy": [r for x, r in pr.items() if x[0] == "spacy"],
            "human": [hum[k] for k in range(3) for _ in range(2)],
        }
        med = {c: float(np.median([r[M] for r in v])) for c, v in cls.items()}
        f1 = {c: float(np.median([r["cell_f1"] for r in v])) for c, v in cls.items()}
        K3b = sorted(med, key=med.get) == sorted(f1, key=f1.get)
        X = []
        Xr = []
        for x, r in pr.items():
            if x[0] in LLM:
                h, s_ = hum[x[1]][M], shf[x][M]
                X.append((r[M] - s_) / (h - s_) if h != s_ else float("nan"))
                Xr.append(r[M] / h)
        J[M] = {
            "K1": bool(K1),
            "K1_above_all_noise": f"{sum(k1)}/6",
            "K1_median_ratio": float(np.nanmedian(ratio)),
            "K1_ratios": [float(x) for x in ratio],
            "K2": bool(K2),
            "K2_pairs": f"{sum(k2)}/{len(k2)}",
            "K3a": bool(K3a),
            "K3a_dose_medians": [float(x) for x in dose],
            "K3b": bool(K3b),
            "K3b_medians": med,
            "K3b_f1": f1,
            "pass": bool(K1 and K2 and K3a and K3b),
            "X_chance_corrected": float(np.nanmedian(X)),
            "X_raw": float(np.median(Xr)),
        }
        print(dom, M, {k: v for k, v in J[M].items() if k not in ("K1_ratios",)})
    d["judge"] = J
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return J


OA_REPS = 5


def fit_main_effects(T, F, lim=30.0, tol=1e-3, sweeps=5000):
    """Fit Pr(flip) = sigmoid(a_g + b_m) on the cells T by matching row and column sums; raises if it does not converge."""
    T = np.asarray(T, bool)
    F = np.asarray(F, bool)
    assert not (F & ~T).any()
    ro, co = F.sum(1).astype(float), F.sum(0).astype(float)
    a = np.zeros(T.shape[0])
    b = np.zeros(T.shape[1])
    W = T.astype(float)
    sig = lambda z: 1 / (1 + np.exp(-z))

    def solve(base, w, target):
        lo, hi = np.full(len(target), -lim), np.full(len(target), lim)
        for _ in range(60):
            mid = (lo + hi) / 2
            f = (w * sig(mid[:, None] + base[None, :])).sum(1)
            lo, hi = np.where(f < target, mid, lo), np.where(f < target, hi, mid)
        return (lo + hi) / 2

    for it in range(sweeps):
        a = solve(b, W, ro)
        b = solve(a, W.T, co)
        P = W * sig(a[:, None] + b[None, :])
        res = max(np.abs(P.sum(1) - ro).max(), np.abs(P.sum(0) - co).max())
        if res < tol:
            break
    else:
        raise RuntimeError(
            f"main-effects model did not converge after {sweeps} sweeps: row and column residual {res:.2e}"
        )
    finite(P, "oa_p")
    return P, {
        "sweeps": it + 1,
        "margin_residual": float(res),
        "at_lower_bound": int((a <= -lim + 1e-6).sum() + (b <= -lim + 1e-6).sum()),
        "at_upper_bound": int((a >= lim - 1e-6).sum() + (b >= lim - 1e-6).sum()),
    }


REDUCED = []


def fit_main_effects_robust(T, F, tag=""):
    """As fit_main_effects, after fixing rows and columns that flip completely or never."""
    try:
        return fit_main_effects(T, F)
    except RuntimeError:
        pass
    T = np.asarray(T, bool)
    F = np.asarray(F, bool)
    act = T.copy()
    P = np.zeros(T.shape)
    changed = True
    while changed:
        changed = False
        for ax in (1, 0):
            nt, nf = act.sum(ax), (F & act).sum(ax)
            full, none = (nt > 0) & (nf == nt), (nt > 0) & (nf == 0)
            if full.any() or none.any():
                sel = full | none
                if ax == 1:
                    P[full[:, None] & act] = 1.0
                    act[sel, :] = False
                else:
                    P[full[None, :] & act] = 1.0
                    act[:, sel] = False
                changed = True
    Q, dg = fit_main_effects(act, F & act)
    P[act] = Q[act]
    res = max(np.abs((P * T).sum(1) - F.sum(1)).max(), np.abs((P * T).sum(0) - F.sum(0)).max())
    if res >= 1e-3:
        raise RuntimeError(f"still not converged after removing degenerate rows and columns: residual {res:.2e}")
    REDUCED.append(tag)
    return P, {**dg, "reduced": True, "removed_cells": int((T & ~act).sum()), "margin_residual": float(res)}


def oa_rates(A, B):
    """Object x attribute main-effect rates of the misses and false alarms of B against A."""
    pm, dm = fit_main_effects(A, A & ~B)
    pf, df = fit_main_effects(~A, ~A & B)
    return pm, pf, {"miss": dm, "fa": df}


def oa_jobs(dom):
    J = []
    diag = []
    for k, d, A, B in assignments(dom):
        pm, pf, dg = oa_rates(A, B)
        fn = (A & ~B).sum(0) / np.maximum(A.sum(0), 1)
        assert np.allclose(pm.sum(0) / np.maximum(A.sum(0), 1), fn, atol=1e-3 / max(A.sum(0).min(), 1) + 1e-6), (
            "attribute-wise miss rates do not match"
        )
        diag.append(
            {
                "k": k,
                "dir": d,
                **dg,
                "expected_cell_err": float((pm.sum() + pf.sum()) / A.size),
                "observed_cell_err": float((A != B).mean()),
            }
        )
        for rep in range(OA_REPS):
            U = np.random.default_rng([2027, DOMS.index(dom), k, d, rep]).random(A.shape)
            J.append(({"source": "oanoise", "k": k, "dir": d, "rep": rep}, np.where(A, U >= pm, U < pf), A, ("M1",)))
    return J, diag


def judge_oa(dom):
    """K1': raters above every object x attribute noise draw in >= 5/6 assignments and a median ratio >= 1.10."""
    f = RES / f"approx_oa_{dom}.json"
    d = json.loads(f.read_text())
    rows = d["results"]
    base = json.loads((RES / f"approx_{dom}.json").read_text())["results"]
    hum = {r["k"]: r["M1"] for r in base if r["source"] == "human"}
    old = lambda k, dd: [
        r["M1"] for r in base if r["source"] == "noise" and r["s"] == 1.0 and r["k"] == k and r["dir"] == dd
    ]
    above, ratio, weak, closed, size = [], [], [], [], []
    for k in range(3):
        for dd in range(2):
            nz = [r for r in rows if r["k"] == k and r["dir"] == dd]
            assert len(nz) == OA_REPS and all(not r.get("over_cap") and not r.get("empty_lattice") for r in nz), (k, dd)
            v = [r["M1"] for r in nz]
            above.append(hum[k] > max(v))
            ratio.append(hum[k] / np.mean(v))
            weak.append(hum[k] > np.mean(v))
            closed.append((np.mean(v) - np.mean(old(k, dd))) / (hum[k] - np.mean(old(k, dd))))
            size.append(float(np.median([r["n_concepts"][0] for r in nz])))
    K1p = sum(above) >= 5 and float(np.median(ratio)) >= 1.10
    J = {
        "K1p": bool(K1p),
        "above_all": f"{sum(above)}/6",
        "median_ratio": float(np.median(ratio)),
        "ratios": [float(x) for x in ratio],
        "weak_above_mean": f"{sum(weak)}/6",
        "gap_closed_vs_attribute_noise": [float(x) for x in closed],
        "median_noise_lattice_size": size,
    }
    print(dom, J)
    d["judge"] = J
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return J


SA_EMB = EMB + ["gemma-7b"]


def oa_noise(ref, src, seed, reps=OA_REPS):
    """Independent object x attribute noise on ref, fitted to the flips of src against ref."""
    pm, _ = fit_main_effects_robust(ref, ref & ~src, f"{seed}:miss")
    pf, _ = fit_main_effects_robust(~ref, ~ref & src, f"{seed}:false alarm")
    for rep in range(reps):
        U = np.random.default_rng(seed + [rep]).random(ref.shape)
        yield rep, np.where(ref, U >= pm, U < pf)


def sa_jobs(dom, which):
    """Sources of the structural agreement: probes, shuffled probes (against R2) and the raters (against R1)."""
    J = []
    base = {(k, d): (A, B) for k, d, A, B in assignments(dom)}
    if which == "main":
        rec, sh = probe_records(dom)
        for k, d, A, B in assignments(dom):
            pm, pf, _ = oa_rates(A, B)
            for rep in range(OA_REPS):
                U = np.random.default_rng([2027, DOMS.index(dom), k, d, rep]).random(A.shape)
                J.append(
                    (
                        {"source": "human_noise", "k": k, "dir": d, "rep": rep},
                        np.where(A, U >= pm, U < pf),
                        A,
                        ("M3only",),
                    )
                )
    else:
        z = np.load(RES / f"approx_gemma_P_{dom}.npz", allow_pickle=True)
        rec, sh = [z[f].item() for f in z.files], []
        assert len(rec) == 6
    for r_ in rec + sh:
        A, B = base[(r_["k"], r_["dir"])]
        if "P_T_matrix" in r_:
            assert np.array_equal(r_["YA"], A) and np.array_equal(r_["YB"], B)
            P, of = r_["P_T_matrix"], "probe"
        else:
            P, of = r_["P"], "shuffle"
        C, _ = matched(P, int(A.sum()))
        tag = {"of": of, "emb": r_["emb"], "k": r_["k"], "dir": r_["dir"]}
        if which == "gemma":
            J.append(({"source": "src", **tag}, C, B, ("M1", "M3")))
        for rep, Nz in oa_noise(
            B, C, [2028, DOMS.index(dom), r_["k"], r_["dir"], SA_EMB.index(r_["emb"]), int(of == "shuffle")]
        ):
            J.append(({"source": "noise", **tag, "rep": rep}, Nz, B, ("M1", "M3")))
    return J


def sa_job(a):
    tag, Xa, Xb, metrics = a
    if metrics == ("M3only",):
        t0 = time.time()
        Sa, Sb = implications(Xa), implications(Xb)
        return {
            **tag,
            "M3": 2 * len(Sa & Sb) / max(len(Sa) + len(Sb), 1),
            "cell_err": float((Xa != Xb).mean()),
            "sec": round(time.time() - t0, 1),
        }
    seed = [
        8,
        tag.get("k", 0),
        tag.get("dir", 0),
        tag.get("rep", 9),
        SA_EMB.index(tag["emb"]) if "emb" in tag else 9,
        int(tag.get("of") == "shuffle"),
        int(tag["source"] == "src"),
    ]
    t0 = time.time()
    return {**tag, **compare(Xa, Xb, seed, metrics), "sec": round(time.time() - t0, 1)}


def sa_table(dom):
    """S_BM (S1) and S_imp (S3) of each source."""
    base = json.loads((RES / f"approx_{dom}.json").read_text())["results"]
    oa = json.loads((RES / f"approx_oa_{dom}.json").read_text())["results"]
    sa = json.loads((RES / f"approx_sa_{dom}.json").read_text())["results"]
    g = RES / f"approx_sa_gemma_{dom}.json"
    sa_g = json.loads(g.read_text())["results"] if g.exists() else []
    bad = [r for r in sa + sa_g + oa if r.get("over_cap") or r.get("empty_lattice")]
    assert not bad, f"{len(bad)} comparisons over the limit or empty"
    hum = {r["k"]: r for r in base if r["source"] == "human"}
    rows = []
    for k in range(3):
        for d in range(2):
            n1 = [r["M1"] for r in oa if r["k"] == k and r["dir"] == d]
            n3 = [r["M3"] for r in sa if r["source"] == "human_noise" and r["k"] == k and r["dir"] == d]
            assert len(n1) == len(n3) == OA_REPS
            rows.append(
                {
                    "src": "human",
                    "emb": None,
                    "k": k,
                    "dir": d,
                    "S1": hum[k]["M1"] / np.mean(n1),
                    "S3": hum[k]["M3"] / np.mean(n3),
                }
            )
    for of in ("probe", "shuffle"):
        for r in base:
            if r["source"] == of and r["variant"] == "matched":
                nz = [
                    x
                    for x in sa
                    if x["source"] == "noise"
                    and x["of"] == of
                    and x["emb"] == r["emb"]
                    and x["k"] == r["k"]
                    and x["dir"] == r["dir"]
                ]
                assert len(nz) == OA_REPS
                rows.append(
                    {
                        "src": of,
                        "emb": r["emb"],
                        "k": r["k"],
                        "dir": r["dir"],
                        "S1": r["M1"] / np.mean([x["M1"] for x in nz]),
                        "S3": r["M3"] / np.mean([x["M3"] for x in nz]),
                    }
                )
    for r in sa_g:
        if r["source"] == "src":
            nz = [x for x in sa_g if x["source"] == "noise" and x["k"] == r["k"] and x["dir"] == r["dir"]]
            assert len(nz) == OA_REPS
            rows.append(
                {
                    "src": "gemma",
                    "emb": "gemma-7b",
                    "k": r["k"],
                    "dir": r["dir"],
                    "S1": r["M1"] / np.mean([x["M1"] for x in nz]),
                    "S3": r["M3"] / np.mean([x["M3"] for x in nz]),
                }
            )
    for x in rows:
        finite(np.array([x["S1"], x["S3"]]), "S")
        x["D"] = float(np.log(x["S3"]) - np.log(x["S1"]))
    return rows


def judge_sa(dom):
    """E1: shuffled probes near 1; E2: raters above 1; E3: raters and probes separated."""
    rows = sa_table(dom)
    hum = {(x["k"], x["dir"]): x for x in rows if x["src"] == "human"}
    med = lambda v: float(np.median(v))
    sh = [x for x in rows if x["src"] == "shuffle"]
    pr = [x for x in rows if x["src"] == "probe"]
    gm = [x for x in rows if x["src"] == "gemma"]
    E1 = abs(med([x["S1"] for x in sh]) - 1) <= 0.05 and abs(med([x["S3"] for x in sh]) - 1) <= 0.05
    e2 = (sum(x["S1"] > 1 for x in hum.values()), sum(x["S3"] > 1 for x in hum.values()))
    E2 = e2[0] >= 5 and e2[1] >= 5
    a = sum(hum[(x["k"], x["dir"])]["S1"] > x["S1"] for x in pr)
    b = sum(x["S3"] > hum[(x["k"], x["dir"])]["S3"] for x in pr)
    E3 = len(pr) == 24 and a >= 20 and b >= 20
    J = {
        "E1": bool(E1),
        "E2": bool(E2),
        "E3": bool(E3),
        "pass": bool(E1 and E2 and E3),
        "shuffle_median_S1": med([x["S1"] for x in sh]),
        "shuffle_median_S3": med([x["S3"] for x in sh]),
        "human_S1_gt1": f"{e2[0]}/6",
        "human_S3_gt1": f"{e2[1]}/6",
        "E3a_human_S1_gt_probe": f"{a}/{len(pr)}",
        "E3b_probe_S3_gt_human": f"{b}/{len(pr)}",
        "medians": {
            c: {"S1": med([x["S1"] for x in v]), "S3": med([x["S3"] for x in v]), "D": med([x["D"] for x in v])}
            for c, v in (("human", list(hum.values())), ("probe", pr), ("shuffle", sh), ("gemma", gm))
            if v
        },
        "by_emb": {
            e: {"S1": med([x["S1"] for x in pr if x["emb"] == e]), "S3": med([x["S3"] for x in pr if x["emb"] == e])}
            for e in EMB
        },
    }
    if gm:
        ga = sum(hum[(x["k"], x["dir"])]["S1"] > x["S1"] for x in gm)
        gb = sum(x["S3"] > hum[(x["k"], x["dir"])]["S3"] for x in gm)
        J.update(
            gemma_E3a=f"{ga}/{len(gm)}",
            gemma_E3b=f"{gb}/{len(gm)}",
            gemma_E3=bool(len(gm) == 6 and ga >= 5 and gb >= 5),
        )
    f = RES / f"approx_sa_{dom}.json"
    d = json.loads(f.read_text())
    d["judge"] = J
    d["table"] = rows
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(dom, J)
    return J


def judge_sa_conf(dom):
    """Confirmation on Artifacts: E1 and E2; E3 reported descriptively."""
    rows = sa_table(dom)
    hum = {(x["k"], x["dir"]): x for x in rows if x["src"] == "human"}
    med = lambda v: float(np.median(v))
    rng_ = lambda v: [float(np.min(v)), float(np.max(v))]
    sh = [x for x in rows if x["src"] == "shuffle"]
    pr = [x for x in rows if x["src"] == "probe"]
    assert len(hum) == 6 and len(sh) == 18 and len(pr) == 24
    E1 = abs(med([x["S1"] for x in sh]) - 1) <= 0.05 and abs(med([x["S3"] for x in sh]) - 1) <= 0.05
    e2 = (sum(x["S1"] > 1 for x in hum.values()), sum(x["S3"] > 1 for x in hum.values()))
    E2 = e2[0] >= 5 and e2[1] >= 5
    a = sum(hum[(x["k"], x["dir"])]["S1"] > x["S1"] for x in pr)
    b = sum(x["S3"] > hum[(x["k"], x["dir"])]["S3"] for x in pr)
    J = {
        "E1": bool(E1),
        "E2": bool(E2),
        "pass": bool(E1 and E2),
        "shuffle_median_S1": med([x["S1"] for x in sh]),
        "shuffle_median_S3": med([x["S3"] for x in sh]),
        "shuffle_range_S1": rng_([x["S1"] for x in sh]),
        "shuffle_range_S3": rng_([x["S3"] for x in sh]),
        "human_S1_gt1": f"{e2[0]}/6",
        "human_S3_gt1": f"{e2[1]}/6",
        "descriptive": {
            "E3a_human_S1_gt_probe": f"{a}/24",
            "E3b_probe_S3_gt_human": f"{b}/24",
            "medians": {
                c: {"S1": med([x["S1"] for x in v]), "S3": med([x["S3"] for x in v]), "D": med([x["D"] for x in v])}
                for c, v in (("human", list(hum.values())), ("probe", pr), ("shuffle", sh))
            },
            "by_emb": {
                e: {
                    "S1": med([x["S1"] for x in pr if x["emb"] == e]),
                    "S3": med([x["S3"] for x in pr if x["emb"] == e]),
                }
                for e in EMB
            },
        },
    }
    f = RES / f"approx_sa_{dom}.json"
    d = json.loads(f.read_text())
    d["judge_confirm"] = J
    d["table"] = rows
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(dom, J)
    return J


CATS11 = [
    "Birds",
    "Clothing",
    "Fish",
    "Insects",
    "KitchenUtensils",
    "Mammals",
    "MusicalInstruments",
    "Reptiles",
    "Tools",
    "Vehicles",
    "Weapons",
]
CAT_MIN = 3


def cat_jobs(cat):
    R, _, _ = categories.category_context(cat)
    n = R.shape[1]
    J = []
    info = []
    for k, (x, y) in enumerate(raters.SPLIT3):
        for d, (p, q) in enumerate(((x, y), (y, x))):
            s_ = R[list(p)].all(0).sum(0)
            cols = np.flatnonzero((s_ >= CAT_MIN) & (s_ <= n - CAT_MIN))
            A, B = R[list(p)].all(0)[:, cols], R[list(q)].all(0)[:, cols]
            info.append(
                {"cat": cat, "k": k, "dir": d, "n": int(n), "m": int(len(cols)), "cell_err": float((A != B).mean())}
            )
            if d == 0:
                J.append(({"cat": cat, "source": "human", "k": k, "dir": d}, A, B, ("M1", "M5")))
            elif not np.array_equal(
                cols, np.flatnonzero((R[list(x)].all(0).sum(0) >= CAT_MIN) & (R[list(x)].all(0).sum(0) <= n - CAT_MIN))
            ):
                J.append(({"cat": cat, "source": "human", "k": k, "dir": d}, A, B, ("M1", "M5")))
            for rep, Nz in oa_noise(A, B, [2029, CATS11.index(cat), k, d]):
                J.append(({"cat": cat, "source": "noise", "k": k, "dir": d, "rep": rep}, Nz, A, ("M1", "M5")))
    return J, info


def cat_job(a):
    tag, Xa, Xb, metrics = a
    t0 = time.time()
    seed = [9, CATS11.index(tag["cat"]), tag["k"], tag["dir"], tag.get("rep", 9)]
    return {**tag, **compare(Xa, Xb, seed, metrics), "sec": round(time.time() - t0, 1)}


def judge_cat():
    """M5 on the eleven category matrices against noise, and against BM."""
    f = RES / "approx_cat.json"
    d = json.loads(f.read_text())
    rows = d["results"]
    bad = [r for r in rows if r.get("over_cap") or r.get("empty_lattice")]
    assert not bad, f"{len(bad)} comparisons over the limit or empty"
    out = []
    for cat in CATS11:
        for k in range(3):
            for dd in range(2):
                h = [
                    r for r in rows if r["cat"] == cat and r["source"] == "human" and r["k"] == k and r["dir"] == dd
                ] or [r for r in rows if r["cat"] == cat and r["source"] == "human" and r["k"] == k and r["dir"] == 0]
                nz = [r for r in rows if r["cat"] == cat and r["source"] == "noise" and r["k"] == k and r["dir"] == dd]
                assert len(h) == 1 and len(nz) == OA_REPS, (cat, k, dd)
                o = {"cat": cat, "k": k, "dir": dd}
                for M in ("M1", "M5"):
                    v = [r[M] for r in nz]
                    o[M + "_above_all"] = bool(h[0][M] > max(v))
                    o[M + "_ratio"] = h[0][M] / np.mean(v)
                out.append(o)
    a5 = sum(o["M5_above_all"] for o in out)
    m5 = float(np.median([o["M5_ratio"] for o in out]))
    b2 = sum(o["M5_ratio"] > o["M1_ratio"] for o in out)
    J = {
        "B1": bool(a5 >= 55 and m5 >= 1.10),
        "B2": bool(b2 >= 44),
        "pass": bool(a5 >= 55 and m5 >= 1.10 and b2 >= 44),
        "M5_above_all": f"{a5}/{len(out)}",
        "M5_median_ratio": m5,
        "M5_gt_M1": f"{b2}/{len(out)}",
        "M1_above_all": f"{sum(o['M1_above_all'] for o in out)}/{len(out)}",
        "M1_median_ratio": float(np.median([o["M1_ratio"] for o in out])),
        "by_cat": {
            c: {M: float(np.median([o[M + "_ratio"] for o in out if o["cat"] == c])) for M in ("M1", "M5")}
            for c in CATS11
        },
    }
    d["judge"] = J
    d["table"] = out
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(J)
    return J


def cat_k1_jobs():
    """Attribute-wise noise (K1) on the eleven category contexts."""
    J = []
    for cat in CATS11:
        R, _, _ = categories.category_context(cat)
        n = R.shape[1]
        for k, (x, y) in enumerate(raters.SPLIT3):
            for d, (p, q) in enumerate(((x, y), (y, x))):
                s_ = R[list(p)].all(0).sum(0)
                cols = np.flatnonzero((s_ >= CAT_MIN) & (s_ <= n - CAT_MIN))
                A, B = R[list(p)].all(0)[:, cols], R[list(q)].all(0)[:, cols]
                fn = (A & ~B).sum(0) / np.maximum(A.sum(0), 1)
                fp = (~A & B).sum(0) / np.maximum((~A).sum(0), 1)
                for rep in range(OA_REPS):
                    U = np.random.default_rng([2030, CATS11.index(cat), k, d, rep]).random(A.shape)
                    J.append(
                        (
                            {"cat": cat, "source": "attr_noise", "k": k, "dir": d, "rep": rep},
                            np.where(A, U >= fn, U < fp),
                            A,
                            ("M1",),
                        )
                    )
    return J


def dom_r1_jobs(dom):
    """K1 and K1' on the domains with attributes selected on R1 alone."""
    R, _, _ = categories.domain_context(dom)
    n = R.shape[1]
    J = []
    for k, (x, y) in enumerate(raters.SPLIT3):
        for d, (p, q) in enumerate(((x, y), (y, x))):
            s_ = R[list(p)].all(0).sum(0)
            cols = np.flatnonzero((s_ >= 10) & (s_ <= n - 10))
            A, B = R[list(p)].all(0)[:, cols], R[list(q)].all(0)[:, cols]
            J.append(({"dom": dom, "source": "human", "k": k, "dir": d, "m": int(len(cols))}, A, B, ("M1",)))
            fn = (A & ~B).sum(0) / np.maximum(A.sum(0), 1)
            fp = (~A & B).sum(0) / np.maximum((~A).sum(0), 1)
            for rep in range(OA_REPS):
                U = np.random.default_rng([2031, DOMS.index(dom), k, d, rep]).random(A.shape)
                J.append(
                    (
                        {"dom": dom, "source": "attr_noise", "k": k, "dir": d, "rep": rep},
                        np.where(A, U >= fn, U < fp),
                        A,
                        ("M1",),
                    )
                )
            for rep, Nz in oa_noise(A, B, [2032, DOMS.index(dom), k, d]):
                J.append(({"dom": dom, "source": "oa_noise", "k": k, "dir": d, "rep": rep}, Nz, A, ("M1",)))
    return J


def dom_r1_job(a):
    tag, Xa, Xb, metrics = a
    t0 = time.time()
    seed = [10, DOMS.index(tag["dom"]), tag["k"], tag["dir"], tag.get("rep", 9), len(tag["source"])]
    return {**tag, **compare(Xa, Xb, seed, metrics), "sec": round(time.time() - t0, 1)}


def matched_jobs(dom, reps=5):
    """Independent noise on R2 at each probe's attribute-wise miss and false-alarm rates."""
    J = []
    base = {(k, d): (A, B) for k, d, A, B in assignments(dom)}
    rec, sh = probe_records(dom)
    for r in rec + sh:
        A, B = base[(r["k"], r["dir"])]
        P = r["P_T_matrix"] if "P_T_matrix" in r else r["P"]
        C, _ = matched(P, int(A.sum()))
        fn = (B & ~C).sum(0) / np.maximum(B.sum(0), 1)
        fp = (~B & C).sum(0) / np.maximum((~B).sum(0), 1)
        for i in range(reps):
            U = np.random.default_rng(
                [4711, DOMS.index(dom), r["k"], r["dir"], EMB.index(r["emb"]), int("P" in r), i]
            ).random(B.shape)
            J.append(
                (
                    {
                        "source": "probe_noise",
                        "of": "shuffle" if "P" in r else "probe",
                        "emb": r["emb"],
                        "k": r["k"],
                        "dir": r["dir"],
                        "rep": i,
                    },
                    np.where(B, U >= fn, U < fp),
                    B,
                    ("M1", "M3"),
                )
            )
    return J


def exact_counts(dom):
    """Identical concepts of every source against R2 (raters: R1 against R2)."""
    base = {(k, d): (A, B) for k, d, A, B in assignments(dom)}
    rec, sh = probe_records(dom)
    out = []
    for (k, d), (A, B) in base.items():
        out.append({"source": "human", "k": k, "dir": d, "exact": len(raters.lat(A) & raters.lat(B))})
    for r in rec + sh:
        A, B = base[(r["k"], r["dir"])]
        P = r["P_T_matrix"] if "P_T_matrix" in r else r["P"]
        LB = raters.lat(B)
        for var, C in (("matched", matched(P, int(A.sum()))[0]), ("half", P >= 0.5)):
            L = raters.lat(C)
            assert L is not None, "over the limit"
            out.append(
                {
                    "source": "shuffle" if "P" in r else "probe",
                    "emb": r["emb"],
                    "k": r["k"],
                    "dir": r["dir"],
                    "variant": var,
                    "exact": len(L & LB),
                }
            )
    (RES / f"approx_exact_{dom}.json").write_text(
        json.dumps({"results": out, "note": "post hoc, not preregistered"}, ensure_ascii=False, indent=1)
    )
    for src in ("human", "probe", "shuffle"):
        for var in ("matched", "half") if src != "human" else (None,):
            v = [x["exact"] for x in out if x["source"] == src and x.get("variant") == var]
            print(dom, src, var or "", "assignments", len(v), "identical concepts", sorted(set(v)), "total", sum(v))


def example():
    """The running example: the concept shared by both rater groups and its best match in every source's lattice."""
    import csv

    ex, fs, cols, _ = raters.main_cols("Animals")
    en, exen = {}, {}
    for row in csv.DictReader(open(RES.parent / "processed" / "leuven_domain_long.csv", encoding="utf-8")):
        if row["category"] == "Animals":
            en[row["feature_nl"]] = row["feature_en"]
            exen[row["exemplar_nl"]] = row["exemplar_en"]
    names = [en[fs[c]] for c in cols]
    rec, sh = probe_records("Animals")
    out = {"concept": None, "rows": []}
    for k, d, A, B in assignments("Animals"):
        sharedc = raters.lat(A) & raters.lat(B)
        if not sharedc:
            continue
        assert len(sharedc) == 1, len(sharedc)
        ((e, b),) = sharedc
        Ei = np.array([e >> i & 1 for i in range(A.shape[0])], bool)
        Bi = np.array([b >> j & 1 for j in range(A.shape[1])], bool)
        out["concept"] = {
            "extent": [exen[ex[i]] for i in np.flatnonzero(Ei)],
            "intent": [names[j] for j in np.flatnonzero(Bi)],
        }

        def best(X, tag):
            E, Bm = lattice(X)
            ia = (E & Ei).sum(1)
            ib = (Bm & Bi).sum(1)
            j = ia * ib / (E.sum(1) * Bm.sum(1) + Ei.sum() * Bi.sum() - ia * ib)
            t = int(np.argmax(j))
            out["rows"].append(
                {
                    "k": k,
                    "dir": d,
                    **tag,
                    "J": float(j[t]),
                    "extent_size": int(E[t].sum()),
                    "shared_objects": int(ia[t]),
                    "intent_size": int(Bm[t].sum()),
                    "shared_attributes": int(ib[t]),
                    "extra_attributes": [names[x] for x in np.flatnonzero(Bm[t] & ~Bi)],
                    "extra_objects": [exen[ex[i]] for i in np.flatnonzero(E[t] & ~Ei)],
                    "missing_objects": [exen[ex[i]] for i in np.flatnonzero(Ei & ~E[t])],
                }
            )

        for r in rec + sh:
            if r["k"] == k and r["dir"] == d:
                P = r["P_T_matrix"] if "P_T_matrix" in r else r["P"]
                best(matched(P, int(A.sum()))[0], {"source": "shuffle" if "P" in r else "probe", "emb": r["emb"]})
        fn = (A & ~B).sum(0) / np.maximum(A.sum(0), 1)
        fp = (~A & B).sum(0) / np.maximum((~A).sum(0), 1)
        for rep in range(5):
            U = np.random.default_rng([2026, 0, k, d, 100, rep]).random(A.shape)
            best(np.where(A, U >= fn, U < fp), {"source": "noise", "rep": rep})
    (RES / "approx_example.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(out["concept"]["intent"], len(out["concept"]["extent"]))
    for src in ("probe", "shuffle", "noise"):
        for e in sorted({x.get("emb", "") for x in out["rows"] if x["source"] == src}):
            v = [x for x in out["rows"] if x["source"] == src and x.get("emb", "") == e]
            print(
                src, e, "J", [round(x["J"], 3) for x in v], "extra attributes", [x["extra_attributes"] for x in v][:2]
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=[
            "shuffle",
            "run",
            "judge",
            "matched",
            "exact",
            "example",
            "oa",
            "judge_oa",
            "sa",
            "judge_sa",
            "judge_sa_conf",
            "cat",
            "judge_cat",
            "cat_k1",
            "dom_r1",
        ],
    )
    ap.add_argument("--domain", choices=DOMS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument(
        "--metrics",
        default=",".join(METRICS),
        help="measures to compute (on Artifacts only those that passed on Animals)",
    )
    a = ap.parse_args()
    A = Audit("approx_lattice")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

    def pool_run(fn, J, show):
        out = []
        with Pool(a.jobs) as p:
            for i, r in enumerate(p.imap_unordered(fn, J, chunksize=1)):
                out.append(r)
                print(i + 1, "/", len(J), *show(r), flush=True)
        for r in out:
            A.add("comparisons", 1, int(bool(r.get("over_cap")) or bool(r.get("empty_lattice"))))
        return out

    def write(name, **res):
        (RES / name).write_text(json.dumps({**res, "audit": A.summary()}, ensure_ascii=False, indent=1))
        print("wrote", name, A.summary())

    if a.cmd == "shuffle":
        tasks = [(a.domain, e, k, d) for e in LLM for k in range(3) for d in range(2)]
        with Pool(a.jobs) as p:
            out = p.map(shuffle_one, tasks, chunksize=1)
        for o in out:
            A.add("fits", o["fit_stats"].get("fit", 0), o["fit_stats"].get("unconverged", 0))
        np.savez_compressed(
            RES / f"approx_shuffle_P_{a.domain}.npz", **{f"r{i}": np.array(o, dtype=object) for i, o in enumerate(out)}
        )
        print("wrote", len(out), "shuffled probes", A.summary())
    elif a.cmd == "run":
        mets = tuple(a.metrics.split(","))
        assert set(mets) <= set(METRICS), mets
        J = sorted([(t, x, y, mets) for t, x, y in jobs(a.domain)], key=lambda x: -x[1].sum())
        out = pool_run(
            job,
            J,
            lambda r: (
                r["source"],
                r.get("emb", ""),
                r.get("s", ""),
                r.get("k"),
                r.get("dir"),
                {k: round(r[k], 4) for k in METRICS if k in r},
            ),
        )
        for r in out:
            if r.get("ties"):
                A.flag(
                    "matched_ties", f"{r['source']} {r.get('emb')} {r['k']} {r['dir']}: {r['ties']} tied cells taken"
                )
        write(f"approx_{a.domain}.json", results=out, metrics=list(mets))
    elif a.cmd == "matched":
        out = pool_run(
            job,
            sorted(matched_jobs(a.domain), key=lambda x: -x[1].sum()),
            lambda r: (r["of"], r["emb"], r["k"], r["dir"], r["rep"]),
        )
        write(f"approx_matched_{a.domain}.json", results=out)
    elif a.cmd == "oa":
        J, diag = oa_jobs(a.domain)
        out = pool_run(
            job,
            sorted(J, key=lambda x: -x[1].sum()),
            lambda r: (r["k"], r["dir"], r["rep"], round(r.get("M1", float("nan")), 4)),
        )
        write(f"approx_oa_{a.domain}.json", results=out, fit=diag)
    elif a.cmd in ("sa", "cat"):
        if a.cmd == "sa":
            J, fn, name, info = sa_jobs(a.domain, "main"), sa_job, f"approx_sa_{a.domain}.json", None
        else:
            J, info = [], []
            for c in CATS11:
                j_, i_ = cat_jobs(c)
                J += j_
                info += i_
            fn, name = cat_job, "approx_cat.json"
        out = pool_run(fn, sorted(J, key=lambda x: -x[1].sum()), lambda r: ())
        if REDUCED:
            A.flag("reduced_fits", f"{len(REDUCED)} models fitted without degenerate rows and columns: {REDUCED}")
        write(name, results=out, contexts=info, reduced_fits=REDUCED)
    elif a.cmd == "cat_k1":
        write("approx_cat_k1.json", results=pool_run(cat_job, cat_k1_jobs(), lambda r: ()))
    elif a.cmd == "dom_r1":
        out = pool_run(
            dom_r1_job,
            sorted(dom_r1_jobs(a.domain), key=lambda x: -x[1].sum()),
            lambda r: (r["source"], r["k"], r["dir"], round(r.get("M1", float("nan")), 4)),
        )
        write(f"approx_dom_r1_{a.domain}.json", results=out, reduced_fits=REDUCED)
    elif a.cmd == "judge_oa":
        judge_oa(a.domain)
    elif a.cmd == "judge_sa":
        judge_sa(a.domain)
    elif a.cmd == "judge_sa_conf":
        judge_sa_conf(a.domain)
    elif a.cmd == "judge_cat":
        judge_cat()
    elif a.cmd == "example":
        example()
    elif a.cmd == "exact":
        exact_counts(a.domain)
    else:
        judge(a.domain)
