"""Proposition 1: the expected number of identical concepts under independent cell errors, in closed form.

    python exact.py [enum] [raters] [full] [sim] [curve] [size] [mono]

enum checks the closed form against exhaustive enumeration on small random contexts; raters, full and sim evaluate it
on the norms at the raters' error rates and compare it with simulation; curve and size give the critical error rate e_c.
"""

import json
import sys
from fractions import Fraction as Fr

import numpy as np

import raters as rating

out = {}


def closed(A, B, p, n, m):
    r = Fr(1)
    for g in A:
        for j in B:
            r *= p[g][j]
    for j in set(range(m)) - set(B):
        x = Fr(1)
        for g in A:
            x *= p[g][j]
        r *= 1 - x
    for g in set(range(n)) - set(A):
        x = Fr(1)
        for j in B:
            x *= p[g][j]
        r *= 1 - x
    return r


def concept_set(X, n, m):
    """All concepts by exhaustive enumeration over object subsets (independent of fca.py)."""
    o = set()
    for s in range(1 << n):
        b = (1 << m) - 1
        for g in range(n):
            if s >> g & 1:
                b &= X[g]
        a = sum(1 << g for g in range(n) if X[g] & b == b)
        o.add((a, b))
    return o


def enum():
    rng = np.random.default_rng(11)
    tot = viol = cmp_ = neq = 0
    for n, m, reps in ((2, 3, 60), (3, 3, 60), (3, 4, 12)):
        for _ in range(reps):
            I = rng.random((n, m)) < rng.choice([0.35, 0.5, 0.7])
            q = [[Fr(int(rng.integers(0, 11)), 10) for _ in range(m)] for _ in range(n)]
            p = [[1 - q[g][j] if I[g, j] else q[g][j] for j in range(m)] for g in range(n)]
            pr = {}
            for bits in range(1 << (n * m)):
                X = tuple((bits >> (g * m)) & ((1 << m) - 1) for g in range(n))
                w = Fr(1)
                for g in range(n):
                    for j in range(m):
                        w *= p[g][j] if X[g] >> j & 1 else 1 - p[g][j]
                    if not w:
                        break
                if w:
                    for c in concept_set(X, n, m):
                        pr[c] = pr.get(c, 0) + w
            rowsI = tuple(int(sum(1 << j for j in range(m) if I[g, j])) for g in range(n))
            CI = concept_set(rowsI, n, m)
            for a in range(1 << n):
                for b in range(1 << m):
                    A, B = [g for g in range(n) if a >> g & 1], [j for j in range(m) if b >> j & 1]
                    v = closed(A, B, p, n, m)
                    cmp_ += 1
                    neq += v != pr.get((a, b), 0)
                    if (a, b) in CI:
                        bd = Fr(1)
                        for g in A:
                            for j in B:
                                bd *= 1 - q[g][j]
                        tot += 1
                        viol += pr.get((a, b), 0) > bd
    print(
        f"enumeration: closed form against exhaustive count for {cmp_} pairs (A,B), {neq} unequal; {tot} true concepts, {viol} above the product bound"
    )
    assert neq == 0 and viol == 0
    out["enum"] = {"pairs": cmp_, "unequal": neq, "concepts": tot, "bound_violations": viol}


def unpack(L, n, m):
    """Bit-mask concepts to boolean extent and intent matrices."""
    L = list(L)
    nb, mb = (n + 7) // 8, (m + 7) // 8
    E = np.unpackbits(
        np.frombuffer(b"".join(int(a).to_bytes(nb, "little") for a, _ in L), np.uint8).reshape(-1, nb),
        axis=1,
        bitorder="little",
    )[:, :n]
    B = np.unpackbits(
        np.frombuffer(b"".join(int(b).to_bytes(mb, "little") for _, b in L), np.uint8).reshape(-1, mb),
        axis=1,
        bitorder="little",
    )[:, :m]
    return E.astype(bool), B.astype(bool)


def expected(T, L, fn, fp, P=None, EB=None):
    """Closed form, product bound and rectangle-and-outside-columns term, summed over the concepts."""
    n, m = T.shape
    E, B = unpack(L, n, m) if EB is None else EB
    k = int(np.argmax(E.sum(1) * B.sum(1)))
    assert T[np.ix_(E[k], B[k])].all() and not T[np.ix_(E[k], ~B[k])].all(0).any(), "bit order is wrong"
    p = np.where(T, 1 - fn, fp) if P is None else P
    lp = np.where(p > 0, np.log(np.where(p > 0, p, 1)), -1e6)
    full = rect = cols = 0.0
    for s in range(0, len(E), 20000):
        e, b = E[s : s + 20000].astype(float), B[s : s + 20000].astype(float)
        c = e @ lp
        r = b @ lp.T
        R = (c * b).sum(1)
        out_c = np.where(b > 0, 0, np.log1p(-np.minimum(np.exp(np.minimum(c, 0)), 1 - 1e-15))).sum(1)
        out_r = np.where(e > 0, 0, np.log1p(-np.minimum(np.exp(np.minimum(r, 0)), 1 - 1e-15))).sum(1)
        rect += np.exp(R).sum()
        cols += np.exp(R + out_c).sum()
        full += np.exp(R + out_c + out_r).sum()
    return float(full), float(rect), float(cols)


def raters():
    S = rating.load_res("scale")["results"]
    res = {}
    for dom in rating.DOMS:
        R, _ = rating.load(dom)
        n = R.shape[1]
        pre = []
        for k in range(3):
            for d in range(2):
                p, q = rating.SPLIT3[k] if d == 0 else rating.SPLIT3[k][::-1]
                T, B = R[list(p)].all(0), R[list(q)].all(0)
                L = rating.lat(T)
                LB = rating.lat(B)
                fn = (T & ~B).sum(0) / np.maximum(T.sum(0), 1)
                fp = (~T & B).sum(0) / np.maximum((~T).sum(0), 1)
                pre.append((k, d, T, B, L, LB, fn, fp))
        for sc in (1, 0.5, 0.25, 0.1):
            rows = []
            for k, d, T, B, L, LB, fn, fp in pre:
                f, r, c = expected(T, L, fn * sc, fp * sc)
                sim = [
                    x["ab"]["exact"]
                    for x in S
                    if x["dom"] == dom and x["k"] == k and x["dir"] == d and x["scale"] == sc and not x["drop"]
                ]
                row = {
                    "k": k,
                    "dir": d,
                    "n_concepts": len(L),
                    "closed": f,
                    "product": r,
                    "rect_cols": c,
                    "sim_mean": float(np.mean(sim)),
                    "sim_n": len(sim),
                    "miss_rate": float((T & ~B).sum() / T.sum()) * sc,
                }
                if sc == 1:
                    E, Bm = unpack(L, n, T.shape[1])
                    Z = (~B).astype(float)
                    row["rect_kept_real"] = int((((E.astype(float) @ Z) * Bm).sum(1) == 0).sum())
                    row["exact_real"] = len(L & LB)
                rows.append(row)
            res[f"{dom}|{sc}"] = rows
            g = lambda key: [x[key] for x in rows]
            print(
                dom,
                f"s={sc}",
                "expected identical concepts (closed form, six directions)",
                [float(f"{v:.3g}") for v in g("closed")],
                "mean",
                f"{np.mean(g('closed')):.3g}",
                "| sum of product bounds",
                [float(f"{v:.3g}") for v in g("product")],
                "| simulated mean",
                [round(v, 2) for v in g("sim_mean")],
                "assignments",
                g("sim_n"),
                "| overall simulated mean",
                round(float(np.mean(g("sim_mean"))), 3),
            )
            if sc == 1:
                print(
                    "   miss rate",
                    [round(v, 3) for v in g("miss_rate")],
                    "rectangles actually intact",
                    g("rect_kept_real"),
                    "identical concepts actually observed",
                    g("exact_real"),
                )
    out["raters"] = res


SGRID = np.round(np.geomspace(0.01, 2, 31), 5)


def p_scaled(T, fn, fp, sc):
    """Probability that a cell is 1 when the attribute-wise error rates are scaled by s."""
    return np.where(T, 1 - np.minimum(fn * sc, 1), np.minimum(fp * sc, 1))


def e_scaled(T, EB, fn, fp, sc):
    return expected(T, None, None, None, P=p_scaled(T, fn, fp, sc), EB=EB)[0]


def s_crit(T, EB, fn, fp, lo=1e-3, hi=20.0):
    """Critical scale s_c: the smallest s at which the expected number of identical concepts falls to 1 (bisection)."""
    if not len(EB[0]):
        return None
    if e_scaled(T, EB, fn, fp, hi) >= 1:
        return hi
    if e_scaled(T, EB, fn, fp, lo) < 1:
        return lo
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if e_scaled(T, EB, fn, fp, mid) >= 1 else (lo, mid)
    return float(np.sqrt(lo * hi))


def cell_err(T, fn, fp, sc):
    return float(np.where(T, np.minimum(fn * sc, 1), np.minimum(fp * sc, 1)).mean())


def curve():
    """Expected identical concepts as a function of s, the critical scale s_c and its cell error rate e_c."""
    res = {}
    for dom in rating.DOMS:
        rows = []
        for k, d, T, B in pairs(dom):
            L = rating.lat(T)
            EB = unpack(L, *T.shape)
            fn, fp = rates(T, B)
            e = [e_scaled(T, EB, fn, fp, sc) for sc in SGRID]
            assert all(e[i] >= e[i + 1] - 1e-9 * max(e[i], 1e-300) for i in range(len(e) - 1)), (
                "expectation does not decrease monotonically in s"
            )
            sc_ = s_crit(T, EB, fn, fp)
            rows.append(
                {
                    "k": k,
                    "dir": d,
                    "n_concepts": len(L),
                    "s": SGRID.tolist(),
                    "cell_err": [cell_err(T, fn, fp, x) for x in SGRID],
                    "expected": e,
                    "s_c": sc_,
                    "cell_err_at_s_c": cell_err(T, fn, fp, sc_),
                    "pair_cell_err": float((T != B).mean()),
                    "pair_identical": len(L & rating.lat(B)),
                }
            )
            print(
                dom,
                k,
                d,
                "concepts",
                len(L),
                "s_c",
                f"{sc_:.3f}",
                "corresponding cell error rate",
                f"{rows[-1]['cell_err_at_s_c']:.4f}",
                "raters",
                f"{rows[-1]['pair_cell_err']:.3f}",
                flush=True,
            )
        res[dom] = rows
        print(
            dom,
            "median s_c",
            f"{np.median([r['s_c'] for r in rows]):.3f}",
            "median corresponding cell error rate",
            f"{np.median([r['cell_err_at_s_c'] for r in rows]):.4f}",
        )
    out["curve"] = res


SIZES = [4, 6, 8, 12, 16, 24, 32, 48, 64]


def size():
    """s_c on random attribute subsets of R1 of growing size, with the identical concepts of the real rater groups."""
    res = {}
    for dom in rating.DOMS:
        rows = []
        for k, d, T, B in pairs(dom):
            if d:
                continue
            m = T.shape[1]
            rng = np.random.default_rng([11, k, m])
            for sz in SIZES + [m]:
                for r in range(3 if sz < m else 1):
                    c = np.sort(rng.choice(m, sz, replace=False)) if sz < m else np.arange(m)
                    Tc, Bc = T[:, c], B[:, c]
                    L, LB = rating.lat(Tc), rating.lat(Bc)
                    fn, fp = rates(Tc, Bc)
                    EB = unpack(L, *Tc.shape)
                    sc_ = s_crit(Tc, EB, fn, fp)
                    rows.append(
                        {
                            "k": k,
                            "size": sz,
                            "rep": r,
                            "n_concepts": len(L),
                            "s_c": sc_,
                            "e_at_1": e_scaled(Tc, EB, fn, fp, 1.0),
                            "pair_cell_err": float((Tc != Bc).mean()),
                            "pair_identical": len(L & LB),
                            "pair_share": len(L & LB) / max(len(L), 1),
                        }
                    )
            print(
                dom,
                k,
                [
                    (x["size"], round(x["s_c"], 3), round(x["e_at_1"], 3), x["pair_identical"], x["n_concepts"])
                    for x in rows
                    if x["k"] == k and x["rep"] == 0
                ],
                flush=True,
            )
        res[dom] = rows
    out["size"] = res


def mono():
    """Check that E(s) decreases monotonically on the grid and that s_c lies in the interval of the first crossing."""
    G = np.geomspace(0.01, 20, 81)
    res = {}
    for dom in rating.DOMS:
        rows = []
        for k, d, T, B in pairs(dom):
            if d:
                continue
            m = T.shape[1]
            rng = np.random.default_rng([11, k, m])
            for sz in SIZES + [m]:
                for r in range(3 if sz < m else 1):
                    c = np.sort(rng.choice(m, sz, replace=False)) if sz < m else np.arange(m)
                    Tc, Bc = T[:, c], B[:, c]
                    L = rating.lat(Tc)
                    EB = unpack(L, *Tc.shape)
                    fn, fp = rates(Tc, Bc)
                    assert len(EB[0]), (dom, k, sz, r)
                    e = np.array([e_scaled(Tc, EB, fn, fp, x) for x in G])
                    sc_ = s_crit(Tc, EB, fn, fp)
                    up = [float(G[i + 1]) for i in range(len(e) - 1) if e[i + 1] > e[i] * (1 + 1e-9)]
                    flips = int((np.diff((e >= 1).astype(int)) != 0).sum())
                    j = int(np.argmax(e < 1)) if (e < 1).any() else None
                    inside = j is not None and j > 0 and G[j - 1] <= sc_ <= G[j]
                    rows.append(
                        {
                            "k": k,
                            "size": sz,
                            "rep": r,
                            "full": sz == m,
                            "s_c": sc_,
                            "monotone": not up,
                            "first_rise": up[0] if up else None,
                            "sign_changes": flips,
                            "s_c_in_first_crossing": bool(inside),
                        }
                    )
        res[dom] = rows
        nm = [x for x in rows if not x["monotone"]]
        print(
            dom,
            "contexts",
            len(rows),
            "not monotone",
            len(nm),
            " (full contexts",
            sum(x["full"] for x in nm),
            ") earliest rise",
            min((x["first_rise"] for x in nm), default=None),
            "sign changes",
            sorted({x["sign_changes"] for x in rows}),
            "s_c lies in the interval of the first crossing",
            sum(x["s_c_in_first_crossing"] for x in rows),
            flush=True,
        )
    out["mono"] = res


def pairs(dom):
    R, _ = rating.load(dom)
    for k in range(3):
        for d in range(2):
            p, q = rating.SPLIT3[k] if d == 0 else rating.SPLIT3[k][::-1]
            yield k, d, R[list(p)].all(0), R[list(q)].all(0)


def rates(T, B):
    return (T & ~B).sum(0) / np.maximum(T.sum(0), 1), (~T & B).sum(0) / np.maximum((~T).sum(0), 1)


def full():
    res = {}
    for dom in rating.DOMS:
        rows = []
        for k, d, T, B in pairs(dom):
            n, m = T.shape
            L = rating.lat(T)
            fn, fp = rates(T, B)
            E, Bm = unpack(L, n, m)
            f, rect, cols = expected(T, L, fn, fp)
            f2, _, rws = expected(T.T, {(b, a) for a, b in L}, np.zeros(0), np.zeros(0), P=np.where(T, 1 - fn, fp).T)
            assert abs(f - f2) <= 1e-9 * max(f, 1e-300) + 1e-12, (f, f2)
            fc = B.all(0) & ~T.all(0)
            zero = int((~Bm[:, fc]).any(1).sum()) if fc.any() else 0
            keep = ((E.astype(float) @ (~B).astype(float)) * Bm).sum(1) == 0
            kill = int((~Bm[keep][:, fc]).any(1).sum()) if fc.any() else 0
            c = ~(T.all(0) | B.all(0) | ~T.any(0) | ~B.any(0))
            Tc, Bc = T[:, c], B[:, c]
            Lc, LBc = rating.lat(Tc), rating.lat(Bc)
            fnc, fpc = rates(Tc, Bc)
            g, rg, _ = expected(Tc, Lc, fnc, fpc)
            rows.append(
                {
                    "k": k,
                    "dir": d,
                    "rect": rect,
                    "rect_cols": cols,
                    "rect_rows": rws,
                    "closed": f,
                    "n_concepts": len(L),
                    "n_full_cols_fp1": int(fc.sum()),
                    "n_prob_zero": zero,
                    "rect_kept_real": int(keep.sum()),
                    "kept_killed_by_full_cols": kill,
                    "clean_n_cols": int(c.sum()),
                    "clean_closed": g,
                    "clean_rect": rg,
                    "clean_exact_real": len(Lc & LBc),
                    "clean_n_concepts": len(Lc),
                }
            )
            r_ = rows[-1]
            print(
                dom,
                k,
                d,
                "rectangle / x outside columns / x outside rows / all",
                [float(f"{v:.3g}") for v in (rect, cols, rws, f)],
                "columns with fp = 1",
                r_["n_full_cols_fp1"],
                "concepts with probability exactly 0",
                f"{zero}/{len(L)}",
                "intact rectangles destroyed by all-1 columns",
                f"{kill}/{int(keep.sum())}",
                "| without all-1 / all-0 columns: columns",
                r_["clean_n_cols"],
                "closed form",
                f"{g:.3g}",
                "rectangles",
                f"{rg:.3g}",
                "identical (observed)",
                r_["clean_exact_real"],
            )
        res[dom] = rows
        v = [x["clean_closed"] for x in rows]
        print(
            dom,
            "mean of the closed form without all-1 / all-0 columns",
            f"{np.mean(v):.3g}",
            "range",
            f"{min(v):.2g}–{max(v):.3g}",
        )
    out["full"] = res


def sim(plan=((1, 200), (0.5, 200), (0.1, 40)), seed=5, key="sim", doms=None):
    res = {}
    for dom in doms or rating.DOMS:
        for sc, reps in plan:
            mean, var, cl, n_any = [], [], [], 0
            for k, d, T, B in pairs(dom):
                n, m = T.shape
                L = rating.lat(T)
                fn, fp = rates(T, B)
                E, Bm = unpack(L, n, m)
                E32, B32 = E.astype(np.float32), Bm.astype(np.float32)
                rng = np.random.default_rng([seed, k, d, int(sc * 100), n])
                cnt = []
                ext, itt = E.sum(1), Bm.sum(1)
                ok0 = (ext > 0) & (itt > 0)
                for _ in range(reps):
                    X = np.where(rng.random((n, m)) < np.where(T, fn, fp) * sc, ~T, T)
                    Z = (~X).astype(np.float32)
                    hit = 0
                    for a in range(0, len(E), 30000):
                        C = E32[a : a + 30000] @ Z
                        b = Bm[a : a + 30000]
                        ok = ok0[a : a + 30000] & ~((C > 0.5) & b).any(1) & ~((C < 0.5) & ~b).any(1)
                        j = np.flatnonzero(ok)
                        if len(j):
                            D = B32[a + j] @ Z.T
                            hit += int((~((D < 0.5) & ~E[a + j]).any(1)).sum())
                    cnt.append(hit)
                f, _, _ = expected(T, L, fn * sc, fp * sc)
                mean.append(np.mean(cnt))
                var.append(np.var(cnt, ddof=1) / reps)
                cl.append(f)
                n_any += sum(c > 0 for c in cnt)
            z = (np.mean(mean) - np.mean(cl)) / max(np.sqrt(np.sum(var)) / 6, 1e-12) if np.sum(var) > 0 else None
            res[f"{dom}|{sc}"] = {
                "reps_per_assignment": reps,
                "sim_mean": float(np.mean(mean)),
                "closed_mean": float(np.mean(cl)),
                "z": None if z is None else float(z),
                "share_runs_with_any": n_any / (6 * reps),
                "per_assignment": [[float(a), float(b)] for a, b in zip(mean, cl)],
            }
            print(
                dom,
                f"s={sc}",
                "simulation",
                f"{np.mean(mean):.4g}",
                "closed form",
                f"{np.mean(cl):.4g}",
                "z",
                z if z is None else round(float(z), 2),
                "share of runs with at least one identical concept",
                round(n_any / (6 * reps), 3),
                " (per direction",
                reps,
                " runs)",
                flush=True,
            )
    out[key] = res


if __name__ == "__main__":
    for w in sys.argv[1:] or ["enum", "raters", "full", "sim", "curve", "size", "mono"]:
        print("\n==", w)
        {"enum": enum, "raters": raters, "full": full, "sim": sim, "curve": curve, "size": size, "mono": mono}[w]()
    f = rating.RES / "survival.json"
    out = {**(json.loads(f.read_text()) if f.exists() else {}), **out}
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("wrote", f.name)
