"""Probes on embeddings and the lattice of the probed context against the rater lattice.

Cross-fitted logistic-regression probes (C chosen by nested cross-validation) or the LDA probe with a midpoint
threshold, followed by exact concept enumeration, identical concepts and the retention probability of each true concept.
"""

import argparse
import collections
import csv
import json
import math
import pathlib
import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from fca import concepts

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "processed" / "leuven_domain_long.csv"
NAME_FIX = {
    "adder": "viper",
    "hazelworm": "slow worm",
    "kanarie": "canary",
    "meikever": "cockchafer",
    "kip": "chicken",
    "vlo": "flea",
    "kanon": "cannon",
    "brommer": "moped",
    "luchtballon": "hot air balloon",
    "zeppelin": "zeppelin",
}
DROP = {"camion", "koevoet"}
NL_FIX = {"libel (langpootmug)": "libel"}


def dutch_name(nl):
    return NL_FIX.get(nl, nl)


AMBIGUOUS = {
    "vleermuis": ("bat (animal)", "verb bat; a bat for ball games"),
    "vlieg": ("housefly", "verb fly"),
    "zwaluw": ("barn swallow", "verb swallow"),
    "rog": ("ray (fish)", "light (radiation)"),
    "tong": ("sole (fish)", "sole of a shoe or foot; adjective sole"),
    "eend": ("duck (bird)", "verb duck (to dodge)"),
    "kraai": ("crow (bird)", "verb crow (to call, to boast)"),
    "python": ("python (snake)", "the programming language Python"),
    "muis": ("mouse (animal)", "computer mouse"),
    "krekel": ("cricket (insect)", "cricket (the sport)"),
    "schaaf": ("hand plane", "aeroplane; plane (surface)"),
    "knuppel": ("wooden club", "club (association); club (bat)"),
    "boog": ("bow (weapon)", "verb bow; a bow (knot)"),
    "topje": ("tank top", "top (upper part)"),
    "waterpas": ("spirit level", "level (degree, layer)"),
    "vijl": ("metal file", "file (document); verb file"),
    "zaag": ("handsaw", "past tense of see"),
    "weegschaal": ("weighing scales", "scale (measure, musical scale, fish scale)"),
    "spijker": ("nail (hardware)", "fingernail"),
    "orgel": ("pipe organ", "organ (body part)"),
    "glas": ("drinking glass", "glass (the material)"),
    "das": ("necktie", "verb tie; a tie (draw)"),
    "triangel": ("triangle (instrument)", "triangle (shape)"),
    "koets": ("horse-drawn carriage", "carriage (railway car, pram)"),
    "bord": ("dinner plate", "plate (home plate); board"),
    "fluit": ("recorder (instrument)", "tape recorder"),
}


def load_domain(path, domain, names="orig"):
    """Domain matrix of the norms; with names='disamb' the ambiguous English names are replaced."""
    votes = {}
    names_ = {}
    feats = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["category"] != domain or r["exemplar_nl"] in DROP:
            continue
        votes[(r["exemplar_nl"], r["feature_nl"])] = int(r["votes"])
        names_[r["exemplar_nl"]] = english_name(r["exemplar_nl"], r["exemplar_en"], names)
        feats[r["feature_nl"]] = r["feature_en"] or r["feature_nl"]
    ex = sorted(names_)
    fs = sorted(feats)
    V = np.array([[votes[(e, f)] for f in fs] for e in ex], dtype=int)
    return ex, [names_[e] for e in ex], fs, [feats[f] for f in fs], V


def english_name(nl, en, names="orig"):
    """English name given to the model: NAME_FIX applied, ambiguous names replaced with names='disamb'."""
    if names == "disamb" and nl in AMBIGUOUS:
        return AMBIGUOUS[nl][0]
    return NAME_FIX.get(nl, en).strip()


def embed(spec, words, exemplars_nl):
    kind, arg = spec.split(":", 1)
    if kind == "spacy":
        import spacy

        nlp = spacy.load(arg, exclude=["parser", "ner", "tagger", "lemmatizer", "attribute_ruler", "senter"])
        return np.array([nlp(w).vector for w in words])
    if kind == "npz":
        path, _, layer = arg.partition("@")
        z = np.load(path, allow_pickle=True)
        idx = {k: i for i, k in enumerate(z["exemplar_nl"])}
        X = z["X"] if not layer else z["X_layers"][int(layer)].astype(np.float32)
        if "names" in z.files and str(z["names"]) == "nl":
            bad = [
                (str(z["exemplar_input"][idx[e]]), e)
                for e in exemplars_nl
                if str(z["exemplar_input"][idx[e]]) != dutch_name(e)
            ]
            if bad:
                raise ValueError(f"the input names of {path} are not the original Dutch names, e.g. {bad[:3]}")
        elif "exemplar_en" in z.files:
            got = [str(z["exemplar_en"][idx[e]]) for e in exemplars_nl]
            bad = [(g, w) for g, w in zip(got, words) if g != w]
            if bad:
                raise ValueError(
                    f"the English names of {path} do not match the current setting, e.g. {bad[:3]}; "
                    f"the renamed analysis needs embeddings extracted with --names disamb"
                )
        return X[[idx[e] for e in exemplars_nl]]
    raise ValueError(spec)


C_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]


def _probe_one(Xs, y, seed, C, folds, inner):
    """Cross-fitting for one attribute; with C='cv' C is chosen by inner cross-validation inside each training fold."""
    n = len(y)
    p = np.zeros(n)
    chosen = []
    k = min(folds, y.sum(), n - y.sum())
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in skf.split(Xs, y):
        if C == "cv":
            ki = min(inner, y[tr].sum(), len(tr) - y[tr].sum())
            if ki < 2:
                p[te] = (y[tr].sum() + 0.5) / (len(tr) + 1)
                continue
            clf = LogisticRegressionCV(
                Cs=C_GRID,
                l1_ratios=(0,),
                scoring="neg_log_loss",
                max_iter=5000,
                cv=StratifiedKFold(ki, shuffle=True, random_state=seed + 7919),
                use_legacy_attributes=False,
            )
            clf.fit(Xs[tr], y[tr])
            chosen.append(float(np.ravel(clf.C_)[0]))
        else:
            clf = LogisticRegression(C=C, max_iter=5000).fit(Xs[tr], y[tr])
        p[te] = clf.predict_proba(Xs[te])[:, 1]
    return p, chosen


def _lw_lowrank(Z):
    """Low-rank Ledoit-Wolf shrinkage computed from the n x n Gram matrix, as sklearn's ledoit_wolf."""
    n, d = Z.shape
    Zc = Z - Z.mean(0)
    G = Zc @ Zc.T
    tr = np.trace(G) / n
    mu = tr / d
    delta_ = np.sum(G**2) / n**2
    beta = (np.sum(np.diag(G) ** 2) / n - delta_) / (d * n)
    delta = (delta_ - 2.0 * mu * tr + d * mu**2) / d
    beta = min(beta, delta)
    s = 0.0 if (beta == 0 or d == 1) else beta / delta
    return Zc, s, mu


def _lda_fit(X, y):
    """LDA probe with Ledoit-Wolf shrinkage and a midpoint threshold, solved with the Woodbury identity."""
    pos, neg = X[y == 1], X[y == 0]
    Zp, sp, mp = _lw_lowrank(pos)
    Zn, sn, mn = _lw_lowrank(neg)
    U = np.vstack([np.sqrt((1 - sp) / len(pos)) * Zp, np.sqrt((1 - sn) / len(neg)) * Zn])
    c = sp * mp + sn * mn + 1e-5
    diff = pos.mean(0) - neg.mean(0)
    d = (diff - U.T @ np.linalg.solve(c * np.eye(len(U)) + U @ U.T, U @ diff)) / c
    d /= np.linalg.norm(d)
    return d, ((pos @ d).mean() + (neg @ d).mean()) / 2


def _fit_alpha(z, y):
    """Temperature alpha of P = sigmoid(alpha z) by maximum likelihood."""
    clf = LogisticRegression(fit_intercept=False, C=1e6, max_iter=5000).fit(z[:, None], y)
    return max(float(clf.coef_[0, 0]), 0.0)


def _probe_one_lda(X, y, seed, folds, inner):
    """Cross-fitting of the LDA probe for one attribute; alpha estimated inside each training fold."""
    n = len(y)
    p = np.zeros(n)
    alphas = []
    k = min(folds, y.sum(), n - y.sum())
    for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(X, y):
        ytr = y[tr]
        ki = min(inner, ytr.sum(), len(tr) - ytr.sum())
        if ki < 2:
            p[te] = (ytr.sum() + 0.5) / (len(tr) + 1)
            continue
        z_in = np.zeros(len(tr))
        for itr, iva in StratifiedKFold(ki, shuffle=True, random_state=seed + 7919).split(X[tr], ytr):
            d, tau = _lda_fit(X[tr][itr], ytr[itr])
            z_in[iva] = X[tr][iva] @ d - tau
        alpha = _fit_alpha(z_in, ytr)
        d, tau = _lda_fit(X[tr], ytr)
        p[te] = 1 / (1 + np.exp(-alpha * (X[te] @ d - tau)))
        alphas.append(alpha)
    return p, alphas


def probe_probs(X, I, seed=0, C=1.0, folds=5, inner=4, n_jobs=-1, probe="logreg"):
    """Out-of-sample probabilities P (n x m), one probe per attribute."""
    n, m = I.shape
    y_all = I.astype(int)
    degen = np.minimum(y_all.sum(0), n - y_all.sum(0)) < 2
    fit = [j for j in range(m) if not degen[j]]
    if probe == "lda":
        X = np.asarray(X, dtype=np.float64)
        out = Parallel(n_jobs=n_jobs)(delayed(_probe_one_lda)(X, y_all[:, j], seed + j, folds, inner) for j in fit)
    else:
        Xs = StandardScaler().fit_transform(X)
        out = Parallel(n_jobs=n_jobs)(delayed(_probe_one)(Xs, y_all[:, j], seed + j, C, folds, inner) for j in fit)
    P = np.zeros((n, m))
    for j, (p, _) in zip(fit, out):
        P[:, j] = p
    for j in np.flatnonzero(degen):
        P[:, j] = (y_all[:, j].sum() - y_all[:, j] + 0.5) / n
    return P, [c for _, cs in out for c in cs]


def probe_quality(P, I):
    """Cell-level probe quality: error rate, F1, ECE, log-loss, Brier score and mean q."""
    p = np.clip(P, 1e-6, 1 - 1e-6)
    return {
        **cell_metrics(I, P >= 0.5),
        "ece": ece(P, I),
        "log_loss": float(-(I * np.log(p) + (~I) * np.log(1 - p)).mean()),
        "brier": float(((P - I) ** 2).mean()),
        "mean_q": float(np.minimum(P, 1 - P).mean()),
    }


def c_summary(cs):
    """Distribution of the C values chosen by nested cross-validation."""
    if not cs:
        return None
    vals, cnt = np.unique(cs, return_counts=True)
    return {"median": float(np.median(cs)), "counts": {f"{v:g}": int(c) for v, c in zip(vals, cnt)}}


def ece(P, I, bins=10):
    p, y = P.ravel(), I.ravel()
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        if sel.any():
            e += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return e


def to_extents(B):
    n, m = B.shape
    out = []
    for j in range(m):
        e = 0
        for g in np.flatnonzero(B[:, j]):
            e |= 1 << int(g)
        out.append(e)
    return out


def rect_cells(a, b, n, m):
    gs = [g for g in range(n) if a >> g & 1]
    ms = [j for j in range(m) if b >> j & 1]
    return gs, ms


def ft_fixed_points(Y, tau, valid=None, s_obj=2, s_att=2, max_iter=30):
    """Fault-tolerant closure on a real-valued matrix: alternate thresholded means between objects and attributes."""
    n, m = Y.shape
    W = np.ones_like(Y, dtype=bool) if valid is None else valid
    Yw = np.where(W, Y, 0.0)

    def col_mean(A):
        cnt = W[A].sum(0)
        return np.where(cnt > 0, Yw[A].sum(0) / np.maximum(cnt, 1), -np.inf)

    def row_mean(B):
        cnt = W[:, B].sum(1)
        return np.where(cnt > 0, Yw[:, B].sum(1) / np.maximum(cnt, 1), -np.inf)

    seeds = [np.eye(n, dtype=bool)[g] for g in range(n)]
    seeds += [(Y[:, j] >= tau) for j in range(m)]
    found = set()
    for A in seeds:
        if not A.any():
            continue
        for _ in range(max_iter):
            B = col_mean(A) >= tau
            if not B.any():
                break
            A2 = row_mean(B) >= tau
            if not A2.any() or (A2 == A).all():
                A = A2
                break
            A = A2
        if A.any():
            B = col_mean(A) >= tau
            if A.sum() >= s_obj and B.sum() >= s_att:
                found.add((A.tobytes(), B.tobytes()))
    rects = [(np.frombuffer(a, dtype=bool), np.frombuffer(b, dtype=bool)) for a, b in found]
    return rects


def union_of_rects(rects, n, m):
    K = np.zeros((n, m), dtype=bool)
    for A, B in rects:
        K[np.ix_(A, B)] = True
    return K


def masks_from(Cset, n, m):
    """Concepts to boolean extent and intent matrices."""
    C = list(Cset)
    A = np.array([[(a >> g) & 1 for g in range(n)] for a, _ in C], dtype=bool)
    B = np.array([[(b >> j) & 1 for j in range(m)] for _, b in C], dtype=bool)
    return C, A, B


def survival_prob_exact(I, q, A, B):
    """Probability that a true concept is still a concept of the observed context under independent flips."""
    p1 = np.where(I, 1 - q, q)
    l1 = np.log(np.clip(p1, 1e-300, 1))
    out = np.empty(len(A))
    for k in range(len(A)):
        a, b = A[k], B[k]
        inside = l1[np.ix_(a, b)].sum()
        col_all1 = np.exp(l1[a].sum(0))[~b]
        row_all1 = np.exp(l1[:, b].sum(1))[~a]
        out[k] = math.exp(
            inside + np.log1p(-np.clip(col_all1, 0, 1 - 1e-15)).sum() + np.log1p(-np.clip(row_all1, 0, 1 - 1e-15)).sum()
        )
    return out


def best_jaccard(Atrue, Ahat, max_block=5e7):
    """Best Jaccard of each true extent over the observed extents, computed in blocks."""
    T = Atrue.astype(np.float32)
    H = Ahat.astype(np.float32)
    st = T.sum(1)
    sh = H.sum(1)
    chunk = max(1, int(max_block // max(len(H), 1)))
    best = np.zeros(len(T))
    for i in range(0, len(T), chunk):
        inter = T[i : i + chunk] @ H.T
        union = st[i : i + chunk, None] + sh[None, :] - inter
        best[i : i + chunk] = (inter / np.maximum(union, 1)).max(1)
    return best


def auc(scores, labels):
    scores = np.asarray(scores)
    labels = np.asarray(labels, dtype=bool)
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def lattice_metrics(C_true, C_hat):
    """Identical concepts with (hits) and without (hits_nontrivial) the two trivial concepts."""
    inter = C_true & C_hat
    return {
        "concepts_true": len(C_true),
        "concepts_hat": len(C_hat),
        "hits": len(inter),
        "hits_nontrivial": sum(1 for a, b in inter if a and b),
        "exact_recall": len(inter) / len(C_true),
        "exact_precision": len(inter) / len(C_hat) if C_hat else 0.0,
    }


def cell_metrics(I, Ih):
    """Cell F1 of the positive class and the macro F1 over both classes."""
    tp = int((I & Ih).sum())
    fp = int((~I & Ih).sum())
    fn = int((I & ~Ih).sum())
    tn = int((~I & ~Ih).sum())
    f1_pos = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1_neg = 2 * tn / (2 * tn + fp + fn) if tn else 0.0
    return {"cell_error": float((I != Ih).mean()), "cell_f1": f1_pos, "cell_f1_macro": (f1_pos + f1_neg) / 2}


def truth_context(args):
    """True context (votes >= truth_votes) on the attributes whose support at attr_votes lies in [smin, n - smin]."""
    ex, words, fs, fnames, V = load_domain(args.data, args.domain, getattr(args, "names", "orig"))
    n = len(ex)
    sup = (V >= args.attr_votes).sum(0)
    keep = (sup >= args.smin) & (sup <= n - args.smin)
    if getattr(args, "exclude_ambiguous", False):
        rows = [i for i, e in enumerate(ex) if e not in AMBIGUOUS]
        ex, words, V = [ex[i] for i in rows], [words[i] for i in rows], V[rows]
    return ex, words, (V >= args.truth_votes)[:, keep], V[:, keep]


def scan(args):
    """Probe quality only, layer by layer and for each C."""
    ex, words, I, _ = truth_context(args)
    res = {
        "domain": args.domain,
        "emb": args.emb,
        "n_objects": len(ex),
        "n_attrs": I.shape[1],
        "truth": f"votes >= {args.truth_votes}",
        "seeds": args.seeds,
        "layers": {},
    }
    for layer in args.scan_layers:
        X = embed(f"{args.emb}@{layer}", words, ex)
        res["layers"][str(layer)] = {}
        for C in args.scan_C:
            per_seed = []
            for seed in range(args.seeds):
                P, cs = probe_probs(X, I, seed=seed, C=C)
                per_seed.append({**probe_quality(P, I), "C_chosen": c_summary(cs)})
            mean = {k: float(np.mean([s[k] for s in per_seed])) for k in per_seed[0] if k != "C_chosen"}
            res["layers"][str(layer)][str(C)] = {"mean": mean, "runs": per_seed}
            print(
                f"layer {layer:>2}  C {C!s:>6}  " + "  ".join(f"{k} {v:.4f}" for k, v in mean.items()),
                file=sys.stderr,
                flush=True,
            )
    return res


def run(args):
    ex, words, I, Vk = truth_context(args)
    n, m = I.shape
    unsure = (Vk >= 1) & (Vk <= 3)
    certain = ~unsure
    X = embed(args.emb, words, ex)

    res = {
        "domain": args.domain,
        "emb": args.emb,
        "n_objects": n,
        "n_attrs": m,
        "probe": args.probe,
        "C": args.C if args.probe == "logreg" else None,
        "truth": f"votes >= {args.truth_votes}",
        "attr_votes": args.attr_votes,
        "degenerate_attrs": int((np.minimum(I.sum(0), n - I.sum(0)) < 2).sum()),
        "unsure_cell_share": float(unsure.mean()),
        "vote_shares": {str(v): float((Vk == v).mean()) for v in range(5)},
    }
    C_true = concepts(to_extents(I), n, cap=args.cap)
    if C_true is None:
        sys.exit(f"the true lattice has more than cap = {args.cap} concepts; stopping")
    res["concepts_true"] = len(C_true)

    runs, Ps, Cs = [], [], []
    for seed in range(args.seeds):
        P, cs = probe_probs(X, I, seed=seed, C=args.C, probe=args.probe)
        Ps.append(P)
        Cs.append(cs)
        q = np.minimum(P, 1 - P)
        Ih = P >= 0.5
        pq = probe_quality(P, I)
        r = {"seed": seed, "ece": pq["ece"], "mean_q": pq["mean_q"], "log_loss": pq["log_loss"], "brier": pq["brier"]}
        if args.probe == "lda":
            r["alpha"] = {"median": float(np.median(cs)), "min": float(np.min(cs)), "max": float(np.max(cs))}
        else:
            r["C_chosen"] = c_summary(cs)
        r["naive_cells"] = cell_metrics(I, Ih)
        r["probe_certain_cells"] = probe_quality(P[certain], I[certain])
        r["by_votes"] = {
            str(v): {
                "cells": int((Vk == v).sum()),
                "mean_P": float(P[Vk == v].mean()),
                "share_pred_1": float(Ih[Vk == v].mean()),
            }
            for v in range(5)
        }
        Ih_f = np.where(unsure, I, Ih)
        C_f = concepts(to_extents(Ih_f), n, cap=args.cap)
        r["naive_forgive_unsure"] = (
            {"concepts_hat": f"> {args.cap}"}
            if C_f is None
            else {**lattice_metrics(C_true, C_f), **cell_metrics(I, Ih_f)}
        )
        C_naive = concepts(to_extents(Ih), n, cap=args.cap)
        if C_naive is None:
            r["naive"] = {"concepts_hat": f"> {args.cap}"}
        else:
            r["naive"] = lattice_metrics(C_true, C_naive)

            logq1 = np.log(np.clip(1 - q, 1e-12, 1))
            bins = collections.defaultdict(lambda: [0, 0, 0.0])
            for a, b in C_true:
                gs, ms = rect_cells(a, b, n, m)
                area = len(gs) * len(ms)
                if area == 0:
                    continue
                bound = math.exp(logq1[np.ix_(gs, ms)].sum())
                key = min(int(math.log2(area)), 9)
                bins[key][0] += 1
                bins[key][1] += (a, b) in C_naive
                bins[key][2] += bound
            Ct, At, Bt = masks_from(C_true, n, m)
            area = At.sum(1) * Bt.sum(1)
            ok = area > 0
            ps = survival_prob_exact(I, q, At[ok], Bt[ok])
            Cn, An, Bn = masks_from(C_naive, n, m)
            bj = best_jaccard(At[ok], An)
            keys = np.minimum(np.log2(area[ok]).astype(int), 9)
            for k in sorted(bins):
                sel = keys == k
                bins[k] += [float(ps[sel].mean()), float(bj[sel].mean()), float((bj[sel] >= 0.8).mean())]
            r["prop1"] = {
                f"area 2^{k}": {
                    "n": v[0],
                    "survived": v[1] / v[0],
                    "bound_mean": v[2] / v[0],
                    "exact_prob_mean": v[3],
                    "best_jaccard_mean": v[4],
                    "share_jaccard_ge_0.8": v[5],
                }
                for k, v in sorted(bins.items())
            }
            r["predicted_survivors_exact"] = float(ps.sum())
            r["actual_survivors"] = int(sum((c in C_naive) for c, o in zip(Ct, ok) if o))

            logP = np.log(np.clip(P, 1e-12, 1))
            rho_sum, rect_true, is_true = 0.0, 0, 0
            rhos, labs, cls = [], [], []
            for a, b in C_naive:
                gs, ms = rect_cells(a, b, n, m)
                if not gs or not ms:
                    continue
                cell = np.ix_(gs, ms)
                rho = math.exp(logP[cell].sum())
                lab = bool(I[cell].all())
                rho_sum += rho
                rect_true += lab
                is_true += (a, b) in C_true
                rhos.append(rho)
                labs.append(lab)
                cls.append("votes4" if (Vk[cell] == 4).all() else ("zero" if (Vk[cell] == 0).any() else "ambiguous"))
            cls = np.array(cls)
            rhos = np.array(rhos)
            sel = cls != "ambiguous"
            r["diagnostic"] = {
                "naive_concepts": len(rhos),
                "sum_rho": rho_sum,
                "rect_all_true": rect_true,
                "true_concepts_in_naive": is_true,
                "auc_rho_for_rect_true": auc(rhos, labs),
                "rect_votes4": int((cls == "votes4").sum()),
                "rect_has_zero": int((cls == "zero").sum()),
                "rect_ambiguous": int((cls == "ambiguous").sum()),
                "auc_rho_votes4_vs_zero": auc(rhos[sel], cls[sel] == "votes4"),
            }

        q_cap = args.q_cap
        valid = q <= q_cap
        Z = (Ih.astype(float) - q) / (1 - 2 * np.minimum(q, q_cap))
        inputs = {"debiased_Z": (Z, valid), "hard_labels": (Ih.astype(float), None), "soft_P": (P, None)}
        r["recovery"] = {}
        for name, (Y, W) in inputs.items():
            for tau in args.taus:
                rects = ft_fixed_points(Y, tau, W, s_obj=args.s_obj, s_att=args.s_att)
                K = union_of_rects(rects, n, m)
                Ch = concepts(to_extents(K), n, cap=args.cap)
                entry = {"rects": len(rects), **cell_metrics(I, K)}
                entry.update({"concepts_hat": f"> {args.cap}"} if Ch is None else lattice_metrics(C_true, Ch))
                r["recovery"][f"{name} tau={tau}"] = entry
        runs.append(r)
        print(json.dumps(r, ensure_ascii=False), file=sys.stderr)
    res["runs"] = runs
    if args.save_probes:
        save_probes(args.save_probes, np.stack(Ps), Cs, I, Vk, ex, words, args)
    return res


def save_probes(name, Ps, Cs, I, V, ex, words, args):
    """Save probe probabilities, the true context and the votes to data/probes/<name>.npz."""
    d = ROOT / "data" / "probes"
    d.mkdir(exist_ok=True)
    np.savez_compressed(
        d / f"{name}.npz",
        P=Ps.astype(np.float64),
        I=I,
        V=V,
        exemplar_nl=np.array(ex),
        exemplar_en=np.array(words),
        C_or_alpha=np.array(Cs, dtype=float),
        emb=args.emb,
        probe=args.probe,
        truth_votes=args.truth_votes,
    )


def c_arg(s):
    return s if s == "cv" else float(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--domain", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument(
        "--truth_votes", type=int, default=4, help="target: a cell is 1 if at least this many raters said yes"
    )
    ap.add_argument(
        "--attr_votes",
        type=int,
        default=4,
        help="votes needed for a cell to count towards the support of an attribute when selecting attributes (independent of the target)",
    )
    ap.add_argument("--smin", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--C",
        type=c_arg,
        default="cv",
        help='regularisation strength; default "cv": C chosen by nested cross-validation',
    )
    ap.add_argument(
        "--probe",
        choices=["logreg", "lda"],
        default="logreg",
        help="logreg: L2 logistic regression (default); lda: the LDA probe with a midpoint threshold of Xiong",
    )
    ap.add_argument(
        "--scan_layers",
        type=int,
        nargs="+",
        default=None,
        help="with a layer list, only scan probes layer by layer (--emb must be npz:path without @layer)",
    )
    ap.add_argument("--scan_C", type=c_arg, nargs="+", default=C_GRID + ["cv"])
    ap.add_argument("--q_cap", type=float, default=0.4)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.6, 0.7, 0.8])
    ap.add_argument("--s_obj", type=int, default=2)
    ap.add_argument("--s_att", type=int, default=2)
    ap.add_argument("--cap", type=int, default=3_000_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save_probes", default=None, help="save probe probabilities to data/probes/<name>.npz")
    ap.add_argument(
        "--names",
        choices=["orig", "disamb"],
        default="orig",
        help="disamb: ambiguous English names replaced (AMBIGUOUS); npz embeddings must be extracted with the same names",
    )
    ap.add_argument(
        "--exclude_ambiguous", action="store_true", help="drop the objects with ambiguous English names (AMBIGUOUS)"
    )
    args = ap.parse_args()
    res = scan(args) if args.scan_layers else run(args)
    if args.out:
        json.dump(res, open(args.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
