"""Probes on the small contexts, with attributes selected on R1 alone (run after categories.py probs).

For each context, embedding and assignment: the within-fold AUC against R1, the cell error and the density-matched
cell F1 against R1 and R2, next to the F1 of the raters R1 against R2; the same for probes on shuffled embeddings.
Writes data/results/small_ctx_check.json.
"""

import json

import numpy as np
from sklearn.metrics import roc_auc_score

import categories
import probes
import raters
from rater_checks import infold

KD = [(k, d) for k in range(3) for d in range(2)]
CONTEXTS = categories.CATS + raters.DOMS
EMBS = {c: ["gemma-7b", "mistral-7b-v0.1", "olmo-2-1124-7b", "qwen2.5-3b", "spacy"] for c in categories.CATS}
EMBS |= {d: ["gemma-7b"] for d in raters.DOMS}


def f1(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def pooled(Y, P):
    return np.mean([roc_auc_score(Y[:, j], P[:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)])


def main():
    out = {}
    count = {"auc": [0, 0], "f1": [0, 0], "T1auc": [0, 0], "T1f1": [0, 0]}
    for c in CONTEXTS:
        R, _, _ = categories.context(c)
        n = R.shape[1]
        folds = [probes.make_split(n, f)[0] for f in categories.FOLDS]
        assert sorted(np.concatenate(folds)) == list(range(n))
        AB = {}
        for i, d in KD:
            x, y = raters.SPLIT3[i] if d == 0 else raters.SPLIT3[i][::-1]
            cols = categories.select_cols(R, x, c)
            AB[i, d] = (R[list(x)].all(0)[:, cols], R[list(y)].all(0)[:, cols])
        zero = []
        for A, _ in AB.values():
            P0 = np.zeros(A.shape)
            for T in folds:
                P0[T] = A[np.setdiff1d(np.arange(n), T)].mean(0)
            zero.append((infold(P0, A, folds), pooled(A, P0)))
        out[f"zero|{c}"] = [float(v) for v in np.median(zero, 0)]
        for e in EMBS[c]:
            keep = {}
            for kind in ("real", "shuffle"):
                z = np.load(raters.RES / f"small_ctx_P_{c}_{e}_{kind}.npz", allow_pickle=True)
                rows = []
                for (i, d), (A, B) in AB.items():
                    P = z[f"Pm{i}{d}"]
                    half, dens = categories.threshold(P, "half", A.mean()), categories.threshold(P, "dens", A.mean())
                    rows.append(
                        (
                            infold(P, A, folds),
                            pooled(A, P),
                            (half != A).mean(),
                            (half.all(0) | ~half.any(0)).mean(),
                            f1(dens, A),
                            f1(dens, B),
                            f1(A, B),
                            f1(dens, B) < f1(A, B),
                            (A != B).mean(),
                        )
                    )
                rows = np.array(rows, float)
                keep[kind] = rows
                out[f"probe|{c}|{e}|{kind}"] = {
                    "median": [float(v) for v in np.median(rows, 0)],
                    "f1B_below_human": int(rows[:, 7].sum()),
                }
                m = out[f"probe|{c}|{e}|{kind}"]["median"]
                print(
                    f"{c:12s} {e:16s} {kind:8s} AUC vs R1 {m[0]:.3f}  F1 vs R2 {m[5]:.3f}  raters {m[6]:.3f}  below raters {int(rows[:, 7].sum())}/6"
                )
            for key, col in (("auc", 0), ("f1", 5)):
                wins = int((keep["real"][:, col] > keep["shuffle"][:, col]).sum())
                count[key][0] += wins
                count[key][1] += 6
                if c not in raters.DOMS:
                    count["T1" + key][0] += wins
                    count["T1" + key][1] += 6
    out["real_gt_shuffle"] = count
    print("real above shuffled:", count)
    (raters.RES / "small_ctx_check.json").write_text(json.dumps(out, indent=1))
    print("wrote small_ctx_check.json")


if __name__ == "__main__":
    main()
