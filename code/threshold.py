"""Sensitivity of the extracted lattice to the threshold kappa applied to the probe probabilities."""

import argparse
import json
import pathlib
import re
from multiprocessing import Pool

import numpy as np

from fca import concepts

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBES = ROOT / "data" / "probes"
OUT = ROOT / "data" / "results" / "threshold.json"
GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def to_extents(B):
    out = []
    for j in range(B.shape[1]):
        e = 0
        for g in np.flatnonzero(B[:, j]):
            e |= 1 << int(g)
        out.append(e)
    return out


def main_settings():
    """Settings of the main analysis, without the robustness variants."""
    keep = []
    for f in sorted(PROBES.glob("*.npz")):
        if re.search(r"_(disamb|noamb|truth\d)$", f.stem):
            continue
        keep.append(f.stem)
    return keep


def is_concept(a, b, ext, n):
    """Whether (extent, intent) is a concept of the context."""
    e = (1 << n) - 1
    m = 0
    for j, x in enumerate(ext):
        if b >> j & 1:
            e &= x
        if a & x == a:
            m |= 1 << j
    return e == a and m == b


def one(I, C_true, Ih, cap):
    n = I.shape[0]
    tp = int((I & Ih).sum())
    fp = int((~I & Ih).sum())
    fn = int((I & ~Ih).sum())
    r = {"density": float(Ih.mean()), "cell_f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0}
    ext = to_extents(Ih)
    r["hits_nontrivial"] = sum(1 for a, b in C_true if a and b and is_concept(a, b, ext, n))
    C = concepts(ext, n, cap=cap)
    r.update(concepts_hat=None if C is None else len(C), truncated=C is None)
    if C is not None:
        assert r["hits_nontrivial"] == sum(1 for a, b in C_true & C if a and b)
    return r


def run_setting(args):
    name, grid, cap = args
    z = np.load(PROBES / f"{name}.npz", allow_pickle=True)
    P, I = z["P"], z["I"].astype(bool)
    n = I.shape[0]
    C_true = concepts(to_extents(I), n)
    res = {"name": name, "concepts_true": len(C_true), "true_density": float(I.mean()), "grid": {}, "density_match": []}
    for k in grid:
        res["grid"][f"{k:g}"] = [one(I, C_true, P[s] >= k, cap) for s in range(len(P))]
    for s in range(len(P)):
        kd = float(np.quantile(P[s], 1 - P[s].mean()))
        res["density_match"].append({"kappa": kd, **one(I, C_true, P[s] >= kd, cap)})
    return res


def summarize(res):
    m = lambda xs: None if any(x is None for x in xs) else float(np.mean(xs))
    out = {}
    for k, rs in res["grid"].items():
        out[k] = {f: m([r[f] for r in rs]) for f in ["concepts_hat", "hits_nontrivial", "cell_f1", "density"]}
    dm = res["density_match"]
    out["density_match"] = {
        f: m([r[f] for r in dm]) for f in ["kappa", "concepts_hat", "hits_nontrivial", "cell_f1", "density"]
    }
    return out


def plot(results, out_png):
    import matplotlib
    import matplotlib.ticker

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in ["PingFang SC", "Heiti SC", "Arial Unicode MS"]:
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    by = {r["name"]: r for r in results}
    doms = [("Animals", "Animals"), ("Artifacts", "Artifacts")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), sharex=True)
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    for i, (D, dn) in enumerate(doms):
        sel = [n for n in PLOT_SETTINGS if f"{D}_{n[0]}" in by]
        for j, (key, ylab) in enumerate(
            [
                ("concepts_hat", "concepts extracted / concepts of the true lattice (log scale)"),
                ("hits_nontrivial", "non-trivial true concepts reproduced"),
            ]
        ):
            ax = axes[i, j]
            for c, (tag, lab, mk) in zip(colors, sel):
                r = by[f"{D}_{tag}"]
                s = summarize(r)
                ks = [k for k in r["grid"] if s[k][key] is not None]
                ys = [s[k][key] / (r["concepts_true"] if key == "concepts_hat" else 1) for k in ks]
                ax.plot(
                    [float(k) for k in ks],
                    ys,
                    color=c,
                    lw=2,
                    marker=mk,
                    ms=7,
                    mec="white",
                    mew=1.2,
                    label=lab,
                    zorder=3,
                )
            if key == "concepts_hat":
                ax.set_yscale("log")
                ax.set_ylim(0.007, 40)
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
                ax.axhline(1, color="#999999", lw=1.2, ls="--", zorder=1)
            else:
                ax.set_ylim(-0.15, 2.6)
            ax.axvline(0.5, color="#cccccc", lw=1, zorder=0)
            ax.grid(True, color="#e8e8e8", lw=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"{dn} · {ylab}", fontsize=11)
            if i == 1:
                ax.set_xlabel("threshold κ (Ĩ = [P ≥ κ])")
    axes[1, 1].legend(loc="upper right", fontsize=9, frameon=False)
    fig.suptitle(
        "Sensitivity of the extracted lattice to the threshold κ (target: unanimous; mean over three seeds; missing points exceed the limit of 300,000 concepts)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=200)
    print(f"wrote {out_png}")


PLOT_SETTINGS = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "settings", nargs="*", help="settings (file names in data/probes without .npz); default: all main settings"
    )
    ap.add_argument("--grid", default=",".join(f"{k:g}" for k in GRID))
    ap.add_argument("--cap", type=int, default=300000, help="record None when more concepts than this are extracted")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--plot", action="store_true", help="only plot from an existing threshold.json")
    ap.add_argument(
        "--plot_settings",
        nargs="*",
        default=[],
        help="settings to plot, as 'setting without the domain prefix=label', at most four, e.g. 'qwen2.5-3b_L12=Qwen 3B layer 12 · LR'",
    )
    a = ap.parse_args()
    if a.plot:
        for spec, mk in zip(a.plot_settings, "os^D"):
            tag, lab = spec.split("=", 1)
            PLOT_SETTINGS.append((tag, lab, mk))
        plot(json.load(open(OUT))["results"], ROOT / "docs" / "figures" / "threshold.png")
        return
    grid = [float(x) for x in a.grid.split(",")]
    names = a.settings or main_settings()
    old = {r["name"]: r for r in json.load(open(OUT))["results"]} if OUT.exists() else {}
    with Pool(a.jobs) as pool:
        for r in pool.imap_unordered(run_setting, [(nm, grid, a.cap) for nm in names]):
            old[r["name"]] = r
            s = summarize(r)
            fmt = lambda x: (
                "> cap"
                if x["concepts_hat"] is None
                else f"{x['concepts_hat'] / r['concepts_true']:.2f}×/{x['hits_nontrivial']:.1f}"
            )
            line = "  ".join(f"{k}:{fmt(s[k])}" for k in r["grid"])
            dm = s["density_match"]
            print(f"{r['name']:38s} {line}  | density-matched κ={dm['kappa']:.2f}: {fmt(dm)}", flush=True)
    res = sorted(old.values(), key=lambda r: r["name"])
    OUT.write_text(
        json.dumps({"grid": grid, "cap": a.cap, "results": res}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"wrote {OUT} ({len(res)} settings)")


if __name__ == "__main__":
    main()
