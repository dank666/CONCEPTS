"""The data figures of the paper (Figs. 2-4) and of Online Appendix P: paper/figures/{dose,boundary,behavior,scale}.{pdf,png}.

Drawn at the size they are printed (LNCS text width, 4.8 inches) with LaTeX text. Colours: raters orange, probes and
models blue, noise grey. Reads only data/results.

    python figures.py [dose] [boundary] [behavior] [scale]
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"
OUT = ROOT / "paper" / "figures"
DOMS = ("Animals", "Artifacts")
WIDTH = 4.8
MODEL, RATER, ALT = "#257de0", "#e76624", "#00a888"
NOISE, INK, MUTED, GRID, SHADE = "#8c8c8c", "#222222", "#666666", "#e6e6e6", "#f3f3f3"
RAMP = ("#0f4a96", "#257de0", "#84b9f3")
MATH_SIZES = "".join(rf"\DeclareMathSizes{{{z}}}{{{z}}}{{6}}{{6}}" for z in ("6", "6.5", "7", "8", "8.5", "9"))


def setup():
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.size": 8,
            "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{amsmath}" + MATH_SIZES,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.6,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "legend.handletextpad": 0.4,
            "legend.borderaxespad": 0.3,
            "legend.labelspacing": 0.3,
            "figure.constrained_layout.use": True,
            "figure.constrained_layout.h_pad": 0.02,
            "figure.constrained_layout.w_pad": 0.02,
        }
    )


def grid(ax, axis="both"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf", "and .png")


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def dose():
    """Figure 2: expected identical concepts under independent noise (Proposition 1) against the cell error rate.

    One line per R1; open circles are simulations, diamonds the real second rater group (0 drawn at the bottom row),
    the dashed line the median critical error rate e_c, the blue bar the range of the probes' error rates.
    """
    floor, logmin = 1e-6, 1e-4
    S = load("survival")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.05), sharey=True)
    for ax, dom in zip(axes, DOMS):
        rows = S["curve"][dom]
        ec = float(np.median([r["cell_err_at_s_c"] for r in rows]))
        ax.axvspan(ec, 0.4, color=SHADE, lw=0, zorder=0)
        ax.axvline(ec, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.text(ec * 1.07, 3e4, rf"$e_c={ec:.3f}$".replace("0.", "."), fontsize=7, color=MUTED, va="center")
        for r in rows:
            y = np.asarray(r["expected"], float)
            keep = y >= logmin * 0.8
            ax.plot(np.asarray(r["cell_err"])[keep], y[keep], color=NOISE, lw=0.7, alpha=0.85, zorder=3)
        for s in ("1", "0.5", "0.25", "0.1"):
            for r, c in zip(S["raters"][f"{dom}|{s}"], rows):
                if r["sim_mean"] >= logmin:
                    ax.scatter(
                        np.interp(float(s), c["s"], c["cell_err"]),
                        r["sim_mean"],
                        s=9,
                        facecolor="white",
                        edgecolor=NOISE,
                        lw=0.6,
                        zorder=4,
                    )
        ax.scatter(
            [r["pair_cell_err"] for r in rows],
            [r["pair_identical"] if r["pair_identical"] > 0 else floor for r in rows],
            marker="D",
            s=16,
            color=RATER,
            edgecolor="white",
            lw=0.5,
            zorder=6,
        )
        pr = [
            r["cell_err"]
            for r in load(f"approx_{dom}")["results"]
            if r["source"] == "probe" and r["variant"] == "matched"
        ]
        ax.plot([min(pr), max(pr)], [floor, floor], color=MODEL, lw=2.4, solid_capstyle="butt", zorder=5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.004, 0.4)
        ax.set_ylim(floor / 2.5, 3e5)
        ax.set_xticks([0.01, 0.03, 0.1, 0.3])
        ax.set_xticklabels(["0.01", "0.03", "0.1", "0.3"])
        ax.set_yticks([floor, 1e-4, 1e-2, 1, 1e2, 1e4])
        ax.set_yticklabels(["0", "$10^{-4}$", "$10^{-2}$", "$1$", "$10^{2}$", "$10^{4}$"])
        ax.minorticks_off()
        ax.axhline(np.sqrt(floor * logmin) * 0.9, color="white", lw=2.6, zorder=2)
        grid(ax, "y")
        ax.set_title(dom, loc="left")
        ax.set_xlabel("cell error rate")
    axes[0].set_ylabel("identical concepts")
    h = [
        plt.Line2D(
            [], [], color=NOISE, lw=0.7, marker="o", ms=3, mfc="white", mec=NOISE, mew=0.6, label="independent noise"
        ),
        plt.Line2D([], [], marker="D", ls="", ms=3.6, color=RATER, mec="white", mew=0.5, label=r"raters ($R_2$)"),
        plt.Line2D([], [], color=MODEL, lw=2.4, label="probes"),
    ]
    axes[0].legend(handles=h, loc="lower left", bbox_to_anchor=(0, 0.2))
    fig.get_layout_engine().set(wspace=0.02)
    save(fig, "dose")


def boundary():
    """Figure 3: the BM ratio of raters to object x attribute noise against the closed-form headroom H and against Delta.

    Each point is a context: whole domains, 50 or 25 sampled objects, and category matrices. The Spearman correlation is
    computed on the 96 registered contexts (the subsamples and the four new category matrices).
    """
    ex = load("m1_boundary_explain")["results"]
    sub = load("m1_boundary_sub")["results"]
    c4 = load("m1_boundary_cat4")["results"]
    groups = [
        ("all objects", [r for r in ex if not r["src"].startswith("cat")], RAMP[0], "o", True),
        ("50 objects", [r for r in sub if r["n_sub"] == 50], RAMP[1], "s", True),
        ("25 objects", [r for r in sub if r["n_sub"] == 25], RAMP[2], "D", True),
        ("category contexts", [r for r in ex if r["src"].startswith("cat")] + c4, NOISE, "^", False),
    ]
    for _, v, _, _, _ in groups:
        for r in v:
            assert np.isfinite([r["ratio"], r["H_closed"], r["delta"]]).all()
    reg = sub + c4
    assert len(reg) == 96, len(reg)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.95), sharey=True)
    for ax, key, lab in (
        (axes[0], "H_closed", r"headroom $\hat H$ (nats)"),
        (axes[1], "delta", r"$\Delta$: fewer fragments than noise (nats)"),
    ):
        ax.axhline(1, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for name, v, col, mk, filled in groups[::-1]:
            kw = (
                dict(facecolor=col, edgecolor="white", lw=0.3)
                if filled
                else dict(facecolor="none", edgecolor=col, lw=0.5)
            )
            ax.scatter(
                [r[key] for r in v],
                [r["ratio"] for r in v],
                s=9 if mk != "D" else 7,
                marker=mk,
                zorder=3,
                label=name,
                **kw,
            )
        rho = spearmanr([r[key] for r in reg], [r["ratio"] for r in reg])[0]
        ax.text(
            0.97, 0.05, rf"$\rho_s={rho:.2f}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=MUTED
        )
        ax.set_xlabel(lab)
        grid(ax, "y")
    axes[1].set_xticks([0, 0.5, 1])
    axes[0].set_ylabel(r"$\mathrm{BM}$ ratio, raters / noise")
    hs, ls = axes[0].get_legend_handles_labels()
    axes[0].legend(hs[::-1], ls[::-1], loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    fig.get_layout_engine().set(wspace=0.02)
    save(fig, "boundary")


def behavior():
    """Figure 4: (a) BM of the model with itself across phrasings and with R2; (b) the self-readout pi_self against the
    number of extra training objects.

    (a) Bars are the median over the six models, whiskers their range; the orange line is raters against raters and the
    dashed grey line the probes trained on R1 against R2. (b) Probes trained on phrasing 1 and evaluated on phrasings 2-4;
    lines are the median over the six models, bands their range (name blue, neutral sentence teal), on a square-root
    axis; the dashed grey line is the question with the objects of the norms alone. The points at 0 and at all extra
    objects are the registered probes, those at 100, 300 and 600 the post hoc learning curve.
    """
    err = dict(fmt="none", ecolor="#3a3a3a", elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3)
    fams = (("name_mean", "name", MODEL), ("neutral_mean", "neutral", ALT))

    def bar(ax, x, v, color, w):
        m = np.median(v)
        ax.bar(x, m, w, color=color, lw=0, zorder=2)
        ax.errorbar(x, m, yerr=[[m - v.min()], [v.max() - m]], **err)

    def hline(ax, x0, x1, y, **kw):
        ax.plot([x0, x1], [y, y], solid_capstyle="butt", dash_capstyle="butt", zorder=4, **kw)

    def curve(dom):
        pts = load(f"behavior_posthoc_curve_{dom}")["curve"]["points"]
        sizes = sorted({p["n_extra"] for p in pts})
        out = {}
        for fam, _, _ in fams:
            Y = np.array(
                [
                    [
                        next(p["X_self"] for p in pts if p["fam"] == fam and p["n_extra"] == n and p["model"] == m)
                        for n in sizes
                    ]
                    for m in sorted({p["model"] for p in pts})
                ]
            )
            assert Y.shape == (6, len(sizes)), (dom, fam, Y.shape)
            out[fam] = Y
        pr = load(f"behavior_posthoc_paired_{dom}")["paired"]["per_model"]
        task = np.array([pr[m]["task_last"]["v1_0"] for m in pr])
        assert len(task) == 6
        return np.array(sizes), out, task

    fig, (a, b1, b2) = plt.subplots(1, 3, figsize=(WIDTH, 1.85), gridspec_kw=dict(width_ratios=(1.12, 1, 1)))
    fig.get_layout_engine().set(wspace=0.04)
    ta, la = [], []
    for i, (dom, b) in enumerate(zip(DOMS, (b1, b2))):
        J = load(f"behavior_gpu_judge_{dom}")
        pm, human = J["registered"]["per_model"], J["human_M1_median"]
        assert len(pm) == 6, sorted(pm)
        A = load(f"approx_{dom}")["results"]
        probe = float(
            np.median(
                [
                    np.median(
                        [r["M1"] for r in A if r["source"] == "probe" and r["variant"] == "matched" and r["emb"] == e]
                    )
                    for e in ("qwen2.5-3b", "mistral-7b-v0.1", "olmo-2-1124-7b")
                ]
            )
        )

        def col(k, pm=pm):
            return np.array([pm[m][k] for m in sorted(pm)])

        x, d = 3.75 * i, 1.25
        bar(a, x, col("raters_median"), MODEL, 0.8)
        bar(a, x + d, col("beh_vs_human"), MODEL, 0.8)
        hline(a, x - 0.55, x + d + 0.55, human, color=RATER, lw=1.1)
        hline(a, x + d - 0.55, x + d + 0.55, probe, color=NOISE, lw=0.9, ls=(0, (2.2, 1.4)))
        ta += [x, x + d]
        la += ["self", r"vs.\ $R_2$"]
        a.text(x + d / 2, -0.17, dom, transform=a.get_xaxis_transform(), ha="center", va="top")
        if i == 0:
            a.text(x + d + 0.75, human, "raters", color=RATER, fontsize=6.5, va="center")
            a.text(x + d + 0.75, probe, "probes", color=MUTED, fontsize=6.5, va="center")
        sizes, Y, task = curve(dom)
        xs = np.sqrt(sizes)
        b.axhline(100 * np.median(task), color=NOISE, lw=0.8, ls=(0, (2.2, 1.4)), zorder=1)
        for fam, lab, c in fams:
            v = 100 * Y[fam]
            b.fill_between(xs, v.min(0), v.max(0), color=c, alpha=0.16, lw=0, zorder=2)
            b.plot(xs, np.median(v, 0), color=c, lw=1.1, marker="o", ms=2.4, zorder=3, label=lab)
        b.set_xticks(np.sqrt([0, 100, 300, 600, 1000]), ["0", "100", "300", "600", "1000"])
        b.set_xlim(-1, np.sqrt(sizes.max()) + 1)
        b.set_ylim(20, 100)
        b.set_yticks([25, 50, 75, 100])
        b.text(
            0.04, 0.97, dom, transform=b.transAxes, ha="left", va="top", fontsize=7.5
        )  # domain name inside the panel; the top is the title of (b)
        b.text(0.5, 100 * np.median(task) + 1.5, "question", color=MUTED, fontsize=6.5, va="bottom")
        grid(b, "y")
        if i == 1:
            b.tick_params(labelleft=False)
    a.set_xticks(ta, la)
    a.set_xlim(-0.65, 5.65)
    a.set_ylim(0, 0.565)
    a.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    a.spines["left"].set_bounds(0, 0.5)
    a.set_title(r"(a) agreement, $\mathrm{BM}$", loc="left")
    grid(a, "y")
    a.tick_params(axis="x", length=0)
    b1.set_title(r"(b) self-readout, $\pi_{\mathrm{self}}$ (\%)", loc="left", x=-0.08)
    b1.legend(loc="lower right", handlelength=1.2, fontsize=6.5)
    fig.supxlabel("extra training objects", x=0.69, fontsize=7, y=0.01)
    save(fig, "behavior")


# parameters in billions (model cards); Qwen3.6-27B at its nominal size
PARAMS = {
    "qwen2.5-3b": 3.09,
    "qwen2.5-7b": 7.62,
    "mistral-7b": 7.24,
    "olmo-2-7b": 7.30,
    "gemma-7b": 8.54,
    "qwen3.6-27b": 27.0,
}


def scale():
    """Online Appendix P: self-agreement, agreement of the answers with R2 and pi_self (neutral sentence with extra
    objects) of the six models against their number of parameters. Filled: Animals; open: Artifacts; orange lines:
    raters against raters (solid: Animals, dashed: Artifacts)."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.75))
    panels = (
        ("raters_median", r"(a) self-agreement, $\mathrm{BM}$"),
        ("beh_vs_human", r"(b) answers vs.\ $R_2$, $\mathrm{BM}$"),
        ("neuA", r"(c) $\pi_{\mathrm{self}}$, neutral$^+$ (\%)"),
    )
    mark = {"Animals": dict(marker="o", mfc=MODEL), "Artifacts": dict(marker="o", mfc="white")}
    for dom in DOMS:
        J = load(f"behavior_gpu_judge_{dom}")
        pm, human = J["registered"]["per_model"], J["human_M1_median"]
        assert set(pm) == set(PARAMS), sorted(pm)
        ms = sorted(pm, key=PARAMS.get)
        x = np.array([PARAMS[m] for m in ms])
        for ax, (k, title) in zip(axes, panels):
            y = np.array([pm[m][k] for m in ms]) * (100 if k == "neuA" else 1)
            ax.plot(x, y, ls="none", ms=3.2, mec=MODEL, mew=0.8, zorder=3, label=dom, **mark[dom])
            if k != "neuA":
                ax.axhline(human, color=RATER, lw=0.8, ls="-" if dom == "Animals" else (0, (2.2, 1.4)), zorder=1)
            ax.set_title(title, loc="left", fontsize=7.5)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([3, 7, 27], ["3", "7", "27"])
        ax.minorticks_off()
        ax.set_xlim(2.5, 33)
        grid(ax, "y")
    axes[0].set_ylim(0.15, 0.55)
    axes[1].set_ylim(0.1, 0.4)
    axes[2].set_ylim(50, 100)
    axes[0].text(2.7, 0.372, "raters", color=RATER, fontsize=6.5, va="bottom")
    axes[2].legend(loc="lower right", handlelength=0.8, fontsize=6.5)
    fig.supxlabel("parameters (billions, log scale)", fontsize=7)
    save(fig, "scale")


if __name__ == "__main__":
    setup()
    for name in sys.argv[1:] or ["dose", "boundary", "behavior", "scale"]:
        {"dose": dose, "boundary": boundary, "behavior": behavior, "scale": scale}[name]()
