"""The numbers of the paper and its online appendix, as LaTeX macros: paper/paper_tables.tex.

Only summarises the result files in data/results; nothing is refitted. Missing files or non-finite values raise.
"""

import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "results"
OUT = ROOT / "paper" / "paper_tables.tex"
DOMS = ["Animals", "Artifacts"]
LLM = ["qwen2.5-3b", "mistral-7b-v0.1", "olmo-2-1124-7b"]
NAME = {
    "qwen2.5-3b": "Qwen2.5-3B",
    "mistral-7b-v0.1": "Mistral-7B",
    "olmo-2-1124-7b": "OLMo-2-7B",
    "spacy": "static (spaCy)",
    "gemma-7b": "Gemma-7B",
}


def load(name):
    d = json.loads((RES / f"{name}.json").read_text())
    return d["results"] if isinstance(d, dict) and set(d) <= {"results", "audit"} else d


def arr(v, n):
    v = np.array(v, float)
    assert len(v) == n and np.isfinite(v).all(), (len(v), n)
    return v


def d2(v):
    return f"{v:.2f}".replace("0.", ".", 1) if v < 1 else f"{v:.2f}"


def d3(v):
    return f"{v:.3f}".replace("0.", ".", 1) if v < 1 else f"{v:.3f}"


def pc(v):
    return f"{100 * v:.0f}"


def med(x):
    """Median: integers as is, halves with one decimal."""
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.1f}"


def tenpow(v, digits=0):
    m, e = f"{v:.{digits}e}".split("e")
    return f"${m}\\cdot 10^{{{int(e)}}}$"


def num(v, mean=False):
    """Three significant digits from 1 (integers with separators from 1000), two decimals from .01, else m * 10^e."""
    if v == 0:
        return "0"
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 1:
        s = f"{v:.3g}"
        return f"{float(s):g}" if "." in s or "e" in s else s
    if v >= 0.01:
        return f"{v:.2f}"
    return tenpow(v, 1 if mean else 0)


def num1(v):
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 1:
        s = f"{v:#.3g}".rstrip(".")
        return s if "e" not in s else f"{v:.0f}"
    return num(v)


def expected(v):
    return f"{v:,.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}" if v >= 0.01 else tenpow(v, 1)


def texrow(cells):
    """Cells to a LaTeX row: no leading zero on three-decimal numbers, () for [], escaped %, math minus."""
    c = [re.sub(r"(?<![\d.])0(\.\d{3})\b", r"\1", x) for x in cells]
    c = [x.replace("[", "(").replace("]", ")").replace("%", r"\%") for x in c]
    c = [re.sub(r"(^|[ (])-(?=[\d.])", r"\1$-$", x) for x in c]
    return " & ".join(c) + r" \\"


TT, MAC = {}, {}
L = load("human_ref_llm")
human = {d: [r["human"]["ab"] for r in L if r["dom"] == d and r["emb"] == "spacy"] for d in DOMS}
for d in DOMS:
    ex = [x["exact"] for x in human[d]]
    assert len(ex) == 6 and ex[0::2] == ex[1::2]
identical_raters = {d: ", ".join(str(x["exact"]) for x in human[d][::2]) for d in DOMS}

# Proposition 1 on the rater groups (Table 1 of the appendix)
SV = json.loads((RES / "survival.json").read_text())
for d in DOMS:
    x = SV["raters"][f"{d}|1"]
    assert len(x) == 6
    rows = []
    for s in (1, 0.5, 0.25, 0.1):
        cells = []
        for k in ("closed", "product"):
            v = [r[k] for r in SV["raters"][f"{d}|{s:g}"]]
            assert len(v) == 6
            m = np.mean(v)
            cells.append(f"{num1(m) if m >= 0.01 else num(m, True)} ({num1(min(v))}--{num1(max(v))})")
        rows.append(f"$s={s:g}$ & " + " & ".join(cells) + r" \\")
    rows.append("rectangles intact, real pairs & & " + ", ".join(str(r["rect_kept_real"]) for r in x) + r" \\")
    TT[f"TabProp{d}"] = rows

# exact agreement: real rater groups and independent noise
SC = load("human_ref_scale")
cols = load("human_ref_extra")["cols"]
for d in DOMS:
    err = [x["cell_err"] for x in human[d]]
    rows = [
        texrow(["real pairs, 3 splits", f"{100 * min(err):.1f}–{100 * max(err):.1f}%", identical_raters[d], "", ""]),
        texrow(
            [
                "attributes from $R_1$ (6)",
                f"{100 * min(cols[d]['A_only_err']):.1f}–{100 * max(cols[d]['A_only_err']):.1f}%",
                ", ".join(map(str, cols[d]["A_only_exact"])),
                "",
                "",
            ]
        ),
        r"\midrule",
    ]
    for s in (1, 0.5, 0.25, 0.1):
        x = [r for r in SC if r["dom"] == d and abs(r["scale"] - s) < 1e-9 and r["drop"] == 0]
        assert x and not any(r["ab"]["over_cap"] for r in x), (d, s)
        ex = [r["ab"]["exact"] for r in x]
        share = [100 * r["ab"]["exact"] / r["ab"]["n_true"] for r in x]
        closed = np.mean([r["closed"] for r in SV["raters"][f"{d}|{s:g}"]])
        rows.append(
            texrow(
                [
                    f"noise, $s={s:g}$ ({len(x)} runs)",
                    f"{100 * np.median([r['ab']['cell_err'] for r in x]):.1f}%",
                    f"{med(np.median(ex))} [{min(ex):,.0f}, {max(ex):,.0f}]",
                    f"{np.median(share):.2g}%",
                    expected(closed),
                ]
            )
        )
    TT[f"TabNoise{d}"] = rows

# graded agreement on contested cells: real, input-side and target-side controls, leave-one-rater-out AUC
for d in DOMS:
    D = load(f"explore_dconf_{d}")
    C = load(f"explore_control_{d}")
    rows = []
    for e in LLM + ["spacy"]:
        hard = {r["kind"]: r for r in D if r["emb"] == e and r["model"] == "hard"}
        assert set(hard) == {"real", "shuffle", "random", "randdir", "baserate"}
        dc = {k: float(np.mean(arr([f["dc_mid"] for f in r["folds"]], 5))) for k, r in hard.items()}

        def g(t, e=e):
            return arr(
                [
                    np.mean([r["folds"][f]["hard"]["dc_mid"] for r in C if r["emb"] == e and r["target"] == t])
                    for f in range(5)
                ],
                5,
            )

        real = g("real")
        ctrl = {t: g(t) for t in ("perm", "permcat", "cdiff", "geom")}
        above = int((real > np.max([ctrl[t] for t in ("perm", "permcat", "cdiff")], 0)).sum())
        assert abs(real.mean() - dc["real"]) < 1e-9
        loo = {k: r["loo"]["auc_P"] for k, r in hard.items()}
        rows.append(
            texrow(
                [
                    NAME[e],
                    f"{real.mean():.3f}",
                    f"{max(v for k, v in dc.items() if k != 'real'):.3f}",
                    *(f"{ctrl[t].mean():.3f}" for t in ("perm", "permcat", "cdiff")),
                    f"{above}/5",
                    f"{ctrl['geom'].mean():.3f}",
                    f"{loo['real']:.3f}",
                    f"{max(loo[k] for k in ('shuffle', 'random', 'baserate', 'randdir')):.3f}",
                ]
            )
        )
        three = hard["real"]["loo"]["auc_three"]
    rows.append(texrow(["other three raters", "", "", "", "", "", "", "", f"{three:.3f}", ""]))
    TT[f"TabGraded{d}"] = rows

# cell F1 against R2 after density matching
S = {k: v for k, v in json.loads((RES / "small_ctx_check.json").read_text()).items() if k.startswith("probe|")}
assert len(S) == 2 * (4 * 5 + 2)
M = load("human_ref_matched")
for d in DOMS:
    gem = S[f"probe|{d}|gemma-7b|real"]
    rows = [
        texrow(
            [
                "Gemma-7B, attributes from $R_1$",
                f"{S[f'probe|{d}|gemma-7b|shuffle']['median'][5]:.3f}",
                f"{gem['median'][5]:.3f}",
                f"{gem['median'][6]:.3f}",
                f"{gem['f1B_below_human']}/6",
            ]
        ),
        r"\midrule",
    ]
    for e in LLM + ["spacy"]:
        m = [r for r in M if r["dom"] == d and r["emb"] == e]
        f, h = arr([r["f1_matched_B"] for r in m], 6), arr([r["human_f1_B_to_A"] for r in m], 6)
        rows.append(
            texrow(
                [
                    f"{NAME[e]}, all-vote attributes",
                    "–",
                    f"{np.median(f):.3f}",
                    f"{np.median(h):.3f}",
                    f"{int((f < h).sum())}/6",
                ]
            )
        )
    TT[f"TabFone{d}"] = rows
TT["TabCategories"] = [
    texrow(
        [
            f"{k.split('|')[1]}, {NAME[k.split('|')[2]]}",
            f"{S[k[:-4] + 'shuffle']['median'][5]:.3f}",
            f"{S[k]['median'][5]:.3f}",
            f"{S[k]['median'][6]:.3f}",
            f"{S[k]['f1B_below_human']}/6",
        ]
    )
    for k in sorted(S, key=lambda k: (k.split("|")[1] not in DOMS, k))
    if k.endswith("|real")
]

# lattice-level measures (M1 in the result files is BM, M3 the implication Dice)
APX = [
    ("qwen2.5-3b", "Qwen2.5-3B"),
    ("mistral-7b-v0.1", "Mistral-7B"),
    ("olmo-2-1124-7b", "OLMo-2-7B"),
    ("spacy", "spaCy"),
]
for d in DOMS:
    AX = json.loads((RES / f"approx_{d}.json").read_text())
    rows_, J = AX["results"], AX["judge"]

    def sel(f, rows_=rows_):
        return [r for r in rows_ if f(r)]

    lines = []

    def add(label, v, full=False):
        def cell(k):
            x = [r[k] for r in v]
            return f"{d3(np.median(x))} ({d3(min(x))}--{d3(max(x))})" if full else d3(np.median(x))

        lines.append(f"{label} & {len(v)} & " + " & ".join(cell(k) for k in ("cell_f1", "M1", "M3")) + r" \\")

    add("second rater group", sel(lambda r: r["source"] == "human"), True)
    for s in (1.0, 0.5, 0.25, 0.1):
        add(f"noise, $s={s:g}$", sel(lambda r, s=s: r["source"] == "noise" and r["s"] == s), s == 1.0)
    lines.append(r"\midrule")
    for e, nm in APX:
        add(f"{nm} probe", sel(lambda r, e=e: r["source"] == "probe" and r["emb"] == e and r["variant"] == "matched"))
    add("LLM probes, shuffled", sel(lambda r: r["source"] == "shuffle" and r["variant"] == "matched"))
    TT[f"TabApprox{d}"] = lines
    MAC[f"Xcc{d}"] = f"{100 * J['M1']['X_chance_corrected']:.0f}\\%"
    MAC[f"Xcc{d}Mthree"] = f"{100 * J['M3']['X_chance_corrected']:.0f}\\%"
    MAC[f"Xraw{d}"] = f"{100 * J['M1']['X_raw']:.0f}\\%"
    MAC[f"KoneRatio{d}"] = f"{J['M1']['K1_median_ratio']:.2f}"
    TT[f"TabCrit{d}"] = [
        f"{m} & {J[m]['K1_above_all_noise']} & {J[m]['K1_median_ratio']:.2f} & {J[m]['K2_pairs']} & "
        f"{'yes' if J[m]['K3a'] else 'no'} & {'yes' if J[m]['K3b'] else 'no'} & {'\\textbf{yes}' if J[m]['pass'] else 'no'}"
        + r" \\"
        for m in ("M1", "M2", "M3", "M4")
        if m in J
    ]

    # critical error rate e_c (Proposition 1) against the raters' and the probes' error rates
    C = SV["curve"][d]
    ec = [r["cell_err_at_s_c"] for r in C]
    pe = [r["pair_cell_err"] for r in C]
    pr = [r["cell_err"] for r in sel(lambda r: r["source"] == "probe" and r["variant"] == "matched")]
    MAC[f"Ec{d}"] = d3(np.median(ec))
    MAC[f"EcRange{d}"] = f"{d3(min(ec))}--{d3(max(ec))}"
    MAC[f"RaterErr{d}"] = f"{d3(min(pe))}--{d3(max(pe))}"
    MAC[f"RaterOverEc{d}"] = f"{min(a / b for a, b in zip(pe, ec)):.3g}--{max(a / b for a, b in zip(pe, ec)):.3g}"
    MAC[f"ProbeErr{d}"] = f"{d3(min(pr))}--{d3(max(pr))}"
    MAC[f"MoneHuman{d}"] = d3(np.median([r["M1"] for r in sel(lambda r: r["source"] == "human")]))
    MAC[f"MoneNoise{d}"] = d3(np.median([r["M1"] for r in sel(lambda r: r["source"] == "noise" and r["s"] == 1.0)]))
    llm = [
        np.median(
            [
                r["M1"]
                for r in sel(lambda r, e=e: r["source"] == "probe" and r["emb"] == e and r["variant"] == "matched")
            ]
        )
        for e, _ in APX[:3]
    ]
    MAC[f"MoneLLM{d}"] = f"{d3(min(llm))}--{d3(max(llm))}"

    # chance-corrected share X with cell F1 in place of BM, and with the threshold-1/2 shuffled context as zero point
    raters_ = {r["k"]: r for r in sel(lambda r: r["source"] == "human")}

    def xcc(key, variant, sel=sel, raters_=raters_):
        zero = {
            (r["emb"], r["k"], r["dir"]): r[key]
            for r in sel(lambda r: r["source"] == "shuffle" and r["variant"] == variant)
        }
        v = [
            (r[key] - zero[(r["emb"], r["k"], r["dir"])]) / (raters_[r["k"]][key] - zero[(r["emb"], r["k"], r["dir"])])
            for r in sel(lambda r: r["source"] == "probe" and r["variant"] == "matched" and r["emb"] != "spacy")
        ]
        assert len(v) == 18
        return f"{100 * np.median(v):.0f}\\%"

    MAC[f"Xfone{d}"] = xcc("cell_f1", "matched")
    MAC[f"Xhalf{d}"] = xcc("M1", "half")
    assert abs(float(xcc("M1", "matched")[:-2]) - round(100 * J["M1"]["X_chance_corrected"])) < 1

    # K1': object x attribute noise
    OA = json.loads((RES / f"approx_oa_{d}.json").read_text())["judge"]
    gap = OA["gap_closed_vs_attribute_noise"]
    MAC[f"KonepRatio{d}"] = f"{OA['median_ratio']:.3f}"
    MAC[f"KonepAbove{d}"] = OA["above_all"]
    MAC[f"KonepRange{d}"] = f"{min(OA['ratios']):.2f}--{max(OA['ratios']):.2f}"
    MAC[f"KonepGapRange{d}"] = f"{100 * min(gap):.0f}--{100 * max(gap):.0f}\\%"
    MAC[f"ExactHuman{d}"] = str(
        sum(
            x["exact"]
            for x in json.loads((RES / f"approx_exact_{d}.json").read_text())["results"]
            if x["source"] == "human"
        )
    )

# the running example
EX = json.loads((RES / "approx_example.json").read_text())


def d2range(v):
    return f"{d2(min(v))}--{d2(max(v))}"


MAC["ExExtent"] = str(len(EX["concept"]["extent"]))
MAC["ExIntent"] = ", ".join(EX["concept"]["intent"])
MAC["ExJLLM"] = d2range([x["J"] for x in EX["rows"] if x["source"] == "probe" and x["emb"] != "spacy"])
MAC["ExJShuf"] = d2range([x["J"] for x in EX["rows"] if x["source"] == "shuffle"])
MAC["ExJNoise"] = d2range([x["J"] for x in EX["rows"] if x["source"] == "noise"])

# smooth lower bound and where BM separates raters from noise
SB = json.loads((RES / "smooth_bound.json").read_text())["leuven"]
for d in DOMS:
    rows = SB[d]
    i1, i10 = rows[0]["s"].index(0.1), rows[0]["s"].index(1.0)

    def obs(r, s):
        return float(np.mean(r["observed"][str(s)]))

    ident = np.median([r["identity_frac"][i1] for r in rows])
    big = np.median([r["identity_frac"][i10] for r in rows])
    e = int(np.floor(np.log10(big)))
    bound = [r["bound"][i1] for r in rows]
    MAC[f"BndErrSmall{d}"] = f"{100 * np.median([r['cell_err'][i1] for r in rows]):.1f}\\%"
    MAC[f"BndIdSmall{d}"] = f"{100 * ident:.1f}\\%" if ident < 0.1 else f"{100 * ident:.0f}\\%"
    MAC[f"BndLowSmall{d}"] = f"{d2(min(bound))}--{d2(max(bound))}"
    MAC[f"BndGapSmall{d}"] = f"{100 * (1 - np.median([r['bound'][i1] / obs(r, 0.1) for r in rows])):.0f}\\%"
    MAC[f"BndIdRater{d}"] = f"${big / 10**e:.0f}\\times10^{{{e}}}$"
    MAC[f"BndTightRater{d}"] = f"{100 * np.median([r['bound'][i10] / obs(r, 1.0) for r in rows]):.0f}\\%"
MJ = json.loads((RES / "m1_boundary_sub.json").read_text())["judge"]
for d in DOMS:
    MAC[f"BndNtwentyfive{d}"] = f"{MJ['P1'][d]['ratio_25']:.3f}"
    MAC[f"BndNfifty{d}"] = f"{MJ['P1'][d]['ratio_50']:.3f}"
    MAC[f"BndNall{d}"] = f"{MJ['P1'][d]['ratio_full']:.3f}"
MAC["BndSpearman"] = f"{MJ['P3']['spearman']:.2f}"
MAC["BndCatFourRatio"] = f"{MJ['cat4']['ratio_median']:.3f}"
CAT = json.loads((RES / "m1_boundary_explain.json").read_text())["table"]["levels"]["category"]
MAC["BndCatRatio"] = f"{CAT['ratio']:.3f}"
MAC["BndMoneCat"] = d2(CAT["M1_human"])
MAC["BndFloorCat"] = d2(CAT["floor"])

# structural agreement S_BM (S1) and S_imp (S3): registered judgement, plug-in bias and the conditional null
for d in DOMS:
    SA = json.loads((RES / f"approx_sa_{d}.json").read_text())
    j = SA["judge"] if d == "Animals" else SA["judge_confirm"]
    desc = j if d == "Animals" else j["descriptive"]
    MAC[f"SAshufSone{d}"] = f"{j['shuffle_median_S1']:.3f}"
    MAC[f"SAshufSthree{d}"] = f"{j['shuffle_median_S3']:.3f}"
    for src in ("human", "probe"):
        MAC[f"SA{src}Sthree{d}"] = f"{desc['medians'][src]['S3']:.3f}"
    MAC[f"SAEthreeA{d}"] = desc["E3a_human_S1_gt_probe"]
    MAC[f"SAEthreeB{d}"] = desc["E3b_probe_S3_gt_human"]
CN = json.loads((RES / "sa_conditional.json").read_text())
for d in DOMS:
    b = CN["bias"][d]["summary"]
    for key, src in (
        ("SAbias", "S_plug_minus_oracle"),
        ("SAcondbias", "S_cond_minus_oracle"),
        ("SAoracle", "S_oracle"),
    ):
        for q, nm in (("S1", "Sone"), ("S3", "Sthree")):
            v = b[src][q][0]
            MAC[f"{key}{nm}{d}"] = f"{v:.3f}" if key == "SAoracle" else f"${v:+.3f}$"
    c = CN["cond"][d]["rows"]
    for src, nm in (("human", "human"), ("probe", "probe"), ("shuffle", "shuf")):
        for q, qn in (("S1_cond", "Sone"), ("S3_cond", "Sthree")):
            MAC[f"SAcond{nm}{qn}{d}"] = f"{float(np.median([r[q] for r in c if r['src'] == src])):.3f}"
    H = {(r["k"], r["dir"]): r for r in c if r["src"] == "human"}
    P = [r for r in c if r["src"] == "probe"]
    MAC[f"SAcondEthreeA{d}"] = f"{sum(H[(r['k'], r['dir'])]['S1_cond'] > r['S1_cond'] for r in P)}/{len(P)}"
    MAC[f"SAcondEthreeB{d}"] = f"{sum(r['S3_cond'] > H[(r['k'], r['dir'])]['S3_cond'] for r in P)}/{len(P)}"

# original Dutch names against English translations
DJ = json.loads((RES / "dutch_names_Animals.json").read_text())["judge"]
T1 = DJ["T1"]
DUTCH = ["eurollm-1.7b", "salamandra-2b"]
SHORT = {
    "eurollm-1.7b": "Euro",
    "salamandra-2b": "Sala",
    "tweety-7b-dutch-v24a": "Tweety",
    "mistral-7b-v0.1": "Mistral",
    "qwen2.5-3b": "Qwen",
}


def points(v):
    return f"${100 * v:+.0f}$"


MAC["DutchPosN"], MAC["DutchPairs"] = T1["positive"].split("/")
e = int(np.floor(np.log10(T1["sign_test_p"])))
MAC["DutchSignP"] = f"{T1['sign_test_p'] / 10**e:.0f}\\times10^{{{e}}}"
for d in DOMS:
    MAC[f"DutchdX{d}"] = points(T1[d]["median_dX"])
    for mdl, sh in SHORT.items():
        for lang, suf in (("En", ""), ("Nl", "_nl")):
            v = DJ["desc"][f"{d}:{mdl}{suf}"]
            MAC[f"DutchX{sh}{lang}{d}"] = f"{100 * v['X']:.0f}\\%"
            MAC[f"DutchFone{sh}{lang}{d}"] = d2(v["cell_f1"])
        v = DJ["desc"][f"{d}:{mdl}:nl-en"]
        MAC[f"DutchPos{sh}{d}"] = f"{v['positive_M1']}/6"
        if mdl in DUTCH:
            MAC[f"DutchdX{sh}{d}"] = points(v["median_dX"])
            MAC[f"DutchdFone{sh}{d}"] = f"${v['median_dF1']:+.2f}$".replace("0.", ".")
    MAC[f"DutchTweetydX{d}"] = points(DJ["desc"][f"{d}:tweety-nl-vs-mistral-en"]["median_dX"])
    AM = DJ["desc"]["ambiguous"]
    MAC[f"DutchAmbN{d}"] = str(AM[f"{d}:eurollm-1.7b"]["n_ambiguous"])
    for lang, suf in (("En", ""), ("Nl", "_nl")):
        MAC[f"DutchAmb{lang}{d}"] = f"{np.mean([AM[f'{d}:{m}{suf}']['err_ambiguous'] for m in DUTCH]):.3f}"
        MAC[f"DutchOth{lang}{d}"] = f"{np.mean([AM[f'{d}:{m}{suf}']['err_other'] for m in DUTCH]):.3f}"
for lang, suf in (("En", ""), ("Nl", "_nl")):
    v = [DJ["desc"][f"{d}:{m}{suf}"]["S1"] for d in DOMS for m in SHORT]
    MAC[f"DutchSoneRange{lang}"] = f"{min(v):.2f}--{max(v):.2f}"

# the model's own lattice: phrasings, raters and the self-readout pi_self (registered values per model)
BMOD = [
    ("qwen2.5-3b", "Qwen2.5-3B"),
    ("qwen2.5-7b", "Qwen2.5-7B"),
    ("mistral-7b", "Mistral-7B"),
    ("olmo-2-7b", "OLMo-2-7B"),
    ("gemma-7b", "Gemma-7B"),
    ("qwen3.6-27b", "Qwen3.6-27B"),
]
XKEYS = [
    ("name0", "BehXNameZero"),
    ("nameA", "BehXNameAll"),
    ("neu0", "BehXNeuZero"),
    ("neuA", "BehXNeuAll"),
    ("task_last0", "BehXTask"),
]
HYP = {"H1": "Hone", "H2": "Htwo", "H3": "Hthree", "H4": "Hfour", "H5": "Hfive", "U": "U"}
PM = {}
for d in DOMS:
    J = json.loads((RES / f"behavior_gpu_judge_{d}.json").read_text())
    B = json.loads((RES / f"behavior_gpu_{d}.json").read_text())
    pm = PM[d] = J["registered"]["per_model"]
    assert set(pm) == {m for m, _ in BMOD}, sorted(pm)
    for m, _ in BMOD:
        arr([pm[m][k] for k, _ in XKEYS] + [pm[m]["raters_median"], pm[m]["beh_vs_human"]], 7)
    MAC[f"BehHuman{d}"] = d3(J["human_M1_median"])
    for key, mac in (("raters_median", "BehSelf"), ("beh_vs_human", "BehVsHuman")):
        v = [pm[m][key] for m, _ in BMOD]
        MAC[f"{mac}{d}"] = f"{d3(min(v))}--{d3(max(v))}"
    for key, mac in XKEYS:
        v = [pm[m][key] for m, _ in BMOD]
        MAC[f"{mac}{d}"] = f"{pc(min(v))}--{pc(max(v))}\\%"
    MAC[f"BehGapMax{d}"] = f"{max(abs(pm[m]['neuA'] - pm[m]['task_last0']) for m, _ in BMOD):.2f}"
    for h, hn in HYP.items():
        MAC[f"Beh{hn}{d}"] = f"{J['registered']['verdict'][h]['n_models']}/6"
    MAC[f"BehHthreeSens{d}"] = f"{J['sensitivity_drop_27b_v4']['verdict']['H3']['n_models']}/6"
    fail = [(lab, abs(pm[m]["neuA"] - pm[m]["task_last0"])) for m, lab in BMOD if not pm[m]["H3"]]
    MAC[f"BehHthreeFail{d}"] = ", ".join(f"{lab} ({g:.3f})" for lab, g in fail) if fail else "none"
    n_extra = {pm[m]["n_extra"] for m, _ in BMOD}
    assert len(n_extra) == 1, n_extra
    MAC[f"BehNExtra{d}"] = f"{n_extra.pop():,}"
    big = B["models"]["qwen3.6-27b"]
    lm = big["low_mass_frac"]
    MAC[f"BehLowMass{d}"] = f"{pc(min(lm.values()))}--{100 * max(lm.values()):.1f}\\%"
    v4 = [x for q, x in big["raters"].items() if "v4" in q and x is not None]
    MAC[f"BehBigVfour{d}"] = f"{d3(min(v4))}--{d3(max(v4))}"
    MAC[f"BehOverCap{d}"] = str(len(B.get("over_cap", [])))
    MAC[f"BehVsHumanBig{d}"] = d3(pm["qwen3.6-27b"]["beh_vs_human"])
    TT[f"TabBehav{d}"] = [
        f"{lab} & {d3(pm[m]['raters_median'])} & {d3(pm[m]['beh_vs_human'])} & "
        + " & ".join(pc(pm[m][k]) for k, _ in XKEYS)
        + r"\\"
        for m, lab in BMOD
    ]
for keys, mac in ((("name0", "neu0"), "BehXOutZero"), (("neuA",), "BehXNeuAllBoth")):
    v = [PM[d][m][k] for d in DOMS for m, _ in BMOD for k in keys]
    MAC[mac] = f"{pc(min(v))}--{pc(max(v))}\\%"

# post hoc analyses of the model's own lattice (code/model_lattice_posthoc.py)
# paired comparison (train on phrasing 1, evaluate on 2-4, also without extra objects) and self-readout on cell F1
POS = {d: json.loads((RES / f"behavior_posthoc_paired_{d}.json").read_text())["paired"] for d in DOMS}
for d in DOMS:
    pr = POS[d]["per_model"]
    assert set(pr) == {m for m, _ in BMOD}, sorted(pr)
    for fam, mac in (
        ("name_mean", "BehXNameVoneZero"),
        ("neutral_mean", "BehXNeuVoneZero"),
        ("task_last", "BehXTaskVone"),
    ):
        v = arr([pr[m][fam]["v1_0"] for m, _ in BMOD], 6)
        MAC[f"{mac}{d}"] = f"{pc(min(v))}--{pc(max(v))}\\%"
    MAC[f"BehHonePaired{d}"] = f"{POS[d]['summary']['H1_paired']}/6"
    lo, mid, hi, npos, n = POS[d]["summary"]["f1_minus_bm"]
    assert n == 42, n
    MAC[f"BehFoneAbove{d}"] = f"{npos} of {n}"
    MAC[f"BehFoneGap{d}"] = f"{100 * mid:.0f}"
v = arr([POS[d]["per_model"][m]["neutral_mean"]["v1_0"] for d in DOMS for m, _ in BMOD], 12)
MAC["BehXNeuVoneZeroBoth"] = f"{pc(min(v))}--{pc(max(v))}\\%"
# learning curve: medians over models at each number of extra objects
for d in DOMS:
    pts = json.loads((RES / f"behavior_posthoc_curve_{d}.json").read_text())["curve"]["points"]
    sizes = sorted({x["n_extra"] for x in pts})
    for fam, tag in (("name_mean", "Name"), ("neutral_mean", "Neu")):
        meds = []
        for ne in sizes:
            v = [x["X_self"] for x in pts if x["fam"] == fam and x["n_extra"] == ne]
            assert len(v) == 6, (d, fam, ne, len(v))
            meds.append(float(np.median(v)))
        MAC[f"BehCurve{tag}{d}"] = ", ".join(pc(x) for x in meds[:-1]) + f" and {pc(meds[-1])}\\%"
        assert all(b > a for a, b in zip(meds, meds[1:])), (d, fam)
    MAC[f"BehCurveSizes{d}"] = ", ".join(f"{x:,}" for x in sizes[:-1]) + f" and {sizes[-1]:,}"
# single curves (two domains, two representations, six models): how many fail to rise at some step, and the largest drop
dips = []
for d in DOMS:
    pts = json.loads((RES / f"behavior_posthoc_curve_{d}.json").read_text())["curve"]["points"]
    sizes = sorted({x["n_extra"] for x in pts})
    for m, _ in BMOD:
        for fam in ("name_mean", "neutral_mean"):
            xs = [
                next(x["X_self"] for x in pts if x["model"] == m and x["fam"] == fam and x["n_extra"] == ne)
                for ne in sizes
            ]
            dips.append(max([a - b for a, b in zip(xs, xs[1:])] + [0.0]))
assert len(dips) == 24
MAC["BehCurveDips"] = str(sum(x > 0 for x in dips))
MAC["BehCurveDipMax"] = f"{max(dips):.2f}"
# structural agreement of the answers to phrasing 1 against R2 (conditional null)
for d in DOMS:
    sm = json.loads((RES / f"behavior_posthoc_sa_{d}.json").read_text())["sa"]["summary"]
    assert sm["prompts"] == ["v1"] and all(sm[m]["n"] == 6 for m, _ in BMOD), d
    v = arr([sm[m]["S_BM_median"] for m, _ in BMOD], 6)
    MAC[f"BehSbm{d}"] = f"{min(v):.3f}--{max(v):.3f}"
    MAC[f"BehSbmAbove{d}"] = (
        f"{sum(sm[m]['above_raters'][0] for m, _ in BMOD)} of {sum(sm[m]['above_raters'][1] for m, _ in BMOD)}"
    )
    assert not any(x["over_cap"] for x in sm["cap_raised"]), d
    MAC[f"BehSbmCap{d}"] = str(
        len(sm["cap_raised"])
    )  # null draws recomputed with the raised limit of six million concepts
# examples (Table 2; Animals, assignment 0): the two concepts of R1 that R2 reproduces best, and the differences all six models share
EX = json.loads((RES / "behavior_posthoc_examples_Animals.json").read_text())["examples"]


def concept_label(h, n_show=4):
    at = h["intent"]
    if len(at) <= 5:
        return f"{h['extent_size']} animals: \\emph{{" + ", ".join(at) + "}"
    shown = [
        a
        for a in (
            "is a fish",
            "is a bird",
            "mammal",
            "is an insect",
            "has gills",
            "has fins",
            "has feathers",
            "lives in water",
        )
        if a in at
    ][:n_show]
    assert len(shown) == n_show, at
    return f"{h['extent_size']} animals: \\emph{{" + ", ".join(shown) + f"}}, \\dots{{}} ({len(at)} attributes)"


def shared_by_all(h, key):
    c = {}
    for x in h["models"].values():
        for y in x[key]:
            c[y] = c.get(y, 0) + 1
    return [y for y in c if c[y] == len(h["models"])]


rows = []
for h in EX["human"][:2]:
    jm = [x["J"] for x in h["models"].values()]
    assert len(jm) == 6
    parts = []
    for key, verb, em in (
        ("objects_added", "adds", False),
        ("objects_missing", "lacks", False),
        ("attrs_added", "adds", True),
        ("attrs_missing", "drops", True),
    ):
        v = shared_by_all(h, key)[:5]
        if v:
            parts.append(f"{verb} " + (r"\emph{" + ", ".join(v) + "}" if em else ", ".join(v)))
    rows.append(f"{concept_label(h)} & {d2(h['J'])} & {d2(min(jm))}--{d2(max(jm))} & " + "; ".join(parts) + r"\\")
TT["TabExamples"] = rows
st = [(min(v["rows"][0]["J_phrasings"]), v["rows"][0]["J"]) for v in EX["model"].values()]
assert len(st) == 6
MAC["BehStableSelf"] = f"{d2(min(s for s, _ in st))}--{d2(max(s for s, _ in st))}"
MAC["BehStableRone"] = f"{d2(min(r for _, r in st))}--{d2(max(r for _, r in st))}"

# two larger models over an API (0-10 ratings, global density matching, seed 0)
AP = json.loads((RES / "behavior_apirate_compare_Animals.json").read_text())["models"]
API = ("deepseek-v4-flash", "qwen3.6-27b")
v = arr([AP[m]["seeds"]["0"]["medians"]["M1_glob"] for m in API], 2)
MAC["ApiMone"] = f"{d3(min(v))}--{d3(max(v))}"
v = arr([AP[m]["seeds"]["0"]["medians"]["X_glob"] for m in API], 2)
MAC["ApiX"] = f"{pc(min(v))}--{pc(max(v))}\\%"
v = [AP[m]["seeds"]["0"]["self_M1"] for m in API]
MAC["ApiSelf"] = f"{d3(min(v))}--{d3(max(v))}"
MAC["ApiMoneQwen"] = d3(AP["qwen3.6-27b"]["seeds"]["0"]["medians"]["M1_glob"])

OUT.parent.mkdir(exist_ok=True)
OUT.write_text(
    "% Generated by code/tables.py.\n"
    + "".join(f"\\newcommand{{\\{k}}}{{%\n" + "\n".join(v) + "}\n" for k, v in TT.items())
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in MAC.items()),
    encoding="utf-8",
)
print("wrote", OUT, len(TT) + len(MAC), "macros")
