"""Read the raw Leuven feature norms (De Deyne et al., 2008) into long tables.

    python leuven.py <zip or exceldata folder> <output csv> [category|domain|ratings]

category: one row per exemplar and feature of each category matrix (data/processed/leuven_long.csv); domain: the
Animals and Artifacts domain matrices (leuven_domain_long.csv); ratings: typicality, familiarity and frequency ratings
of the exemplars. Blank cells, values other than 0/1 and inconsistent sums raise unless listed; the counts are written
next to the output as <output>.audit.json.
"""

import csv
import json
import pathlib
import re
import sys
import zipfile

import xlrd

MATRIX_DIR = "exceldata/exemplar feature judgments/TypeI_ExemplarFeatureMatrices/"
DOMAIN_DIR = "exceldata/exemplar feature judgments/"
DOMAIN_FILES = {
    "Animals": "TypeIIAnimalExemplarFeatureMatrix.xls",
    "Artifacts": "TypeIIArtifactsExemplarFeatureMatrix.xls",
}
KNOWN_BLANKS = {
    (
        "Animals",
        "participant 2",
        "heeft een hoorn",
        "muis",
    ): "the sum sheet has 0 in this cell and the other three raters have 0"
}
KNOWN_BAD_VALUES = {
    ("Animals", "log", "dinosaurus"): [2, 1, 1, 0],
    ("Artifacts", "gebruikt door mannen", "staalborstel"): [0, 1, 1, 10],
}


def read_sheet(sh, cat, blanks):
    """Exemplar names and features of one sheet; blank cells must be on the allow-list, other values must be 0/1."""
    freq_col = next(c for c in range(sh.ncols) if str(sh.cell_value(1, c)).strip() == "freq")
    en_col = 1 if freq_col == 2 else None
    exemplar_cols = [c for c in range(freq_col + 1, sh.ncols) if str(sh.cell_value(0, c)).strip()]
    ex_en = [str(sh.cell_value(0, c)).strip() for c in exemplar_cols]
    ex_nl = [str(sh.cell_value(1, c)).strip() for c in exemplar_cols]
    rows = []
    for r in range(2, sh.nrows):
        f_nl = str(sh.cell_value(r, 0)).strip()
        f_en = str(sh.cell_value(r, en_col)).strip() if en_col is not None else ""
        if not f_nl and not f_en:
            continue
        freq = sh.cell_value(r, freq_col)
        vals = []
        for c, nl in zip(exemplar_cols, ex_nl):
            v = sh.cell_value(r, c)
            if v == "":
                key = (cat, sh.name, f_nl, nl)
                blanks.append(key)
                if key not in KNOWN_BLANKS:
                    raise ValueError(f"blank cell not in the allow-list: {key} (row {r + 1})")
                v = 0
            elif not isinstance(v, (int, float)) or v != int(v):
                raise ValueError(f"not an integer: {cat} {sh.name} {f_nl} x {nl} = {v!r}")
            vals.append(int(v))
        rows.append((f_nl, f_en, int(freq) if freq != "" else None, vals))
    return ex_en, ex_nl, rows


def open_source(src, level):
    """Sheets of the raw norms from the original zip or the extracted folder, at category or domain level."""
    src = pathlib.Path(src)
    if src.is_dir():
        if (src / "exceldata").is_dir():
            src = src / "exceldata"
        all_names = ["exceldata/" + str(f.relative_to(src)) for f in src.rglob("*.xls")]
        read = lambda n: (src / n.removeprefix("exceldata/")).read_bytes()
    else:
        zf = zipfile.ZipFile(src)
        all_names = zf.namelist()
        read = zf.read
    if level == "domain":
        items = [(cat, DOMAIN_DIR + f) for cat, f in DOMAIN_FILES.items()]
    else:
        items = [
            (re.sub(r"^exemplar|DiagonalMatrices\.xls$", "", n.rsplit("/", 1)[1]), n)
            for n in sorted(all_names)
            if n.startswith(MATRIX_DIR) and n.endswith(".xls")
        ]
    return items, read


RATING_DIR = "exceldata/exemplar judgments/"
RATING_FILES = {
    "typicality": "exemplarTypicalityRatings.xls",
    "goodness": "exemplarGoodnessRatings.xls",
    "familiarity": "exemplarFamiliarityRatings.xls",
}
WF_FILE = "exemplarWFAoAPercKnownRatings.xls"


def ratings(src, out_path):
    """Exemplar ratings (typicality, familiarity, frequency, ...) per category."""
    _, read = open_source(src, "category")
    table = {}
    skipped = {}
    for key, fname in RATING_FILES.items():
        wb = xlrd.open_workbook(file_contents=read(RATING_DIR + fname))
        for sh in wb.sheets():
            for r in range(1, sh.nrows):
                nl = str(sh.cell_value(r, 0)).strip()
                if not nl:
                    continue
                raw = sh.row_values(r, 2)
                vals = [float(v) for v in raw if v != "" and not isinstance(v, str)]
                k = skipped.setdefault(key, {"rows": 0, "blank": 0, "text": 0, "rows_without_value": 0})
                k["rows"] += 1
                k["blank"] += sum(v == "" for v in raw)
                k["text"] += sum(isinstance(v, str) and v != "" for v in raw)
                k["rows_without_value"] += not vals
                d = table.setdefault((sh.name, nl), {"exemplar_en": str(sh.cell_value(r, 1)).strip()})
                d[key] = sum(vals) / len(vals) if vals else ""
                d[f"{key}_n"] = len(vals)
    wb = xlrd.open_workbook(file_contents=read(RATING_DIR + WF_FILE))
    for sh in wb.sheets():
        for r in range(1, sh.nrows):
            nl = str(sh.cell_value(r, 0)).strip()
            if not nl:
                continue
            d = table.setdefault((sh.name, nl), {"exemplar_en": str(sh.cell_value(r, 1)).strip()})
            d["log_freq_nl"], d["aoa"], d["pct_known"] = (sh.cell_value(r, c) for c in (2, 3, 4))
    cols = [
        "typicality",
        "typicality_n",
        "goodness",
        "goodness_n",
        "familiarity",
        "familiarity_n",
        "log_freq_nl",
        "aoa",
        "pct_known",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(["rating_category", "exemplar_nl", "exemplar_en"] + cols)
        for (cat, nl), d in sorted(table.items()):
            w.writerow([cat, nl, d["exemplar_en"]] + [d.get(c, "") for c in cols])
    pathlib.Path(str(out_path).removesuffix(".csv") + ".audit.json").write_text(
        json.dumps({"level": "ratings", "skipped_in_means": skipped}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"wrote {out_path}: {len(table)} rows (category, exemplar)")
    print("audit (cells not counted in the means): ", skipped)


def main(src, out_path, level="category"):
    if level == "ratings":
        return ratings(src, out_path)
    items, read = open_source(src, level)
    tmp = pathlib.Path(str(out_path) + ".tmp")
    out = open(tmp, "w", newline="", encoding="utf-8")
    w = csv.writer(out)
    w.writerow(
        [
            "category",
            "exemplar_en",
            "exemplar_nl",
            "feature_en",
            "feature_nl",
            "feature_freq",
            "votes",
            "r1",
            "r2",
            "r3",
            "r4",
        ]
    )
    problems = []
    bad_values = []
    blanks = []
    n_cells = 0
    name_diffs = set()
    for cat, name in items:
        wb = xlrd.open_workbook(file_contents=read(name))
        raters = [wb.sheet_by_name(f"participant {i}") for i in range(1, 5)]
        ex_en, ex_nl, sum_rows = read_sheet(wb.sheet_by_name("sum"), cat, blanks)
        rater_rows = []
        for sh in raters:
            _, r_ex_nl, r_rows = read_sheet(sh, cat, blanks)
            assert r_ex_nl == ex_nl, (cat, sh.name, "exemplar order differs from the sum sheet")
            assert len(r_rows) == len(sum_rows), (cat, sh.name, "number of feature rows differs from the sum sheet")
            for (a, *_), (b, *_) in zip(sum_rows, r_rows):
                if a != b:
                    name_diffs.add((cat, a, b))
            rater_rows.append(r_rows)
        for i, (f_nl, f_en, freq, sums) in enumerate(sum_rows):
            per = [rr[i][3] for rr in rater_rows]
            for j, ex in enumerate(ex_en):
                rs = [p[j] for p in per]
                n_cells += 1
                if sum(rs) != sums[j]:
                    problems.append((cat, ex, f_en, sums[j], rs))
                if any(v not in (0, 1) for v in rs):
                    bad_values.append((cat, f_nl, ex_nl[j], rs))
                    if KNOWN_BAD_VALUES.get((cat, f_nl, ex_nl[j])) != rs:
                        raise ValueError(f"rating outside 0/1 not in the allow-list: {cat} {f_nl} x {ex_nl[j]} = {rs}")
                    rs = [1 if v >= 1 else 0 for v in rs]
                w.writerow([cat, ex, ex_nl[j], f_en, f_nl, freq, sum(rs), *rs])
    out.close()
    for d in sorted(name_diffs):
        print("feature names spelled differently (aligned by row, ignored): ", d)
    cats = {c for c, _ in items}
    missing = [k for k in KNOWN_BLANKS if k[0] in cats and k not in blanks] + [
        k for k in KNOWN_BAD_VALUES if k[0] in cats and k not in {b[:3] for b in bad_values}
    ]
    audit = {
        "level": level,
        "cells": n_cells,
        "blanks_as_0": [list(b) + [KNOWN_BLANKS[b]] for b in blanks],
        "non_binary_as_1": [list(b) for b in bad_values],
        "sum_mismatch": [list(p) for p in problems],
        "feature_name_diffs": [list(d) for d in sorted(name_diffs)],
        "whitelist_not_found": [list(m) for m in missing],
    }
    pathlib.Path(str(out_path).removesuffix(".csv") + ".audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"audit: {n_cells} cells; blanks read as 0: {len(blanks)}, values outside 0/1 read as 1: {len(bad_values)}, sums inconsistent: {len(problems)}, allow-list entries not found: {len(missing)}"
    )
    if problems or missing:
        raise SystemExit(
            f"did not write {out_path}: inconsistent sums {problems[:3]}; allow-list entries not found {missing[:3]}"
        )
    tmp.replace(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "category")
