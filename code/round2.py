"""Definitions for the second GPU rental: the two rating phrasings and the attributes selected by R1 alone."""

import pathlib

import numpy as np

import categories
import pipeline
import raters

ROOT = pathlib.Path(__file__).resolve().parents[1]
RATE_PROMPTS = {
    "r1": (
        "Rate how well each property applies to the object, from 0 (certainly does not apply) to 10 (certainly applies).\n\n"
        "Object: carrot\nProperty: is orange\nRating: 10\n\nObject: sofa\nProperty: can fly\nRating: 0\n\n"
        "Object: onion\nProperty: makes you cry\nRating: 7\n\nObject: pillow\nProperty: is heavy\nRating: 1\n\n"
        "Object: lemon\nProperty: is sour\nRating: 9\n\nObject: oak tree\nProperty: is found in gardens\nRating: 4\n\n",
        "Object: {o}\nProperty: {f}\nRating:",
    ),
    "r2": (
        "For each statement, give a number from 0 to 10 for how true it is of the thing (0 = completely false, 10 = completely true).\n\n"
        "Thing: banana\nStatement: is yellow\nScore: 9\n\nThing: chair\nStatement: can swim\nScore: 0\n\n"
        "Thing: snow\nStatement: is cold\nScore: 10\n\nThing: candle\nStatement: is used at dinner\nScore: 4\n\n"
        "Thing: pencil\nStatement: is sharp\nScore: 6\n\nThing: book\nStatement: is heavy\nScore: 3\n\n",
        "Thing: {o}\nStatement: {f}\nScore:",
    ),
}


def r1_cols(dom):
    """Columns selected by R1 alone for every assignment, the columns of the main analysis, and the columns to be scored anew."""
    R, ex, _ = categories.domain_context(dom)
    _, _, main, _ = raters.main_cols(dom)
    per = {}
    for k, (x, y) in enumerate(raters.SPLIT3):
        for d, p in enumerate((x, y)):
            per[(k, d)] = categories.select_cols(R, p, dom)
    union = sorted(set(np.concatenate(list(per.values())).tolist()))
    if not set(main) <= set(union):
        raise RuntimeError(
            f"{dom}: not all columns of the main analysis are in the union of the columns selected by R1 alone"
        )
    new = [c for c in union if c not in set(main)]
    return R, ex, per, list(main), new


def new_attrs(dom):
    """English names of the attributes to be scored anew."""
    _, _, _, attrs_all, _ = pipeline.load_domain(
        str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), dom, "orig"
    )
    _, _, _, _, new = r1_cols(dom)
    return [attrs_all[c] for c in new]
