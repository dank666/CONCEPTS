"""The yes/no questions put to the language models: prompts, objects, attributes and density matching per column."""

import pathlib

import numpy as np

import pipeline
import raters

ROOT = pathlib.Path(__file__).resolve().parents[1]
PREFIX = (
    "For each object and property, answer Yes if the property applies to the object and No otherwise.\n\n"
    "Object: carrot\nProperty: is orange\nAnswer: Yes\n\nObject: sofa\nProperty: can fly\nAnswer: No\n\n"
    "Object: lemon\nProperty: grows on trees\nAnswer: Yes\n\nObject: pillow\nProperty: is used to cut things\nAnswer: No\n\n"
    "Object: oak tree\nProperty: has leaves\nAnswer: Yes\n\nObject: onion\nProperty: is a kind of fruit\nAnswer: No\n\n"
)
SUFFIX = "Object: {o}\nProperty: {f}\nAnswer:"
PROMPTS = {
    "v1": (PREFIX, SUFFIX, " Yes", " No"),
    "v2": (
        "Judge whether the property describes the thing.\n\n"
        "Thing: banana\nProperty: is yellow\nJudgement: true\n\nThing: chair\nProperty: can swim\nJudgement: false\n\n"
        "Thing: rose\nProperty: has thorns\nJudgement: true\n\nThing: cloud\nProperty: is made of stone\nJudgement: false\n\n"
        "Thing: apple\nProperty: grows on trees\nJudgement: true\n\nThing: book\nProperty: is alive\nJudgement: false\n\n",
        "Thing: {o}\nProperty: {f}\nJudgement:",
        " true",
        " false",
    ),
    "v3": (
        "Answer each question with yes or no.\n\n"
        'Q: Consider "pencil". Is the description "is used for writing" true of it?\nA: yes\n\n'
        'Q: Consider "mountain". Is the description "can be folded" true of it?\nA: no\n\n'
        'Q: Consider "ice cube". Is the description "is cold" true of it?\nA: yes\n\n'
        'Q: Consider "candle". Is the description "has roots" true of it?\nA: no\n\n',
        'Q: Consider "{o}". Is the description "{f}" true of it?\nA:',
        " yes",
        " no",
    ),
    "v4": (
        "Below, a person reads short statements and says whether they agree or disagree.\n\n"
        "Statement about cactus: has spines.\nResponse: agree\n\n"
        "Statement about cushion: is made of metal.\nResponse: disagree\n\n"
        "Statement about river: flows downhill.\nResponse: agree\n\n"
        "Statement about tomato: can sing.\nResponse: disagree\n\n"
        "Statement about snow: is white.\nResponse: agree\n\n",
        "Statement about {o}: {f}.\nResponse:",
        " agree",
        " disagree",
    ),
}


def items(dom):
    """Objects (English names, after NAME_FIX) and attributes of the main analysis, in the order of raters.load."""
    ex, words, fs_all, attrs_all, _ = pipeline.load_domain(
        str(ROOT / "data" / "processed" / "leuven_domain_long.csv"), dom, "orig"
    )
    ex2, fs, cols, V = raters.main_cols(dom)
    assert list(ex2) == list(ex) and list(fs) == list(fs_all)
    return list(ex), list(words), [attrs_all[c] for c in cols], [fs[c] for c in cols], V


def colmatch(S, A):
    """Density matching per column: in column j, the |A[:, j]| objects with the largest score (ties all taken; returns the extra cells)."""
    C = np.zeros_like(A, bool)
    ties = 0
    for j in range(A.shape[1]):
        a = int(A[:, j].sum())
        if a:
            t = np.sort(S[:, j])[-a]
            C[:, j] = S[:, j] >= t
            ties += int(C[:, j].sum() - a)
    return C, ties


def auc(s, y):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y.ravel(), s.ravel()))
