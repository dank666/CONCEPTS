"""Extra objects from WordNet for the learning curves (animals and artifacts not in the norms).

python extra_objects.py objects|objects_artifacts [--top 1200]
"""

import argparse
import json
import pathlib
import re

import numpy as np

import answers
import probes
from guard import finite, fit_lr

ROOT = pathlib.Path(__file__).resolve().parents[1]
OBJ = ROOT / "data" / "processed" / "extra_animals.json"
HF = "Qwen/Qwen2.5-3B"


def leuven_names():
    _, words, _, _, _ = answers.items("Animals")
    return [w.lower() for w in words]


def objects(top):
    import torch
    from nltk.corpus import wordnet as wn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    hom = set(wn.synset("hominid.n.01").closure(lambda s: s.hyponyms())) | {wn.synset("hominid.n.01")}
    roots = [wn.synset("chordate.n.01"), wn.synset("invertebrate.n.01")]
    syn = set().union(*[set(r.closure(lambda s: s.hyponyms())) for r in roots]) - hom
    lv = set(leuven_names())
    lvf = lv | {w + "s" for w in lv} | {w + "es" for w in lv}
    lv_syn = {s for s in syn if any(l.name().replace("_", " ").lower() in lvf for l in s.lemmas())}
    bad_syn = set(lv_syn)
    for s in lv_syn:
        bad_syn |= set(s.closure(lambda t: t.hyponyms())) | set(s.hypernyms())
    big = {s for s in syn if sum(1 for _ in s.closure(lambda t: t.hyponyms())) > 150}
    bad_syn |= big
    cand = {}
    for s in sorted(syn - bad_syn, key=lambda s: s.name()):
        for l in s.lemmas():
            n = l.name().replace("_", " ")
            if re.fullmatch(r"[a-z][a-z\- ]{2,}", n) and len(n.split()) <= 3 and n.lower() not in lvf:
                cand.setdefault(n, s.name())
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(HF, local_files_only=True, dtype=torch.float16).to("mps").eval()
    ctx = tok("Here is the name of a common animal:", add_special_tokens=False).input_ids
    names = sorted(cand)
    lp = {}
    for b in range(0, len(names), 256):
        nb = names[b : b + 256]
        ids = [
            ctx + tok(" " + n, add_special_tokens=False).input_ids + tok("\n", add_special_tokens=False).input_ids
            for n in nb
        ]
        T = max(map(len, ids))
        x = torch.tensor([i + [tok.eos_token_id] * (T - len(i)) for i in ids], device="mps")
        lg = torch.log_softmax(lm(x).logits.float(), -1)
        for r, (n, i) in enumerate(zip(nb, ids)):
            pos = range(len(ctx) - 1, len(i) - 1)
            lp[n] = float(sum(lg[r, p, i[p + 1]] for p in pos))
    finite(np.array(list(lp.values())), "familiarity")
    keep = sorted(lp, key=lambda n: -lp[n])[:top]
    OBJ.write_text(
        json.dumps(
            {
                "names": keep,
                "synset": [cand[n] for n in keep],
                "logprob": [lp[n] for n in keep],
                "n_candidates": len(cand),
                "excluded_synsets": len(bad_syn),
                "excluded_superordinates": len(big),
                "note": "WordNet hyponyms of chordate/invertebrate without hominids; without the senses of the Leuven names, their hyponyms and direct hypernyms, and hypernyms with more than 150 hyponyms; top N by familiarity",
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    print(
        "candidates", len(cand), "senses removed", len(bad_syn), "of which large hypernyms", len(big), "kept", len(keep)
    )
    print(keep[:80])
    print(keep[-40:])


OBJ_ART = ROOT / "data" / "processed" / "extra_artifacts.json"
ART_ROOTS = [
    "clothing.n.01",
    "footwear.n.02",
    "kitchen_utensil.n.01",
    "home_appliance.n.01",
    "tableware.n.01",
    "drinking_vessel.n.01",
    "bottle.n.01",
    "musical_instrument.n.01",
    "tool.n.01",
    "vehicle.n.01",
    "craft.n.02",
    "weapon.n.01",
]
FEWSHOT = {
    "carrot",
    "sofa",
    "lemon",
    "pillow",
    "oak tree",
    "onion",
    "banana",
    "chair",
    "rose",
    "cloud",
    "apple",
    "book",
    "pencil",
    "mountain",
    "ice cube",
    "candle",
    "cactus",
    "cushion",
    "river",
    "tomato",
    "snow",
}


def objects_artifacts(top):
    """Extra artifacts: WordNet hyponyms of the six artifact categories, minus the norms' senses, ranked by familiarity."""
    import torch
    from nltk.corpus import wordnet as wn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    if OBJ_ART.exists():
        raise SystemExit(f"{OBJ_ART} exists; not overwritten")
    syn = set().union(*[set(wn.synset(r).closure(lambda s: s.hyponyms())) for r in ART_ROOTS])
    _, words, _, _, _ = answers.items("Artifacts")
    lv = {w.lower() for w in words}
    sing = (
        {w[:-3] + "y" for w in lv if w.endswith("ies")}
        | {w[:-2] for w in lv if w.endswith("es")}
        | {w[:-1] for w in lv if w.endswith("s")}
    )
    lvf = (
        lv
        | sing
        | {w + "s" for w in lv}
        | {w + "es" for w in lv}
        | {w.replace("-", " ") for w in lv}
        | {w.replace(" ", "-") for w in lv}
    )
    lv_syn = {s for s in syn if any(l.name().replace("_", " ").lower() in lvf for l in s.lemmas())}
    bad_syn = set(lv_syn)
    for s in lv_syn:
        bad_syn |= set(s.closure(lambda t: t.hyponyms())) | set(s.hypernyms())
    big = {s for s in syn if sum(1 for _ in s.closure(lambda t: t.hyponyms())) > 150}
    bad_syn |= big
    cand = {}
    for s in sorted(syn - bad_syn, key=lambda s: s.name()):
        for l in s.lemmas():
            n = l.name().replace("_", " ")
            first = wn.synsets(l.name(), "n")
            if (
                re.fullmatch(r"[a-z][a-z\- ]{2,}", n)
                and len(n.split()) <= 3
                and n.lower() not in lvf
                and n.lower() not in FEWSHOT
                and first
                and first[0] in syn
            ):
                cand.setdefault(n, s.name())
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(HF, local_files_only=True, dtype=torch.float16).to("mps").eval()
    ctx = tok("Here is the name of a common object:", add_special_tokens=False).input_ids
    names = sorted(cand)
    lp = {}
    for b in range(0, len(names), 256):
        nb = names[b : b + 256]
        ids = [
            ctx + tok(" " + n, add_special_tokens=False).input_ids + tok("\n", add_special_tokens=False).input_ids
            for n in nb
        ]
        T = max(map(len, ids))
        x = torch.tensor([i + [tok.eos_token_id] * (T - len(i)) for i in ids], device="mps")
        lg = torch.log_softmax(lm(x).logits.float(), -1)
        for r, (n, i) in enumerate(zip(nb, ids)):
            lp[n] = float(sum(lg[r, q, i[q + 1]] for q in range(len(ctx) - 1, len(i) - 1)))
    finite(np.array(list(lp.values())), "familiarity")
    keep = sorted(lp, key=lambda n: -lp[n])[:top]
    OBJ_ART.write_text(
        json.dumps(
            {
                "names": keep,
                "synset": [cand[n] for n in keep],
                "logprob": [lp[n] for n in keep],
                "n_candidates": len(cand),
                "roots": ART_ROOTS,
                "excluded_synsets": len(bad_syn),
                "excluded_superordinates": len(big),
                "note": "WordNet hyponyms of six artifact roots whose most frequent noun sense is also among them; without the senses of the Leuven names, their hyponyms and direct hypernyms, hypernyms with more than 150 hyponyms and the items of the few-shot examples; top N by familiarity",
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    print(
        "candidates", len(cand), "senses removed", len(bad_syn), "of which large hypernyms", len(big), "kept", len(keep)
    )
    print(keep[:80])
    print(keep[-40:])


DROP_NAMES = {"coon"}


def extra_names():
    return [n for n in json.loads(OBJ.read_text())["names"] if n not in DROP_NAMES]


def _attr(Ztr, y, Zte, seed):
    """One attribute: C chosen by four-fold cross-validation on the training set, then fitted on all of it."""
    st = {}
    if y.min() == y.max():
        return np.full(len(Zte), (y.sum() + 0.5) / (len(y) + 1)), {"degenerate": 1}
    probes._STATS.clear()
    c = probes._choose_C(Ztr, y, seed)
    st.update(probes._STATS)
    m = fit_lr(Ztr, y, c, st)
    return m.predict_proba(Zte)[:, 1], st


def probe(Xtr, Ytr, Xte, seed, n_jobs=8):
    """Standardise, reduce to the rank of the training set by SVD, and fit one logistic regression per attribute."""
    from joblib import Parallel, delayed

    stz = probes._standardize(Xtr)
    Ztr, Zte = probes._reduce(stz(Xtr), stz(Xte))
    out = Parallel(n_jobs=n_jobs)(delayed(_attr)(Ztr, Ytr[:, j], Zte, seed + 31 * j) for j in range(Ytr.shape[1]))
    st = {}
    for _, q in out:
        for k, v in q.items():
            st[k] = st.get(k, 0) + v
    return np.column_stack([o for o, _ in out]), st


NEUTRAL = "Please describe the {o}."

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["objects", "objects_artifacts"])
    ap.add_argument("--top", type=int, default=1200)
    a = ap.parse_args()
    {"objects": objects, "objects_artifacts": objects_artifacts}[a.cmd](a.top)
