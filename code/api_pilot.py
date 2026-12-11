"""Pilot with two larger models over a chat-completions API: 0-10 ratings per object and attribute.

    python api_pilot.py ratescore --model <name> | ratecompare --model <name>,<name>

Reads BASELINE_BASE_URL and BASELINE_API_KEY from a .env file in the repository root.
"""

import argparse
import json
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import answers
import measures

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"


def env():
    """Read KEY=VALUE lines of .env without printing any value."""
    d = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            d[k.strip()] = v.strip().strip('"').strip("'")
    base, key = d.get("BASELINE_BASE_URL", "").rstrip("/"), d.get("BASELINE_API_KEY", "")
    if not base or not key:
        raise SystemExit("BASELINE_BASE_URL or BASELINE_API_KEY missing in .env")
    return base, key


def client():
    import httpx

    base, key = env()
    return base, httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=60)


def short(model):
    return model.split("/")[-1].lower()


PRICE = {
    "deepseek-ai/DeepSeek-V4-Flash": (2.0, 8.0),
    "Qwen/Qwen3.6-27B": (4.0, 16.0),
    "deepseek-ai/DeepSeek-V4-Pro": (12.0, 24.0),
}
LHEAD = {"v1": "Animal: {o}\nProperties:\n", "v2": "Thing: {o}\nStatements:\n"}


def lorder(v, i, m):
    """Order of the attributes in the list: as in the norms for v1, a fixed random order per object for v2."""
    return list(range(m)) if v == "v1" else list(np.random.default_rng([31, i]).permutation(m))


RSYS = {
    "v1": "You will be given an animal and a numbered list of properties. For each property, rate how well it applies to the animal on a scale from 0 "
    "(certainly does not apply) to 10 (certainly applies). Reply with exactly one line per property in the form '<number>: <rating>', in the given order, and nothing else.",
    "v2": "Here is a thing and a numbered list of statements about it. For each statement, give a number from 0 to 10 for how true it is of this thing "
    "(0 = completely false, 10 = completely true). Output one line per statement as '<number>: <score>', in the given order, and nothing else.",
}


def rparse(text, m):
    import re

    got = {}
    for line in text.splitlines():
        mt = re.match(r"^\s*(\d+)\s*[:.)\-]\s*\**\s*(\d+(?:\.\d+)?)\b", line.strip())
        if mt:
            k, a = int(mt.group(1)), float(mt.group(2))
            if 1 <= k <= m and 0 <= a <= 10:
                got.setdefault(k, a)
    return got


def ratescore(model, v, budget, total_cap, workers):
    """Score every object with one request per object; total_cap limits the estimated cost over all runs."""
    ex, words, attrs, fs_nl, V = answers.items("Animals")
    n, m = len(words), len(attrs)
    pin, pout = PRICE[model]
    tag = "" if v == "v1" else f"_{v}"
    cache = RES / f"behavior_apirate_Animals_{short(model)}{tag}.jsonl"

    def est(f):
        mdl = next(k for k in PRICE if short(k) in f.name)
        a, b = PRICE[mdl]
        return (
            sum(json.loads(l)["in"] * a + json.loads(l)["out"] * b for l in f.read_text(encoding="utf-8").splitlines())
            / 1e6
        )

    prev = sum(
        est(f)
        for f in list(RES.glob("behavior_apilist_*.jsonl")) + list(RES.glob("behavior_apirate_*.jsonl"))
        if f != cache
    )
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["i"]] = r
    spent = sum(r["in"] * pin + r["out"] * pout for r in done.values()) / 1e6
    todo = [i for i in range(n) if i not in done]
    base, c = client()
    t0 = time.time()
    print(
        model,
        v,
        "done",
        len(done),
        "to do",
        len(todo),
        f"this run estimated {spent:.3f} CNY, earlier runs {prev:.3f} CNY (at the upper price)",
        flush=True,
    )

    def one(i):
        order = lorder(v, i, m)
        user = LHEAD[v].format(o=words[i]) + "".join(f"{k + 1}. {attrs[j]}\n" for k, j in enumerate(order))
        body = {
            "model": model,
            "messages": [{"role": "system", "content": RSYS[v]}, {"role": "user", "content": user}],
            "max_tokens": 1500,
            "temperature": 0,
            "enable_thinking": False,
        }
        for t in range(4):
            r = c.post(f"{base}/chat/completions", json=body)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2**t * 3)
                continue
            if r.status_code != 200:
                raise RuntimeError(f"{r.status_code} {r.text[:200]}")
            js = r.json()
            text = js["choices"][0]["message"].get("content") or ""
            got = rparse(text, m)
            u = js.get("usage", {})
            return {
                "i": i,
                "ans": {str(int(order[k - 1])): a for k, a in got.items()},
                "n_parsed": len(got),
                "in": u.get("prompt_tokens", 0),
                "out": u.get("completion_tokens", 0),
                "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                "finish": js["choices"][0].get("finish_reason"),
                "raw": text,
            }
        raise RuntimeError(f"object {i}: still 429/5xx after four retries")

    with open(cache, "a", encoding="utf-8") as fh, ThreadPoolExecutor(workers) as pool:
        for b in range(0, len(todo), 8):
            for r in pool.map(one, todo[b : b + 8]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[r["i"]] = r
                spent += (r["in"] * pin + r["out"] * pout) / 1e6
            fh.flush()
            print(
                f"{len(done)}/{n} {time.time() - t0:.0f}s, this run {spent:.3f} CNY, total {prev + spent:.3f} CNY",
                flush=True,
            )
            if spent > budget or prev + spent > total_cap:
                raise SystemExit(
                    f"estimated cost over the limit (this run {spent:.3f} / {budget}, total {prev + spent:.3f} / {total_cap}); stopping with {len(done)} objects cached, can resume"
                )
    R = np.full((n, m), -1.0)
    for i, r in done.items():
        for j, a in r["ans"].items():
            R[i, int(j)] = a
    miss = int((R < 0).sum())
    trunc = sum(r["finish"] != "stop" for r in done.values())
    np.savez_compressed(
        RES / f"behavior_apirate_Animals_{short(model)}{tag}.npz",
        R=R,
        exemplar_nl=np.array(ex),
        words=np.array(words),
        attrs=np.array(attrs),
        features_nl=np.array(fs_nl),
        V=V,
        model=np.array(model),
        prompt=np.array(v),
        n_missing=miss,
        n_truncated=trunc,
        est_cost_cny=spent,
    )
    vals, cnt = np.unique(R[R >= 0], return_counts=True)
    print(
        "written; cells not parsed",
        miss,
        "objects that did not finish",
        trunc,
        "distribution of scores",
        dict(zip(vals.tolist(), cnt.tolist())),
        f"this run estimated {spent:.3f} CNY, total {prev + spent:.3f} CNY",
    )


def rate_score(mdl, v, seed):
    """Score = 0-10 rating + 0.5 x the yes/no answer of a second request + a small seeded jitter that breaks the remaining ties."""
    tag = "" if v == "v1" else f"_{v}"
    R = np.load(RES / f"behavior_apirate_Animals_{short(mdl)}{tag}.npz")["R"]
    Y = np.load(RES / f"behavior_apilist_Animals_{short(mdl)}{tag}.npz")["Y"]
    if (R < 0).any() or (Y < 0).any():
        raise RuntimeError(f"{mdl} {v} has missing cells")
    return R + 0.5 * Y + 1e-3 * np.random.default_rng(seed).random(R.shape), R


def tie_info(R, k):
    """The score level at the global density threshold: how many cells it holds and how many are taken."""
    vals = np.sort(R.ravel())[::-1]
    t = vals[k - 1]
    above = int((R > t).sum())
    return {"level": float(t), "cells_at_level": int((R == t).sum()), "needed_from_level": int(k - above)}


def ratecompare(models):
    """AUC, BM and cell F1 against R2 for the six assignments, and v1 against v2 for the model itself."""
    loc = {
        (r["k"], r["dir"]): r
        for r in json.loads((RES / "behavior_summary_Animals_qwen2.5-3b.json").read_text())["rows"]
    }
    hum = list(measures.assignments("Animals"))
    kmed = int(np.median([A.sum() for _, _, A, _ in hum]))
    out = {}
    for mi, mdl in enumerate(models):
        res = {"seeds": {}}
        for sd in (0, 1):
            S1, R1 = rate_score(mdl, "v1", [40, mi, 1, sd])
            S2, R2 = rate_score(mdl, "v2", [40, mi, 2, sd])
            rows = []
            for k, d, A, B in hum:
                kA = int(A.sum())
                L = loc[(k, d)]
                row = {"k": k, "dir": d, "auc": answers.auc(R1, B)}
                for how, C in (("glob", measures.matched(S1, kA)[0]), ("col", answers.colmatch(S1, A)[0])):
                    r = measures.compare(C, B, [41, mi, sd, k, d, int(how == "col")], ("M1",))
                    if r.get("over_cap") or r.get("empty_lattice"):
                        raise RuntimeError(f"{mdl} {k}{d} {how} over the limit or empty")
                    row[f"M1_{how}"] = r["M1"]
                    row[f"cellF1_{how}"] = r["cell_f1"]
                    row[f"X_{how}"] = (r["M1"] - L[f"M1_shuffle_{how}"]) / (L["M1_human"] - L[f"M1_shuffle_{how}"])
                rows.append(row)
            selfc = measures.compare(
                measures.matched(S1, kmed)[0], measures.matched(S2, kmed)[0], [42, mi, sd], ("M1",)
            )
            if selfc.get("over_cap") or selfc.get("empty_lattice"):
                raise RuntimeError(f"{mdl} v1 vs v2 over the limit or empty")
            med = {q: float(np.median([x[q] for x in rows])) for q in rows[0] if isinstance(rows[0][q], float)}
            res["seeds"][sd] = {"rows": rows, "medians": med, "self_M1": selfc["M1"], "self_cellF1": selfc["cell_f1"]}
            print(
                short(mdl),
                "seed",
                sd,
                "| AUC against raters",
                round(med["auc"], 3),
                "global BM",
                round(med["M1_glob"], 3),
                "X",
                round(med["X_glob"], 3),
                "| BM per column",
                round(med["M1_col"], 3),
                "X",
                round(med["X_col"], 3),
                "F1",
                round(med["cellF1_col"], 3),
                "| BM v1 vs v2",
                round(selfc["M1"], 3),
                "F1",
                round(selfc["cell_f1"], 3),
                flush=True,
            )
        res["ties"] = {
            v: tie_info(
                np.load(RES / f"behavior_apirate_Animals_{short(mdl)}{'' if v == 'v1' else '_v2'}.npz")["R"], kmed
            )
            for v in ("v1", "v2")
        }
        res["corr_R_v1_v2"] = float(np.corrcoef(R1.ravel(), R2.ravel())[0, 1])
        print("   ties", res["ties"], "correlation of scores between the two phrasings", round(res["corr_R_v1_v2"], 3))
        out[short(mdl)] = res
    (RES / "behavior_apirate_compare_Animals.json").write_text(
        json.dumps(
            {
                "models": out,
                "density_self": kmed,
                "note": "exploratory, not registered; the zero point of X uses the shuffled probes of the local Qwen summary",
            },
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ratescore", "ratecompare"])
    ap.add_argument("--model", default="")
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--budget", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--total_cap", type=float, default=9.0)
    a = ap.parse_args()
    if a.cmd == "ratescore":
        ratescore(a.model, a.prompt, a.budget, a.total_cap, a.workers)
    else:
        ratecompare(a.model.split(","))
