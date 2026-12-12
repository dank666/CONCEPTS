"""Generate the raw model answers and representations on a GPU server.

    python run_gpu.py check|download|trial|run|pack [--models all] [--set round1|round2]

Models are downloaded at pinned revisions and checked against the hashes in manifest.json.
round1 (first rental): representations, yes/no answers to four phrasings, extra objects.
round2 (second rental): yes/no answers on the attributes added when columns are selected by R1 alone,
and 0-10 ratings read from the probabilities of the digit tokens (expected rating E, mass M, P over 0..10).
"""

import argparse
import copy
import hashlib
import json
import os
import pathlib
import shutil
import sys
import tarfile
import time
import traceback

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ITEMS = json.loads((HERE / "items.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
DOMS = ("Animals", "Artifacts")
PROMPTS = ITEMS["prompts"]
RATE = ITEMS.get("rate_prompts", {})
ORDER = ["mistral-7b", "qwen2.5-7b", "olmo-2-7b", "gemma-7b", "qwen3.6-27b", "qwen2.5-3b"]
ORDER2 = ["mistral-7b", "qwen2.5-7b", "olmo-2-7b", "gemma-7b", "qwen2.5-3b", "qwen3.6-27b"]


class NonFinite(Exception):
    pass


class Deadline(Exception):
    pass


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(work, msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    (work / "logs").mkdir(parents=True, exist_ok=True)
    with open(work / "logs" / "run.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def progress(work, rec):
    (work / "logs").mkdir(parents=True, exist_ok=True)
    with open(work / "logs" / "progress.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def file_hash(p, kind):
    """sha256 for LFS files, the git blob sha1 for small files."""
    if kind == "sha256":
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(f"blob {p.stat().st_size}\0".encode())
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def save_npz(path, **kw):
    """Write to a temporary file and rename, so an interruption leaves no partial result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def device_of(arg):
    import torch

    if arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def versions():
    import torch
    import transformers

    v = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
    }
    if torch.cuda.is_available():
        v["gpu"] = torch.cuda.get_device_name(0)
    return v


def cmd_check(a):
    import importlib.util

    import torch

    work = pathlib.Path(a.work)
    print("library versions", versions())
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU {torch.cuda.get_device_name(0)}: memory {total / 2**30:.1f} GB, free {free / 2**30:.1f} GB")
    else:
        print("no CUDA GPU found (expected on a machine without a GPU; use one for the actual run)")
    work.mkdir(parents=True, exist_ok=True)
    du = shutil.disk_usage(work)
    need = sum(f["size"] for m in MANIFEST["models"].values() for f in m["files"]) / 1e9
    print(
        f"working directory {work}: {du.free / 1e9:.0f} GB free; all six models need about {need:.0f} GB (with --cleanup each model is deleted when done)"
    )
    print("the default source is ModelScope (no token needed); the two items below matter only with --source hf")
    print("  HF_ENDPOINT =", os.environ.get("HF_ENDPOINT", " (not set; connecting to huggingface.co)"))
    print(
        "  HF_TOKEN is set"
        if os.environ.get("HF_TOKEN")
        else "  HF_TOKEN is not set (needed only for Gemma with --source hf)"
    )
    for mod in ("fla", "causal_conv1d", "accelerate"):
        print(f"{mod}: {'installed' if importlib.util.find_spec(mod) else 'missing'}")


def model_dir(work, nm):
    return work / "models" / nm


def ms_download(work, repo, f, d):
    """Download one file from ModelScope with resume and progress; the size is checked before renaming."""
    import urllib.error
    import urllib.request

    dest = d / f["path"]
    part = dest.with_name(dest.name + ".part")
    size = f["size"]
    have = part.stat().st_size if part.exists() else 0
    if have > size:
        part.unlink()
        have = 0
    if have < size:
        url = f"https://www.modelscope.cn/models/{repo}/resolve/master/{f['path']}"
        hdr = {"User-Agent": "truelattice-gpu/1.0"}
        if have:
            hdr["Range"] = f"bytes={have}-"
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=60) as r:
            if have and r.status != 206:
                have = 0
            t0 = t_last = time.time()
            got0 = have
            with open(part, "ab" if have else "wb") as out:
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    out.write(b)
                    have += len(b)
                    if time.time() - t_last > 60:
                        t_last = time.time()
                        log(
                            work,
                            f"  {f['path']}: {have / 1e9:.1f} / {size / 1e9:.1f} GB, {(have - got0) / 1e6 / (t_last - t0):.0f} MB/s",
                        )
    if part.stat().st_size != size:
        raise IOError(
            f"{f['path']} has the wrong size: expected {size}, got {part.stat().st_size} (the next run resumes)"
        )
    part.replace(dest)


def cmd_download(a):
    work = pathlib.Path(a.work)
    names = ORDER if a.models == "all" else a.models.split(",")
    for nm in names:
        m = MANIFEST["models"][nm]
        d = model_dir(work, nm)
        d.mkdir(parents=True, exist_ok=True)
        need = sum(f["size"] for f in m["files"] if not (d / f["path"]).exists())
        free = shutil.disk_usage(d).free
        if need > free:
            raise SystemExit(
                f"{nm} needs {need / 1e9:.1f} GB more, only {free / 1e9:.1f} GB free: add disk space or run one model at a time"
            )
        bad = [f["path"] for f in m["files"] if set(f["hash"]) <= {"*"}]
        if bad:
            raise SystemExit(
                f"the manifest of {nm} has masked hashes ({bad[:3]}) that cannot be checked: rebuild the package"
            )
        src = (
            "ModelScope " + m["ms_repo"]
            if a.source == "modelscope"
            else "Hugging Face (" + os.environ.get("HF_ENDPOINT", "huggingface.co") + ")"
        )
        log(
            work,
            f"downloading {nm} ({m['repo']} @ {m['revision'][:8]}, source {src}): {len(m['files'])} files, {sum(f['size'] for f in m['files']) / 1e9:.1f} GB",
        )
        for f in m["files"]:
            p = d / f["path"]
            if p.exists() and p.stat().st_size == f["size"] and file_hash(p, f["hash_kind"]) == f["hash"]:
                continue
            for attempt in range(3):
                try:
                    if a.source == "modelscope":
                        ms_download(work, m["ms_repo"], f, d)
                    else:
                        from huggingface_hub import hf_hub_download

                        hf_hub_download(
                            m["repo"],
                            f["path"],
                            revision=m["revision"],
                            local_dir=str(d),
                            token=os.environ.get("HF_TOKEN") or None,
                        )
                    break
                except Exception as e:
                    log(
                        work,
                        f"  {f['path']}: download attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:300]}",
                    )
                    if attempt == 2:
                        raise
                    time.sleep(10)
            got = file_hash(p, f["hash_kind"])
            if got != f["hash"]:
                p.unlink()
                raise SystemExit(
                    f"{nm}/{f['path']}: hash mismatch ({f['hash_kind']}: expected {f['hash']}, got {got}); deleted, retry or use another mirror"
                )
            log(work, f"  {f['path']} downloaded and checked ({f['size'] / 1e9:.2f} GB)")
        (d / ".verified").write_text(json.dumps({"repo": m["repo"], "revision": m["revision"], "time": now()}))
        log(work, f"{nm}: all files checked")


def load(work, nm, dtype, device, override=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = pathlib.Path(override) if override else model_dir(work, nm)
    if not override and not (d / ".verified").exists():
        raise SystemExit(f"{nm} is not downloaded or not checked: run python run_gpu.py download --models {nm} first")
    tok = AutoTokenizer.from_pretrained(str(d))
    kw = {"dtype": getattr(torch, dtype)}
    if device == "cuda":
        lm = AutoModelForCausalLM.from_pretrained(str(d), device_map="cuda", **kw).eval()
    else:
        lm = AutoModelForCausalLM.from_pretrained(str(d), **kw).to(device).eval()
    return tok, lm


def text_cfg(lm):
    return getattr(lm.config, "text_config", lm.config)


def sync(device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def digit_spec(tok, PRE, SUF, objs, attrs, cells):
    """Tokens of the answers ' 0' to ' 10' after the prompt: the shared leading token, the ten digits, and whether 10 is split into 1, 0; checked on 64 cells."""

    def ans(i, j):
        base = tok(PRE + SUF.format(o=objs[i], f=attrs[j])).input_ids
        out = []
        for k in range(11):
            full = tok(PRE + SUF.format(o=objs[i], f=attrs[j]) + f" {k}").input_ids
            if full[: len(base)] != base:
                raise RuntimeError(
                    f"Adding the answer {k} changed the tokenization of the prompt: {objs[i]!r} / {attrs[j]!r}"
                )
            out.append(full[len(base) :])
        return out

    a = ans(*cells[0])
    c = []
    while all(len(x) > len(c) + 1 for x in a[:10]) and len({tuple(x[: len(c) + 1]) for x in a}) == 1:
        c = a[0][: len(c) + 1]
    first = [x[len(c)] for x in a]
    if any(len(x) != len(c) + 1 for x in a[:10]) or len(set(first[:10])) != 10:
        raise RuntimeError(f"0-9 are not single tokens each: {a}")
    split10 = len(a[10]) == len(c) + 2
    if split10 and a[10][len(c) :] != [first[1], first[0]]:
        raise RuntimeError(f"10 is not tokenized as 1, 0: {a[10]}")
    if not split10 and (len(a[10]) != len(c) + 1 or first[10] in first[:10]):
        raise RuntimeError(f"Unrecognized tokenization of 10: {a[10]}")
    for q in np.linspace(0, len(cells) - 1, 64).astype(int):
        if ans(*cells[q]) != a:
            raise RuntimeError(f"The tokenization of the answers changes with the cell: {cells[q]}")
    return {"common": c, "digits": first[:10], "ten": None if split10 else first[10], "split10": split10}


def score_cells(lm, tok, objs, attrs, prompt, device, cap, deadline, work, tag, limit=None, mode="yn"):
    """Logit difference yes - no (or, for ratings, the expected 0-10 rating) for every cell; the prompt prefix is computed once and checked against full forward passes."""
    import torch

    cells = [(i, j) for i in range(len(objs)) for j in range(len(attrs))]
    if limit:
        cells = cells[:limit]
    if mode == "yn":
        PRE, SUF, YES, NO = PROMPTS[prompt]
        yes, no = tok.encode(YES, add_special_tokens=False), tok.encode(NO, add_special_tokens=False)
        if len(yes) != 1 or len(no) != 1:
            raise RuntimeError(f"answer words are not single tokens: {YES!r} -> {yes}, {NO!r} -> {no}")
        yes, no = yes[0], no[0]
        tail = []
    else:
        PRE, SUF = RATE[prompt]
        spec = digit_spec(tok, PRE, SUF, objs, attrs, cells)
        tail = spec["common"] + [spec["digits"][1]]
        dig = torch.tensor(spec["digits"], device=device)
    pre_ids = tok(PRE).input_ids
    P0 = len(pre_ids)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    W = lm.get_output_embeddings().weight
    if mode == "yn":
        wd = W[yes].float() - W[no].float()

    def sfx(i, j):
        full = tok(PRE + SUF.format(o=objs[i], f=attrs[j])).input_ids
        if full[:P0] != pre_ids:
            raise RuntimeError(f"tokenisation of the prefix changed within the full prompt: {objs[i]!r} / {attrs[j]!r}")
        return full[P0:] + tail

    def readout(h, last):
        ar = torch.arange(h.shape[0], device=h.device)
        hl = h[ar, last].float()
        if mode == "yn":
            s = hl @ wd
            lp = torch.log_softmax((hl.to(W.dtype) @ W.T).float(), -1)
            return s.cpu().numpy(), (lp[:, yes].exp() + lp[:, no].exp()).cpu().numpy()
        p1 = torch.softmax((h[ar, last - 1].to(W.dtype) @ W.T).float(), -1)
        p2 = torch.softmax((hl.to(W.dtype) @ W.T).float(), -1)
        P = p1[:, dig].clone()
        one = P[:, 1].clone()
        more = p2[:, dig].sum(1)
        P[:, 1] = one * (1 - more)
        ten = one * p2[:, dig[0]] if spec["split10"] else p1[:, spec["ten"]]
        P = torch.cat([P, ten[:, None]], 1)
        M = P.sum(1)
        E = (P @ torch.arange(11, device=P.device, dtype=P.dtype)) / M
        return E.cpu().numpy(), M.cpu().numpy(), P.cpu().numpy()

    def run_cached(pkv, seqs):
        B = len(seqs)
        Lm = max(map(len, seqs))
        ids = torch.tensor([x + [pad] * (Lm - len(x)) for x in seqs], device=device)
        msk = torch.tensor([[1] * len(x) + [0] * (Lm - len(x)) for x in seqs], device=device)
        am = torch.cat([torch.ones(B, P0, dtype=msk.dtype, device=device), msk], 1)
        c = copy.deepcopy(pkv)
        h = lm.model(input_ids=ids, attention_mask=am, past_key_values=c, use_cache=False).last_hidden_state
        out = readout(h, msk.sum(1) - 1)
        del c, h
        return out

    def run_full(seqs):
        full = [pre_ids + x for x in seqs]
        T = max(map(len, full))
        ids = torch.tensor([x + [pad] * (T - len(x)) for x in full], device=device)
        am = torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x in full], device=device)
        h = lm.model(input_ids=ids, attention_mask=am).last_hidden_state
        return readout(h, am.sum(1) - 1)

    def prefix_cache(B):
        return lm.model(input_ids=torch.tensor([pre_ids] * B, device=device), use_cache=True).past_key_values

    with torch.no_grad():
        test = [sfx(*c) for c in cells[:16]]
        s_c = run_cached(prefix_cache(len(test)), test)[0]
        s_f = run_full(test)[0]
        diff = float(np.abs(s_c - s_f).max())
        tol = 0.15 + 0.1 * float(np.abs(s_f).max()) if mode == "yn" else 0.5
        path = "cache" if diff <= tol else "full"
        if path == "full":
            log(
                work,
                f"  [{tag}] the cached-prefix path failed its self-check (largest difference {diff:.3f} > {tol:.3f}); using full forward passes (slow)",
            )
        if device == "cuda":
            sync(device)
            a0 = torch.cuda.memory_allocated()
            c1 = prefix_cache(1)
            sync(device)
            per = max(torch.cuda.memory_allocated() - a0, 1)
            del c1
            torch.cuda.empty_cache()
            tc = text_cfg(lm)
            act = 48 * tc.hidden_size * tc.num_hidden_layers * 2 * 2
            free = torch.cuda.mem_get_info()[0]
            B = int(0.45 * free / ((2 * per + act) if path == "cache" else (act * 8)))
            B = max(8, min(cap, B))
        else:
            per, B = 0, min(cap, 32)
        pkv = prefix_cache(B) if path == "cache" else None
        S = np.full(len(cells), np.nan, np.float32)
        M = np.full(len(cells), np.nan, np.float32)
        PP = np.full((len(cells), 11), np.nan, np.float32) if mode == "rate" else None
        t0 = time.time()
        last_print = t0
        for b in range(0, len(cells), B):
            if deadline and time.time() > deadline:
                raise Deadline(
                    f"[{tag}] reached --stop_after_hours at cell {b}/{len(cells)} (no result written for this task)"
                )
            cb = cells[b : b + B]
            seqs = [sfx(*c) for c in cb]
            if path == "cache":
                seqs_p = seqs + [seqs[0]] * (B - len(seqs))
                r_ = run_cached(pkv, seqs_p)
            else:
                r_ = run_full(seqs)
            S[b : b + len(cb)] = r_[0][: len(cb)]
            M[b : b + len(cb)] = r_[1][: len(cb)]
            if PP is not None:
                PP[b : b + len(cb)] = r_[2][: len(cb)]
            if time.time() - last_print > 60:
                done = b + len(cb)
                r = done / (time.time() - t0)
                log(
                    work,
                    f"  [{tag}] {done}/{len(cells)} cells, {r:.0f} cells/s, about {(len(cells) - done) / r / 60:.1f} minutes left",
                )
                last_print = time.time()
        sync(device)
        sec = time.time() - t0
    bad = int((~np.isfinite(S)).sum() + (~np.isfinite(M)).sum() + (0 if PP is None else (~np.isfinite(PP)).sum()))
    if bad:
        raise NonFinite(f"[{tag}] {bad} values are not finite")
    n, m = (len(objs), len(attrs)) if not limit else (1, len(cells))
    meta = {
        "path": path,
        "selftest_maxdiff": diff,
        "selftest_tol": tol,
        "batch": B,
        "cache_bytes_per_seq": int(per),
        "seconds": sec,
        "cells": len(cells),
        "cells_per_s": len(cells) / sec,
        "prompt": PROMPTS[prompt] if mode == "yn" else RATE[prompt],
        "low_mass_cells": int((M < 0.5).sum()),
        "mode": mode,
    }
    if mode == "rate":
        meta["digit_spec"] = spec
        meta["P"] = PP.reshape(n, m, 11) if not limit else PP
    return S.reshape(n, m) if not limit else S, M.reshape(n, m) if not limit else M, meta


def reps(lm, tok, objs, layers, device, bs, work, tag):
    """Representations at the name, in a neutral sentence and at the last token of the question, for the given layers."""
    import torch

    sink = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    nl = tok("\n", add_special_tokens=False).input_ids
    PRE = PROMPTS["v1"][0]
    pre_ids = tok(PRE).input_ids
    P0 = len(pre_ids)
    NEU = ITEMS["neutral_template"]
    TASK = ITEMS["task_suffix"]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def span(enc, a, b, shift, lo=0):
        s = [j + shift for j, (x, y) in enumerate(enc.offset_mapping) if x < b and y > a and j >= lo]
        if not s:
            raise RuntimeError("tokens of the object name not found")
        return s

    items = {"name": [], "neutral": [], "task": []}
    for o in objs:
        e = tok(o, add_special_tokens=False, return_offsets_mapping=True)
        items["name"].append(([sink] + nl + e.input_ids, span(e, 0, len(o), 1 + len(nl))))
        t = NEU.format(o=o)
        a = NEU.index("{o}")
        e = tok(t, add_special_tokens=False, return_offsets_mapping=True)
        items["neutral"].append(([sink] + e.input_ids, span(e, a, a + len(o), 1)))
        t = PRE + TASK.format(o=o)
        a = len(PRE) + TASK.index("{o}")
        e = tok(t, return_offsets_mapping=True)
        if e.input_ids[:P0] != pre_ids:
            raise RuntimeError(f"tokenisation of the task prefix changed: {o!r}")
        items["task"].append((e.input_ids, span(e, a, a + len(o), 0, lo=P0)))
    out = {}
    t0 = time.time()
    with torch.no_grad():
        for kind, its in items.items():
            mean = np.zeros((len(layers), len(objs), text_cfg(lm).hidden_size), np.float32)
            last = mean.copy() if kind != "name" else None
            for b in range(0, len(its), bs):
                ch = its[b : b + bs]
                T = max(len(x) for x, _ in ch)
                ids = torch.tensor([x + [pad] * (T - len(x)) for x, _ in ch], device=device)
                am = torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x, _ in ch], device=device)
                hs = lm.model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
                wts = torch.zeros(len(ch), T, device=device, dtype=torch.float32)
                for r, (_, p) in enumerate(ch):
                    wts[r, p] = 1.0 / len(p)
                lastpos = torch.tensor([len(x) - 1 for x, _ in ch], device=device)
                ar = torch.arange(len(ch), device=device)
                for li, L in enumerate(layers):
                    h = hs[L].float()
                    mean[li, b : b + len(ch)] = torch.einsum("bt,btd->bd", wts, h).cpu().numpy()
                    if last is not None:
                        last[li, b : b + len(ch)] = h[ar, lastpos].cpu().numpy()
                del hs
            for nm_, arr in (("mean", mean), ("last", last)):
                if arr is None:
                    continue
                if not np.isfinite(arr).all() or np.abs(arr).max() > 6e4:
                    raise NonFinite(
                        f"[{tag}] representations {kind}_{nm_} contain non-finite values or exceed the float16 range"
                    )
                out[f"{kind}_{nm_}"] = arr.astype(np.float16)
    sync(device)
    out["n_tokens_name"] = np.array([len(p) for _, p in items["name"]])
    return out, time.time() - t0


def tasks_for(nm, extras_prompts, which="round1"):
    if which == "round2":
        return [("score", d, "leuven_r1", v) for v in ("v1", "v2", "v3", "v4") for d in DOMS] + [
            ("rate", d, "leuven", r) for r in RATE for d in DOMS
        ]
    t = [("reps", d, None, None) for d in DOMS]
    t += [("score", d, "leuven", v) for v in ("v1", "v2", "v3", "v4") for d in DOMS]
    t += [("score", d, "extra", v) for v in extras_prompts for d in DOMS]
    return t


def out_path(work, nm, t, limited=False):
    kind, d, st, v = t
    base = work / ("limited" if limited else "out") / d
    return (
        base
        / {"reps": f"reps_{nm}.npz", "score": f"scores_{nm}_{st}_{v}.npz", "rate": f"rates_{nm}_{st}_{v}.npz"}[kind]
    )


def do_task(work, nm, m, tok, lm, t, device, deadline, limit=None):
    kind, d, st, v = t
    tag = f"{nm} {d} {kind} {st or ''} {v or ''}".strip()
    common = {
        "model": nm,
        "repo": m["repo"],
        "revision": m["revision"],
        "dtype": m["dtype"],
        "versions": json.dumps(versions()),
        "time": now(),
        "limited": bool(limit),
    }
    if kind == "reps":
        objs = ITEMS[d]["leuven"] + ITEMS[d]["extra"]
        if limit:
            objs = objs[:limit]
        bs = 16 if "27b" in nm else 64
        arrs, sec = reps(lm, tok, objs, m["layers"], device, bs, work, tag)
        save_npz(
            out_path(work, nm, t, bool(limit)),
            **arrs,
            names=np.array(objs),
            n_leuven=len(ITEMS[d]["leuven"]),
            layers=np.array(m["layers"]),
            neutral_template=ITEMS["neutral_template"],
            task_prefix=PROMPTS["v1"][0],
            task_suffix=ITEMS["task_suffix"],
            name_prefix="\n",
            meta=json.dumps({**common, "seconds": sec}),
        )
        return {"objects": len(objs), "seconds": sec}
    objs = ITEMS[d]["leuven" if st.startswith("leuven") else st]
    attrs = ITEMS[d]["attrs_r1new" if st == "leuven_r1" else "attrs"]
    S, M, meta = score_cells(
        lm,
        tok,
        objs,
        attrs,
        v,
        device,
        m["batch_cap"],
        deadline,
        work,
        tag,
        limit,
        mode="rate" if kind == "rate" else "yn",
    )
    if kind == "rate":
        P = meta.pop("P")
        save_npz(
            out_path(work, nm, t, bool(limit)),
            E=S,
            M=M,
            P=P,
            objects=np.array(objs),
            attrs=np.array(attrs),
            meta=json.dumps({**common, **meta}, ensure_ascii=False),
        )
    else:
        save_npz(
            out_path(work, nm, t, bool(limit)),
            S=S,
            M=M,
            objects=np.array(objs),
            attrs=np.array(attrs),
            meta=json.dumps({**common, **meta}, ensure_ascii=False),
        )
    return {k: meta[k] for k in ("cells", "seconds", "cells_per_s", "path", "batch", "selftest_maxdiff")}


def run_model(work, nm, tasks, device, deadline, override=None, limit=None):
    """Run the tasks of one model; on non-finite values in float16 the model is rerun in bfloat16."""
    import torch

    m = dict(MANIFEST["models"][nm])
    for attempt in range(2):
        todo = [t for t in tasks if not out_path(work, nm, t, bool(limit)).exists()]
        if not todo:
            log(work, f"{nm}: nothing to do")
            return True
        tl = time.time()
        tok, lm = load(work, nm, m["dtype"], device, override)
        log(work, f"{nm}: loaded in {m['dtype']} in {time.time() - tl:.0f} s; {len(todo)} tasks")
        try:
            for t in todo:
                t0 = time.time()
                rec = do_task(work, nm, m, tok, lm, t, device, deadline, limit)
                progress(
                    work, {"time": now(), "model": nm, "task": list(t), "status": "done", "dtype": m["dtype"], **rec}
                )
                log(
                    work,
                    f"  done {nm} {t}: {time.time() - t0:.0f} s"
                    + (
                        f", {rec['cells_per_s']:.0f} cells/s ({rec['path']}, batch {rec['batch']})"
                        if "cells_per_s" in rec
                        else ""
                    ),
                )
            return True
        except NonFinite as e:
            progress(work, {"time": now(), "model": nm, "status": "nonfinite", "dtype": m["dtype"], "msg": str(e)})
            if m["dtype"] == "bfloat16" or attempt == 1:
                log(work, f"{nm}: {e}; bfloat16 fails as well, model skipped (not in the results)")
                return False
            log(work, f"{nm}: {e}; moving the float16 results of this model to discarded/ and restarting in bfloat16")
            for t in tasks:
                p = out_path(work, nm, t, bool(limit))
                if p.exists():
                    q = work / "discarded" / p.parent.name / p.name
                    q.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(p, q)
            m["dtype"] = "bfloat16"
        finally:
            del lm
            if device == "cuda":
                torch.cuda.empty_cache()
    return False


def cmd_trial(a):
    work = pathlib.Path(a.work)
    device = device_of(a.device)
    nm = a.model
    deadline = time.time() + 3600 * a.stop_after_hours if a.stop_after_hours else None
    tasks = [("score", "Animals", "leuven", "v1"), ("reps", "Animals", None, None)]
    log(work, f"trial {nm} (device {device}){', only the first %d cells / objects' % a.limit if a.limit else ''}")
    ok = run_model(work, nm, tasks, device, deadline, a.model_dir, a.limit)
    if not ok:
        raise SystemExit("trial failed, see logs/run.log")
    recs = [json.loads(x) for x in (work / "logs" / "progress.jsonl").read_text().splitlines()]
    sc = [r for r in recs if r.get("model") == nm and r.get("status") == "done" and r["task"][0] == "score"][-1]
    rp = [r for r in recs if r.get("model") == nm and r.get("status") == "done" and r["task"][0] == "reps"][-1]
    rate = sc["cells_per_s"]
    sec_per_obj = rp["seconds"] / rp["objects"]
    p0 = MANIFEST["models"][nm]["params_b"]
    nleu = sum(len(ITEMS[d]["leuven"]) * len(ITEMS[d]["attrs"]) for d in DOMS)
    nex = sum(len(ITEMS[d]["extra"]) * len(ITEMS[d]["attrs"]) for d in DOMS)
    nobj = sum(len(ITEMS[d]["leuven"]) + len(ITEMS[d]["extra"]) for d in DOMS)
    print(
        f"\ntrial: {nm} scores {rate:.0f} cells/s ({sc['path']}, batch {sc['batch']}), representations {sec_per_obj * 1000:.0f} ms per object"
    )
    print(
        f"per model: Leuven, four phrasings, {4 * nleu} cells; extra objects {nex} cells per phrasing; representations of {nobj} objects"
    )
    print(
        "Extrapolated by the number of parameters (27B uses hybrid linear attention: a safety factor of 1.5 is applied when extrapolating from 7B, and extrapolating from a 27B trial to 7B is not accurate either), plus about three minutes per model for loading:"
    )
    tot = {1: 0.0, 4: 0.0}
    for k in ORDER:
        if a.models != "all" and k not in a.models.split(","):
            continue
        f = MANIFEST["models"][k]["params_b"] / p0 * (1.5 if "27b" in k and "27b" not in nm else 1.0)
        for ne in (1, 4):
            h = (4 * nleu + ne * nex) / (rate / f) / 3600 + nobj * sec_per_obj * f / 3600 + 0.05
            tot[ne] += h
        print(
            f"  {k:12s} extra objects with v1 only: {((4 * nleu + nex) / (rate / f) + nobj * sec_per_obj * f) / 3600 + 0.05:.1f} hours; with all four phrasings: {((4 * nleu + 4 * nex) / (rate / f) + nobj * sec_per_obj * f) / 3600 + 0.05:.1f} hours"
        )
    for ne in (1, 4):
        print(
            f"total (extra objects with {'v1 only' if ne == 1 else 'four phrasings'}): about {tot[ne]:.1f} hours; at {a.price} per hour about {tot[ne] * a.price:.0f} (without downloads and the trial)"
        )
    print("Use these estimates to choose the models to run and --stop_after_hours.")


def cmd_run(a):
    work = pathlib.Path(a.work)
    device = device_of(a.device)
    names = (ORDER2 if a.set == "round2" else ORDER) if a.models == "all" else a.models.split(",")
    extras = [v for v in a.extras_prompts.split(",") if v]
    deadline = time.time() + 3600 * a.stop_after_hours if a.stop_after_hours else None
    log(
        work,
        f"Run ({a.set}): models {names}, "
        + (f"phrasings for extra objects {extras}, " if a.set == "round1" else "")
        + f"device {device}, "
        + (f"no new task after {a.stop_after_hours} hours" if deadline else "no limit"),
    )
    status = {}
    for nm in names:
        try:
            status[nm] = run_model(work, nm, tasks_for(nm, extras, a.set), device, deadline, a.model_dir, a.limit)
        except Deadline as e:
            log(work, str(e))
            status[nm] = "deadline"
            break
        except Exception as e:
            log(work, f"{nm} failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            status[nm] = "error"
            progress(work, {"time": now(), "model": nm, "status": "error", "msg": f"{type(e).__name__}: {e}"})
            continue
        if a.cleanup and status[nm] is True:
            shutil.rmtree(model_dir(work, nm), ignore_errors=True)
            log(work, f"{nm}: model files deleted (--cleanup)")
    missing = [
        (nm, t)
        for nm in names
        for t in tasks_for(nm, extras, a.set)
        if not out_path(work, nm, t, bool(a.limit)).exists()
    ]
    log(
        work,
        f"finished: status per model {status}; results of {len(missing)} tasks missing"
        + (f", e.g. {missing[:5]}" if missing else ""),
    )


def cmd_pack(a):
    work = pathlib.Path(a.work)
    dest = pathlib.Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, src in (
        ("results_Animals.tar", work / "out" / "Animals"),
        ("results_Artifacts.tar", work / "out" / "Artifacts"),
        ("results_logs.tar", work / "logs"),
    ):
        if not src.exists():
            print("none", src)
            continue
        p = dest / name
        with tarfile.open(p, "w") as tf:
            tf.add(src, arcname=src.name if name != "results_logs.tar" else "logs")
        h = file_hash(p, "sha256")
        sums.append(f"{h}  {name}")
        print(f"{p}: {p.stat().st_size / 1e9:.2f} GB, sha256 {h}")
    (dest / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    print(
        "wrote",
        dest / "SHA256SUMS.txt",
        ". Download the three tar files and SHA256SUMS.txt; keep the Artifacts archive packed until its analysis is registered.",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "download", "trial", "run", "pack"])
    ap.add_argument("--work", default="/root/autodl-tmp/tl", help="working directory (models, results and logs)")
    ap.add_argument("--models", default="all", help="comma-separated, or all: " + ",".join(ORDER))
    ap.add_argument("--model", default="mistral-7b", help="model for the trial")
    ap.add_argument(
        "--extras_prompts",
        default="v1",
        help="phrasings used to score the extra objects, e.g. v1 or v1,v2,v3,v4 (only with --set round1)",
    )
    ap.add_argument(
        "--set",
        default="round2",
        choices=["round1", "round2"],
        help="which tasks run does: round2 is the second rental (2026-12-12), the column-selection test and the 0-10 ratings",
    )
    ap.add_argument(
        "--stop_after_hours",
        type=float,
        default=None,
        help="start no new task after this many hours (a batch in progress stops and its task writes no result)",
    )
    ap.add_argument("--price", type=float, default=6.0, help="price per hour, only for the cost estimate of the trial")
    ap.add_argument(
        "--cleanup",
        action="store_true",
        help="delete the files of a model once all its tasks are done, to save disk space",
    )
    ap.add_argument(
        "--source",
        default="modelscope",
        choices=["modelscope", "hf"],
        help="download source: modelscope (default; files are checked against the hashes of the pinned Hugging Face revision) or hf (Hugging Face, honours HF_ENDPOINT)",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dest", default="/root/autodl-tmp/tl_pack", help="output folder of pack")
    ap.add_argument(
        "--model_dir",
        default=None,
        help="for local tests: read the model from this folder, without checking a download",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="for local tests: only the first few cells / objects, results written to limited/",
    )
    a = ap.parse_args()
    {"check": cmd_check, "download": cmd_download, "trial": cmd_trial, "run": cmd_run, "pack": cmd_pack}[a.cmd](a)


if __name__ == "__main__":
    main()
