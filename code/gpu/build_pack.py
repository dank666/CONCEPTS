"""Build the package for the GPU server: items.json (objects, attributes, prompts) and manifest.json
(pinned model revisions and per-file hashes).
"""

import hashlib
import json
import pathlib
import sys
import tarfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
GPU = ROOT / "code" / "gpu"
sys.path.insert(0, str(ROOT / "code"))
MODELS = {
    "mistral-7b": (
        "mistralai/Mistral-7B-v0.1",
        "27d67f1b5f57dc0953326b2601d68371d40ea8da",
        "float16",
        7.24,
        32,
        [5],
        512,
    ),
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796", "float16", 7.62, 28, [9], 512),
    "olmo-2-7b": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032", "float16", 7.30, 32, [11], 512),
    "gemma-7b": ("google/gemma-7b", "ff6768d9368919a1f025a54f9f5aa0ee591730bb", "bfloat16", 8.54, 28, [8], 512),
    "qwen3.6-27b": ("Qwen/Qwen3.6-27B", "1cda14dd71a3f47115850eb790f416f165da1cb5", "bfloat16", 27.78, 64, [], 128),
    "qwen2.5-3b": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b", "float16", 3.09, 36, [12], 512),
}
KEEP = lambda p: (
    "/" not in p
    and (
        p.endswith(".safetensors")
        or p.endswith(".json")
        or p in ("tokenizer.model", "merges.txt", "vocab.json", "chat_template.jinja")
    )
    and p not in ("configuration.json",)
)
MS_REPO = {
    "mistral-7b": "mistralai/Mistral-7B-v0.1",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B",
    "olmo-2-7b": "allenai/OLMo-2-1124-7B",
    "gemma-7b": "google/gemma-7b",
    "qwen3.6-27b": "Qwen/Qwen3.6-27B",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B",
}


def get(url, tries=5):
    import time

    for t in range(tries):
        try:
            return json.load(
                urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=60)
            )
        except Exception as e:
            if t == tries - 1:
                raise
            print("  retry", url[:60], type(e).__name__)
            time.sleep(3)


def tree(repo, rev):
    """Files of a Hugging Face repository at a revision, with sha256 of the LFS files."""
    t = get(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=1")
    if any(x.get("lfs") and set(x["lfs"]["oid"]) <= {"*"} for x in t):
        sib = {
            s["rfilename"]: s
            for s in get(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true")["siblings"]
        }
        for x in t:
            if x.get("lfs"):
                h = (sib.get(x["path"], {}).get("lfs") or {}).get("sha256", "")
                if len(h) != 64 or set(h) <= {"*"}:
                    raise SystemExit(f"{repo}/{x['path']}: no sha256 available")
                x["lfs"]["oid"] = h
    return t


def check_ms(nm, files):
    """Check that the ModelScope copy of a repository has the same files as the pinned revision."""
    ms = {
        f["Path"]: f
        for f in get(
            f"https://www.modelscope.cn/api/v1/models/{MS_REPO[nm]}/repo/files?Recursive=true&Revision=master"
        )["Data"]["Files"]
    }
    bad = [
        f["path"]
        for f in files
        if f["path"] not in ms
        or ms[f["path"]].get("Size") != f["size"]
        or (f["hash_kind"] == "sha256" and ms[f["path"]].get("Sha256") != f["hash"])
    ]
    if bad:
        raise SystemExit(f"{nm}: ModelScope {MS_REPO[nm]} differs from the pinned Hugging Face revision: {bad}")


def items():
    import answers
    import extra_objects

    out = {
        "prompts": {v: list(p) for v, p in answers.PROMPTS.items()},
        "neutral_template": extra_objects.NEUTRAL,
        "task_suffix": "Object: {o}\nProperty:",
    }
    assert (
        out["prompts"]["v1"][0] + out["task_suffix"].format(o="x") == answers.PROMPTS["v1"][0] + "Object: x\nProperty:"
    )
    for d, extra in (
        ("Animals", extra_objects.extra_names()),
        ("Artifacts", json.loads(extra_objects.OBJ_ART.read_text())["names"]),
    ):
        _, words, attrs, _, _ = answers.items(d)
        lv = {w.lower() for w in words}
        dup = [e for e in extra if e.lower() in lv]
        if dup:
            raise SystemExit(f"{d}: extra objects share names with Leuven objects: {dup}")
        out[d] = {"leuven": list(words), "attrs": list(attrs), "extra": list(extra)}
    import round2

    out["rate_prompts"] = {r: list(p) for r, p in round2.RATE_PROMPTS.items()}
    for d in ("Animals", "Artifacts"):
        out[d]["attrs_r1new"] = round2.new_attrs(d)
    return out


def manifest():
    ms = {}
    for nm, (repo, rev, dt, pb, L, extra_layers, cap) in MODELS.items():
        files = []
        for x in tree(repo, rev):
            if x["type"] != "file" or not KEEP(x["path"]):
                continue
            if x.get("lfs"):
                files.append(
                    {"path": x["path"], "size": x["lfs"]["size"], "hash": x["lfs"]["oid"], "hash_kind": "sha256"}
                )
            else:
                files.append({"path": x["path"], "size": x["size"], "hash": x["oid"], "hash_kind": "git_sha1"})
        if not any(f["path"].endswith(".safetensors") for f in files):
            raise SystemExit(f"{nm} has no safetensors weights")
        check_ms(nm, files)
        layers = sorted(set(range(4, L + 1, 4)) | {L} | set(extra_layers))
        ms[nm] = {
            "repo": repo,
            "revision": rev,
            "ms_repo": MS_REPO[nm],
            "dtype": dt,
            "params_b": pb,
            "num_layers": L,
            "layers": layers,
            "batch_cap": cap,
            "files": files,
        }
        print(nm, len(files), "files", round(sum(f["size"] for f in files) / 1e9, 1), "GB, layers stored", layers)
    return {"models": ms, "note": "revisions as in the paper; Qwen3.6-27B is main as of 2026-12-06"}


def main():
    it = items()
    (GPU / "items.json").write_text(json.dumps(it, ensure_ascii=False, indent=1), encoding="utf-8")
    for d in ("Animals", "Artifacts"):
        print(d, "Leuven", len(it[d]["leuven"]), "extra", len(it[d]["extra"]), "attributes", len(it[d]["attrs"]))
    if "--refresh_manifest" in sys.argv or not (GPU / "manifest.json").exists():
        mf = manifest()
        (GPU / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        print("Keeping the existing manifest.json (add --refresh_manifest to fetch it again from HF)")
    out = ROOT / "data" / "gpu"
    out.mkdir(parents=True, exist_ok=True)
    tgz = out / "truelattice_gpu.tar.gz"
    with tarfile.open(tgz, "w:gz") as tf:
        for f in ("run_gpu.py", "items.json", "manifest.json", "requirements.txt"):
            tf.add(GPU / f, arcname=f"truelattice_gpu/{f}")
        tf.add(GPU / "README.md", arcname="truelattice_gpu/README.md")
    h = hashlib.sha256(tgz.read_bytes()).hexdigest()
    print("wrote", tgz, f"{tgz.stat().st_size / 1e3:.0f} KB", "sha256", h)


if __name__ == "__main__":
    main()
