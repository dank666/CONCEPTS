"""Hidden states of a causal language model for the exemplar names, averaged over the name's tokens, for every layer.

python embeddings.py --model Qwen/Qwen2.5-3B --out data/embeddings/qwen2.5-3b.npz
"""

import argparse
import csv
import importlib.util
import os
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from pipeline import DROP, dutch_name, english_name


def check_network_env():
    """Check proxy and mirror settings before downloading a model."""
    proxies = " ".join(
        os.environ.get(k, "")
        for k in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
    )
    if "socks" in proxies.lower() and importlib.util.find_spec("socksio") is None:
        sys.exit("A SOCKS proxy is set but the socksio package is missing: pip install socksio")
    if not os.environ.get("HF_ENDPOINT"):
        print("Note: HF_ENDPOINT is not set; connecting to huggingface.co. Set HF_ENDPOINT to use a mirror.")


def exemplar_names(path, names_mode="orig"):
    names = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        e = r["exemplar_nl"]
        if e in DROP:
            continue
        names[(r["category"], e)] = (
            dutch_name(e) if names_mode == "nl" else english_name(e, r["exemplar_en"], names_mode)
        )
    return names


def load_offloaded(name, dtype, device, folder):
    """Load a model with the decoder layers offloaded to disk and read layer by layer."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(name)
    with init_empty_weights():
        skel = AutoModel.from_config(cfg)
    dm = {}
    for child, mod in skel.named_children():
        if child == "layers":
            dm.update({f"layers.{i}": "disk" for i in range(len(mod))})
        else:
            dm[child] = device
    os.makedirs(folder, exist_ok=True)
    return AutoModel.from_pretrained(name, dtype=dtype, device_map=dm, offload_folder=folder).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--template", default="{}", help='template for the name, e.g. "a {}"; default: the name alone')
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument(
        "--prefix", default="\n", help='text between the sink token and the name; default a newline ("" disables it)'
    )
    ap.add_argument(
        "--batch", type=int, default=None, help="names per batch; 0 = all at once. Default 1, or 0 with --offload"
    )
    ap.add_argument(
        "--offload",
        default=None,
        help="folder for disk offloading: decoder weights stay on disk and are read layer by layer",
    )
    ap.add_argument(
        "--names",
        choices=["orig", "disamb", "nl"],
        default="orig",
        help="disamb: ambiguous English names replaced (pipeline.AMBIGUOUS), add _disamb to the output name; "
        "nl: the original Dutch names of the norms, add _nl to the output name",
    )
    args = ap.parse_args()
    if not os.path.isdir(args.model):
        check_network_env()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype) if device != "cpu" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.offload:
        model = load_offloaded(args.model, dtype, device, args.offload)
    else:
        model = AutoModel.from_pretrained(args.model, dtype=dtype).to(device).eval()
    bs = args.batch if args.batch is not None else (0 if args.offload else 1)

    sink = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    pre = tok(args.prefix, add_special_tokens=False)["input_ids"] if args.prefix else []
    names = exemplar_names(args.data, args.names)
    keys = sorted(names)
    items = []
    for k in keys:
        text = args.template.format(names[k])
        start = text.index(names[k])
        end = start + len(names[k])
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        span = [j for j, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]
        items.append(([sink] + pre + enc["input_ids"], [j + 1 + len(pre) for j in span]))
    n_tok = [len(p) for _, p in items]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bs = bs or len(items)
    layers, toknorm = [], []
    with torch.no_grad():
        for b0 in range(0, len(items), bs):
            chunk = items[b0 : b0 + bs]
            T = max(len(x) for x, _ in chunk)
            ids = torch.tensor([x + [pad] * (T - len(x)) for x, _ in chunk], device=device)
            mask = None
            if any(len(x) < T for x, _ in chunk):
                mask = torch.tensor([[1] * len(x) + [0] * (T - len(x)) for x, _ in chunk], device=device)
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
            for r, (_, p) in enumerate(chunk):
                pos = torch.tensor(p, device=device)
                layers.append(torch.stack([h[r, pos].float().mean(0) for h in hs]).cpu().numpy())
                toknorm.append(torch.stack([h[r, pos].float().norm(dim=-1) for h in hs]).cpu().numpy())
            if len(items) > 50 and (b0 + len(chunk)) // 50 > b0 // 50:
                print(f"{b0 + len(chunk)}/{len(items)}")
    L = np.stack(layers, 1)
    med = np.median(np.concatenate(toknorm, axis=1), axis=1)
    ratio = np.stack([t.max(1) / med for t in toknorm], 1)
    share = (ratio > 3).mean(1)
    print(
        f"second-sink check: share of names whose token norm exceeds three times the layer median, at most {share.max():.1%}"
        f" (layer {int(share.argmax())}), largest ratio {ratio.max():.1f}"
    )
    big = float(np.abs(L).max())
    if not np.isfinite(L).all() or big > 6e4:
        sys.exit(
            f"embeddings contain inf/nan or exceed the float16 range (max |x| = {big:.3g}): "
            f"extract again with --dtype bfloat16 or float32"
        )
    L = L.astype(np.float16)
    np.savez_compressed(
        args.out,
        X_layers=L,
        X=L[-1].astype(np.float32),
        category=np.array([k[0] for k in keys]),
        exemplar_nl=np.array([k[1] for k in keys]),
        **(
            {"exemplar_input": np.array([names[k] for k in keys])}
            if args.names == "nl"
            else {"exemplar_en": np.array([names[k] for k in keys])}
        ),
        n_tokens=np.array(n_tok),
        sink_token=tok.decode([sink]),
        max_token_norm_ratio=ratio.astype(np.float32),
        pooling="position 0 holds the sink token, followed by the prefix; hidden states are averaged over the tokens of the name",
        prefix=args.prefix,
        model=args.model,
        template=args.template,
        names=args.names,
        batch=bs,
        offload=bool(args.offload),
    )
    print(
        f"wrote {args.out}: {L.shape[1]} names, {L.shape[0]} layers, dimension {L.shape[2]}, "
        f"sink token {tok.decode([sink])!r}, device {device}"
    )


if __name__ == "__main__":
    main()
