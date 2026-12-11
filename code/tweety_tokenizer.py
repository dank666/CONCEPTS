"""Build tokenizer.json for Tweety-7B-Dutch, which ships only a GPT-2 style vocab.json and merges.txt.

Byte-level BPE as in GPT-2 (byte-level pre-tokenisation with the GPT-2 regex, no prefix space); the special tokens
follow added_tokens_decoder of tokenizer_config.json.

    python tweety_tokenizer.py <model folder>
"""

import json
import sys

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers


def main(folder):
    vocab = json.load(open(f"{folder}/vocab.json", encoding="utf-8"))
    with open(f"{folder}/merges.txt", encoding="utf-8") as f:
        merges = [tuple(line.rstrip("\n").split(" ")) for line in f if line.strip() and not line.startswith("#version")]
    tk = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tk.decoder = decoders.ByteLevel()
    added = json.load(open(f"{folder}/tokenizer_config.json", encoding="utf-8"))["added_tokens_decoder"]
    tk.add_special_tokens(
        [
            AddedToken(v["content"], special=True, normalized=False)
            for _, v in sorted(added.items(), key=lambda x: int(x[0]))
        ]
    )
    for k, v in added.items():
        assert tk.token_to_id(v["content"]) == int(k), (k, v["content"], tk.token_to_id(v["content"]))
    tk.save(f"{folder}/tokenizer.json")
    print("wrote", f"{folder}/tokenizer.json", tk.get_vocab_size())


if __name__ == "__main__":
    main(sys.argv[1])
