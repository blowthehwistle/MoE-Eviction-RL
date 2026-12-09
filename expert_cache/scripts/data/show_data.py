"""스트림의 실제 텍스트를 터미널에서 본다.

  uv run python -m scripts.data.show_data --stream train                 # 블록 목록 (도메인, 문서 수, 토큰 수)
  uv run python -m scripts.data.show_data --stream train --block 3       # 3번 블록의 문서 텍스트 전부
  uv run python -m scripts.data.show_data --stream test --block 0 --chars 300   # 문서마다 앞 300자만
"""
import argparse
import json

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--stream", default="train", choices=["train", "test", "ood"])
ap.add_argument("--block", type=int, default=None)
ap.add_argument("--chars", type=int, default=None)
ap.add_argument("--texts", default="data/texts.jsonl")
args = ap.parse_args()

d, s = torch.load("data/traces.pt"), torch.load("data/streams.pt")
st, doms = s["streams"][args.stream], s["domains"]
L = np.diff(d["offs"].numpy())
ends = [b[0] for b in st["blocks"][1:]] + [len(st["docs"])]


def doc_text(i):
    """문서 i의 텍스트. SFT 문서는 texts.jsonl의 i번째 줄, WikiText 조각은 수집 때와 같은 방식으로 다시 자른다.
    (trace는 앞 2048토큰까지만 있으므로, 그보다 긴 문서는 뒷부분이 trace에 없다)"""
    if d["split"][i] == "sft":
        with open(args.texts) as f:
            for j, line in enumerate(f):
                if j == i:
                    return json.loads(line)["text"]
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/OLMoE-1B-7B-0924")
    ids = tok("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])).input_ids
    j = i - d["split"].index("wikitext")
    return tok.decode(ids[j * d["max_len"]:(j + 1) * d["max_len"]])


if args.block is None:
    pos = 0
    print(f"{'블록':>4} {'도메인':6} {'문서':>4} {'토큰':>6} {'스트림 위치(토큰)':>14}")
    for b, ((start, k), end) in enumerate(zip(st["blocks"], ends)):
        n = int(L[st["docs"][start:end]].sum())
        print(f"{b:4d} {doms[k]:6} {end - start:4d} {n:6d} {pos:14d}")
        pos += n
else:
    start, k = st["blocks"][args.block]
    for i in st["docs"][start:ends[args.block]]:
        t = doc_text(i)
        print(f"===== 문서 {i} ({d['source'][i]}, {doms[k]}, {L[i]} 토큰) =====")
        print(t if args.chars is None else t[:args.chars] + (" …" if len(t) > args.chars else ""))
        print()
