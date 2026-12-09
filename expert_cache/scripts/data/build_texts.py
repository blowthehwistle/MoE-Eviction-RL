"""caching 프로젝트의 텍스트 목록(data/texts.jsonl)을 만든다.

  1. Ada-K 때 만든 sft_mix.jsonl(6개 출처 × 최대 1,700개, scripts/data/build_sft_mix.py)을 순서 그대로 옮긴다.
     trace 문서 번호를 유지하기 위해서다.
  2. code가 다른 도메인보다 훨씬 작아서(16만 토큰) CodeAlpaca-20k에서 문서를 더 뽑아 code를 총 --code-total개로 맞춘다.
     - CodeAlpaca 전체를 불러와 build_sft_mix.py와 같은 형식으로 바꾸고, 이미 쓴 1,700개와 텍스트가 같은 행은 뺀다.
     - 남은 행에서 seed로 무작위 추출. 원본 행 번호(hf_row)를 기록한다 (기존 1,700개도 텍스트 일치로 행 번호를 찾아 기록).

한 줄 = {"source", "hf_id", "hf_row"(code만, 나머지 null), "text"}
실행: uv run python -m scripts.data.build_texts
"""
import argparse
import json

import numpy as np
from datasets import load_dataset

HF_ID = {"alpaca_gpt4": "vicgalle/alpaca-gpt4", "ultrachat": "HuggingFaceH4/ultrachat_200k",
         "platypus": "garage-bAInd/Open-Platypus", "codealpaca": "sahil2801/CodeAlpaca-20k",
         "wikiqa": "microsoft/wiki_qa", "mathinstruct": "TIGER-Lab/MathInstruct"}
CODE_REV = "152bb5e9a29651266b018106053980070a0521a1"     # CodeAlpaca-20k 버전 고정 (2026-11-24 기준 최신)

ap = argparse.ArgumentParser()
ap.add_argument("--sft", default="data/sft_mix.jsonl")
ap.add_argument("--code-total", type=int, default=8000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="data/texts.jsonl")
args = ap.parse_args()


def fmt(instruction, response, inp=""):
    """build_sft_mix.py의 fmt와 같은 형식 (Question/Answer)."""
    q = instruction.strip() + (("\n\n" + inp.strip()) if inp and inp.strip() else "")
    return f"Question: {q}\n\nAnswer: {response.strip()}"


old = [json.loads(l) for l in open(args.sft)]
ds = load_dataset(HF_ID["codealpaca"], split="train", revision=CODE_REV)
code_texts = [fmt(e["instruction"], e["output"], e.get("input", "")) for e in ds]
row_of = {}
for r, t in enumerate(code_texts):
    row_of.setdefault(t, r)                                # 중복 텍스트는 첫 행 번호

rows = []
for o in old:
    rows.append(dict(source=o["source"], hf_id=HF_ID[o["source"]],
                     hf_row=row_of.get(o["text"]) if o["source"] == "codealpaca" else None, text=o["text"]))
used = {o["text"] for o in old if o["source"] == "codealpaca"}
missing = sum(r["hf_row"] is None for r in rows if r["source"] == "codealpaca")
assert missing == 0, f"기존 code 문서 {missing}개의 원본 행을 못 찾음 (형식 또는 버전 차이)"

# 아직 안 쓴, 텍스트가 겹치지 않는, 너무 짧지 않은 행 (build_sft_mix.py와 같은 기준: 20자 초과)
seen, cand = set(used), []
for r, t in enumerate(code_texts):
    if t not in seen and len(t) > 20:
        cand.append(r)
        seen.add(t)
n_add = args.code_total - len(used)
pick = np.random.default_rng(args.seed).choice(cand, n_add, replace=False)
for r in sorted(pick):
    rows.append(dict(source="codealpaca", hf_id=HF_ID["codealpaca"], hf_row=int(r), text=code_texts[r]))

with open(args.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"CodeAlpaca 행 {len(ds)}개, 중복 제거 후 후보 {len(cand)}개에서 {n_add}개 추가 → code 총 {len(used) + n_add}개")
print(f"saved {args.out}: {len(rows)}줄 (앞 {len(old)}줄은 sft_mix.jsonl과 같은 순서)")
