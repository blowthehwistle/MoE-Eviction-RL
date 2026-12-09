"""데이터 1단계: 공개 SFT 데이터 6종에서 같은 개수씩 뽑아 하나의 텍스트 목록으로 만든다.
(처음 주제였던 Ada-K 단계에서 만든 스크립트를 2026-12-02에 이 폴더로 옮겼다. 출처 구성은 Ada-K 논문 Appendix E의 SFT 소스, LIMA는 gated라 제외.)
OLMoE-1B-7B는 base 모델(채팅 학습 전)이라 채팅 템플릿 대신 단순한 "질문/답변" 텍스트 형식을 쓴다.

실행: uv run python -m scripts.data.build_sft_mix        # 기본 소스당 1700개 → 약 10.2k
다음 단계: scripts/data/build_texts.py (CodeAlpaca 추가 후 data/texts.jsonl)
결과: data/sft_mix.jsonl  (한 줄 = {"source": ..., "text": ...})
"""
import argparse
import json
import os
import random

from datasets import load_dataset


def fmt(instruction, response, inp=""):
    """instruction(+input)과 response를 한 덩어리 텍스트로 합친다."""
    q = instruction.strip() + (("\n\n" + inp.strip()) if inp and inp.strip() else "")
    return f"Question: {q}\n\nAnswer: {response.strip()}"


def alpaca_like(ex):                    # alpaca-gpt4, CodeAlpaca: instruction / input / output
    return fmt(ex["instruction"], ex["output"], ex.get("input", ""))


def ultrachat(ex):                      # 여러 턴 대화: user/assistant 메시지를 순서대로 이어 붙임
    turns = [("Question: " if m["role"] == "user" else "Answer: ") + m["content"].strip() for m in ex["messages"]]
    return "\n\n".join(turns)


# (HF 이름, config, split, 변환 함수, 거를 조건)
SOURCES = {
    "alpaca_gpt4": ("vicgalle/alpaca-gpt4", None, "train", alpaca_like, None),
    "ultrachat":   ("HuggingFaceH4/ultrachat_200k", None, "train_sft", ultrachat, None),
    "platypus":    ("garage-bAInd/Open-Platypus", None, "train", lambda e: fmt(e["instruction"], e["output"]), None),
    "codealpaca":  ("sahil2801/CodeAlpaca-20k", None, "train", alpaca_like, None),
    "wikiqa":      ("microsoft/wiki_qa", None, "train", lambda e: fmt(e["question"], e["answer"]),
                    lambda e: e["label"] == 1),          # 정답 문장(label=1)만 사용
    "mathinstruct": ("TIGER-Lab/MathInstruct", None, "train", lambda e: fmt(e["instruction"], e["output"]), None),
}

ap = argparse.ArgumentParser()
ap.add_argument("--per-source", type=int, default=1700)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="data/sft_mix.jsonl")
args = ap.parse_args()

rows = []
for name, (hf, cfg, split, conv, keep) in SOURCES.items():
    # streaming: 전체를 받지 않고 앞에서부터 읽음. shuffle은 buffer 안에서 섞는 근사 셔플 (seed 고정)
    ds = load_dataset(hf, cfg, split=split, streaming=True).shuffle(seed=args.seed, buffer_size=20_000)
    got = []
    for ex in ds:
        if keep and not keep(ex):
            continue
        text = conv(ex)
        if len(text) > 20:                                 # 빈 응답 같은 깨진 예시 제외
            got.append({"source": name, "text": text})
        if len(got) == args.per_source:
            break
    print(f"{name:13s} {len(got)}")
    rows += got

random.Random(args.seed).shuffle(rows)                     # 소스가 섞이게
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"saved {args.out}: {len(rows)} samples")
