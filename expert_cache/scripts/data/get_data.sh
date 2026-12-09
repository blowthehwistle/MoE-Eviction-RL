#!/bin/bash
# 데이터 전체 만들기: 공개 데이터셋 내려받기 → OLMoE routing 기록 → train/test/ood 스트림.
# 결과는 모두 data/ 에 생긴다 (용량이 커서 git에는 올리지 않음). 출처·버전·라이선스는 DATA.md.
#   bash scripts/data/get_data.sh            (expert_cache/ 안에서 실행)
# 필요: 인터넷 (Hugging Face에서 데이터셋과 OLMoE-1B-7B 약 14GB를 내려받음), GPU 약 15GB, 전체 약 40분.
set -e
cd "$(dirname "$0")/../.."
mkdir -p data

# 1. 텍스트 내려받기: Hugging Face 공개 SFT 데이터 6종에서 출처당 최대 1,700개 (seed 0)
#    MathInstruct, Open-Platypus, CodeAlpaca-20k, UltraChat-200k, Alpaca-GPT4, WikiQA
#    → data/sft_mix.jsonl
uv run python -m scripts.data.build_sft_mix

# 2. code 도메인 보강: CodeAlpaca-20k에서 6,300개를 더 뽑아 code를 8,000개로 맞춤 (seed 0)
#    → data/texts.jsonl (한 줄 = 출처, Hugging Face ID, 원본 행 번호, 텍스트)
uv run python -m scripts.data.build_texts

# 3. routing 기록 (GPU): OLMoE-1B-7B에 텍스트를 넣고, 토큰마다 16개 layer가 고른 expert 8개를 저장
#    WikiText-2(test)도 여기서 내려받아 2,048토큰 조각으로 넣음
#    → data/traces.pt (문서마다 토큰 × 16 layer × 8 expert 번호)
uv run python -m scripts.data.collect_traces

# 4. 스트림 만들기: 문서를 도메인 블록으로 이어 붙여 train / test / ood(학습에 없는 qa·wiki) 순서를 정함 (seed 0)
#    → data/streams.pt
uv run python -m scripts.data.build_streams

# (선택) 추가 실험용 데이터 — 본 실험(DQN·PPO 학습)에는 필요 없음
# uv run python -m scripts.data.collect_attention --layers 8     # attention 특징 실험 (GPU) → data/attention_L8.pt
# uv run python -m scripts.data.build_cost --layer 8             # 혼합 정밀도 토의용 → data/cost_L8_*.npy

echo "데이터 완료: $(ls data)"
