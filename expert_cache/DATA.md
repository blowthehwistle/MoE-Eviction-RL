# Dataset

공개 텍스트를 OLMoE-1B-7B에 넣어 **토큰마다 layer별 expert 8개(routing trace)** 를 기록하고, 학습·평가 때는 이 기록을 재생합니다.

## 데이터 만들기
```bash
bash scripts/data/get_data.sh   
```
| 순서 | 스크립트 (`scripts/data/`) | 결과 |
| --- | --- | --- |
| ① 텍스트 내려받기 | `build_sft_mix.py`, `build_texts.py` | `data/texts.jsonl` |
| ② routing trace 기록 | `collect_traces.py` | `data/traces.pt` |
| ③ train / test / ood 나누기 | `build_streams.py` | `data/streams.pt` |

## Quick start용 데이터: `data_small/layer8.npz` (저장소 포함, 24MB)
layer 7·8 trace만 잘라 둔 파일. `data/`가 없으면 자동으로 사용합니다 (평가, layer 8 학습 가능).

## train / test / ood
| 구분 | 데이터셋 (domain) | 토큰 수 |
| --- | --- | --- |
| train (뒤 10%는 validation) | MathInstruct, Open-Platypus (math), CodeAlpaca (code), UltraChat, Alpaca-GPT4 (chat) | 184만 |
| test | train과 같은 데이터셋, 학습에 안 쓴 문서 20% | 45만 |
| ood | WikiQA (qa), WikiText-2 (wiki) | 9.6만 |

Episode: train에서 무작위 위치의 연속 2,048토큰 (앞 512토큰은 LRU warm-up). 평가는 stream 전체를 한 번 재생.

## 데이터셋 출처
| 데이터셋 | Hugging Face ID | revision | 라이선스 |
| --- | --- | --- | --- |
| OLMoE-1B-7B (모델) | `allenai/OLMoE-1B-7B-0924` | `6d84c48` | Apache-2.0 |
| MathInstruct | `TIGER-Lab/MathInstruct` | `b4fdc32` | MIT |
| Open-Platypus | `garage-bAInd/Open-Platypus` | `37141ed` | 하위 데이터셋마다 다름 |
| CodeAlpaca-20k | `sahil2801/CodeAlpaca-20k` | `152bb5e` | CC-BY-4.0 |
| UltraChat-200k | `HuggingFaceH4/ultrachat_200k` | `8049631` | MIT |
| Alpaca-GPT4 | `vicgalle/alpaca-gpt4` | `f7e3ded` | CC-BY-NC-4.0 (비상업) |
| WikiQA | `microsoft/wiki_qa` | `3f10467` | other |
| WikiText-2 | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | `b08601e` | CC-BY-SA-3.0 |
