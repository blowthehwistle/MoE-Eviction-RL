# MoE Expert Cache Eviction with RL

MoE 모델의 GPU expert cache가 꽉 찼을 때 어떤 expert를 내보낼지(eviction)를 DQN·PPO로 학습해, LRU·LFU 같은 규칙 기반 정책보다 miss를 줄이는 프로젝트입니다.

- Model: [OLMoE-1B-7B](https://huggingface.co/allenai/OLMoE-1B-7B-0924), 환경: routing trace를 재생하는 cache 시뮬레이터 (layer 8, C=32)
- 실행 환경: Ubuntu 22.04.5, RTX 5060 Ti 16GB, CUDA 12.8, Python 3.11.18, PyTorch 2.11.0+cu128

## Quick start (CPU만, 데이터 내려받기 없음)
저장소에 든 Quick start용 routing trace(`data_small/`)와 학습된 모델(seed 0)로 바로 돌아갑니다.
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # uv 설치
cd expert_cache
uv sync
uv run pytest                                      # 단위 테스트 22개
uv run python -m scripts.eval.demo --show 1        # 평가 (약 20초)
```
`demo`는 test·ood 앞 20,000토큰을 cache 시뮬레이터로 재생하고, 정책별 결과를 터미널에 출력합니다.
```
=== test: layer 8, cache 32칸, 토큰 512~20511 ===
  LRU                miss rate 0.1321  hit rate 86.79%
  감쇠 LFU             miss rate 0.1160  hit rate 88.40%
  DQN (시드 0)         miss rate 0.1036  hit rate 89.64%
  ...
  --- Belady 대비 달성률 (무작위 0%, Belady 100%) ---
  DQN (시드 0)           54.9%
```
- `--show N`: DQN이 처음 N번 내보낼 때 후보 expert별 state(idle_time, recent_freq, reuse_prob)·Q값·선택을 보여 줌
- `--tokens 0`: test·ood 전체를 평가 (수십 분). seed 0 하나의 값이라 [RESULTS.md](expert_cache/results/RESULTS.md)의 seed 5개 평균과 조금 다름

짧게 학습해 보기 (CPU, 약 2~4분):
```bash
uv run python -m scripts.train.train_dqn --seed 0 --name try_dqn --set steps=15000 eval_every=5000
```
진행 상황(step, validation miss rate)이 터미널에 출력되고, 결과는 `results/runs/try_dqn/`에 저장됩니다.
- `test.yaml`: `test_best`(학습한 DQN의 test miss rate)와 비교용 `test_lru`, `test_decay`(감쇠 LFU). 예: 0.1136 / 0.1428 / 0.1297
- `curve.csv`: 학습 중 validation miss rate, `best.pt`: 모델

## 데이터
전체 데이터를 다시 만들 때만 필요합니다 ([DATA.md](expert_cache/DATA.md)).
```bash
bash scripts/data/get_data.sh                      # GPU 약 40분
```

## 학습
```bash
uv run python -m scripts.train.train_dqn --seed 0 --name main_dqn_s0
uv run python -m scripts.train.train_ppo --seed 0 --name main_ppo_s0
uv run python -m scripts.train.train_supervised --variant ours --seed 0 --name sup_ours_s0   # 비교용 지도학습
bash scripts/run/run_batch.sh configs/batch/batch_main.txt 6                                # 본 실험 전체 (seed 5개)
```
- 하이퍼파라미터: `configs/dqn.yaml`, `configs/ppo.yaml` (`--set lr=3e-4`로 변경)
- 결과: `results/runs/<이름>/`
- 학습된 모델 (seed 0): `results/runs/main_dqn_s0/best.pt`, `results/runs/main_ppo_s0/best.pt`

## 결과
[RESULTS.md](expert_cache/results/RESULTS.md). 그림은 `results/figs/`, 그림 데이터는 `results/`에 같은 이름으로 있습니다.

## 폴더 구조
```
expert_cache/
  cache/        환경(env.py, sim.py), 데이터 로더(data.py), 신경망(models.py), DQN(dqn.py), PPO(ppo.py)
  scripts/      data/, train/, eval/, run/
  configs/      하이퍼파라미터, 실험 목록
  tests/        단위 테스트
  results/      RESULTS.md, figs/, runs/, gen/
  data_small/   Quick start용 routing trace (24MB)
```

## 생성형 AI 사용
Claude Code: 코드 작성 보조, 선행 연구 검색·요약, 결과 정리와 슬라이드 문구 초안.
직접 한 일: 알고리즘 코드 검토, 단위 테스트·sanity check 확인, 실험 설계, 결과 해석.
