"""학습된 DQN의 trajectory를 결정 단위로 기록한다: (s_k, a_k, r_k, Δt_k).
그림 10과 같은 구간(test, layer 8, C=32)을 같은 절차(직전 512토큰을 LRU로 채움)로 재생한다.

  results/trajectory_dqn.csv        결정마다 한 줄: 시각, 후보 수, 고른 expert와 그 특징, Q값, Belady의 선택, 보상, Δt
  results/method_net_state.csv 첫 결정의 state 전체: 후보마다 특징 3개, Q값, 실제 다음 사용까지 토큰 수

보상은 학습 환경과 같은 귀속 보상: 내보낸 expert가 d토큰 뒤 다시 쓰이면 −γ^d (γ=0.99), 구간 안에서 안 쓰이면 0.
(학습 때는 여기에 reward_scale 0.1을 곱한다)
실행: uv run python -m scripts.eval.show_trajectory [--start 428512 --length 64]
"""
import argparse

import numpy as np
import pandas as pd
import torch
import yaml

from cache.data import load_stream
from cache.env import IDLE_CAP, EvictionEnv, reuse_prob_table
from cache.models import QNet

ap = argparse.ArgumentParser()
ap.add_argument("--start", type=int, default=428512)   # 그림 10의 구간
ap.add_argument("--length", type=int, default=64)
args = ap.parse_args()
L, C = 8, 32

full, _, _ = load_stream("train")
tr = full[:int(len(full) * 0.9)]
P = reuse_prob_table(tr[:, L - 1], tr[:, L], horizon=16)
te, _, _ = load_stream("test")
cfg = yaml.safe_load(open("results/runs/main_dqn_s0/config.yaml"))
q = QNet(len(cfg["features"]), cfg["hidden"], cfg["dueling"])
q.load_state_dict(torch.load("results/runs/main_dqn_s0/best.pt"))
env = EvictionEnv(te[:, L], te[:, L - 1], P, C=C, warm=512, gamma=cfg["gamma"], reward_mode="attributed",
                  features=tuple(cfg["features"]))

rows, k = [], 0
obs = env.reset(args.start, args.length)
while obs is not None:
    c, t = env.cand.copy(), env.t
    with torch.no_grad():
        qv = q(torch.from_numpy(obs)[None], torch.ones(1, len(obs), dtype=torch.bool))[0].numpy()
    a = int(qv.argmax())
    nu = env.next_use[t, c] - t                                   # 후보마다 실제 다음 사용까지 토큰 수 (평가용, 정책은 모름)
    if k == 0:                                                    # 첫 결정의 state 전체
        pd.DataFrame(dict(expert=c, idle_tokens=np.minimum(t - env.last[c], IDLE_CAP), idle_time=obs[:, 0], recent_freq=obs[:, 1],
                          reuse_prob=obs[:, 2], Q=qv, next_use=nu, dqn_choice=np.arange(len(c)) == a,
                          belady_choice=np.arange(len(c)) == int(nu.argmax())))\
            .sort_values("Q", ascending=False).round(4).to_csv("results/method_net_state.csv", index=False)
    need = env.pending[0]                                         # 이번 결정으로 자리를 만들어 줄 miss expert
    row = dict(k=k, token=t - args.start, miss_expert=int(need), n_cand=len(c), evict=int(c[a]),
               idle_tokens=int(min(t - env.last[c[a]], IDLE_CAP)), recent_freq=round(float(obs[a, 1]), 3),
               reuse_prob=round(float(obs[a, 2]), 3), Q=round(float(qv[a]), 3), next_use=int(nu[a]),
               belady_evict=int(c[nu.argmax()]), belady_next_use=int(nu.max()))
    obs, r, done = env.step(a)
    row.update(reward=round(float(r), 4), dt=None if done else env.dt)   # dt: 다음 결정까지 지난 토큰 수
    rows.append(row)
    k += 1
df = pd.DataFrame(rows)
df.to_csv("results/trajectory_dqn.csv", index=False)
print(df.head(15).to_string(index=False))
print(f"결정 {len(df)}번, 보상 합 {df.reward.sum():.2f}, Belady와 같은 선택 {np.mean(df.evict == df.belady_evict):.0%}")
print("첫 결정 state (Q 높은 순 상위 8개):")
print(pd.read_csv("results/method_net_state.csv").head(8).to_string(index=False))
