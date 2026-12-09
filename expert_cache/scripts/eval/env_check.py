"""실제 trace(layer 8)에서 환경 속도와 기준선 miss rate 확인, reuse_prob 표 저장.
실행: uv run python -m scripts.eval.env_check   결과: data/cross16_L8.npy
"""
import time

import numpy as np

from cache.data import load_stream
from cache.env import EvictionEnv, reuse_prob_table, decay_action, lru_action, run_episode

L = 8
tr, _, _ = load_stream("train")
te, _, _ = load_stream("test")
t0 = time.time()
P = reuse_prob_table(tr[:, L - 1], tr[:, L], horizon=16)
np.save(f"data/cross16_L{L}.npy", P)
print(f"reuse_prob 표: {time.time()-t0:.1f}s, 평균 {P.mean():.3f}, 행별 최대의 평균 {P.max(1).mean():.3f}")

env = EvictionEnv(te[:, L], te[:, L - 1], P, C=32)
cross_action = lambda obs, env: int(np.argmin(obs[:, 2]))       # reuse_prob만 보고 가장 낮은 것을 내보냄
for name, act in [("LRU", lru_action), ("decay0.99", decay_action), ("reuse_prob만", cross_action)]:
    t0 = time.time()
    m, n, d = run_episode(env, act, start=1000, length=len(te) - 1000)
    dt = time.time() - t0
    print(f"{name:10s} test miss rate {m/n:.4f}  결정 {d}회, {dt:.0f}s ({dt/d*1e6:.0f}µs/결정)")
