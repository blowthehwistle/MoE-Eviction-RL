"""test 스트림(layer 8)에서 C=32 기준선과 Belady(상한)를 학습 평가와 같은 절차(warm 512, LRU로 채움)로 잰다.
실행: uv run python -m scripts.eval.test_bounds   결과: results/test_bounds.csv
"""
import numpy as np
import pandas as pd

from cache.data import load_stream
from cache.env import EvictionEnv, decay_action, lru_action, run_episode

L, warm = 8, 512
te, _, _ = load_stream("test")
rows = []
for C in (32,):
    env = EvictionEnv(te[:, L], te[:, L - 1], np.zeros((64, 64)), C=C, warm=warm, oracle=True)
    for name, act in [("lru", lru_action), ("decay", decay_action), ("belady", lambda o, e: int(np.argmax(o[:, 2])))]:
        m, n, _ = run_episode(env, act, start=warm, length=len(te) - warm)
        rows.append(dict(C=C, policy=name, miss_rate=m / n))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/test_bounds.csv", index=False)
