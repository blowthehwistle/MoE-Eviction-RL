"""reuse_prob의 16토큰 범위 확인: Belady가 내보내는 expert와 남기는 expert는 다음 사용까지 몇 토큰 남았나 (학습 구간, layer 8, C=32).
실행: uv run python -m scripts.eval.belady_horizon
"""
import numpy as np
from cache.data import load_stream
from cache.env import EvictionEnv, run_episode
full, _, _ = load_stream("train"); te = full[:int(len(full) * 0.9)]
L, C = 8, 32
env = EvictionEnv(te[:, L], te[:, L - 1], np.zeros((64, 64)), C=C, warm=512, reward_mode="attributed")
D, K = [], []   # Belady 희생자의 다음 사용까지 거리, 남긴 후보들(희생자 아닌 후보) 거리
def bel(o, e):
    nu = e.next_use[e.t, e.cand] - e.t
    a = int(np.argmax(nu)); D.append(nu[a]); K.extend(np.delete(nu, a))
    return a
run_episode(env, bel, start=512, length=len(te) - 512)
D, K = np.array(D), np.array(K)
print("Belady 결정", len(D))
for q in (10, 25, 50, 75, 90): print(f"희생자 다음 사용 거리 {q}% 분위: {np.percentile(D, q):.0f}")
print("희생자 중 16토큰 안에 다시 쓰이는 비율:", round((D <= 16).mean(), 3))
print("남긴 후보 중 16토큰 안에 다시 쓰이는 비율:", round((K <= 16).mean(), 3))
