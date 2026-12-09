"""선행 연구식 기준선: Belady(최적)의 선택을 지도학습으로 따라 하는 eviction scorer.

변형 (--variant):
  flashmoe : FlashMoE (arXiv 2601.17063). 특징 [1/recency, 빈도/최대빈도], 3층 FFN(128, SiLU), MSE 회귀.
             라벨 = 후보가 Belady의 victim이면 1, 아니면 0. 점수가 가장 높은 후보를 내보냄.
             (논문의 라벨 구성("masked target")이 정확히 공개되지 않아 victim 지시값으로 둠)
  carbon   : arXiv 2611.15842의 learned scorer (App. C.2). 과거 사용 특징 [마지막 사용 후 시간, decay 0.9/0.99/0.999
             사용 횟수, 사용 간격의 평균], 2층 MLP, 후보들 위 softmax로 Belady의 선택을 맞히는 분류(cross-entropy).
             (논문의 decay율·간격 정의·loss는 공개 텍스트에 없어 위처럼 정함)
  ours     : RL과 같은 state [idle_time, recent_freq, reuse_prob]로 같은 분류 학습. RL 대 지도학습의 차이만 보기 위한 비교.
             --features로 특징을 바꿀 수 있다 (예: idle_time,recent_freq,reuse_prob,attn_next. attention 특징의 효과를 빠르게 보는 용도)
데이터: train 스트림(학습 부분)에서 decay 규칙으로 cache를 운영하며 결정 시점마다 (후보 특징, Belady 선택)을 모은다.
선택은 검증 miss rate로 epoch을 고르고, test는 마지막에 한 번 평가 (RL과 같은 절차).

실행: uv run python -m scripts.train.train_supervised --variant carbon --seed 0
결과: results/runs/<이름>/curve.csv, best.pt, test.yaml
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from cache.data import load_attention, load_stream, slice_attention
from cache.env import IDLE_CAP, EvictionEnv, reuse_prob_table, decay_action, lru_action, run_episode
from cache.models import supervised_net

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["flashmoe", "carbon", "ours"], required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--layer", type=int, default=8)
ap.add_argument("--C", type=int, default=32)
ap.add_argument("--decisions", type=int, default=300_000)   # 모을 결정 수 (RL 학습 결정 수와 같게)
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--name", default=None)
ap.add_argument("--features", default="idle_time,recent_freq,reuse_prob")   # ours 변형의 state 특징
ap.add_argument("--cost", default="none")   # 혼합 정밀도 실험: 비용 표 이름. 라벨은 여전히 Belady(비용 무시)
args = ap.parse_args()
torch.manual_seed(args.seed)
torch.set_num_threads(4)
rng = np.random.default_rng(args.seed)
L, C = args.layer, args.C
out = f"results/runs/{args.name or f'sup_{args.variant}_s{args.seed}'}"
os.makedirs(out, exist_ok=True)
yaml.safe_dump(vars(args), open(f"{out}/config.yaml", "w"))

full, _, _ = load_stream("train")
cut = int(len(full) * 0.9)
tr, va = full[:cut], full[cut:]
te, _, _ = load_stream("test")
P = reuse_prob_table(tr[:, L - 1], tr[:, L], horizon=16)
FEATS = args.features.split(",") if args.variant == "ours" else ["idle_time", "recent_freq", "reuse_prob"]
A_tr = A_va = A_te = None
COST = None if args.cost == "none" else np.load(f"data/cost_L{L}_{args.cost}.npy")
if any(f.startswith("attn") for f in FEATS):            # attention 특징: 같은 구간의 top-K를 잘라 넘긴다
    A = load_attention("train", L)
    A_tr, A_va, A_te = slice_attention(A, 0, cut), slice_attention(A, cut, len(full)), load_attention("test", L)


def feats(obs, env):
    """변형별 후보 특징 (후보 수, F). env 내부 기록에서 계산 (과거 정보만)."""
    c = env.cand
    idle = np.minimum(env.t - env.last[c], IDLE_CAP).astype(np.float64)
    if args.variant == "flashmoe":
        rec = np.where(env.last[c] > -IDLE_CAP, 1.0 / np.maximum(idle, 1), 0.0)     # 1/recency (쓴 적 없으면 0)
        frq = env.cnt[c] / max(env.cnt.max(), 1)                                 # 빈도 / 최대 빈도
        return np.stack([rec, frq], 1).astype(np.float32)
    if args.variant == "carbon":
        lg = lambda x: np.log1p(x) / np.log1p(IDLE_CAP)
        return np.stack([lg(idle), env.count90[c] / 10, env.recent_count[c] / 100, env.count999[c] / 1000, lg(env.spacing[c])],
                        1).astype(np.float32)
    return obs                                                                   # ours: [idle_time, recent_freq, reuse_prob]


F = {"flashmoe": 2, "carbon": 5, "ours": len(FEATS)}[args.variant]
net = supervised_net(args.variant, F)


def act(obs, env):
    with torch.no_grad():
        return int(net(torch.from_numpy(feats(obs, env))).squeeze(-1).argmax())


def evaluate(env, a=act):
    m, n, _ = run_episode(env, a, start=512, length=len(env.trace) - 512)
    return float(m / n)


# ---- 데이터 모으기: decay 규칙으로 운영, 결정마다 Belady 선택을 라벨로 ----
env = EvictionEnv(tr[:, L], tr[:, L - 1], P, C=C, warm=512, seed=args.seed, reward_mode="attributed",
                  features=FEATS, attn=A_tr, cost=COST)   # next_use 표 필요
X = np.zeros((args.decisions, C, F), np.float32); M = np.zeros((args.decisions, C), bool)
Y = np.zeros((args.decisions, C), np.float32)
t0, k = time.time(), 0
obs = env.reset()
while k < args.decisions:
    f = feats(obs, env)
    nu = env.next_use[env.t, env.cand]
    best = (nu == nu.max()).astype(np.float32)                 # Belady: 다음 사용이 가장 늦은 후보 (동률이면 모두 정답)
    n = len(f)
    X[k, :n], M[k, :n], Y[k, :n] = f, True, best / best.sum()
    k += 1
    obs, _, done = env.step(decay_action(obs, env))
    if done:
        obs = env.reset()
print(f"collected {k} decisions in {time.time()-t0:.0f}s", flush=True)

# ---- 학습 ----
val_env = EvictionEnv(va[:, L], va[:, L - 1], P, C=C, warm=512, features=FEATS, attn=A_va, cost=COST)
test_env = EvictionEnv(te[:, L], te[:, L - 1], P, C=C, warm=512, features=FEATS, attn=A_te, cost=COST)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
Xt, Mt, Yt = torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(Y)
rows, best_val = [], 1.0
for ep in range(1, args.epochs + 1):
    perm = torch.randperm(len(Xt))
    losses = []
    for i in range(0, len(perm), 1024):
        j = perm[i:i + 1024]
        s = net(Xt[j]).squeeze(-1)                             # (B, C) 후보 점수
        if args.variant == "flashmoe":                         # MSE: victim 지시값 회귀 (빈 칸 제외)
            loss = (((s - (Yt[j] > 0).float()) ** 2) * Mt[j]).sum() / Mt[j].sum()
        else:                                                  # 후보들 위 softmax cross-entropy
            logp = torch.log_softmax(s.masked_fill(~Mt[j], -1e9), -1)
            loss = -(Yt[j] * logp).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    v = evaluate(val_env)
    if v < best_val:
        best_val = v
        torch.save(net.state_dict(), f"{out}/best.pt")
    rows.append(dict(epoch=ep, loss=np.mean(losses), val_miss=v, time=time.time() - t0))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/curve.csv", index=False)

net.load_state_dict(torch.load(f"{out}/best.pt"))
res = dict(test_best=evaluate(test_env), test_final=np.nan, val_best=best_val,
           test_lru=evaluate(test_env, lru_action), test_decay=evaluate(test_env, decay_action))
res = {k_: float(v_) for k_, v_ in res.items()}
yaml.safe_dump(res, open(f"{out}/test.yaml", "w"))
print("test", res)
