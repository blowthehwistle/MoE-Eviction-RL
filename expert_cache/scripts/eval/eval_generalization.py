"""일반화 평가: layer 8, C=32에서 학습한 정책을 다시 학습하지 않고 다른 조건에 그대로 적용한다.
  - 다른 도메인: ood 스트림 (qa, wiki. 학습에 없던 도메인)
  - 다른 layer : layer L (1..15)의 trace. reuse_prob 표 P는 그 layer 쌍(L-1 → L)으로 train 스트림에서 다시 센다
                 (P는 정책 파라미터가 아니라 state를 만드는 통계라서. 정책 네트워크는 layer 8 것 그대로)
                 layer 0은 앞 layer가 없어 reuse_prob를 만들 수 없으므로 제외.
정책: 고정 규칙(LRU, decay0.99, Belady 상한)과 학습된 모델 best.pt (DQN, PPO, Belady 지도학습 3종) × 시드 5개.
평가 속도를 위해 저장된 가중치로 numpy forward를 한다 (torch와 같은 계산. 아래 check로 확인).

실행: uv run python -m scripts.eval.eval_generalization --layer 8      결과: results/gen/L8.csv
      (전체는 scripts/run/run_generalization.sh)
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
import torch

from cache.data import load_attention, load_stream
from cache.env import (IDLE_CAP, EvictionEnv, reuse_prob_table, decay_action, decay_cost_action, greedydual_action,
                       lfu_action, lifo_action, lru_action, random_action, run_episode)

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--C", type=int, default=32)
ap.add_argument("--streams", default="test,ood")
ap.add_argument("--attn", action="store_true")   # attention 특징(attn_next) 모델만 평가 → results/gen/attn_L*.csv
# 일반 모드: 지정한 그룹만, 지정한 state 특징으로 평가 → results/gen/<tag>_L*.csv (예: reuse_prob 없는 모델)
ap.add_argument("--groups", default=None)        # 쉼표 목록 (예: feat_nocross_dqn,feat_nocross_ppo)
ap.add_argument("--features", default="idle_time,recent_freq,reuse_prob")
ap.add_argument("--tag", default=None)
# 섞기 시험: 이 특징 값을 결정마다 후보끼리 무작위로 섞는다. 성능이 많이 떨어질수록 모델이 그 특징에 기댄다는 뜻
ap.add_argument("--shuffle", default=None)
# 혼합 정밀도 실험: 비용 표 이름(freq | random). 지표가 요청당 전송 비용이 된다. --baselines면 고정 규칙·Belady도 함께
ap.add_argument("--cost", default="none")
ap.add_argument("--baselines", action="store_true")
# 규칙만 평가: --rules lfu → results/gen/rules_L*.csv (기본 모드에 없던 규칙을 나중에 추가할 때)
ap.add_argument("--rules", default=None)
args = ap.parse_args()
torch.set_num_threads(1)
L, C = args.layer, args.C
os.makedirs("results/gen", exist_ok=True)


# ---------- 저장된 모델 → numpy MLP (후보마다 점수 하나) ----------
ACT = {"relu": lambda x: np.maximum(x, 0), "tanh": np.tanh, "silu": lambda x: x / (1 + np.exp(-x))}


def load_mlp(path, prefix, act):
    """state_dict에서 prefix로 시작하는 Linear 층들을 순서대로 꺼낸다. 마지막 층 뒤에는 활성화 없음."""
    sd = torch.load(path, map_location="cpu")
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith("weight")})
    Ws = [(sd[f"{prefix}{i}.weight"].numpy().astype(np.float64), sd[f"{prefix}{i}.bias"].numpy().astype(np.float64))
          for i in idx]

    def f(x):
        h = x.astype(np.float64)
        for n, (W, b) in enumerate(Ws):
            h = h @ W.T + b
            if n < len(Ws) - 1:
                h = ACT[act](h)
        return h[:, 0]
    return f


# 그룹 → (best.pt prefix, 활성화, 특징 종류, 높은 점수를 내보내는가)
#   DQN: Q가 가장 큰 행동 = 내보낼 후보 / PPO: logit 최대 / 지도학습: 점수 최대 (모두 argmax)
GROUPS = {"main_dqn": ("mlp.", "relu", "ours"), "main_ppo": ("actor.", "tanh", "ours"),
          "sup_ours": ("", "relu", "ours"), "sup_carbon": ("", "relu", "carbon"),
          "sup_flashmoe": ("", "silu", "flashmoe")}
# attention 특징 모델 (state = idle_time, recent_freq, reuse_prob, attn_next). 그 layer의 attention(data/attention_L*.pt)이 필요
ATTN_GROUPS = {"attn_dqn": ("mlp.", "relu", "ours"), "attn_ppo": ("actor.", "tanh", "ours"),
               "sup_attn_next": ("", "relu", "ours")}
GROUPS.update(ATTN_GROUPS)
SEEDS = {g: range(3) if g == "sup_attn_next" else range(5) for g in GROUPS}   # sup_attn_next는 시드 3개


def feats(kind, obs, env):
    """train_supervised.py의 feats와 같은 계산."""
    if kind == "ours":
        return obs
    c = env.cand
    idle = np.minimum(env.t - env.last[c], IDLE_CAP).astype(np.float64)
    if kind == "flashmoe":
        rec = np.where(env.last[c] > -IDLE_CAP, 1.0 / np.maximum(idle, 1), 0.0)
        frq = env.cnt[c] / max(env.cnt.max(), 1)
        return np.stack([rec, frq], 1).astype(np.float32)
    lg = lambda x: np.log1p(x) / np.log1p(IDLE_CAP)
    return np.stack([lg(idle), env.count90[c] / 10, env.recent_count[c] / 100, env.count999[c] / 1000, lg(env.spacing[c])],
                    1).astype(np.float32)


def spec(group):
    """그룹 이름으로 저장 형식을 정한다: *_dqn → QNet(mlp, ReLU), *_ppo → actor(Tanh), sup_* → Sequential(ReLU)."""
    if group in GROUPS:
        return GROUPS[group]
    if group.endswith("_dqn"):
        return ("mlp.", "relu", "ours")
    if group.endswith("_ppo"):
        return ("actor.", "tanh", "ours")
    assert group.startswith("sup_"), group
    return ("", "relu", "ours")


def make_act(group, seed):
    prefix, act, kind = spec(group)
    f = load_mlp(f"results/runs/{group}_s{seed}/best.pt", prefix, act)
    return lambda obs, env: int(np.argmax(f(feats(kind, obs, env))))


def check_numpy_forward():
    """numpy forward가 torch 모델과 같은 점수를 내는지 (layer 8 DQN, PPO 하나씩)."""
    from cache.models import ActorCritic, QNet
    x = np.random.default_rng(0).random((20, 3)).astype(np.float32)
    q = QNet(3, 64, dueling=False); q.load_state_dict(torch.load("results/runs/main_dqn_s0/best.pt"))
    p = ActorCritic(3, 64); p.load_state_dict(torch.load("results/runs/main_ppo_s0/best.pt"))
    m = torch.ones(1, 20, dtype=torch.bool)
    with torch.no_grad():
        tq = q(torch.from_numpy(x)[None], m)[0].numpy()
        tp = p(torch.from_numpy(x)[None], m)[0][0].numpy()
    assert np.allclose(load_mlp("results/runs/main_dqn_s0/best.pt", "mlp.", "relu")(x), tq, atol=1e-4)
    assert np.allclose(load_mlp("results/runs/main_ppo_s0/best.pt", "actor.", "tanh")(x), tp, atol=1e-4)


check_numpy_forward()
belady_action = lambda obs, env: int(np.argmax(env.next_use[env.t, env.cand]))   # 다음 사용이 가장 늦은 후보

full, _, _ = load_stream("train")
tr = full[:int(len(full) * 0.9)]                       # RL 학습과 같은 부분으로 P를 센다
P = reuse_prob_table(tr[:, L - 1], tr[:, L], horizon=16)
rows, t0 = [], time.time()
for sname in args.streams.split(","):
    tr_s, _, _ = load_stream(sname)
    # reward_mode="attributed"는 next_use 표를 만들게 하려는 것 (Belady 행동용). 평가 miss 수에는 영향 없음
    if args.groups:   # 일반 모드
        feats_ = tuple(args.features.split(","))
        need_attn = any(f.startswith("attn") for f in feats_)
        COST = None if args.cost == "none" else np.load(f"data/cost_L{L}_{args.cost}.npy")
        env = EvictionEnv(tr_s[:, L], tr_s[:, L - 1], P, C=C, warm=512, features=feats_,
                          attn=load_attention(sname, L) if need_attn else None, cost=COST, reward_mode="attributed")
        base_pols = [("lru", -1, lru_action), ("decay", -1, decay_action), ("belady", -1, belady_action),
                     ("greedydual", -1, greedydual_action), ("decay_cost", -1, decay_cost_action)] if args.baselines else []
        pols = base_pols + [(g, int(d.rsplit("_s", 1)[1]), make_act(g, int(d.rsplit("_s", 1)[1])))
                for g in args.groups.split(",") for d in sorted(glob.glob(f"results/runs/{g}_s[0-9]"))]
        if args.shuffle:
            col = feats_.index(args.shuffle)
            def shuffled(a, seed):
                rng = np.random.default_rng(1000 + seed)
                def act(obs, env):
                    o = obs.copy(); o[:, col] = rng.permutation(o[:, col])
                    return a(o, env)
                return act
            pols = [(g, s, shuffled(a, s)) if s >= 0 else (g, s, a) for g, s, a in pols]
    elif args.rules:
        env = EvictionEnv(tr_s[:, L], tr_s[:, L - 1], P, C=C, warm=512)
        RULES = {"lru": lru_action, "lfu": lfu_action, "decay": decay_action, "random": random_action,
                 "lifo": lifo_action}
        pols = [(r, -1, RULES[r]) for r in args.rules.split(",")]
    elif args.attn:   # 기준 정책(LRU 등)은 기본 모드에서 이미 평가했으므로 attention 모델만
        env = EvictionEnv(tr_s[:, L], tr_s[:, L - 1], P, C=C, warm=512, features=("idle_time", "recent_freq", "reuse_prob", "attn_next"),
                          attn=load_attention(sname, L))
        pols = [(g, s, make_act(g, s)) for g in ATTN_GROUPS for s in SEEDS[g]]
    else:
        env = EvictionEnv(tr_s[:, L], tr_s[:, L - 1], P, C=C, warm=512, reward_mode="attributed")
        pols = [("lru", -1, lru_action), ("decay", -1, decay_action), ("belady", -1, belady_action)]
        pols += [(g, s, make_act(g, s)) for g in GROUPS if g not in ATTN_GROUPS for s in SEEDS[g]]
    for name, seed, a in pols:
        m, n, _ = run_episode(env, a, start=512, length=len(env.trace) - 512)
        rows.append(dict(stream=sname, layer=L, policy=name, seed=seed, miss_rate=m / n))
        print(f"{sname} L{L} {name} s{seed} {m/n:.4f} ({time.time()-t0:.0f}s)", flush=True)
        tag = f"{args.tag}_" if args.groups else ("rules_" if args.rules else ("attn_" if args.attn else ""))
        out_f, df = f"results/gen/{tag}L{L}.csv", pd.DataFrame(rows)
        if args.rules and os.path.exists(out_f):   # 규칙 모드: 기존 파일의 다른 규칙 결과는 남기고 이번 규칙만 바꿔 넣는다
            old = pd.read_csv(out_f)
            df = pd.concat([old[~old.policy.isin(df.policy.unique())], df], ignore_index=True)
        df.to_csv(out_f, index=False)
print("done")
