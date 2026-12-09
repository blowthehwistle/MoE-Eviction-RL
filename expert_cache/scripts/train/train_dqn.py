"""DQN으로 layer 하나의 eviction 정책을 학습한다.

실행: uv run python -m scripts.train.train_dqn --config configs/dqn.yaml [--seed 0] [--set key=value ...]
결과: results/runs/<run>/curve.csv (step, 학습 에피소드 miss rate, 평가 miss rate), results/runs/<run>/model.pt, config.yaml
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from cache.data import load_attention, load_stream, slice_attention
from cache.dqn import Replay, dqn_loss
from cache.env import (EvictionEnv, reuse_prob_table, decay_action, decay_cost_action, greedydual_action,
                       lru_action, run_episode)
from cache.models import QNet, pad

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/dqn.yaml")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--set", nargs="*", default=[])          # 설정 덮어쓰기: --set gamma=0.95 lr=3e-4
ap.add_argument("--name", default=None)
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))
for kv in args.set:
    k, v = kv.split("=")
    if isinstance(cfg[k], list):
        cfg[k] = v.split(",")                              # 예: features=idle_time,recent_freq
    else:
        cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], bool) else v.lower() == "true"
cfg["seed"] = args.seed
run = args.name or f"dqn_L{cfg['layer']}_C{cfg['C']}_s{args.seed}"
out = f"results/runs/{run}"
os.makedirs(out, exist_ok=True)
yaml.safe_dump(cfg, open(f"{out}/config.yaml", "w"), allow_unicode=True)

torch.manual_seed(args.seed)
torch.set_num_threads(cfg["threads"])
rng = np.random.default_rng(args.seed)
L, C = cfg["layer"], cfg["C"]

# 데이터: train 스트림 앞 (1-val_frac)로 학습, 뒤 val_frac은 검증(최고 모델 선택). reuse_prob 표는 학습 부분에서만 센다.
# test 스트림은 마지막에 한 번만 평가한다 (모델 선택에 쓰지 않음).
full, _, _ = load_stream("train")
cut = int(len(full) * (1 - cfg["val_frac"]))
tr, va = full[:cut], full[cut:]
te, _, _ = load_stream("test")
P = reuse_prob_table(tr[:, L - 1], tr[:, L], horizon=cfg["horizon"])
# attention 특징(attn_*)을 쓸 때만: 같은 구간의 attention top-K를 잘라서 환경에 넘긴다 (scripts/data/collect_attention.py)
# 혼합 정밀도 실험: expert별 전송 비용 (none이면 모두 1 = 기존 실험과 같음)
COST = None if cfg.get("cost", "none") == "none" else np.load(f"data/cost_L{L}_{cfg['cost']}.npy")
A_tr = A_va = A_te = None
if any(f.startswith("attn") for f in cfg["features"]):
    A = load_attention("train", L)
    A_tr, A_va, A_te = slice_attention(A, 0, cut), slice_attention(A, cut, len(full)), load_attention("test", L)
orc = cfg.get("oracle", False)                            # sanity check: 세 번째 특징 = 실제 다음 사용 거리
env = EvictionEnv(tr[:, L], tr[:, L - 1], P, C=C, ep_len=cfg["ep_len"], warm=cfg["warm"], gamma=cfg["gamma"], seed=args.seed,
                  oracle=orc, reward_mode=cfg["reward_mode"], features=cfg["features"], attn=A_tr, cost=COST)
eval_env = EvictionEnv(va[:, L], va[:, L - 1], P, C=C, warm=cfg["warm"], oracle=orc, features=cfg["features"], attn=A_va, cost=COST)      # 검증
test_env = EvictionEnv(te[:, L], te[:, L - 1], P, C=C, warm=cfg["warm"], oracle=orc, features=cfg["features"], attn=A_te, cost=COST)

q_net, target = QNet(len(cfg["features"]), cfg["hidden"], cfg["dueling"]), QNet(len(cfg["features"]), cfg["hidden"], cfg["dueling"])
target.load_state_dict(q_net.state_dict())
opt = torch.optim.Adam(q_net.parameters(), lr=cfg["lr"])
buf = Replay(cfg["buffer"], C, len(cfg["features"]))


def greedy(obs, env=None):
    with torch.no_grad():
        return int(q_net(torch.from_numpy(obs)[None], torch.ones(1, len(obs), dtype=torch.bool)).argmax())


def evaluate(env=None, act=None):
    """검증 스트림(기본) 또는 주어진 env 전체에서 miss rate."""
    env = env or eval_env
    m, n, _ = run_episode(env, act or greedy, start=cfg["warm"], length=len(env.trace) - cfg["warm"])
    return float(m / n)


# 같은 평가 구간에서의 기준선 (곡선과 비교용)
base = {}
rules = [("lru", lru_action), ("decay", decay_action)]
if COST is not None:                                     # 비용을 고려하는 고정 규칙 기준선
    rules += [("greedydual", greedydual_action), ("decay_cost", decay_cost_action)]
if orc:
    rules.append(("belady", lambda o, e: int(np.argmax(o[:, 2]))))   # oracle 특징이 가장 큰 것 = Belady (400 이상은 동률)
for name, act in rules:
    base[name] = evaluate(eval_env, act)
print("baseline", base, flush=True)
yaml.safe_dump(base, open(f"{out}/baseline.yaml", "w"))

rows, t0, best = [], time.time(), 1.0
early, early_until = cfg.get("eval_early_every"), cfg.get("eval_early_until", 0)   # 학습 곡선용: 초반을 촘촘히 평가
if early:                                                  # 학습 전(무작위 초기화) 모델도 한 번 평가
    rows.append(dict(step=0, eps=1.0, train_miss=np.nan, val_miss=evaluate(), loss=np.nan, time=0.0))
obs, ep_miss, ep_req, ep_rates, losses = env.reset(), 0, 0, [], []
episodes = []                                              # 에피소드마다 (끝난 step, 학습 중 miss rate)
for step in range(1, cfg["steps"] + 1):
    eps = max(cfg["eps_end"], 1 - (1 - cfg["eps_end"]) * step / cfg["eps_decay"])   # 1 → eps_end 선형
    a = int(rng.integers(len(obs))) if rng.random() < eps else greedy(obs)
    obs2, r, done = env.step(a)
    x, m = pad(obs, C)
    x2, m2 = pad(obs2, C) if not done else (np.zeros_like(x), np.zeros_like(m))
    # 에피소드 끝은 실제 종료가 아니라 긴 스트림을 자른 것이지만, 다음 상태가 없으므로 종료로 처리한다 (끝부분 약간의 편향)
    disc = 0.0 if done else cfg["gamma"] ** env.dt            # 토큰 단위 할인 (semi-MDP)
    buf.add(x, m, a, r * cfg["reward_scale"], x2, m2, disc)
    obs = obs2
    if done:
        ep_rates.append(env.total_cost / env.n_req)
        episodes.append(dict(episode=len(episodes) + 1, step=step, eps=eps, miss=ep_rates[-1]))
        obs = env.reset()

    if step >= cfg["learn_start"] and step % cfg["train_every"] == 0:
        loss = dqn_loss(q_net, target, buf.sample(cfg["batch"], rng), cfg["double"])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
        opt.step()
        losses.append(loss.item())
    if step % cfg["target_every"] == 0:
        target.load_state_dict(q_net.state_dict())

    if step % cfg["eval_every"] == 0 or (early and step <= early_until and step % early == 0):
        ev = evaluate()
        if ev < best:                                          # 검증 최고 모델 저장 (early stopping 역할)
            best = ev
            torch.save(q_net.state_dict(), f"{out}/best.pt")
        rows.append(dict(step=step, eps=eps, train_miss=np.mean(ep_rates[-20:]) if ep_rates else np.nan,
                         val_miss=ev, loss=np.mean(losses[-1000:]) if losses else np.nan, time=time.time() - t0))
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()), flush=True)
        pd.DataFrame(rows).to_csv(f"{out}/curve.csv", index=False)

torch.save(q_net.state_dict(), f"{out}/final.pt")
pd.DataFrame(episodes).to_csv(f"{out}/episodes.csv", index=False)   # 에피소드별 학습 중 miss rate (ε-greedy 행동 기준)
# test 스트림 최종 평가: 기준선, 마지막 모델, 검증 최고 모델
res = {f"test_{k}": evaluate(test_env, a) for k, a in rules}
res["test_final"] = evaluate(test_env)
q_net.load_state_dict(torch.load(f"{out}/best.pt"))
res["test_best"] = evaluate(test_env)
res["val_best"] = best
res = {k: float(v) for k, v in res.items()}
yaml.safe_dump(res, open(f"{out}/test.yaml", "w"))
print("test", res)
