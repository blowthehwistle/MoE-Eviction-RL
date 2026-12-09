"""PPO로 layer 하나의 eviction 정책을 학습한다. 데이터 분할·평가 절차는 train_dqn.py와 같다.

실행: uv run python -m scripts.train.train_ppo --config configs/ppo.yaml [--seed 0] [--set key=value ...]
결과: results/runs/<run>/curve.csv, best.pt(검증 최고), final.pt, test.yaml
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import yaml

from cache.data import load_attention, load_stream, slice_attention
from cache.env import (EvictionEnv, reuse_prob_table, decay_action, decay_cost_action, greedydual_action,
                       lru_action, run_episode)
from cache.models import ActorCritic, pad
from cache.ppo import gae, ppo_loss

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/ppo.yaml")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--set", nargs="*", default=[])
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
run = args.name or f"ppo_L{cfg['layer']}_C{cfg['C']}_s{args.seed}"
out = f"results/runs/{run}"
os.makedirs(out, exist_ok=True)
yaml.safe_dump(cfg, open(f"{out}/config.yaml", "w"), allow_unicode=True)

torch.manual_seed(args.seed)
torch.set_num_threads(cfg["threads"])
rng = np.random.default_rng(args.seed)
L, C = cfg["layer"], cfg["C"]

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
orc = cfg.get("oracle", False)
env = EvictionEnv(tr[:, L], tr[:, L - 1], P, C=C, ep_len=cfg["ep_len"], warm=cfg["warm"], gamma=cfg["gamma"], seed=args.seed,
                  oracle=orc, reward_mode=cfg["reward_mode"], features=cfg["features"], attn=A_tr, cost=COST)
eval_env = EvictionEnv(va[:, L], va[:, L - 1], P, C=C, warm=cfg["warm"], oracle=orc, features=cfg["features"], attn=A_va, cost=COST)
test_env = EvictionEnv(te[:, L], te[:, L - 1], P, C=C, warm=cfg["warm"], oracle=orc, features=cfg["features"], attn=A_te, cost=COST)

model = ActorCritic(len(cfg["features"]), cfg["hidden"])
opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)


def act_greedy(obs, env=None):
    """평가: 가장 확률이 높은 후보 (logit 최대)."""
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(obs)[None], torch.ones(1, len(obs), dtype=torch.bool))
    return int(logits.argmax())


def evaluate(env_=None, act=None):
    env_ = env_ or eval_env
    m, n, _ = run_episode(env_, act or act_greedy, start=cfg["warm"], length=len(env_.trace) - cfg["warm"])
    return float(m / n)


rules = [("lru", lru_action), ("decay", decay_action)]
if COST is not None:                                     # 비용을 고려하는 고정 규칙 기준선
    rules += [("greedydual", greedydual_action), ("decay_cost", decay_cost_action)]
if orc:
    rules.append(("belady", lambda o, e: int(np.argmax(o[:, 2]))))
base = {name: evaluate(eval_env, a) for name, a in rules}
print("baseline(val)", base, flush=True)

rows, t0, best, step = [], time.time(), 1.0, 0
early, early_until = cfg.get("eval_early_every"), cfg.get("eval_early_until", 0)   # 학습 곡선용: 초반을 촘촘히 평가
if early:                                                  # 학습 전(무작위 초기화) 모델도 한 번 평가
    rows.append(dict(step=0, train_miss=np.nan, val_miss=evaluate(), time=0.0))
obs, ep_rates = env.reset(), []
episodes = []                                              # 에피소드마다 (끝난 step, 학습 중 miss rate)
next_eval = early if early else cfg["eval_every"]
while step < cfg["steps"]:
    # ---- rollout: 현재 정책으로 n_rollout 결정을 모은다 ----
    X, M, A, LP, R, V, D = [], [], [], [], [], [], []
    for _ in range(cfg["n_rollout"]):
        x, m = pad(obs, C)
        with torch.no_grad():
            logits, v = model(torch.from_numpy(x)[None], torch.from_numpy(m)[None])
        dist = torch.distributions.Categorical(logits=logits[0])
        a = dist.sample()
        obs2, r, done = env.step(int(a))
        X.append(x); M.append(m); A.append(int(a)); LP.append(dist.log_prob(a).item()); V.append(v.item())
        R.append(r * cfg["reward_scale"]); D.append(0.0 if done else cfg["gamma"] ** env.dt)
        obs = obs2
        if done:
            ep_rates.append(env.total_cost / env.n_req)
            episodes.append(dict(episode=len(episodes) + 1, step=step + len(A), miss=ep_rates[-1]))
            obs = env.reset()
    step += cfg["n_rollout"]
    with torch.no_grad():                                  # 마지막 상태의 가치 (rollout이 에피소드 중간에서 끊긴 경우 부트스트랩)
        x, m = pad(obs, C)
        last_v = model(torch.from_numpy(x)[None], torch.from_numpy(m)[None])[1].item()
    adv, ret = gae(R, V, D, last_v, cfg["lam"])

    # ---- update: n_epochs × minibatch ----
    X, M = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(M))
    A, LP = torch.tensor(A), torch.tensor(LP)
    adv_t, ret_t = torch.from_numpy(adv), torch.from_numpy(ret)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)  # advantage 정규화
    for _ in range(cfg["n_epochs"]):
        perm = torch.randperm(len(A))
        for i in range(0, len(A), cfg["minibatch"]):
            j = perm[i:i + cfg["minibatch"]]
            loss, info = ppo_loss(model, X[j], M[j], A[j], LP[j], adv_t[j], ret_t[j],
                                  cfg["clip"], cfg["vf_coef"], cfg["ent_coef"])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()

    if step >= next_eval:
        next_eval += early if (early and step < early_until) else cfg["eval_every"]
        ev = evaluate()
        if ev < best:
            best = ev
            torch.save(model.state_dict(), f"{out}/best.pt")
        rows.append(dict(step=step, train_miss=np.mean(ep_rates[-20:]) if ep_rates else np.nan, val_miss=ev,
                         time=time.time() - t0, **info))
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()), flush=True)
        pd.DataFrame(rows).to_csv(f"{out}/curve.csv", index=False)

torch.save(model.state_dict(), f"{out}/final.pt")
pd.DataFrame(episodes).to_csv(f"{out}/episodes.csv", index=False)   # 에피소드별 학습 중 miss rate (확률적 정책 기준)
res = {f"test_{k}": evaluate(test_env, a) for k, a in rules}
res["test_final"] = evaluate(test_env)
model.load_state_dict(torch.load(f"{out}/best.pt"))
res["test_best"] = evaluate(test_env)
res["val_best"] = best
res = {k: float(v) for k, v in res.items()}
yaml.safe_dump(res, open(f"{out}/test.yaml", "w"))
print("test", res)
