"""채점·확인용 데모: 저장된 DQN·PPO 정책(best.pt)을 불러와 cache 시뮬레이터에서 추론하고, 규칙 정책과 miss를 비교한다.

GPU와 큰 데이터 없이 CPU로 돈다. data/traces.pt가 없으면 저장소에 들어 있는 data_small/layer8.npz를 쓴다.
  uv run python -m scripts.eval.demo                       # test·ood 앞 2만 토큰, 시드 0 (1~2분)
  uv run python -m scripts.eval.demo --tokens 0            # 스트림 전체 (본 결과와 같은 평가, 수십 분)
  (저장소에는 시드 0 모델만 있음. 다른 시드는 직접 학습한 뒤 --seeds 0,1 처럼 지정)
  uv run python -m scripts.eval.demo --show 3              # DQN이 처음 3번 내보낼 때 후보 특징·Q값·선택을 출력

달성률 = Belady 대비 달성률: 같은 구간에서 무작위 eviction = 0%, Belady(미래를 아는 최적) = 100%.
"""
import argparse
import time

import numpy as np
import torch
import yaml

from cache.data import load_stream
from cache.env import EvictionEnv, decay_action, lru_action, random_action, reuse_prob_table, run_episode
from cache.models import ActorCritic, QNet

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=20000, help="평가할 토큰 수 (0 = 스트림 전체)")
ap.add_argument("--streams", default="test,ood")
ap.add_argument("--seeds", default="0")
ap.add_argument("--show", type=int, default=0, help="DQN의 처음 몇 번의 결정을 자세히 출력할지")
args = ap.parse_args()
torch.set_num_threads(1)
L, C, WARM = 8, 32, 512


def load_policy(algo, seed):
    """results/runs/main_{algo}_s{seed}/의 설정과 가중치로 정책을 만든다. 반환: act(obs, env) → 내보낼 후보 위치."""
    run = f"results/runs/main_{algo}_s{seed}"
    cfg = yaml.safe_load(open(f"{run}/config.yaml"))
    if algo == "dqn":
        net = QNet(len(cfg["features"]), cfg["hidden"], cfg["dueling"])
    else:
        net = ActorCritic(len(cfg["features"]), cfg["hidden"])
    net.load_state_dict(torch.load(f"{run}/best.pt", map_location="cpu"))
    net.eval()

    def scores(obs):
        x = torch.from_numpy(obs)[None]                       # (1, 후보 수, 특징 3)
        m = torch.ones(1, len(obs), dtype=torch.bool)
        with torch.no_grad():
            out = net(x, m)
        return (out if algo == "dqn" else out[0])[0].numpy()  # DQN: Q값 / PPO: actor logit (softmax 전)

    return (lambda obs, env: int(np.argmax(scores(obs)))), scores   # 평가는 greedy (가장 큰 값)


# reuse_prob 표: RL 학습과 같은 train 스트림 앞 90%로 센다
full, _, _ = load_stream("train")
tr = full[:int(len(full) * 0.9)]
P = reuse_prob_table(tr[:, L - 1], tr[:, L], horizon=16)
seeds = [int(s) for s in args.seeds.split(",")]
belady = lambda obs, env: int(np.argmax(env.next_use[env.t, env.cand]))   # 다음 사용이 가장 늦은 후보

for sname in args.streams.split(","):
    st, _, _ = load_stream(sname)
    n = len(st) - WARM if args.tokens == 0 else min(args.tokens, len(st) - WARM)
    # 평가 구간: 앞 512토큰은 LRU로 cache를 채우는 데만 쓰고, 그 뒤 n토큰의 miss를 센다
    env = EvictionEnv(st[:, L], st[:, L - 1], P, C=C, warm=WARM, reward_mode="attributed")
    pols = [("무작위", random_action), ("LRU", lru_action), ("감쇠 LFU", decay_action)]
    pols += [(f"DQN (시드 {s})", load_policy("dqn", s)[0]) for s in seeds]
    pols += [(f"PPO (시드 {s})", load_policy("ppo", s)[0]) for s in seeds]
    pols += [("Belady (미래를 앎)", belady)]
    print(f"\n=== {sname}: layer {L}, cache {C}칸, 토큰 {WARM}~{WARM + n - 1} ({n:,}토큰, 요청 {n * 8:,}번) ===")
    res = {}
    for name, act in pols:
        env.rng = np.random.default_rng(0)                    # 무작위 정책도 매번 같은 결과
        t0 = time.time()
        miss, req, dec = run_episode(env, act, start=WARM, length=n)
        res[name] = miss / req
        print(f"  {name:<18} miss rate {miss / req:.4f}  hit rate {1 - miss / req:.2%}  ({time.time() - t0:.0f}초)",
              flush=True)
    rnd, bel = res["무작위"], res["Belady (미래를 앎)"]
    print("  --- Belady 대비 달성률 (무작위 0%, Belady 100%) ---")
    for name, m in res.items():
        print(f"  {name:<18} {(rnd - m) / (rnd - bel) * 100:6.1f}%")

if args.show:
    # 추론 과정 보기: DQN(시드 첫 번째)이 test 앞부분에서 내보낼 때마다 후보별 특징과 Q값
    st, _, _ = load_stream("test")
    env = EvictionEnv(st[:, L], st[:, L - 1], P, C=C, warm=WARM)
    act, scores = load_policy("dqn", seeds[0])
    obs, k = env.reset(start=WARM, length=2048), 0
    print(f"\n=== DQN (시드 {seeds[0]}) 추론 예시: test 토큰 {WARM}부터 ===")
    while obs is not None and k < args.show:
        q = scores(obs)
        order = np.argsort(-q)
        print(f"\n[결정 {k + 1}] 토큰 {env.t}, 내보낼 수 있는 후보 {len(obs)}개 (cache에 있고 이번 토큰이 안 쓰는 expert)")
        print("    expert   idle_time  recent_freq  reuse_prob      Q값")
        for r, i in enumerate(order[:3].tolist() + order[-2:].tolist()):
            mark = "  ← 내보냄" if r == 0 else ""
            print(f"    #{env.cand[i]:<6} {obs[i, 0]:9.3f} {obs[i, 1]:12.3f} {obs[i, 2]:11.3f} {q[i]:9.3f}{mark}")
            if r == 2:
                print("    ...")
        obs, _, _ = env.step(act(obs, env))
        k += 1
