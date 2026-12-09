"""DQN 하이퍼파라미터 한 개씩 바꾸기 결과 표 (configs/batch/batch_hparam.txt).

기준 = 채택 설정(configs/dqn.yaml) = main_dqn_s0~4. 나머지는 그대로 두고 하나만 바꾼 hp_* 실행(시드 3개)과 비교.
지표: Belady 대비 달성률 = (무작위 − miss) / (무작위 − Belady) × 100, test 스트림 (layer 8, C=32).
  최고 모델 = 검증 성능이 가장 좋았던 체크포인트(best.pt), 최종 모델 = 학습이 끝난 모델(final.pt). 평균 ± 95% CI (t 분포).
입력: results/runs/{main_dqn,hp_*}_s*/test.yaml, curve.csv, results/gen_summary.csv(무작위·Belady)
실행: uv run python -m scripts.eval.summarize_hparam [dqn|ppo]      결과: results/hparam_onefactor.csv (PPO: hparam_onefactor_ppo.csv) (+ 화면에 markdown 표)
"""
import glob

import numpy as np
import pandas as pd
import yaml

T95 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
G = pd.read_csv("results/gen_summary.csv")
g8 = G[(G.stream == "test") & (G.layer == 8)].set_index("policy")
RAND, BEL = g8.loc["random", "miss"], g8.loc["belady", "miss"]
import sys

ALGO = sys.argv[1] if len(sys.argv) > 1 else "dqn"
ROWS_DQN = [("main_dqn", "기준 (채택)", "lr 1e-4, target 10k, γ 0.99, Double 끔"),
        ("hp_lr3e-4", "lr", "1e-4 → 3e-4"),
        ("hp_lr3e-5", "lr", "1e-4 → 3e-5"),
        ("hp_target2k", "target 갱신 주기", "10k → 2k steps"),
        ("hp_g95", "γ", "0.99 → 0.95"),
        ("hp_double", "Double DQN", "끔 → 켬")]
ROWS_PPO = [("main_ppo", "기준 (채택)", "lr 3e-4, clip 0.2, λ 0.95, entropy 0.01"),
            ("hpp_lr1e-4", "lr", "3e-4 → 1e-4"),
            ("hpp_lr1e-3", "lr", "3e-4 → 1e-3"),
            ("hpp_clip0.1", "clip ε", "0.2 → 0.1"),
            ("hpp_lam0.8", "GAE λ", "0.95 → 0.8"),
            ("hpp_ent0", "entropy 계수", "0.01 → 0")]
ROWS = ROWS_PPO if ALGO == "ppo" else ROWS_DQN


def ach(m):
    return (RAND - np.asarray(m)) / (RAND - BEL) * 100


def mci(v):
    v = np.asarray(v)
    return v.mean(), (T95[len(v)] * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)


out = []
for grp, what, change in ROWS:
    runs = sorted(glob.glob(f"results/runs/{grp}_s[0-9]/test.yaml"))
    if not runs:
        continue
    T = [yaml.safe_load(open(f)) for f in runs]
    # 학습 중 검증 hit rate의 최저값 (학습 시작 10k steps 이후, 흔들림 확인용)
    lows = []
    for f in runs:
        c = pd.read_csv(f.replace("test.yaml", "curve.csv"))
        c = c[(c.step >= 20000) & c.val_miss.notna()]
        lows.append((1 - c.val_miss.max()) * 100)
    b, bc = mci(ach([t["test_best"] for t in T]))
    f_, fc = mci(ach([t["test_final"] for t in T]))
    lo, _ = mci(lows)
    out.append(dict(group=grp, param=what, change=change, n=len(T), best=b, best_ci=bc, final=f_, final_ci=fc,
                    val_hit_min=lo))
D = pd.DataFrame(out)
D.to_csv("results/hparam_onefactor.csv" if ALGO == "dqn" else "results/hparam_onefactor_ppo.csv", index=False)
print("| 바꾼 것 | 값 | 시드 | 달성률 (최고 모델) | 달성률 (최종 모델) | 학습 중 최저 검증 hit |")
print("| --- | --- | --- | --- | --- | --- |")
for r in D.itertuples():
    print(f"| {r.param} | {r.change} | {r.n} | {r.best:.1f} ± {r.best_ci:.1f}% | {r.final:.1f} ± {r.final_ci:.1f}% | {r.val_hit_min:.1f}% |")
