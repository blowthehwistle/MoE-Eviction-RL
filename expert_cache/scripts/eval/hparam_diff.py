"""하이퍼파라미터 비교: 기준 대비 변화량과 그 95% 신뢰구간 (Welch t, 시드 수가 달라도 됨).

변화량 = 변경 설정 평균 − 기준 평균 (Belady 대비 달성률 %p, test, 검증으로 고른 최고 모델).
신뢰구간이 0을 포함하면 "차이가 있다고 말할 수 없음".
실행: uv run python -m scripts.eval.hparam_diff [dqn|ppo]      결과: results/result3_hparam_{dqn,ppo}.csv
"""
import glob
import math
import sys

import numpy as np
import pandas as pd
import yaml

ALGO = sys.argv[1] if len(sys.argv) > 1 else "dqn"
GROUPS = {"dqn": ("main_dqn", ["hp_lr3e-4", "hp_lr3e-5", "hp_target2k", "hp_g95", "hp_double"]),
          "ppo": ("main_ppo", ["hpp_lr1e-4", "hpp_lr1e-3", "hpp_clip0.1", "hpp_lam0.8", "hpp_ent0"])}
G = pd.read_csv("results/gen_summary.csv")
g8 = G[(G.stream == "test") & (G.layer == 8)].set_index("policy")
RAND, BEL = g8.loc["random", "miss"], g8.loc["belady", "miss"]


def ach(grp, key="test_best"):
    fs = sorted(glob.glob(f"results/runs/{grp}_s[0-9]/test.yaml"))
    return np.array([(RAND - yaml.safe_load(open(f))[key]) / (RAND - BEL) * 100 for f in fs])


def t_cdf(t, df):
    """Student t 누적분포 (수치 적분, scipy 없이)."""
    xs = np.linspace(0, abs(t), 4001)
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    pdf = c * (1 + xs ** 2 / df) ** (-(df + 1) / 2)
    half = np.trapezoid(pdf, xs)
    return 0.5 + half if t >= 0 else 0.5 - half


def t_ppf(q, df):
    lo, hi = 0.0, 50.0
    for _ in range(60):                                   # 이분법
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


base_name, groups = GROUPS[ALGO]
b = ach(base_name)
rows = []
for grp in groups:
    x = ach(grp)
    if len(x) < 2:
        continue
    v1, v2 = x.var(ddof=1) / len(x), b.var(ddof=1) / len(b)
    se = math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x) - 1) + v2 ** 2 / (len(b) - 1))   # Welch 자유도
    d = x.mean() - b.mean()
    h = t_ppf(0.975, df) * se
    p = 2 * (1 - t_cdf(abs(d) / se, df))
    rows.append(dict(group=grp, n=len(x), diff=d, ci95=h, p=p, significant=abs(d) > h))
    print(f"{grp:14s} 변화량 {d:+.2f} ± {h:.2f}%p   p={p:.3f}   {'유의' if abs(d) > h else '차이 없음'}")
pd.DataFrame(rows).to_csv(f"results/result3_hparam_{ALGO}.csv", index=False)
