"""results/runs/*/test.yaml을 모아 실험 그룹별 평균과 95% 신뢰구간(t 분포)을 낸다.
그룹 = 실행 이름에서 마지막 "_s<시드>"를 뗀 것.  실행: uv run python -m scripts.eval.aggregate [--prefix main_]
결과: results/summary_runs.csv (실행별), results/summary_groups.csv (그룹별)
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import yaml

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}  # 자유도별 t(0.975)

ap = argparse.ArgumentParser()
ap.add_argument("--prefix", default="")
args = ap.parse_args()

rows = []
for f in sorted(glob.glob(f"results/runs/{args.prefix}*/test.yaml")):
    run = os.path.basename(os.path.dirname(f))
    m = re.match(r"(.*)_s(\d+)$", run)
    if not m:
        continue
    r = yaml.safe_load(open(f))
    rows.append(dict(run=run, group=m.group(1), seed=int(m.group(2)), **r))
df = pd.DataFrame(rows)
df.to_csv("results/summary_runs.csv", index=False)


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return x.mean(), np.nan
    return x.mean(), T95[n - 1] * x.std(ddof=1) / np.sqrt(n)


g = []
for name, d in df.groupby("group"):
    mb, cb = ci(d.test_best)
    mf, cf = ci(d.test_final)
    dec = d.test_decay.iloc[0]
    g.append(dict(group=name, n=len(d), test_best=mb, ci95_best=cb, test_final=mf, ci95_final=cf,
                  test_decay=dec, test_lru=d.test_lru.iloc[0],
                  vs_decay=(dec - mb) / dec))                 # decay 대비 miss 감소 비율
G = pd.DataFrame(g)
G.to_csv("results/summary_groups.csv", index=False)
pd.set_option("display.width", 200)
print(G.round(4).to_string(index=False))
