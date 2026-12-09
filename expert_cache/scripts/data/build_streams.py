"""trace의 문서들을 "도메인 블록 스트림"으로 재배열한다 (trace는 다시 수집하지 않고 순서만 바꾼다).

왜: 원래 순서는 무작위라 거의 문서마다 도메인이 바뀐다. 실제로는 한 사용자가 한동안 같은 종류의 작업을 하므로,
같은 도메인 문서를 block 토큰 이상 이어 붙인 블록을 만들고 블록 단위로 도메인이 바뀌게 한다.

  1. 학습 도메인 3개(math, code, chat)의 문서를 도메인별로 섞어 train 80% / test 20%로 나눈다 (문서 단위).
  2. 도메인 간 토큰 수를 맞춘다: 가장 작은 도메인(code)의 토큰 수만큼만 각 도메인에서 쓴다.
  3. 블록: 한 도메인의 문서를 합이 block 토큰 이상이 될 때까지 이어 붙인다.
     블록의 도메인 순서는 무작위이되, 바로 앞 블록과 같은 도메인은 피한다 (블록 경계 = 도메인 전환).
  4. 일반화 평가용 ood 스트림: 학습에 안 쓴 qa(wikiqa)와 wiki(WikiText) 블록을 같은 방식으로 섞는다.

실행: uv run python -m scripts.data.build_streams
결과: data/streams.pt  {"domains", "args", "streams": {train|test|ood: {docs, doc_domain, blocks}}}
"""
import argparse

import numpy as np
import torch

from cache.data import DOMAIN

ap = argparse.ArgumentParser()
ap.add_argument("--traces", default="data/traces.pt")
ap.add_argument("--block", type=int, default=2048)       # 블록 최소 토큰 수 (도메인이 바뀌는 간격)
ap.add_argument("--test-frac", type=float, default=0.2)
ap.add_argument("--ood-tokens", type=int, default=49000)  # ood에서 도메인당 토큰 수 (wikiqa 전체가 약 5만)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="data/streams.pt")
args = ap.parse_args()

TRAIN_DOMAINS, OOD_DOMAINS = ["math", "code", "chat"], ["qa", "wiki"]
DOMAINS = TRAIN_DOMAINS + OOD_DOMAINS
rng = np.random.default_rng(args.seed)
d = torch.load(args.traces)
L = np.diff(d["offs"].numpy())                            # 문서별 토큰 수
dom_of = np.array([DOMAINS.index(DOMAIN[s]) for s in d["source"]])


def take(docs, budget):
    """문서 리스트 앞에서부터 토큰 합이 budget을 넘지 않게 자른다."""
    keep = np.cumsum(L[docs]) <= budget
    return list(np.asarray(docs)[keep])


def make_stream(pools):
    """pools: {도메인 번호: 문서 리스트}. 도메인 블록을 무작위 순서로 이어 붙인 스트림을 만든다."""
    pools = {k: list(v) for k, v in pools.items()}
    docs, doc_domain, blocks, prev = [], [], [], None
    while any(pools.values()):
        cands = [k for k, v in pools.items() if v and k != prev] or [k for k, v in pools.items() if v]
        k = cands[rng.integers(len(cands))]
        n = 0
        blocks.append((len(docs), k))                      # (블록이 시작하는 문서 위치, 도메인)
        while pools[k] and n < args.block:
            i = pools[k].pop()
            docs.append(int(i)); doc_domain.append(k); n += L[i]
        prev = k
    return dict(docs=docs, doc_domain=doc_domain, blocks=blocks)


train, test = {}, {}
for k in [DOMAINS.index(x) for x in TRAIN_DOMAINS]:
    idx = rng.permutation(np.flatnonzero(dom_of == k))
    n_test = int(len(idx) * args.test_frac)
    test[k], train[k] = idx[:n_test], idx[n_test:]
# 도메인 간 토큰 수 맞추기: 가장 작은 도메인 기준
tr_budget = min(L[v].sum() for v in train.values())
te_budget = min(L[v].sum() for v in test.values())
train = {k: take(v, tr_budget) for k, v in train.items()}
test = {k: take(v, te_budget) for k, v in test.items()}
ood = {DOMAINS.index(x): take(rng.permutation(np.flatnonzero(dom_of == DOMAINS.index(x))), args.ood_tokens)
       for x in OOD_DOMAINS}

out = dict(domains=DOMAINS, args=vars(args),
           streams={"train": make_stream(train), "test": make_stream(test), "ood": make_stream(ood)})
torch.save(out, args.out)
for name, st in out["streams"].items():
    tok = {DOMAINS[k]: int(sum(L[i] for i, dd in zip(st["docs"], st["doc_domain"]) if dd == k)) for k in sorted(set(st["doc_domain"]))}
    print(f"{name:5s}: 문서 {len(st['docs']):5d}, 블록 {len(st['blocks']):4d}, 토큰 {sum(tok.values()):7d}  {tok}")
