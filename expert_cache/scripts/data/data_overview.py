"""데이터 브리핑 문서(results/data_overview.md)를 만든다: 출처·도메인 통계, 스트림 구성, 도메인 간 expert 겹침,
스트림 위 기준선 miss rate(도메인별), 출처별 예시 텍스트.
실행: uv run python -m scripts.data.data_overview
"""
import json
from multiprocessing import Pool

import numpy as np
import torch

from cache.data import DOMAIN, load_stream
from cache.sim import LFU, LRU, Belady, DecayedFreq, simulate

C = 32
POLS = {"LRU": LRU, "LFU": LFU, "decay0.99": lambda: DecayedFreq(0.99), "Belady": Belady}


TRACE = None   # 작업 프로세스가 fork로 물려받는 스트림 trace (복사본을 프로세스마다 보내지 않기 위해 전역에 둔다)


def per_token_miss(job):
    """한 layer, 한 정책을 스트림 전체에 돌려 토큰별 miss 수(int8)를 돌려준다."""
    l, pol = job
    out = np.zeros(len(TRACE), dtype=np.int8)
    simulate(TRACE[:, l], C, POLS[pol](), per_token=out)
    return out


def main():
    global TRACE
    d, s = torch.load("data/traces.pt"), torch.load("data/streams.pt")
    L, src, doms = np.diff(d["offs"].numpy()), np.array(d["source"]), s["domains"]
    md = ["# 데이터 브리핑 (expert caching)", "",
          "자동 생성: `uv run python -m scripts.data.data_overview`. 텍스트를 직접 보려면 `scripts/data/show_data.py`. "
          "데이터셋 ID·버전·라이선스·뽑은 방법은 `DATA.md`.", ""]

    md += ["## 1. 무엇을 모았나", "",
           "OLMoE-1B-7B(기본 top-8)에 텍스트를 넣고, **토큰마다 16개 layer가 고른 expert 8개의 번호**를 기록했다 (`data/traces.pt`, "
           f"{len(L)}개 문서, {L.sum():,} 토큰). 모델 출력이나 가중치는 없다. cache 정책은 어떤 expert가 쓰이는지를 바꾸지 않으므로, "
           "이 기록이 곧 cache가 받는 요청 순서다. 문서는 앞 2048토큰까지만 기록했다.", "",
           "| 출처 | 도메인 | 내용 | 문서 | 토큰 | 평균 길이 |", "| --- | --- | --- | --- | --- | --- |"]
    desc = {"mathinstruct": "수학 문제와 풀이", "platypus": "수학·과학·논리 추론 문제와 풀이", "codealpaca": "짧은 코딩 지시와 코드",
            "ultrachat": "여러 턴 대화 (긴 답변)", "alpaca_gpt4": "일반 지시문과 GPT-4 답변", "wikiqa": "짧은 위키 질의응답",
            "wikitext": "위키백과 본문 (WikiText-2 test, 2048토큰 조각)"}
    for n in ["mathinstruct", "platypus", "codealpaca", "ultrachat", "alpaca_gpt4", "wikiqa", "wikitext"]:
        l = L[src == n]
        md.append(f"| {n} | {DOMAIN[n]} | {desc[n]} | {len(l):,} | {l.sum():,} | {l.mean():.0f} |")

    md += ["", "## 2. 스트림 구성 (`data/streams.pt`)", "",
           "원래 순서는 무작위라 거의 문서마다 도메인이 바뀐다. 실제로는 한동안 같은 종류의 작업이 이어지므로, "
           f"같은 도메인 문서를 {s['args']['block']}토큰 이상 이어 붙인 **블록**을 만들고 블록 단위로 도메인이 바뀌게 했다 "
           "(바로 앞 블록과 같은 도메인은 피함). 문서 단위로 train 80% / test 20%를 나누고, 도메인 간 토큰 수는 가장 작은 도메인(code)에 맞췄다. "
           "qa·wiki는 학습에 쓰지 않는 일반화 평가(ood)용이다.", "",
           "| 스트림 | 용도 | 블록 | 문서 | 도메인별 토큰 |", "| --- | --- | --- | --- | --- |"]
    use = {"train": "RL 학습", "test": "같은 도메인, 본 적 없는 문서로 평가", "ood": "학습에 없던 도메인으로 평가"}
    for name, st in s["streams"].items():
        tok = {}
        for i, k in zip(st["docs"], st["doc_domain"]):
            tok[doms[k]] = tok.get(doms[k], 0) + int(L[i])
        md.append(f"| {name} | {use[name]} | {len(st['blocks'])} | {len(st['docs']):,} | "
                  + ", ".join(f"{k} {v:,}" for k, v in tok.items()) + " |")
    full = {k: int(L[np.isin(src, [n for n, dd in DOMAIN.items() if dd == k])].sum()) for k in ["math", "code", "chat"]}
    used = {doms[k]: 0 for k in range(3)}
    for name in ["train", "test"]:
        for i, k in zip(s["streams"][name]["docs"], s["streams"][name]["doc_domain"]):
            used[doms[k]] += int(L[i])
    md += ["", "균형을 맞추느라 안 쓴 양 (train+test에 쓴 토큰 / 도메인 전체 토큰): "
           + ", ".join(f"{k} {used[k]:,} / {full[k]:,}" for k in full) + ".", ""]

    # 도메인 간 expert 사용 겹침 (train 스트림 기준이 아니라 출처 전체 기준)
    # 문서별 도메인을 토큰별로 펼친 뒤, layer마다 (도메인, expert) 쌍을 한 번에 센다. trace는 uint8 그대로 두고 layer 조각만 변환
    tok_dom = np.repeat([["math", "code", "chat", "qa", "wiki"].index(DOMAIN[x]) for x in src], L)
    F = {k: torch.zeros(16, 64) for k in ["math", "code", "chat", "qa", "wiki"]}
    for l in range(16):
        key = torch.from_numpy(tok_dom)[:, None] * 64 + d["experts"][:, l].long()   # (ΣT, 8), layer 하나만 int64
        cnt = torch.bincount(key.flatten(), minlength=5 * 64).view(5, 64).float()
        for j, k in enumerate(F):
            F[k][l] = cnt[j]
        del key
    md += ["## 3. 도메인마다 쓰는 expert가 다르다", "",
           "도메인별 가장 많이 쓰는 expert 32개가 얼마나 겹치는지 (16 layer 평균). 무작위로 32개씩 뽑으면 약 0.50.", "",
           "| | " + " | ".join(F) + " |", "|" + " --- |" * (len(F) + 1)]
    for a in F:
        r = [np.mean([len(set(F[a][l].topk(32).indices.tolist()) & set(F[b][l].topk(32).indices.tolist())) / 32
                      for l in range(16)]) for b in F]
        md.append(f"| {a} | " + " | ".join(f"{x:.2f}" for x in r) + " |")
    md += ["", "상위 32개 expert가 차지하는 요청 비율 (높을수록 cache가 쉬움): "
           + ", ".join(f"{k} {(F[k].sort(1, descending=True).values[:, :32].sum(1) / F[k].sum(1)).mean():.2f}" for k in F), ""]

    # 스트림 위 기준선 miss rate, 도메인별
    md += [f"## 4. 기준선 miss rate (C={C}/64, 16 layer 평균)", "",
           "| 스트림 | 도메인 | " + " | ".join(POLS) + " | decay0.99가 메운 LRU→Belady 격차 |",
           "|" + " --- |" * (len(POLS) + 3)]
    for name in ["train", "test", "ood"]:
        TRACE, dom, _ = load_stream(name)
        jobs = [(l, p) for p in POLS for l in range(16)]
        with Pool(16) as pool:                                 # fork: TRACE를 복사하지 않고 공유
            res = pool.map(per_token_miss, jobs)
        miss = {p: np.mean([res[i * 16 + l] for l in range(16)], axis=0) for i, p in enumerate(POLS)}  # 토큰별 layer 평균
        for k in sorted(set(dom)) + ["전체"]:
            m = dom == k if k != "전체" else np.ones(len(dom), bool)
            r = {p: miss[p][m].mean() / 8 for p in POLS}
            closed = (r["LRU"] - r["decay0.99"]) / (r["LRU"] - r["Belady"])
            md.append(f"| {name} | {doms[k] if k != '전체' else k} | " + " | ".join(f"{r[p]:.3f}" for p in POLS) + f" | {closed:.0%} |")
    md.append("")

    # 예시 텍스트
    md += ["## 5. 출처별 예시 (앞 300자)", ""]
    lines = open("data/texts.jsonl").readlines()
    for n in ["mathinstruct", "platypus", "codealpaca", "ultrachat", "alpaca_gpt4", "wikiqa"]:
        i = int(np.flatnonzero(src == n)[3])
        t = json.loads(lines[i])["text"][:300].replace("```", "'''")
        md += [f"**{n}** (문서 {i}, {L[i]} 토큰)", "", "```text", t + " …", "```", ""]
    open("results/data_overview.md", "w").write("\n".join(md))
    print("saved results/data_overview.md")


if __name__ == "__main__":
    main()
