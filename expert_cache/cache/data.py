"""trace를 도메인 블록 스트림으로 재배열한 결과(data/streams.pt)를 읽는 도구."""
import os

import numpy as np
import torch

# 출처 → 도메인. 자주 쓰는 expert가 많이 겹치는 출처끼리 묶었다 (top-32 겹침: math 0.88, chat 0.82)
DOMAIN = {"mathinstruct": "math", "platypus": "math", "codealpaca": "code",
          "ultrachat": "chat", "alpaca_gpt4": "chat", "wikiqa": "qa", "wikitext": "wiki"}
SMALL = "data_small/layer8.npz"   # 저장소에 포함된 작은 데이터 (scripts/data/export_small.py)


def load_stream(name, traces="data/traces.pt", streams="data/streams.pt"):
    """스트림 하나를 (trace, domain_id, doc_start) numpy 배열로 돌려준다.
    trace: (T, 16, 8) expert 번호 / domain_id: (T,) 토큰별 도메인 번호 / doc_start: (T,) 문서 첫 토큰이면 True.
    도메인 번호는 streams.pt의 "domains" 리스트 순서.
    data/traces.pt가 없으면(저장소만 받은 경우) data_small/layer8.npz를 대신 읽는다. 이때는 layer 7, 8만 들어 있고
    나머지 layer 칸은 255(없는 expert 번호)로 채워서, 다른 layer를 쓰려 하면 바로 오류가 나게 한다."""
    if not os.path.exists(traces) and os.path.exists(SMALL):
        z = np.load(SMALL)
        e = z[f"{name}_experts"]
        tr = np.full((len(e), 16, 8), 255, np.uint8)
        tr[:, z["layers"]] = e
        return tr, z[f"{name}_domain"].astype(np.int64), z[f"{name}_start"]
    d, s = torch.load(traces), torch.load(streams)
    st = s["streams"][name]
    offs = d["offs"]
    parts = [d["experts"][offs[i]:offs[i + 1]] for i in st["docs"]]
    dom = np.concatenate([np.full(len(p), st["doc_domain"][j]) for j, p in enumerate(parts)])
    start = np.concatenate([np.arange(len(p)) == 0 for p in parts])
    return torch.cat(parts).numpy(), dom, start


def load_attention(name, layer=8, streams="data/streams.pt", path=None):
    """scripts/data/collect_attention.py 결과를 load_stream과 같은 순서로 이어 붙인다.
    반환: pos (T, K) int64 스트림 전체 기준 위치 (-1 = 없음), w (T, K) float32."""
    a, s = torch.load(path or f"data/attention_L{layer}.pt"), torch.load(streams)
    st, offs = s["streams"][name], a["offs"]
    P, W, base = [], [], 0
    for i in st["docs"]:
        p = a["pos"][offs[i]:offs[i + 1]].long()
        P.append(torch.where(p >= 0, p + base, p))         # 문서 안 위치 → 스트림 위치
        W.append(a["w"][offs[i]:offs[i + 1]].float())
        base += int(offs[i + 1] - offs[i])
    return torch.cat(P).numpy(), torch.cat(W).numpy()


def slice_attention(attn, lo, hi):
    """스트림 구간 [lo, hi)만 쓸 때 위치를 다시 맞춘다. 구간 앞을 가리키던 위치는 -1(없음)로."""
    pos, w = attn
    p = pos[lo:hi] - lo
    keep = pos[lo:hi] >= lo
    return np.where(keep, p, -1), np.where(keep, w[lo:hi], 0.0)
