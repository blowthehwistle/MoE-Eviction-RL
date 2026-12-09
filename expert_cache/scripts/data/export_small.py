"""채점·재현용 작은 데이터: 본 실험(layer 8)에 필요한 부분만 잘라 저장소에 함께 올린다 (2026-12-09).

전체 trace(data/traces.pt, 547MB)는 16개 layer를 모두 담지만, layer 8 실험에는 layer 7(reuse_prob 계산용 앞 layer)과
layer 8의 expert 번호만 필요하다. train/test/ood 스트림 순서대로 이 두 layer만 저장한다 (텍스트는 들어 있지 않음).
data/traces.pt가 없으면 cache/data.py의 load_stream이 이 파일을 대신 읽는다 (layer 7, 8만 쓸 수 있음).

실행: uv run python -m scripts.data.export_small      결과: data_small/layer8.npz
"""
import os

import numpy as np
import torch

from cache.data import load_stream

os.makedirs("data_small", exist_ok=True)
out = {"layers": np.array([7, 8]), "domains": np.array(torch.load("data/streams.pt")["domains"])}
for s in ("train", "test", "ood"):
    tr, dom, start = load_stream(s)
    out[f"{s}_experts"] = tr[:, 7:9].astype(np.uint8)        # (T, 2, 8): layer 7, layer 8
    out[f"{s}_domain"] = dom.astype(np.uint8)
    out[f"{s}_start"] = start
    print(s, tr.shape[0], "tokens")
np.savez_compressed("data_small/layer8.npz", **out)
print("saved data_small/layer8.npz", round(os.path.getsize("data_small/layer8.npz") / 2**20, 1), "MB")
