"""routing trace 수집: OLMoE 기본 top-8로 텍스트를 돌려 토큰마다 16개 layer가 고른 expert 8개를 저장한다.

routing은 causal이라 위치 t의 선택은 앞부분 x_≤t에만 의존한다. 그래서 텍스트 전체를 한 번에 넣어도
(teacher forcing) 그 텍스트를 한 토큰씩 생성(decoding)할 때와 같은 expert 순서가 나온다.
이 trace를 재생하는 것이 caching 환경이다 (학습 중에는 LLM을 다시 돌리지 않는다).

실행: uv run python -m scripts.data.collect_traces
결과: data/traces.pt
  experts: (ΣT, 16, 8) uint8, 문서들을 이어 붙인 것. 문서 i = experts[offs[i]:offs[i+1]]
  offs, source(문서별 출처 이름), split(문서별 "sft" | "wikitext")
"""
import argparse
import json
import time

import torch
from datasets import load_dataset

from cache.utils import check_gpu_free, load_olmoe

ap = argparse.ArgumentParser()
ap.add_argument("--texts", default="data/texts.jsonl")     # scripts/data/build_texts.py 결과 (출처는 DATA.md)
ap.add_argument("--max-len", type=int, default=2048)
ap.add_argument("--limit", type=int, default=None)       # 빠른 확인용: SFT 문서 수 제한
ap.add_argument("--out", default="data/traces.pt")
args = ap.parse_args()

check_gpu_free()
model, tok = load_olmoe("eager")

# 각 layer의 router(mlp.gate) 출력 중 router_indices (T, 8)를 forward hook으로 가로챈다
captured = [None] * len(model.model.layers)
def make_hook(l):
    def hook(module, inp, out):
        captured[l] = out[2].to(torch.uint8).cpu()       # out = (logits, scores, indices); expert 번호 0..63
    return hook
for l, layer in enumerate(model.model.layers):
    layer.mlp.gate.register_forward_hook(make_hook(l))

# 문서 목록: texts.jsonl(문서별, SFT 6개 출처 + 추가 CodeAlpaca) + WikiText-2 test(이어 붙여 max_len 단위로 자름)
docs = []
for line in list(open(args.texts))[:args.limit]:
    d = json.loads(line)
    ids = tok(d["text"], truncation=True, max_length=args.max_len).input_ids
    docs.append((d["source"], "sft", ids))
wt = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
wt_ids = tok(wt).input_ids
for s in range(0, len(wt_ids), args.max_len):
    docs.append(("wikitext", "wikitext", wt_ids[s:s + args.max_len]))

traces, offs, t0 = [], [0], time.time()
with torch.no_grad():
    for i, (_, _, ids) in enumerate(docs):
        model.model(torch.tensor([ids], device="cuda"))  # lm_head는 필요 없어서 본체만 돌린다
        traces.append(torch.stack(captured, dim=1))      # (T, 16, 8)
        offs.append(offs[-1] + len(ids))
        if (i + 1) % 1000 == 0:
            print(f"{i+1}/{len(docs)}  {time.time()-t0:.0f}s", flush=True)

out = dict(experts=torch.cat(traces), offs=torch.tensor(offs),
           source=[d[0] for d in docs], split=[d[1] for d in docs], max_len=args.max_len)
torch.save(out, args.out)
print(f"saved {args.out}: {len(docs)} docs, {offs[-1]} tokens, {time.time()-t0:.0f}s")
