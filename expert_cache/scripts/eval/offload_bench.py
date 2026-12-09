"""실제 offloading 실측: OLMoE-1B-7B의 expert를 CPU(pinned memory)에 두고, GPU에는 layer마다 C칸짜리 slot만 둔다.
토큰을 한 개씩 넣으며(teacher forcing, KV cache 사용 = 생성할 때와 같은 decode 경로) 필요한 expert가 slot에 없으면
CPU→GPU로 복사한다(동기 복사, prefetch 없음). cache가 꽉 차 있으면 정책이 내보낼 expert를 고른다.

eviction 판단은 시뮬레이터와 같은 코드(cache.env.EvictionEnv)를 온라인으로 돌린다:
  토큰 t, layer l에서 router가 고른 expert 8개를 env에 넣고 _process_token → 대기 중인 miss마다 (빈 칸 or 정책 결정).
  state 특징(idle_time, recent_freq, reuse_prob)은 과거와 이번 토큰의 앞 layer 선택만 쓰므로 실행 중에 그대로 계산된다.
정책: lru, lfu, decay(감쇠 LFU), sup(Belady 지도학습), ppo, dqn (학습 모델은 layer 8에서 학습한 시드 0 모델을 모든 layer에 적용.
      reuse_prob 표만 그 layer 쌍으로 train에서 센다. layer 0은 앞 layer가 없어 학습 정책 대신 decay를 쓴다),
      belady(첫 실행에서 기록한 routing으로 미래를 앎. 상한 참고용).
측정: 토큰당 시간(ms, GPU 동기화 포함), miss 수, 결정 수, 정책 계산 시간(특징 만들기 + MLP).
검증: (1) 시작할 때 원래 모델과 offload 모델의 출력(logits)을 비교  (2) 실행마다 기록한 routing으로 시뮬레이터를 다시 돌려
      miss 수가 같은지  (3) routing이 첫 실행(기준)과 같은지, 저장된 trace(data/traces.pt, 한 번에 넣은 forward)와 얼마나 같은지.

결과는 실행(정책 × 반복)마다 results/offload/C{C}/runs.csv에 바로 덧붙인다. 다시 실행하면 끝난 것은 건너뛴다.
실행: uv run python -m scripts.eval.offload_bench --C 32
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from cache.data import load_stream
from cache.env import EvictionEnv, reuse_prob_table, decay_action, lfu_action, lru_action, run_episode
from cache.utils import check_gpu_free, load_olmoe

ap = argparse.ArgumentParser()
ap.add_argument("--C", type=int, default=32)
ap.add_argument("--tokens", type=int, default=6000)       # test 스트림 앞쪽 문서들을 이만큼 (문서 단위로 자름)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--policies", default="lru,lfu,decay,sup,ppo,dqn,belady")
ap.add_argument("--seed", type=int, default=0)            # 학습 모델 시드
ap.add_argument("--out", default=None)
args = ap.parse_args()
C, NL, E = args.C, 16, 64
OUT = args.out or f"results/offload/C{C}"
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(4)


# ---------- 학습된 정책: 저장된 가중치로 numpy forward (scripts/eval/eval_generalization.py와 같은 계산) ----------
ACT = {"relu": lambda x: np.maximum(x, 0), "tanh": np.tanh}


def load_mlp(path, prefix, act):
    sd = torch.load(path, map_location="cpu")
    idx = sorted({int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix) and k.endswith("weight")})
    Ws = [(sd[f"{prefix}{i}.weight"].numpy().astype(np.float32), sd[f"{prefix}{i}.bias"].numpy().astype(np.float32))
          for i in idx]

    def f(x):
        h = x
        for n, (W, b) in enumerate(Ws):
            h = h @ W.T + b
            if n < len(Ws) - 1:
                h = ACT[act](h)
        return h[:, 0]
    return f


MODELS = {"sup": ("sup_ours", "", "relu"), "ppo": ("main_ppo", "actor.", "tanh"), "dqn": ("main_dqn", "mlp.", "relu")}


def make_policy(name, layer):
    """(obs, env) → 후보 위치. obs가 None이면(온라인) 필요할 때 env.obs()로 만든다."""
    if name == "lru":
        return lru_action
    if name == "lfu":
        return lfu_action
    if name == "decay" or (name in MODELS and layer == 0):   # layer 0: reuse_prob를 만들 수 없어 감쇠 LFU로
        return decay_action
    if name == "belady":
        return lambda obs, env: int(np.argmax(env.next_use[env.t, env.cand]))
    g, prefix, act = MODELS[name]
    f = load_mlp(f"results/runs/{g}_s{args.seed}/best.pt", prefix, act)
    return lambda obs, env: int(np.argmax(f(env.obs() if obs is None else obs)))


# ---------- reuse_prob 표 (layer 1..15, train 스트림 앞 90%) ----------
P_PATH = "data/cross_P16_layers.npy"
if not os.path.exists(P_PATH):
    full, _, _ = load_stream("train")
    tr = full[:int(len(full) * 0.9)]
    Ps = np.zeros((NL, E, E), np.float32)
    for l in range(1, NL):
        Ps[l] = reuse_prob_table(tr[:, l - 1], tr[:, l], horizon=16)
    np.save(P_PATH, Ps)
    del full, tr
Ps = np.load(P_PATH)

# ---------- 텍스트: test 스트림 앞쪽 문서 (collect_traces.py와 같은 토큰화) ----------
st = torch.load("data/streams.pt")["streams"]["test"]
meta = torch.load("data/traces.pt")
offs = meta["offs"].numpy()
lines = open("data/texts.jsonl").readlines()
check_gpu_free()
model, tok = load_olmoe("eager")
docs, n_tok, doms = [], 0, []
for i, dom in zip(st["docs"], st["doc_domain"]):
    ids = tok(json.loads(lines[i])["text"], truncation=True, max_length=meta["max_len"]).input_ids
    assert len(ids) == offs[i + 1] - offs[i], "문서 번호 대응이 trace와 다름"
    docs.append(ids); doms.append(int(dom)); n_tok += len(ids)
    if n_tok >= args.tokens:
        break
T = n_tok
trace_ref = load_stream("test")[0][:T]                    # 한 번에 넣은 forward로 모은 trace (비교용)
print(f"문서 {len(docs)}개, {T} 토큰, 도메인 {sorted(set(doms))}", flush=True)


# ---------- offload된 expert 모듈 ----------
class LayerCache:
    """layer 하나의 cache 상태와 eviction 판단. 시뮬레이터 EvictionEnv를 토큰 단위로 직접 진행한다."""

    def __init__(self, layer, policy, ref_routing=None):
        if ref_routing is not None:                       # Belady: 미래(기록된 routing)를 아는 env
            trace = ref_routing[:, layer].astype(np.int64).copy()
            mode = "attributed"                           # next_use 표를 만들게 함
        else:
            trace, mode = np.zeros((T, 8), np.int64), "delayed"
        prev = np.zeros((T, 8), np.int64)
        self.env = EvictionEnv(trace, prev, Ps[layer], C=C, warm=0, reward_mode=mode)
        self.env.reset(start=0, length=0)                 # 상태만 초기화 (토큰은 아래 process에서 하나씩)
        self.env.end = T
        self.policy, self.layer = policy, layer
        self.n_dec, self.p_time, self.future_mismatch = 0, 0.0, 0

    def process(self, t, need, prev_need):
        """토큰 t의 이 layer 선택 need(8개)를 반영. 반환: [(올릴 expert, 내보낸 expert 또는 -1), ...]"""
        e = self.env
        if (e.trace[t] != need).any():                    # Belady가 아는 미래와 실제 routing이 다르면 기록
            self.future_mismatch += 1
        e.trace[t], e.prev[t] = need, prev_need
        assert e.t == t - 1
        e._process_token()
        loads = []
        while e.pending:
            j = e.pending.pop(0)
            victim = -1
            if e.resident.sum() >= C:
                e.cand = np.flatnonzero(e.resident & ~e.need)
                t0 = time.perf_counter()
                a = self.policy(None, e)
                self.p_time += time.perf_counter() - t0
                self.n_dec += 1
                victim = int(e.cand[a])
                e.resident[victim] = False
            e._insert(j)
            loads.append((j, victim))
        return loads


class OffloadedExperts(nn.Module):
    """OlmoeExperts 대신 쓴다. 가중치는 CPU pinned, GPU에는 slot C칸. 한 번에 토큰 1개만 처리 (decode)."""

    def __init__(self, old, layer, runner):
        super().__init__()
        self.layer, self.runner, self.act_fn = layer, runner, old.act_fn
        self.gu_cpu = old.gate_up_proj.data.cpu().pin_memory()     # (64, 2I, H)
        self.dn_cpu = old.down_proj.data.cpu().pin_memory()        # (64, H, I)
        self.gu = torch.empty((C,) + tuple(self.gu_cpu.shape[1:]), dtype=self.gu_cpu.dtype, device="cuda")
        self.dn = torch.empty((C,) + tuple(self.dn_cpu.shape[1:]), dtype=self.dn_cpu.dtype, device="cuda")
        self.reset()

    def reset(self):
        self.slot_of = np.full(E, -1)
        self.free = list(range(C))[::-1]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        assert hidden_states.shape[0] == 1
        need = top_k_index[0].cpu().numpy().astype(np.int64)        # GPU 동기화 지점
        for j, victim in self.runner.on_route(self.layer, need):
            if victim >= 0:
                s = self.slot_of[victim]; self.slot_of[victim] = -1
            else:
                s = self.free.pop()
            self.gu[s].copy_(self.gu_cpu[j]); self.dn[s].copy_(self.dn_cpu[j])   # CPU → GPU (동기)
            self.slot_of[j] = s
        out = torch.zeros_like(hidden_states)
        for k in np.argsort(need, kind="stable"):                    # OlmoeExperts.forward와 같은 계산·같은 순서(expert 번호 오름차순)
            s = self.slot_of[need[k]]
            gate, up = F.linear(hidden_states, self.gu[s]).chunk(2, dim=-1)
            h = F.linear(self.act_fn(gate) * up, self.dn[s])
            out += (h * top_k_weights[:, k, None]).to(out.dtype)
        return out


class Runner:
    """토큰 번호와 layer별 cache를 들고 있다가, 각 layer의 routing을 받으면 해당 LayerCache로 넘긴다."""

    def __init__(self):
        self.t, self.caches = -1, None
        self.routing = np.zeros((T, NL, 8), np.uint8)

    def start(self, policy_name, ref_routing=None):
        self.t = -1
        self.caches = [LayerCache(l, make_policy(policy_name, l), ref_routing) for l in range(NL)]
        for m in mods:
            m.reset()

    def on_route(self, layer, need):
        if layer == 0:
            self.t += 1
        self.routing[self.t, layer] = need
        prev = self.routing[self.t, layer - 1].astype(np.int64) if layer > 0 else np.zeros(8, np.int64)
        return self.caches[layer].process(self.t, need, prev)


def decode(token_ids, per_token=None):
    """문서들을 한 토큰씩 넣는다. 문서마다 KV cache는 새로 (expert cache는 이어짐). 마지막 logits 목록 반환 옵션."""
    logits = []
    with torch.no_grad():
        for ids in token_ids:
            pkv = None
            for x in ids:
                t0 = time.perf_counter()
                o = model(input_ids=torch.tensor([[x]], device="cuda"), past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values
                if per_token is not None:
                    torch.cuda.synchronize()
                    per_token.append(time.perf_counter() - t0)
                else:
                    logits.append(o.logits[0, -1].float().cpu())
    return logits


# ---------- 검증 (1): 원래 모델과 출력 비교 (처음 32토큰) ----------
check_ids = [docs[0][:32]]
ref_logits = decode(check_ids)
runner = Runner()
mods = []
for l, layer in enumerate(model.model.layers):
    m = OffloadedExperts(layer.mlp.experts, l, runner)
    layer.mlp.experts = m
    mods.append(m)
    torch.cuda.empty_cache()
print(f"offload 완료. GPU {torch.cuda.memory_allocated()/2**30:.1f}GB", flush=True)
runner.start("lru")
off_logits = decode(check_ids)
diff = max((a - b).abs().max().item() for a, b in zip(ref_logits, off_logits))
same_top = np.mean([int(a.argmax() == b.argmax()) for a, b in zip(ref_logits, off_logits)])
print(f"출력 비교: logits 최대 차이 {diff:.4f}, 다음 토큰 예측 일치 {same_top:.3f}", flush=True)
json.dump(dict(max_logit_diff=diff, top1_agree=same_top, tokens=T, docs=len(docs)), open(f"{OUT}/check.json", "w"))

# ---------- 측정 ----------
CSV, REF = f"{OUT}/runs.csv", f"{OUT}/routing_ref.npy"
done = set()
if os.path.exists(CSV):
    d = pd.read_csv(CSV)
    done = set(zip(d.policy, d.rep))
ref = np.load(REF) if os.path.exists(REF) else None
pols = args.policies.split(",")
for rep in range(args.reps):
    for name in pols:
        if (name, rep) in done:
            continue
        if name == "belady" and ref is None:
            print("belady는 기준 routing이 필요해서 건너뜀 (다른 정책이 먼저 한 번 돌아야 함)")
            continue
        runner.start(name, ref if name == "belady" else None)
        torch.cuda.synchronize()
        per_tok, t0 = [], time.perf_counter()
        decode(docs, per_tok)
        wall = time.perf_counter() - t0
        R = runner.routing.copy()
        if ref is None:
            np.save(REF, R); ref = R
        miss = sum(c.env.total_miss for c in runner.caches)
        nreq = sum(c.env.n_req for c in runner.caches)
        ndec = sum(c.n_dec for c in runner.caches)
        ptime = sum(c.p_time for c in runner.caches)
        # 검증 (2): 기록한 routing으로 시뮬레이터를 다시 돌려 miss 수 비교
        sim_ok = True
        for l in range(NL):
            prev = R[:, l - 1] if l > 0 else np.zeros_like(R[:, 0])
            env = EvictionEnv(R[:, l].astype(np.int64), prev.astype(np.int64), Ps[l], C=C, warm=0,
                              reward_mode="attributed" if name == "belady" else "delayed")
            m, n, _ = run_episode(env, make_policy(name, l), start=0, length=T)
            sim_ok &= (m == runner.caches[l].env.total_miss)
        pt = np.array(per_tok) * 1000
        row = dict(policy=name, rep=rep, C=C, tokens=T, wall_s=wall, ms_per_token=pt.mean(),
                   ms_median=np.median(pt), ms_p90=np.percentile(pt, 90), misses=miss, miss_rate=miss / nreq,
                   miss_per_token=miss / T, decisions=ndec, policy_ms_total=ptime * 1000,
                   policy_us_per_dec=ptime / max(ndec, 1) * 1e6, sim_match=bool(sim_ok),
                   routing_same_as_ref=float((R == ref).all(axis=2).mean()),
                   routing_same_as_trace=float((np.sort(R, 2) == np.sort(trace_ref, 2)).all(axis=2).mean()),
                   belady_future_mismatch=sum(c.future_mismatch for c in runner.caches) if name == "belady" else 0)
        pd.DataFrame([row]).to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
        print(f"rep{rep} {name:7s} {row['ms_per_token']:.2f} ms/tok  miss {row['miss_rate']:.4f}  "
              f"정책 {row['policy_us_per_dec']:.1f}us/결정  sim {sim_ok}  routing=ref {row['routing_same_as_ref']:.4f}",
              flush=True)
print("done")
