"""expert cache 시뮬레이터와 기준선 eviction 정책.

설정 (layer마다 독립인 cache):
  - layer 하나에 expert 64개. GPU에는 그중 C개만 올릴 수 있다 (나머지는 CPU 메모리).
  - 토큰 t의 이 layer 계산에는 trace[t]의 expert k개(OLMoE는 8개)가 모두 GPU에 있어야 한다.
  - 없는 것(miss)은 CPU에서 가져온다. 자리가 없으면 지금 필요하지 않은 resident 하나를 내보낸다(eviction).
  - 지표: miss rate = 총 miss 수 / 총 요청 수(T*k). miss 한 번 = expert 하나 전송.

정책은 resident마다 "남길 가치" 점수를 매기고, 점수가 가장 낮은 것부터 내보낸다.
한 토큰 안에서는 점수가 바뀌지 않으므로 miss가 여러 개면 낮은 순서로 한꺼번에 고른다.
"""
import numpy as np

E = 64  # layer당 expert 수


def next_use_table(trace):
    """next[t, e] = t 이후(t 포함 안 함) expert e가 처음 다시 쓰이는 토큰 위치. 없으면 T (무한대 역할). Belady용."""
    T = len(trace)
    nxt = np.empty((T, E), dtype=np.int32)
    cur = np.full(E, T, dtype=np.int32)
    for t in range(T - 1, -1, -1):          # 뒤에서부터 훑으며 "다음 사용 위치"를 갱신
        nxt[t] = cur
        cur[trace[t]] = t
    return nxt


class Policy:
    """점수 기반 정책의 공통 틀. score(t)가 높을수록 남긴다. observe(t, need)로 사용 기록을 갱신."""
    def reset(self, trace): pass
    def observe(self, t, need): pass
    def on_load(self, t, experts): pass        # GPU에 새로 올린 expert (LIFO처럼 적재 시각을 보는 정책용)
    def score(self, t): raise NotImplementedError


class LRU(Policy):
    """가장 오래전에 쓴 것을 내보낸다. 점수 = 마지막 사용 시각."""
    def reset(self, trace): self.last = np.full(E, -1, dtype=np.int64)
    def observe(self, t, need): self.last[need] = t
    def score(self, t): return self.last


class LFU(Policy):
    """지금까지 가장 적게 쓴 것을 내보낸다. 점수 = 누적 사용 횟수 (cache 밖에 있을 때도 센다)."""
    def reset(self, trace): self.cnt = np.zeros(E)
    def observe(self, t, need): self.cnt[need] += 1
    def score(self, t): return self.cnt


class DecayedFreq(Policy):
    """최근에 많이 쓴 것을 남긴다. 점수 = Σ γ^(t - 사용 시각). γ→1이면 LFU, γ→0이면 LRU에 가까워진다."""
    def __init__(self, gamma=0.9): self.gamma = gamma
    def reset(self, trace): self.s = np.zeros(E)
    def observe(self, t, need):
        self.s *= self.gamma
        self.s[need] += 1
    def score(self, t): return self.s


class LIFO(Policy):
    """가장 최근에 GPU에 올린 것을 내보낸다 (Last-In First-Out). 점수 = -적재 시각. 사용(hit)은 보지 않는다.
    FlashMoE(arXiv 2601.17063)가 비교 대상으로 이름만 든 규칙이라, 캐시에서 쓰는 표준 정의(적재 순서 기준)로 구현."""
    def reset(self, trace): self.loaded = np.full(E, -1, dtype=np.int64)
    def on_load(self, t, experts): self.loaded[experts] = t
    def score(self, t): return -self.loaded


class Random(Policy):
    def __init__(self, seed=0): self.rng = np.random.default_rng(seed)
    def score(self, t): return self.rng.random(E)


class Belady(Policy):
    """미래를 아는 최적 정책(상한). 다음 사용이 가장 늦은 것을 내보낸다. 점수 = -다음 사용 위치."""
    def reset(self, trace): self.nxt = next_use_table(trace)
    def score(self, t): return -self.nxt[t]


def simulate(trace, C, policy, warmup=0, log=None, per_token=None):
    """trace: (T, k) int 배열(한 layer). C: cache 슬롯 수. warmup 토큰 동안의 miss는 세지 않는다.
    log: 리스트를 주면 토큰마다 (resident 직전 상태, hit, miss, victims)를 쌓는다 (시각화용, 짧은 구간에만. 토큰당 수백 바이트).
    per_token: 길이 T인 정수 배열을 주면 토큰별 miss 수를 채운다 (긴 스트림의 도메인별 집계용, 토큰당 1바이트).
    반환: (miss 수, 요청 수)."""
    trace = np.asarray(trace, dtype=np.int64)
    T, k = trace.shape
    assert k <= C <= E
    policy.reset(trace)
    resident = np.zeros(E, dtype=bool)
    misses = 0
    for t in range(T):
        need = trace[t]
        before = resident.copy()
        miss = need[~resident[need]]                       # 지금 필요한데 GPU에 없는 expert
        n_free = C - resident.sum()
        n_evict = len(miss) - n_free
        if n_evict > 0:
            cand = np.flatnonzero(resident)                # 내보낼 후보: resident 중
            cand = cand[~np.isin(cand, need)]              #   지금 토큰이 쓰는 것은 제외
            s = policy.score(t)[cand]
            victims = cand[np.argsort(s, kind="stable")[:n_evict]]   # 점수 낮은 순
            resident[victims] = False
        else:
            victims = np.empty(0, dtype=np.int64)
        if log is not None:
            log.append((before, need[resident[need]], miss, victims))
        if per_token is not None:
            per_token[t] = len(miss)
        resident[miss] = True
        policy.on_load(t, miss)
        policy.observe(t, need)
        if t >= warmup:
            misses += len(miss)
    return misses, (T - warmup) * k
