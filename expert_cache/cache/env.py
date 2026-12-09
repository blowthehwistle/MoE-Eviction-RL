"""expert cache eviction 환경 (layer 하나).

trace를 한 토큰씩 재생한다. 토큰 t가 이 layer에서 expert 8개를 요구하고, cache(슬롯 C개)에 없는 것은 가져온다.
cache가 꽉 차서 하나를 내보내야 할 때만 정책에게 묻는다 (= 결정 시점, RL의 한 step).

  state  : 후보(cache에 있고 이번 토큰이 쓰지 않는 expert)마다 특징 3개 → (후보 수, 3)
             idle_time   = log(1 + 마지막 사용 후 지난 토큰 수) / log(1 + 10000)                 [0, 1]
             recent_freq = c / 100, c = 감쇠 사용 횟수 (매 토큰 c ← 0.99·c + 사용 여부)          [0, 1]
             reuse_prob  = 이번 토큰의 앞 layer 선택 8개로 본 "16토큰 안에 쓰일 확률"의 평균     [0, 1]
           (2026-12-08 이름 변경: 예전 이름 gap, ema, cross. 예전 설정 파일의 이름도 FEATURE_ALIAS로 읽힌다)
  action : 후보 중 내보낼 것의 위치 (0 .. 후보 수-1)
  reward : 이번 결정(토큰 t_k)부터 다음 결정까지 생긴 miss마다 -γ^(miss가 난 토큰 - t_k).  miss 하나 = 전송 1번 = 0.61ms
           (한 토큰의 miss는 그 토큰을 처리할 때 센다. 그 토큰의 결정으로는 막을 수 없으므로 직전 결정의 몫이다)
           할인은 결정 횟수가 아니라 토큰(시간) 단위다 (semi-MDP). 다음 결정까지 dt 토큰이 지나면 다음 상태 가치에 γ^dt를 곱한다.
           결정 단위로 할인하면, cache가 꽉 찬 뒤에는 miss 1개 = 결정 1개라서 모든 step 보상이 -1이 되고
           return이 정책과 무관해진다 (2026-11-28 첫 DQN이 이 때문에 실패).  γ=1이면 보상 합 = -(miss 수).
  reward_mode="attributed" (보상 재분배): cold miss를 빼면 모든 miss는 "그 expert를 마지막으로 내보낸 결정" 때문에 생긴다
           (expert는 miss가 날 때만 다시 올라오므로). 그래서 결정 k(토큰 t)에서 j를 내보내면, j가 다시 쓰이는 토큰 t'에 날 miss의
           벌점 -γ^(t'-t)를 결정 k에 바로 준다 (t'가 에피소드 밖이면 0). 총 보상(= 총 miss)은 같아서 최적 정책은 그대로이고,
           "delayed"처럼 벌점이 몇 결정 뒤의 보상에 섞여 들어가지 않아 신용 할당이 쉽다.
           벌점은 원래 t'에 관측되지만, trace를 미리 알고 있으므로 결정 시점에 계산해 넣는다 (학습 편의. 정책 입력에는 미래 정보 없음).

에피소드: 시작점 start부터 ep_len 토큰. 앞의 warm 토큰은 LRU로 재생해서 cache를 채워 두고 miss를 세지 않는다.
"""
import numpy as np

E = 64
IDLE_CAP = 10_000                                          # idle_time을 셀 때 최대 토큰 수
GAP_CAP = IDLE_CAP                                         # 예전 이름 (호환용)


def reuse_prob_table(prev_trace, trace, horizon=16):
    """P[i, j] = 앞 layer에서 expert i를 쓴 토큰들 중, 그 뒤 horizon 토큰 안에 이 layer에서 j가 한 번이라도 쓰인 비율.
    prev_trace, trace: (T, 8) 같은 스트림의 앞 layer / 이 layer trace. train 스트림으로만 만든다."""
    T = len(trace)
    A_prev = np.zeros((T, E), np.float32)
    A_prev[np.arange(T)[:, None], prev_trace] = 1
    A = np.zeros((T + 1, E), np.int32)
    A[1 + np.arange(T)[:, None], trace] = 1
    cum = A.cumsum(0)                                      # cum[t] = 토큰 0..t-1의 사용 횟수
    t = np.arange(T)
    hi = np.minimum(t + 1 + horizon, T)                    # 구간 (t, t+horizon]
    future = (cum[hi] - cum[t + 1]) > 0                    # (T, 64): 뒤 horizon 토큰 안에 쓰였나
    valid = t + horizon < T                                # 끝부분은 구간이 잘려서 제외
    cnt = A_prev[valid].T @ future[valid].astype(np.float32)          # (64, 64)
    return cnt / np.maximum(A_prev[valid].sum(0), 1)[:, None]


FEATURES = ("idle_time", "recent_freq", "reuse_prob", "attn_use", "attn_next", "cost")   # cost: 후보의 전송 비용 (혼합 정밀도 실험)
FEATURE_ALIAS = {"gap": "idle_time", "ema": "recent_freq", "cross": "reuse_prob"}       # 예전 이름 → 새 이름 (저장된 config.yaml 호환)


def attn_features(trace, t, pos, w, cand, horizon=16):
    """attention 특징 (실험, 2026-11-30). 토큰 t가 layer L attention으로 많이 참고한 과거 토큰 p_k (가중치 w_k)를 이용한다.
      attn_use [j]  = Σ_k w_k · [토큰 p_k가 이 layer에서 j를 썼나]
      attn_next[j]  = Σ_k w_k · [p_k 바로 뒤 horizon 토큰 (p_k, p_k+horizon] 안에서 j가 쓰였나]   (induction: "전에 이 부분 다음엔 j")
    미래를 보지 않도록 뒤 구간은 t까지만 본다 (p_k < t라서 항상 과거). 반환 (후보 수, 2), 값은 [0, 1] (Σ w_k ≤ 1)."""
    k = pos >= 0
    p, wk = pos[k], w[k]
    if len(p) == 0:
        return np.zeros((len(cand), 2), np.float32)
    use = np.zeros((len(p), E), bool)
    nxt = np.zeros((len(p), E), bool)
    for i, pi in enumerate(p):
        use[i, trace[pi]] = True
        nxt[i, trace[pi + 1:min(pi + horizon, t) + 1].ravel()] = True
    return np.stack([wk @ use[:, cand], wk @ nxt[:, cand]], 1).astype(np.float32)


class EvictionEnv:
    def __init__(self, trace, prev_trace, P, C=32, ep_len=2048, warm=512, gamma=1.0, seed=0, oracle=False,
                 reward_mode="delayed", features=("idle_time", "recent_freq", "reuse_prob"), attn=None, cost=None):
        """trace: (T, 8) 이 layer의 expert 선택. prev_trace: (T, 8) 앞 layer. P: reuse_prob_table 결과.
        oracle=True: 세 번째 특징을 reuse_prob 대신 "실제 다음 사용까지 토큰 수"(미래 정보, /400, 최대 1)로 바꾼다.
          이 값이 가장 큰 후보를 내보내면 Belady(최적)라서, RL 구현이 정답을 배우는지 확인하는 sanity check용.
        attn: (pos (T, K), w (T, K)) 이 trace 기준 attention top-K (cache.data.load_attention). attn_* 특징을 쓸 때만 필요.
        cost: (64,) expert별 전송 비용 (bf16 = 1). 혼합 정밀도 실험용. None이면 모두 1 (= miss 수와 같음).
          miss 하나의 벌점과 평가 지표(total_cost)가 그 expert의 비용이 된다."""
        self.trace, self.prev, self.P = np.asarray(trace), np.asarray(prev_trace), P
        self.oracle, self.reward_mode = oracle, reward_mode
        self.feat_idx = [FEATURES.index(FEATURE_ALIAS.get(f, f)) for f in features]   # state 비교 실험용: 쓸 특징만 고름
        self.use_attn = any(i in (3, 4) for i in self.feat_idx)
        self.cost = np.ones(E) if cost is None else np.asarray(cost, float)
        assert not self.use_attn or (attn is not None and len(attn[0]) == len(self.trace)), "attn_* 특징에는 attn이 필요"
        self.attn = attn
        assert reward_mode in ("delayed", "attributed")
        if oracle or reward_mode == "attributed":
            from .sim import next_use_table
            self.next_use = next_use_table(self.trace)
        self.C, self.ep_len, self.warm, self.gamma = C, ep_len, warm, gamma
        self.rng = np.random.default_rng(seed)

    # ---------- 에피소드 ----------
    def reset(self, start=None, length=None):
        """start를 안 주면 무작위. length를 주면 ep_len 대신 사용 (평가 때 스트림 전체를 돌릴 때)."""
        T = len(self.trace)
        n = self.ep_len if length is None else length
        if start is None:
            start = int(self.rng.integers(self.warm, T - n + 1))
        self.learn_from, self.end = start, min(start + n, T)
        self.t = max(start - self.warm, 0) - 1             # 지금 처리 중인 토큰 (아직 없음)
        self.resident = np.zeros(E, bool)
        self.last = np.full(E, -IDLE_CAP, np.int64)          # 마지막 사용 시각
        self.recent_count = np.zeros(E)                         # recent_freq의 c (감쇠 사용 횟수)
        # 선행 연구 기준선(지도학습 scorer)용 추가 기록. RL state에는 쓰지 않는다
        self.count90, self.count999 = np.zeros(E), np.zeros(E)  # decay 0.9 / 0.999 사용 횟수
        self.cnt = np.zeros(E)                                  # 누적 사용 횟수 (FlashMoE의 frequency)
        self.loaded = np.full(E, -1, np.int64)                  # GPU에 올린 시각 (LIFO 기준선용)
        self.spacing = np.full(E, 64.0)                         # 사용 간격의 지수 평균 (처음엔 평균 간격 8의 8배로 둠)
        self.pending = []                                  # 이번 토큰에서 아직 못 올린 miss
        self.need = np.zeros(E, bool)
        self.total_miss, self.n_req = 0, 0
        self.total_cost = 0.0                              # 비용 가중 miss 합 (cost가 모두 1이면 total_miss와 같음)
        self.gd_H, self.gd_L = np.zeros(E), 0.0             # GreedyDual 기준선용 기록 (cost 실험)
        self.reward_acc, self.t_dec, self.dt = 0.0, 0, 0
        return self._run()                                 # 첫 결정 시점까지 진행 (그 전 miss는 보상에 안 들어감)

    def step(self, a):
        """후보 a를 내보내고 대기 중인 miss 하나를 올린 뒤, 다음 결정 시점까지 진행한다.
        반환: (obs 또는 None, reward, done). 다음 결정까지 지난 토큰 수는 self.dt (할인 γ^dt에 사용)."""
        victim = self.cand[a]
        assert self.resident[victim] and not self.need[victim]
        self.resident[victim] = False
        self._insert(self.pending.pop(0))
        self.reward_acc = 0.0
        if self.reward_mode == "attributed":               # 내보낸 expert가 다시 쓰일 때 날 miss의 벌점(그 expert의 비용)을 지금 받는다
            nu = self.next_use[self.t, victim]
            self.reward_acc = -self.cost[victim] * self.gamma ** (nu - self.t) if nu < self.end else 0.0
        t_prev = self.t_dec
        obs = self._run()
        self.dt = self.t - t_prev
        return obs, self.reward_acc, obs is None

    # ---------- 내부 ----------
    def _insert(self, j):
        """expert j를 GPU에 올린다. GreedyDual 값 H = L + 비용."""
        self.resident[j] = True
        self.loaded[j] = self.t
        self.gd_H[j] = self.gd_L + self.cost[j]

    def _process_token(self):
        """다음 토큰으로 넘어가 사용 기록을 갱신하고 miss를 센다."""
        self.t += 1
        need = self.trace[self.t]
        self.recent_count *= 0.99                          # recent_freq: c ← 0.99·c + 사용 여부
        self.recent_count[need] += 1
        self.count90 *= 0.9; self.count90[need] += 1
        self.count999 *= 0.999; self.count999[need] += 1
        self.cnt[need] += 1
        seen = self.last[need] > -IDLE_CAP                     # 전에 쓴 적 있으면 간격 갱신
        gap_now = np.minimum(self.t - self.last[need], IDLE_CAP)
        self.spacing[need] = np.where(seen, 0.8 * self.spacing[need] + 0.2 * gap_now, self.spacing[need])
        self.last[need] = self.t
        self.need[:] = False
        self.need[need] = True
        miss = need[~self.resident[need]]
        hit = need[self.resident[need]]
        self.gd_H[hit] = self.gd_L + self.cost[hit]          # GreedyDual: 쓰인 expert는 H = L + 비용으로
        if self.t >= self.learn_from:                      
            self.total_miss += len(miss)
            self.total_cost += self.cost[miss].sum()
            self.n_req += len(need)
            if self.reward_mode == "delayed":
                self.reward_acc -= self.cost[miss].sum() * self.gamma ** (self.t - self.t_dec)
        self.pending = list(miss)
        self.reuse_prob = self.P[self.prev[self.t]].mean(0)   # (64,) expert별 reuse_prob

    def _run(self):
        
        while True:
            if self.pending:
                if self.resident.sum() < self.C:           # 빈 슬롯이 있으면 그냥 올림
                    self._insert(self.pending.pop(0))
                    continue
                self.cand = np.flatnonzero(self.resident & ~self.need)   # 내보낼 수 있는 후보 (번호 오름차순)
                if self.t < self.learn_from:               # warm 구간: LRU로 자동 처리
                    victim = self.cand[np.argmin(self.last[self.cand])]
                    self.resident[victim] = False
                    self._insert(self.pending.pop(0))
                    continue
                self.t_dec = self.t                        # 이번 결정의 시각
                return self.obs()
            if self.t + 1 >= self.end:
                return None
            self._process_token()

    def obs(self):
        """(후보 수, 특징 수) 특징 행렬. 기본은 [idle_time, recent_freq, reuse_prob] 3개."""
        c = self.cand
        idle = np.minimum(self.t - self.last[c], IDLE_CAP)               # 마지막 사용 후 지난 토큰 수
        idle_time = np.log1p(idle) / np.log1p(IDLE_CAP)
        recent_freq = self.recent_count[c] / 100
        reuse_prob = (np.minimum(self.next_use[self.t, c] - self.t, 400) / 400 if self.oracle   # sanity check용 미래 정보
                      else self.reuse_prob[c])
        f = np.stack([idle_time, recent_freq, reuse_prob], 1).astype(np.float32)
        a = (attn_features(self.trace, self.t, self.attn[0][self.t], self.attn[1][self.t], c) if self.use_attn
             else np.zeros((len(c), 2), np.float32))       # attn_use, attn_next (FEATURES 순서 3, 4)
        f = np.concatenate([f, a, self.cost[c, None].astype(np.float32)], 1)   # cost (순서 5)
        return f[:, self.feat_idx]


# ---------- 고정 규칙 정책 (기준선, 테스트용) ----------
def lru_action(obs, env):
    return int(np.argmin(env.last[env.cand]))            # 마지막 사용이 가장 오래된 것


def decay_action(obs, env):
    return int(np.argmin(env.recent_count[env.cand]))    # 감쇠 LFU: recent_freq가 가장 낮은 것


def random_action(obs, env):
    return int(env.rng.integers(len(env.cand)))          # 후보 중 무작위 (지표의 0점 기준)


def lfu_action(obs, env):
    return int(np.argmin(env.cnt[env.cand]))             # 누적 사용 횟수가 가장 적은 것 (LFU)


def lifo_action(obs, env):
    return int(np.argmax(env.loaded[env.cand]))          # 가장 최근에 GPU에 올린 것 (LIFO)


def decay_cost_action(obs, env):
    """비용 가중 decay: (사용 빈도 × 전송 비용)이 가장 작은 것. 다시 쓰일 가능성과 그때 치를 비용을 함께 본다."""
    return int(np.argmin(env.recent_count[env.cand] * env.cost[env.cand]))


def greedydual_action(obs, env):
    """GreedyDual (Young 1994): 가중 caching의 고전 온라인 알고리즘. 쓰거나 올릴 때 H = L + 비용,
    내보낼 때 H가 가장 작은 것을 고르고 L을 그 H로 올린다 (오래 안 쓴 것은 상대적으로 H가 낮아짐 = 비용 가중 LRU)."""
    c = env.cand
    i = int(np.lexsort((env.last[c], env.gd_H[c]))[0])    # H가 같으면 오래 안 쓴 것부터 (표준 동률 처리)
    env.gd_L = env.gd_H[c[i]]
    return i


def run_episode(env, act, start=None, length=None):
    """정책 act(obs, env) → 후보 위치 로 에피소드 하나를 돌린다. 반환: (전송 비용 합, 요청 수, 결정 수).
    cost를 주지 않은 환경이면 전송 비용 합 = miss 수."""
    obs, n_dec = env.reset(start, length), 0
    while obs is not None:
        obs, _, _ = env.step(act(obs, env))
        n_dec += 1
    return env.total_cost, env.n_req, n_dec
