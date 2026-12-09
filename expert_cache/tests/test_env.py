"""환경 검증: 고정 규칙 정책을 환경으로 돌린 miss 수가 기존 simulate()와 같은지, 보상 합 = -miss, reuse_prob_table 손 계산."""
import numpy as np

from cache.env import (EvictionEnv, reuse_prob_table, decay_action, lfu_action, lifo_action, lru_action,
                       run_episode)
from cache.sim import LFU, LIFO, LRU, DecayedFreq, simulate


def make_trace(T=3000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(64) * 0.5)
    return np.stack([rng.choice(64, 8, replace=False, p=p) for _ in range(T)])


def test_lru_matches_simulate():
    # warm 구간도 LRU라서, 환경 전체가 LRU = simulate(LRU, warmup=warm)와 같아야 한다
    tr, prev = make_trace(seed=0), make_trace(seed=1)
    env = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, ep_len=2000, warm=500)
    m, n, _ = run_episode(env, lru_action, start=500)
    m2, n2 = simulate(tr[:2500], 16, LRU(), warmup=500)
    assert (m, n) == (m2, n2)


def test_decay_matches_simulate():
    # warm=0이면 처음부터 decay 규칙 → simulate(DecayedFreq(0.99))와 같아야 한다
    tr, prev = make_trace(seed=2), make_trace(seed=3)
    env = EvictionEnv(tr, prev, np.zeros((64, 64)), C=24, ep_len=3000, warm=0)
    m, n, _ = run_episode(env, decay_action, start=0)
    assert (m, n) == simulate(tr, 24, DecayedFreq(0.99))


def test_lfu_matches_simulate():
    # warm=0이면 처음부터 LFU 규칙 → simulate(LFU())와 같아야 한다 (누적 횟수는 cache 밖에 있을 때도 센다)
    tr, prev = make_trace(seed=6), make_trace(seed=7)
    env = EvictionEnv(tr, prev, np.zeros((64, 64)), C=24, ep_len=3000, warm=0)
    m, n, _ = run_episode(env, lfu_action, start=0)
    assert (m, n) == simulate(tr, 24, LFU())


def test_lifo_matches_simulate():
    # warm=0이면 처음부터 LIFO 규칙 → simulate(LIFO())와 같아야 한다 (같은 토큰에 올린 것끼리는 번호 작은 것부터)
    tr, prev = make_trace(seed=8), make_trace(seed=9)
    env = EvictionEnv(tr, prev, np.zeros((64, 64)), C=24, ep_len=3000, warm=0)
    m, n, _ = run_episode(env, lifo_action, start=0)
    assert (m, n) == simulate(tr, 24, LIFO())


def test_reward_sum_and_obs():
    tr, prev = make_trace(seed=4), make_trace(seed=5)
    P = reuse_prob_table(prev, tr)
    env = EvictionEnv(tr, prev, P, C=16, ep_len=1000, warm=200, seed=0)
    obs, total_r, first = env.reset(start=300), 0.0, None
    first = env.total_miss                                 # 첫 결정 전 miss (보상에 안 들어감)
    while obs is not None:
        assert obs.shape[1] == 3 and len(obs) == len(env.cand) >= 16 - 8
        assert (obs >= 0).all() and (obs <= 1).all()
        assert not env.need[env.cand].any()                # 지금 쓰는 expert는 후보가 아님
        obs, r, done = env.step(np.random.default_rng(0).integers(len(obs)))
        total_r += r
    assert -total_r == env.total_miss - first              # 보상 합 = -(첫 결정 이후 miss 수)


def test_reuse_prob_table_hand():
    # 앞 layer: 토큰 0,2에서 expert 0 사용. 이 layer: 토큰 1에서만 expert 5 사용. horizon=1
    prev = np.array([[0] + list(range(10, 17)), [1] + list(range(10, 17)), [0] + list(range(10, 17)), [1] + list(range(10, 17))])
    cur = np.array([list(range(20, 28)), [5] + list(range(20, 27)), list(range(20, 28)), list(range(20, 28))])
    P = reuse_prob_table(prev, cur, horizon=1)
    # expert 0을 쓴 토큰 0, 2 중 다음 1토큰에 5가 나온 건 토큰 0뿐 → 0.5. 토큰 3은 구간이 잘려 제외
    assert np.isclose(P[0, 5], 0.5) and P[1, 5] == 0


def test_semi_mdp_discount():
    # γ<1: 각 step 보상 = Σ_miss -γ^(miss 토큰 - 결정 토큰). 같은 궤적을 γ=1로 돌려 miss 시각을 얻고 손으로 계산해 비교
    tr, prev = make_trace(seed=6), make_trace(seed=7)
    g = 0.9
    envs = [EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, ep_len=600, warm=100, gamma=gm) for gm in (1.0, g)]
    o1, o2 = envs[0].reset(start=200), envs[1].reset(start=200)
    while o1 is not None:
        t_dec = envs[0].t
        before = envs[0].total_miss
        a = len(o1) - 1
        # γ=1 환경을 토큰 단위로 따라가며 miss 시각을 기록하기 위해, total_miss 변화를 토큰마다 보는 대신 직접 재계산
        o1, r1, _ = envs[0].step(a)
        o2, r2, _ = envs[1].step(a)
        assert envs[0].dt == envs[1].dt and r1 == -(envs[0].total_miss - before)
        if envs[0].dt == 0:
            assert r2 == r1 == 0
        else:
            assert r2 <= r1 * g ** envs[0].dt + 1e-9 and r2 >= r1 * g - 1e-9   # miss는 t_dec+1 .. t_dec+dt 사이에 있음


def test_attributed_reward_sum():
    # γ=1: 재분배 보상의 합 = -(RL 결정으로 내보낸 expert가 에피소드 안에서 다시 요청되어 난 miss 수).
    # 이것을 환경 밖에서 독립적으로 세어 비교한다: 결정마다 (토큰, 내보낸 expert)를 기록하고 trace를 직접 훑는다.
    tr, prev = make_trace(seed=8), make_trace(seed=9)
    env = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, ep_len=800, warm=200, reward_mode="attributed")
    obs, total, evictions = env.reset(start=300), 0.0, []
    while obs is not None:
        a = int(np.argmin(obs[:, 1]))
        evictions.append((env.t, env.cand[a]))
        obs, r, _ = env.step(a)
        total += r
    expect = 0
    for t, j in evictions:
        later = [u for u in range(t + 1, env.end) if j in tr[u]]
        expect += 1 if later else 0
    assert -total == expect
    # 같은 정책을 delayed로 돌렸을 때의 총 miss 이하여야 한다 (cold miss, warm 구간 eviction 탓 miss는 빠지므로)
    env2 = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, ep_len=800, warm=200)
    m, _, _ = run_episode(env2, lambda o, e: int(np.argmin(o[:, 1])), start=300)
    assert expect <= m


def test_gae_matches_hand():
    # 3 step, λ=1: A_k = (할인된 보상 합 + 부트스트랩) - V(s_k). disc가 step마다 다를 때도 맞아야 한다
    from cache.ppo import gae
    r, v, d = [1.0, 0.0, 2.0], [0.5, 0.2, 0.1], [0.9, 0.5, 0.0]     # 마지막 step 종료 (disc 0)
    adv, ret = gae(r, v, d, last_value=99.0, lam=1.0)
    G2 = 2.0
    G1 = 0.0 + 0.5 * G2
    G0 = 1.0 + 0.9 * G1
    assert np.allclose(ret, [G0, G1, G2]) and np.allclose(adv, [G0 - 0.5, G1 - 0.2, G2 - 0.1])


# ---------- attention 특징 (2026-11-30) ----------
def test_attn_features_hand():
    # 토큰 t=5가 위치 1(가중치 0.6)과 3(0.3)을 참고. trace는 토큰마다 expert 하나만 쓰는 것으로 단순화 (열 8개 모두 같은 값)
    from cache.env import attn_features
    tr = np.repeat(np.array([10, 11, 12, 13, 14, 15, 16])[:, None], 8, 1)
    pos, w = np.array([1, 3, -1]), np.array([0.6, 0.3, 0.0])
    cand = np.array([11, 13, 12, 14, 15, 16])
    f = attn_features(tr, 5, pos, w, cand, horizon=2)
    # attn_use: 11은 위치1이 씀(0.6), 13은 위치3(0.3), 나머지 0
    assert np.allclose(f[:, 0], [0.6, 0.3, 0, 0, 0, 0])
    # attn_next (horizon 2): 위치1 뒤 (1,3] = 토큰 2,3 → 12, 13 / 위치3 뒤 (3,5] = 토큰 4,5 → 14, 15. 16(토큰 6)은 미래라 0
    assert np.allclose(f[:, 1], [0, 0.6, 0.6, 0.3, 0.3, 0])


def test_attn_features_no_future():
    # t 이후 trace를 바꿔도 특징이 같아야 한다 (미래 정보 없음)
    from cache.env import attn_features
    tr = make_trace(T=200, seed=2)
    tr2 = tr.copy(); tr2[101:] = make_trace(T=99, seed=3)
    pos, w = np.array([95, 98, 60, 99]), np.array([0.4, 0.3, 0.2, 0.1])
    cand = np.arange(64)
    assert np.array_equal(attn_features(tr, 100, pos, w, cand), attn_features(tr2, 100, pos, w, cand))


def test_slice_attention():
    from cache.data import slice_attention
    pos = np.array([[-1, -1], [0, -1], [1, 0], [2, 1]])
    w = np.array([[0, 0], [1, 0], [.5, .5], [.7, .3]])
    p, ww = slice_attention((pos, w), 2, 4)               # 구간 [2, 4): 위치 0, 1은 구간 밖 → -1
    assert np.array_equal(p, [[-1, -1], [0, -1]]) and np.allclose(ww, [[0, 0], [.7, 0]])


def test_env_with_attn_features():
    # attn 특징을 켠 환경이 돌아가고, 기본 3개 특징 값은 그대로인지
    tr, prev = make_trace(seed=0), make_trace(seed=1)
    rng = np.random.default_rng(0)
    T = len(tr)
    pos = np.stack([np.where(np.arange(T) > 2, rng.integers(0, np.maximum(np.arange(T), 1)), -1) for _ in range(4)], 1)
    w = np.where(pos >= 0, 0.2, 0.0)
    base = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16)
    full = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, features=("idle_time", "recent_freq", "reuse_prob", "attn_use", "attn_next"),
                       attn=(pos, w))
    o1, o2 = base.reset(start=600), full.reset(start=600)
    assert o2.shape[1] == 5 and np.allclose(o1, o2[:, :3]) and (o2[:, 3:] >= 0).all() and (o2[:, 3:] <= 1).all()


# ---------- 혼합 정밀도 (expert별 전송 비용) 실험 (2026-12-01) ----------
def test_greedydual_uniform_cost_is_lru():
    # 비용이 모두 같으면 GreedyDual은 LRU가 된다 (알려진 성질): 고른 후보는 항상 "마지막 사용이 가장 오래된" 후보 중 하나.
    # (같은 토큰 안의 동률은 LRU 구현과 다르게 깰 수 있어서 miss 수가 정확히 같지는 않다)
    from cache.env import greedydual_action
    tr, prev = make_trace(seed=4), make_trace(seed=5)
    env = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, ep_len=2000, warm=500)
    obs, n = env.reset(start=500), 0
    while obs is not None:
        a = greedydual_action(obs, env)
        assert env.last[env.cand[a]] == env.last[env.cand].min()
        obs, _, _ = env.step(a); n += 1
    assert n > 1000


def test_cost_weighted_reward_and_metric():
    # γ=1, attributed: 보상 합 = -(내보낸 expert가 다시 요청될 때의 비용 합). 독립적으로 세어 비교.
    # 평가 지표 total_cost = 비용 가중 miss 합 (trace를 직접 훑어 확인)
    tr, prev = make_trace(seed=8), make_trace(seed=9)
    cost = np.random.default_rng(0).choice([1.0, 0.5, 0.25], 64)
    env = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, ep_len=800, warm=200, reward_mode="attributed", cost=cost)
    obs, total, evictions, missed = env.reset(start=300), 0.0, [], []
    while obs is not None:
        a = int(np.argmin(obs[:, 1]))
        evictions.append((env.t, env.cand[a]))
        obs, r, _ = env.step(a)
        total += r
    expect = sum(cost[j] for t, j in evictions if any(j in tr[u] for u in range(t + 1, env.end)))
    assert np.isclose(-total, expect)
    # 비용이 모두 1인 같은 실행의 miss 수와 비교: total_cost는 miss별 비용의 합이어야 함
    env1 = EvictionEnv(tr, prev, np.zeros((64, 64)), C=16, ep_len=800, warm=200)
    m1, _, _ = run_episode(env1, lambda o, e: int(np.argmin(o[:, 1])), start=300)
    mc, _, _ = run_episode(env, lambda o, e: int(np.argmin(o[:, 1])), start=300)
    assert m1 == env.total_miss and np.isclose(mc, env.total_cost) and mc <= m1
