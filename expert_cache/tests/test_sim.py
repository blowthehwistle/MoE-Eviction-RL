"""시뮬레이터 검증: 손으로 계산한 예시, Belady가 다른 정책보다 miss가 적거나 같은지, 경계 조건."""
import numpy as np

from cache.sim import LFU, LIFO, LRU, Belady, DecayedFreq, Random, next_use_table, simulate


def seq(s):
    """'ABCAB' → (T, 1) 배열. 한 토큰에 expert 하나씩 쓰는 고전 caching 예시."""
    return np.array([[ord(c) - ord("A")] for c in s])


def test_belady_vs_lru_hand_example():
    # 슬롯 2개, 요청 A B C A B. Belady: A,B,C,B miss = 4 / LRU: 매번 miss = 5
    assert simulate(seq("ABCAB"), 2, Belady())[0] == 4
    assert simulate(seq("ABCAB"), 2, LRU())[0] == 5


def test_lfu_hand_example():
    # 슬롯 2개, A A B C A: C가 올 때 횟수 A=2, B=1 → B를 내보냄 → 마지막 A는 hit. miss = A,B,C = 3
    assert simulate(seq("AABCA"), 2, LFU())[0] == 3
    # LRU는 C가 올 때 A(마지막 사용 t=1)를 내보냄 → 마지막 A는 miss. miss = 4
    assert simulate(seq("AABCA"), 2, LRU())[0] == 4


def test_next_use_table():
    nxt = next_use_table(seq("ABA"))
    assert nxt[0, 0] == 2 and nxt[0, 1] == 1 and nxt[1, 0] == 2 and nxt[2, 0] == 3  # 없으면 T=3


def test_full_cache_only_cold_misses():
    rng = np.random.default_rng(0)
    trace = np.stack([rng.choice(64, 8, replace=False) for _ in range(500)])
    m, n = simulate(trace, 64, LRU())
    assert m == len(np.unique(trace)) and n == 500 * 8


def test_belady_is_lower_bound_multi_k():
    # 한 토큰에 8개를 쓰는 실제 설정에서도 Belady가 다른 정책보다 나쁘지 않아야 한다
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(64) * 0.5)             # 고르지 않은 사용 빈도
    trace = np.stack([rng.choice(64, 8, replace=False, p=p) for _ in range(2000)])
    for C in (8, 16, 32):
        b = simulate(trace, C, Belady())[0]
        for pol in (LRU(), LFU(), DecayedFreq(0.9), Random(0)):
            assert b <= simulate(trace, C, pol)[0]


def test_never_evicts_current_need():
    # C = k이면 매 토큰 필요한 8개가 전부 올라가야 하고, 남는 자리가 없다 → miss = 직전 토큰과 겹치지 않는 개수
    rng = np.random.default_rng(2)
    trace = np.stack([rng.choice(64, 8, replace=False) for _ in range(200)])
    expect = 8 + sum(len(set(trace[t]) - set(trace[t - 1])) for t in range(1, 200))
    assert simulate(trace, 8, LRU())[0] == expect


def test_lifo_hand():
    # C=2, 토큰당 1개. 0, 1을 올린 뒤 2가 오면 가장 최근에 올린 1을 내보낸다 → 1은 miss, 0은 hit
    tr = np.array([[0], [1], [2], [1], [0]])
    log = []
    m, n = simulate(tr, 2, LIFO(), log=log)
    assert list(log[2][3]) == [1] and list(log[3][3]) == [2]   # 토큰 2: 1 내보냄, 토큰 3: 방금 올린 2 내보냄
    assert (m, n) == (4, 5)                                     # miss: 0, 1, 2, 1 / hit: 0
