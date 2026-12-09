"""DQN (수업 형태: replay buffer + target network + ε-greedy). 직접 구현.

신경망 QNet과 패딩 함수 pad는 cache/models.py에 있다.
후보 수가 매번 달라서, Q(s, a)를 "후보 a의 특징 벡터 하나를 받아 숫자 하나를 내는 MLP"로 만든다.
모든 후보에 같은 MLP를 적용 → (후보 수,) Q값. 배치는 후보를 C개로 패딩하고 mask로 빈 칸을 가린다.
"""
import numpy as np
import torch
import torch.nn as nn


class Replay:
    """고정 크기 원형 버퍼. (s, mask, a, r, s', mask', disc)  disc = γ^dt (끝난 전이는 0)"""
    def __init__(self, size, C, F):
        self.size, self.i, self.n = size, 0, 0
        self.x = np.zeros((size, C, F), np.float32); self.m = np.zeros((size, C), bool)
        self.x2 = np.zeros((size, C, F), np.float32); self.m2 = np.zeros((size, C), bool)
        self.a = np.zeros(size, np.int64); self.r = np.zeros(size, np.float32); self.d = np.zeros(size, np.float32)

    def add(self, x, m, a, r, x2, m2, d):
        i = self.i
        self.x[i], self.m[i], self.a[i], self.r[i], self.x2[i], self.m2[i], self.d[i] = x, m, a, r, x2, m2, d
        self.i = (i + 1) % self.size
        self.n = min(self.n + 1, self.size)           

    def sample(self, B, rng):
        j = rng.integers(self.n, size=B)
        t = lambda v: torch.from_numpy(v[j])
        return t(self.x), t(self.m), t(self.a), t(self.r), t(self.x2), t(self.m2), t(self.d)


def dqn_loss(q_net, target_net, batch, double=False):
    """TD 타깃 y = r + disc · max_a' Q_target(s', a').  disc = γ^dt (semi-MDP, 끝난 전이는 0).  double=True면 a'는 q_net으로 고르고 값은 target으로 (Double DQN).
    done인 전이는 s'가 없으므로(전부 mask False) 부트스트랩 항을 0으로 둔다. Huber loss."""
    x, m, a, r, x2, m2, disc = batch
    q = q_net(x, m).gather(1, a[:, None]).squeeze(1)
    with torch.no_grad():
        has_next = m2.any(1)
        m2 = m2.clone(); m2[~has_next, 0] = True              # 빈 행에서 -inf 연산이 나지 않게 (값은 아래에서 0 처리)
        if double:
            a2 = q_net(x2, m2).argmax(1, keepdim=True)
            q2 = target_net(x2, m2).gather(1, a2).squeeze(1)
        else:
            q2 = target_net(x2, m2).max(1).values
        y = r + disc * torch.where(has_next, q2, torch.zeros_like(q2))
    return nn.functional.smooth_l1_loss(q, y)
