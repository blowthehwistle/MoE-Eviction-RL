"""신경망 정의 모음. 세 방법 모두 "후보 하나의 특징 벡터 → 점수 하나"인 MLP를 모든 후보에 똑같이 적용한다.
후보 수가 매번 달라서 배치에서는 C칸으로 패딩하고 mask로 빈 칸을 가린다 (pad).

  QNet           DQN의 Q(s, a)            (학습: cache/dqn.py, scripts/train/train_dqn.py)
  ActorCritic    PPO의 정책 π(a|s)와 V(s)  (학습: cache/ppo.py, scripts/train/train_ppo.py)
  supervised_net  지도학습(Belady 선택을 정답으로) 점수 (학습: scripts/train/train_supervised.py)
"""
import numpy as np
import torch
import torch.nn as nn


def pad(obs, C):
    """(n, F) 후보 특징 → (C, F) 패딩 + (C,) mask."""
    x = np.zeros((C, obs.shape[1]), np.float32)
    m = np.zeros(C, bool)
    x[:len(obs)], m[:len(obs)] = obs, True
    return x, m


class QNet(nn.Module):
    """입력 (B, C, F) 후보 특징 + (B, C) mask → (B, C) Q값. mask가 False인 칸은 -inf.

    dueling=False: Q(s, a) = MLP(후보 a의 특징).  후보 하나만 보고 상태 전체의 가치까지 맞혀야 해서 TD 타깃이 흔들림.
    dueling=True : 후보마다 h_a = φ(x_a), 상태 요약 g = 후보들의 h 평균 (후보 순서·개수와 무관)
                   V(s) = ρ(g)              상태 전체 가치 (앞으로 miss가 얼마나 날지)
                   A(s, a) = ψ([h_a, g])    후보 a를 내보내는 것이 다른 후보에 비해 얼마나 나은지
                   Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)"""
    def __init__(self, n_feat=3, hidden=64, dueling=True):
        super().__init__()
        self.dueling = dueling
        if not dueling:
            self.mlp = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            return
        self.phi = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.psi = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.rho = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        if not self.dueling:
            return self.mlp(x).squeeze(-1).masked_fill(~mask, float("-inf"))
        mf = mask.unsqueeze(-1).float()
        h = self.phi(x)                                            # (B, C, H)
        g = (h * mf).sum(1) / mf.sum(1).clamp(min=1)               # (B, H) 실제 후보만 평균
        A = self.psi(torch.cat([h, g[:, None].expand_as(h)], -1)).squeeze(-1)   # (B, C)
        A_mean = (A * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        q = self.rho(g) + A - A_mean
        return q.masked_fill(~mask, float("-inf"))


class ActorCritic(nn.Module):
    def __init__(self, n_feat=3, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                   nn.Linear(hidden, 1))
        self.enc = nn.Sequential(nn.Linear(n_feat, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.v_head = nn.Linear(hidden, 1)

    def forward(self, x, mask):
        """x (B, C, F), mask (B, C) → logits (B, C) (빈 칸 -1e9), value (B,)
        빈 칸을 -inf로 두면 entropy의 0·log0 항 gradient가 NaN이 되어서 큰 음수로 가린다 (확률은 사실상 0)."""
        logits = self.actor(x).squeeze(-1).masked_fill(~mask, -1e9)
        mf = mask.unsqueeze(-1).float()
        g = (self.enc(x) * mf).sum(1) / mf.sum(1).clamp(min=1)     # 실제 후보만 평균
        return logits, self.v_head(g).squeeze(-1)


def supervised_net(variant, n_feat):
    """지도학습 scorer. flashmoe는 논문대로 SiLU 128폭, 나머지(carbon, ours)는 ReLU 64폭 2층."""
    if variant == "flashmoe":
        return nn.Sequential(nn.Linear(n_feat, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    return nn.Sequential(nn.Linear(n_feat, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
