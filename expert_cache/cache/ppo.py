"""PPO (수업 형태: clipped surrogate + GAE + value loss + entropy). 

정책: 후보마다 같은 MLP로 점수(logit)를 내고, 후보들 위의 softmax가 π(a|s). 후보 수가 달라도 됨 (패딩 + mask).
Value: V(s) = 후보 특징을 MLP로 바꾼 것의 평균(상태 요약)에서 계산. 상태 전체를 봐야 하므로 평균으로 모은다.
신경망 ActorCritic은 cache/models.py에 있다.
semi-MDP: step마다 지난 토큰 수 dt가 달라서, GAE에서 γ 대신 step별 할인 disc_k = γ^dt_k를 쓴다.
"""

import numpy as np
import torch


def gae(rewards, values, discs, last_value, lam):
    """GAE. discs[k] = γ^dt_k (다음 상태가 없으면 0). values[k] = V(s_k).
    δ_k = r_k + disc_k · V(s_{k+1}) - V(s_k),   A_k = δ_k + disc_k · λ · A_{k+1}.  반환: (advantage, return = A + V)"""
    n = len(rewards)
    adv = np.zeros(n, np.float32)
    nxt_v, nxt_a = last_value, 0.0
    for k in range(n - 1, -1, -1):
        delta = rewards[k] + discs[k] * nxt_v - values[k]
        nxt_a = delta + discs[k] * lam * nxt_a
        adv[k] = nxt_a
        nxt_v = values[k]
    return adv, adv + np.asarray(values, np.float32)


def ppo_loss(model, x, m, a, old_logp, adv, ret, clip, vf_coef, ent_coef):
    """clipped surrogate: L = -E[min(ρ A, clip(ρ, 1-ε, 1+ε) A)] + c_v (V - R)^2 - c_e H(π)"""
    logits, v = model(x, m)
    logp_all = torch.log_softmax(logits, -1)
    logp = logp_all.gather(1, a[:, None]).squeeze(1)
    ratio = torch.exp(logp - old_logp)
    pg = -torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv).mean()
    p = logp_all.exp()
    ent = -(p * logp_all * m).sum(1).mean()                # 빈 칸은 p≈0이고 mask로도 제외
    vf = ((v - ret) ** 2).mean()
    return pg + vf_coef * vf - ent_coef * ent, dict(pg=pg.item(), vf=vf.item(), ent=ent.item(),
                                                     clipfrac=((ratio - 1).abs() > clip).float().mean().item())
