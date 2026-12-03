"""KLENT 改进策略、换手 lambda 回报和双头损失。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_alpha_beta(alpha: float, beta: float) -> None:
    if alpha < 0 or beta < 0 or alpha + beta <= 0:
        raise ValueError("alpha、beta 必须非负且二者之和大于 0")


def improved_policy_and_value(
    policy_logits: torch.Tensor,
    action_q: torch.Tensor,
    legal_mask: torch.Tensor,
    alpha: float,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 u=(q+beta*z)/(alpha+beta)、合法 p_bar 和 v_bar。

    z 是行为网络的原始 policy logits，与作者实现的 improved_logits 一致。
    返回目标始终 detach，不建立行为图到训练图的梯度路径。
    """
    _validate_alpha_beta(alpha, beta)
    if policy_logits.ndim != 2 or policy_logits.shape != action_q.shape:
        raise ValueError("logits 和 action-Q 必须是相同的二维 [batch,N] 数组")
    if legal_mask.shape != policy_logits.shape or legal_mask.dtype != torch.bool:
        raise ValueError("legal_mask 必须是与 logits 同形状的 bool 数组")
    if not torch.any(legal_mask, dim=1).all():
        raise ValueError("全屏蔽状态是终局，不能计算 softmax")
    if not torch.isfinite(policy_logits).all() or not torch.isfinite(action_q).all():
        raise ValueError("行为网络输出含非有限数值")

    u = (action_q + beta * policy_logits) / (alpha + beta)
    u = u.masked_fill(~legal_mask, float("-inf"))
    p_bar = torch.softmax(u, dim=1)
    p_bar = torch.where(legal_mask, p_bar, torch.zeros_like(p_bar))
    v_bar = torch.sum(p_bar * action_q, dim=1)
    if not torch.isfinite(p_bar).all() or not torch.isfinite(v_bar).all():
        raise ValueError("改进策略或价值含非有限数值")
    return p_bar.detach(), v_bar.detach()


def compute_lambda_returns(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    terminals: torch.Tensor,
    lambda_: float,
) -> torch.Tensor:
    """从完整 episode 反向计算 G；next_values[t]=v_bar(s_{t+1})。"""
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda 必须在 [0,1] 内")
    if rewards.ndim != 1 or rewards.shape != next_values.shape or rewards.shape != terminals.shape:
        raise ValueError("rewards、next_values、terminals 必须是一维等长数组")
    if rewards.numel() == 0:
        raise ValueError("空 episode 没有训练目标")
    if terminals.dtype != torch.bool or not bool(terminals[-1]) or bool(terminals[:-1].any()):
        raise ValueError("完整 episode 必须且只能在最后一步终止")

    rewards = rewards.detach()
    next_values = next_values.detach()
    targets = torch.zeros_like(rewards)
    following = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in range(rewards.numel() - 1, -1, -1):
        if bool(terminals[index]):
            targets[index] = rewards[index]
        else:
            continuation = (1.0 - lambda_) * next_values[index] + lambda_ * following
            targets[index] = rewards[index] - continuation
        following = targets[index]
    if not torch.isfinite(targets).all():
        raise ValueError("lambda 回报含非有限数值")
    return targets.detach()


def klent_losses(
    policy_logits: torch.Tensor,
    action_q: torch.Tensor,
    policy_targets: torch.Tensor,
    actions: torch.Tensor,
    q_targets: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """全 N 维 logits CE，加实际执行动作 Q 的平方误差。"""
    if policy_logits.ndim != 2 or action_q.shape != policy_logits.shape:
        raise ValueError("训练双头输出形状不一致")
    if policy_targets.shape != policy_logits.shape:
        raise ValueError("policy 目标必须覆盖完整 N 维动作空间")
    batch = policy_logits.shape[0]
    if actions.shape != (batch,) or q_targets.shape != (batch,):
        raise ValueError("动作或 Q 目标批量形状不一致")
    if actions.dtype != torch.long or bool(((actions < 0) | (actions >= policy_logits.shape[1])).any()):
        raise ValueError("实际动作编号无效")

    policy_targets = policy_targets.detach()
    q_targets = q_targets.detach()
    if not torch.isfinite(policy_targets).all() or not torch.isfinite(q_targets).all():
        raise ValueError("训练目标含非有限数值")
    if bool((policy_targets < 0).any()) or not torch.allclose(
        policy_targets.sum(dim=1), torch.ones(batch, device=policy_targets.device), atol=1e-5, rtol=1e-5
    ):
        raise ValueError("每个 policy 目标必须是非负且和为 1 的分布")

    log_probabilities = F.log_softmax(policy_logits, dim=1)
    policy_loss = -(policy_targets * log_probabilities).sum(dim=1).mean()
    selected_q = action_q.gather(1, actions.unsqueeze(1)).squeeze(1)
    q_loss = F.mse_loss(selected_q, q_targets)
    total = policy_loss + q_loss
    if not torch.isfinite(total):
        raise ValueError("KLENT 损失含非有限数值")
    return {"total": total, "policy": policy_loss, "q": q_loss}
