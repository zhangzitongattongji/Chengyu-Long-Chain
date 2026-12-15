"""Gumbel Top-k + Sequential Halving 改进策略（Danihelka et al., ICLR 2022）、换手 lambda 回报与合法掩码双头损失。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_gumbel(shape: tuple[int, ...], generator: torch.Generator | None = None, device: torch.device | None = None) -> torch.Tensor:
    """采样标准 Gumbel(0, 1) 噪声，数值稳定裁剪避免 log(0)。"""
    u = torch.rand(shape, generator=generator, device=device, dtype=torch.float32)
    u = torch.clamp(u, min=1e-6, max=1.0 - 1e-6)
    return -torch.log(-torch.log(u))


def completed_q_policy_target(
    logits: torch.Tensor,
    prior_q: torch.Tensor,
    empirical_q: torch.Tensor,
    visit_counts: torch.Tensor,
    c_visit: float = 8.0,
    c_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """根据 Gumbel AlphaZero (ICLR 2022, Eq. 8 & Eq. 11) 构造 Completed-Q 单调改进策略目标与状态价值。

    所有输入均为同一状态合法候选集上的一维张量 [K]。
    未访问动作使用网络自身的 prior_q 补全，已访问动作使用前瞻均值 empirical_q。
    """
    if logits.ndim != 1 or prior_q.shape != logits.shape or empirical_q.shape != logits.shape or visit_counts.shape != logits.shape:
        raise ValueError("completed_q_policy_target 需要四个等长一维合法动作张量 [K]")
    if logits.numel() == 0:
        raise ValueError("合法动作集不能为空")

    completed_q = torch.where(visit_counts > 0, empirical_q, prior_q)
    max_visits = float(torch.max(visit_counts).item())
    sigma_q = (c_visit + max_visits) * c_scale * completed_q
    improved_logits = logits + sigma_q
    p_imp = torch.softmax(improved_logits, dim=0)
    v_imp = torch.sum(p_imp * completed_q)
    if not torch.isfinite(p_imp).all() or not torch.isfinite(v_imp):
        raise ValueError("Gumbel 改进策略或状态价值出现非有限数值")
    return p_imp.detach(), v_imp.detach()


def compute_lambda_returns(
    rewards: torch.Tensor,
    next_values: torch.Tensor,
    terminals: torch.Tensor,
    lambda_: float,
) -> torch.Tensor:
    """把下一手行动方的价值换算为当前行动方的价值 (-v_{t+1})，反向递推 G_t^lambda。

    支持自然终局（terminals[-1]=True）以及达到步数上限的满续航截断局（terminals[-1]=False，用 next_values[-1] bootstrap）。
    """
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda 必须在 [0,1] 内")
    if rewards.ndim != 1 or rewards.shape != next_values.shape or rewards.shape != terminals.shape:
        raise ValueError("rewards、next_values、terminals 必须是一维等长数组")
    if rewards.numel() == 0:
        raise ValueError("空 episode 没有训练目标")
    if terminals.dtype != torch.bool or bool(terminals[:-1].any()):
        raise ValueError("中间步不能提前标记为终止")

    rewards = rewards.detach()
    next_values = next_values.detach()
    targets = torch.zeros_like(rewards)
    following = torch.zeros((), dtype=rewards.dtype, device=rewards.device)

    for index in range(rewards.numel() - 1, -1, -1):
        if bool(terminals[index]):
            targets[index] = rewards[index]
        elif index == rewards.numel() - 1:
            # 达到步数上限的截断步：直接以提供的边界续航价值 bootstrap
            targets[index] = rewards[index] - next_values[index]
        else:
            continuation = (1.0 - lambda_) * next_values[index] + lambda_ * following
            targets[index] = rewards[index] - continuation
        following = targets[index]

    targets = torch.clamp(targets, min=-1.0, max=1.0)
    if not torch.isfinite(targets).all():
        raise ValueError("lambda 回报含非有限数值")
    return targets.detach()


def gumbel_graph_losses(
    policy_logits: torch.Tensor,
    action_q: torch.Tensor,
    candidate_mask: torch.Tensor,
    policy_targets: torch.Tensor,
    selected_indices: torch.Tensor,
    q_targets: torch.Tensor,
    all_q_targets: torch.Tensor | None = None,
    all_q_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """仅在合法候选子集 [B, K] 上计算 Masked Policy Cross-Entropy + 动作 Q 价值损失。"""
    if policy_logits.ndim != 2 or action_q.shape != policy_logits.shape or candidate_mask.shape != policy_logits.shape:
        raise ValueError("批量 logits、action_q 与 candidate_mask 形状不一致")
    if policy_targets.shape != policy_logits.shape:
        raise ValueError("policy_targets 形状必须为 [B, K]")
    bsz, k_max = policy_logits.shape
    if selected_indices.shape != (bsz,) or q_targets.shape != (bsz,):
        raise ValueError("selected_indices 或 q_targets 批量形状不一致")

    masked_logits = policy_logits.masked_fill(~candidate_mask, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=1)
    safe_log_probs = torch.where(candidate_mask, log_probs, torch.zeros_like(log_probs))
    policy_loss = -(policy_targets.detach() * safe_log_probs).sum(dim=1).mean()

    chosen_q = action_q.gather(1, selected_indices.unsqueeze(1)).squeeze(1)
    q_loss = F.smooth_l1_loss(chosen_q, q_targets.detach(), beta=0.25)

    # 若前瞻阶段同时评估了多个候选分支的精确/前瞻 Q，也一并作为辅助价值监督加速收敛
    if all_q_targets is not None and all_q_mask is not None and bool(all_q_mask.any()):
        aux_diff = F.smooth_l1_loss(action_q[all_q_mask], all_q_targets.detach()[all_q_mask], beta=0.25)
        q_loss = 0.6 * q_loss + 0.4 * aux_diff

    total = policy_loss + 1.5 * q_loss
    if not torch.isfinite(total):
        raise ValueError("Gumbel-Graph 训练损失出现非有限数值")
    return {"total": total, "policy": policy_loss, "q": q_loss}
