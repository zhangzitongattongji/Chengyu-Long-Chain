"""Gumbel Sequential Halving 自我对弈采样：混合对抗自博弈与随机对手轨迹，保留满续航截断局并生成改进策略与价值目标。"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import torch

from . import COMPUTER_ROLE, HUMAN_ROLE
from .env import GameState, IdiomDictionary, Transition, remaining_steps_utility
from .network import GumbelGraphNetwork, evaluate_states_batch, shape_from_config
from .targets import completed_q_policy_target, compute_lambda_returns, sample_gumbel


@dataclass
class SampleRecord:
    req_char: int
    target_chars: list[int]
    edge_features: list[list[float]]
    role: int
    selected_index: int
    policy_target: list[float]
    q_target: float
    aux_q_values: list[float]
    aux_q_mask: list[bool]


@dataclass
class EpisodeTrajectory:
    records: list[dict[str, Any]]
    rewards: list[float]
    terminals: list[bool]
    state_values: list[float]
    steps: int
    truncated: bool


def _gumbel_sequential_halving_step(
    dictionary: IdiomDictionary,
    state: GameState,
    behavior: GumbelGraphNetwork,
    device: torch.device,
    torch_gen: torch.Generator,
    rng: random.Random,
    *,
    halving_top_m: int,
    c_visit: float,
    c_scale: float,
    random_opponent_mode: bool,
) -> tuple[int, list[int], torch.Tensor, float, list[float], list[bool]]:
    """单步 Gumbel Top-k + 两阶段 Sequential Halving 规划，返回选中动作局部下标、合法列表、改进策略目标、状态价值及前瞻 Q。"""
    legal, logits, prior_q = evaluate_states_batch(behavior, dictionary, [state], device)[0]
    k = len(legal)
    if k == 1:
        p_imp = torch.ones(1, dtype=torch.float32, device=device)
        v_imp = float(prior_q[0].item())
        return 0, legal, p_imp, v_imp, [v_imp], [True]

    gumbel = sample_gumbel((k,), generator=torch_gen, device=device)
    m = min(k, max(2, halving_top_m))
    top_indices = torch.topk(gumbel + logits, k=m).indices.tolist()

    empirical_q = prior_q.clone()
    visits = torch.zeros(k, dtype=torch.float32, device=device)
    transitions_1ply: dict[int, Transition] = {}
    non_term_1ply_states: list[GameState] = []
    non_term_1ply_slots: list[int] = []

    # Sequential Halving 阶段 1：评估全部 m 个候选的一步后继
    for idx in top_indices:
        tr = dictionary.step(state, legal[idx])
        transitions_1ply[idx] = tr
        visits[idx] = 1.0
        if tr.done:
            empirical_q[idx] = remaining_steps_utility(1.0, state.toPlay)
        else:
            non_term_1ply_slots.append(idx)
            non_term_1ply_states.append(tr.state)

    child_eval_map: dict[int, tuple[list[int], torch.Tensor, torch.Tensor]] = {}
    if non_term_1ply_states:
        evals_1 = evaluate_states_batch(behavior, dictionary, non_term_1ply_states, device)
        for slot_idx, ev in zip(non_term_1ply_slots, evals_1):
            child_eval_map[slot_idx] = ev
            _c_legal, c_logits, c_q = ev
            if random_opponent_mode and state.toPlay == COMPUTER_ROLE:
                v_opp = torch.mean(c_q)
            else:
                c_probs = torch.softmax(c_logits, dim=0)
                v_opp = torch.sum(c_probs * c_q)
            empirical_q[slot_idx] = -v_opp

    # Sequential Halving 阶段 2：减半保留前 ceil(m/2) 个候选，向前再推演一步细化价值
    survivors = top_indices
    if m >= 4:
        keep = (m + 1) // 2
        phase1_sigma = (c_visit + 1.0) * c_scale * empirical_q
        survivors = sorted(
            top_indices,
            key=lambda idx: float((gumbel[idx] + logits[idx] + phase1_sigma[idx]).item()),
            reverse=True,
        )[:keep]

        non_term_2ply_states: list[GameState] = []
        non_term_2ply_slots: list[int] = []
        q2_direct: dict[int, float] = {}

        for idx in survivors:
            if idx not in child_eval_map:
                visits[idx] = 2.0
                continue
            c_state = transitions_1ply[idx].state
            c_legal, c_logits, _c_q = child_eval_map[idx]
            if random_opponent_mode and state.toPlay == COMPUTER_ROLE:
                opp_action = rng.choice(c_legal)
            else:
                opp_local = int(torch.argmax(c_logits).item())
                opp_action = c_legal[opp_local]
            tr2 = dictionary.step(c_state, opp_action)
            visits[idx] = 2.0
            if tr2.done:
                # 对手在下一手直接终结接龙（剩余仅 2 步）
                q2_direct[idx] = remaining_steps_utility(2.0, state.toPlay)
            else:
                non_term_2ply_slots.append(idx)
                non_term_2ply_states.append(tr2.state)

        for idx, val2 in q2_direct.items():
            empirical_q[idx] = 0.5 * empirical_q[idx] + 0.5 * val2

        if non_term_2ply_states:
            evals_2 = evaluate_states_batch(behavior, dictionary, non_term_2ply_states, device)
            for slot_idx, (_g_legal, g_logits, g_q) in zip(non_term_2ply_slots, evals_2):
                g_probs = torch.softmax(g_logits, dim=0)
                v_self = torch.sum(g_probs * g_q)
                empirical_q[slot_idx] = 0.5 * empirical_q[slot_idx] + 0.5 * v_self

    p_imp, v_imp = completed_q_policy_target(
        logits, prior_q, empirical_q, visits, c_visit=c_visit, c_scale=c_scale
    )

    max_v = float(torch.max(visits).item())
    final_sigma = (c_visit + max_v) * c_scale * empirical_q
    selected_idx = max(
        survivors,
        key=lambda idx: (float((gumbel[idx] + logits[idx] + final_sigma[idx]).item()), -legal[idx]),
    )
    aux_mask = (visits > 0).detach().cpu().tolist()
    aux_q = empirical_q.detach().cpu().tolist()
    return selected_idx, legal, p_imp, float(v_imp.item()), aux_q, aux_mask


@torch.no_grad()
def rollout_episode(
    dictionary: IdiomDictionary,
    opening_id: int,
    behavior: GumbelGraphNetwork,
    device: torch.device,
    *,
    c_visit: float,
    c_scale: float,
    halving_top_m: int,
    rng: random.Random,
    torch_gen: torch.Generator,
    max_steps: int = 256,
    random_opponent_mode: bool = False,
) -> EpisodeTrajectory:
    """采集一条完整对局轨迹。random_opponent_mode=True 时玩家层采用均匀随机出词以对齐部署评测分布。"""
    behavior.eval()
    raw_steps: list[dict[str, Any]] = []
    rewards: list[float] = []
    terminals: list[bool] = []
    state_values: list[float] = []

    state = dictionary.initial_state(opening_id)
    truncated = False

    for step_idx in range(max_steps):
        legal = dictionary.legal_actions(state)
        if not legal:
            break

        req_idx, tgt_ids, feats = dictionary.encode_candidates(state, legal)
        selected_idx, _legal_checked, p_imp, v_imp, aux_q, aux_mask = _gumbel_sequential_halving_step(
            dictionary,
            state,
            behavior,
            device,
            torch_gen,
            rng,
            halving_top_m=halving_top_m,
            c_visit=c_visit,
            c_scale=c_scale,
            random_opponent_mode=random_opponent_mode,
        )

        # 随机对手模式下，玩家回合真实执行的动作按均匀随机抽取，但不将其噪声动作当作挑战者策略监督
        train_this_step = True
        if random_opponent_mode and state.toPlay == HUMAN_ROLE:
            selected_idx = rng.randrange(len(legal))
            train_this_step = False

        action_id = legal[selected_idx]
        transition = dictionary.step(state, action_id)

        raw_steps.append({
            "req_char": req_idx,
            "target_chars": tgt_ids,
            "edge_features": feats,
            "role": state.toPlay,
            "selected_index": selected_idx,
            "policy_target": p_imp.detach().cpu().tolist(),
            "aux_q_values": aux_q,
            "aux_q_mask": aux_mask,
            "trainable": train_this_step,
        })
        state_values.append(v_imp)
        rewards.append(transition.reward)
        terminals.append(transition.done)
        state = transition.state

        if transition.done:
            break
        if step_idx == max_steps - 1:
            truncated = True

    if not raw_steps:
        raise ValueError("自我对弈没有产生任何合法动作")

    return EpisodeTrajectory(
        records=raw_steps,
        rewards=rewards,
        terminals=terminals,
        state_values=state_values,
        steps=len(raw_steps),
        truncated=truncated,
    )


def collect_episodes(
    dictionary: IdiomDictionary,
    openings: list[int],
    behavior: GumbelGraphNetwork,
    device: torch.device,
    *,
    c_visit: float = 8.0,
    c_scale: float = 1.0,
    halving_top_m: int = 6,
    lambda_: float = 0.85,
    random_opponent_ratio: float = 0.5,
    seed: int = 0,
    max_steps: int = 256,
) -> tuple[list[SampleRecord], dict[str, Any]]:
    """采集一批对局轨迹并构造训练样本；满步截断局按满续航边界效用 bootstrap 保留，绝不丢弃长链成功经验。"""
    rng = random.Random(seed)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(seed & 0x7FFFFFFF)

    samples: list[SampleRecord] = []
    truncated_count = 0
    total_steps = 0

    for ep_i, opening_id in enumerate(openings):
        use_random_opp = rng.random() < random_opponent_ratio
        traj = rollout_episode(
            dictionary,
            opening_id,
            behavior,
            device,
            c_visit=c_visit,
            c_scale=c_scale,
            halving_top_m=halving_top_m,
            rng=rng,
            torch_gen=torch_gen,
            max_steps=max_steps,
            random_opponent_mode=use_random_opp,
        )
        total_steps += traj.steps
        bonus_rem = 48.0 if traj.truncated else 0.0
        if traj.truncated:
            truncated_count += 1

        t_len = traj.steps
        next_vals = traj.state_values[1:] + [0.0]
        for step_t, rec in enumerate(traj.records):
            if not rec["trainable"]:
                continue
            rem_plies = (t_len - step_t) + bonus_rem
            mc_q = remaining_steps_utility(rem_plies, rec["role"])
            if step_t == t_len - 1 and not traj.truncated:
                q_tar = mc_q
            else:
                boot_q = -next_vals[step_t] if step_t < t_len - 1 else mc_q
                q_tar = lambda_ * mc_q + (1.0 - lambda_) * boot_q
            q_tar = max(-1.0, min(1.0, float(q_tar)))
            samples.append(
                SampleRecord(
                    req_char=rec["req_char"],
                    target_chars=rec["target_chars"],
                    edge_features=rec["edge_features"],
                    role=rec["role"],
                    selected_index=rec["selected_index"],
                    policy_target=rec["policy_target"],
                    q_target=q_tar,
                    aux_q_values=rec["aux_q_values"],
                    aux_q_mask=rec["aux_q_mask"],
                )
            )

    metrics = {
        "episodes": len(openings),
        "steps": total_steps,
        "trainSamples": len(samples),
        "mean_steps": total_steps / max(1, len(openings)),
        "truncated": truncated_count,
    }
    return samples, metrics


def collate_sample_batch(
    batch: list[SampleRecord], feature_dim: int, device: torch.device
) -> dict[str, torch.Tensor]:
    """将不同合法候选数 K_i 的样本打包为对齐的批量张量。"""
    if not batch:
        raise ValueError("批量样本不能为空")
    bsz = len(batch)
    max_k = max(len(item.target_chars) for item in batch)

    req_t = torch.zeros(bsz, dtype=torch.long, device=device)
    tgt_t = torch.zeros((bsz, max_k), dtype=torch.long, device=device)
    feat_t = torch.zeros((bsz, max_k, feature_dim), dtype=torch.float32, device=device)
    mask_t = torch.zeros((bsz, max_k), dtype=torch.bool, device=device)
    role_t = torch.zeros(bsz, dtype=torch.long, device=device)
    sel_t = torch.zeros(bsz, dtype=torch.long, device=device)
    pol_t = torch.zeros((bsz, max_k), dtype=torch.float32, device=device)
    q_t = torch.zeros(bsz, dtype=torch.float32, device=device)
    aux_q_t = torch.zeros((bsz, max_k), dtype=torch.float32, device=device)
    aux_m_t = torch.zeros((bsz, max_k), dtype=torch.bool, device=device)

    for i, item in enumerate(batch):
        k = len(item.target_chars)
        req_t[i] = item.req_char
        tgt_t[i, :k] = torch.tensor(item.target_chars, dtype=torch.long, device=device)
        feat_t[i, :k] = torch.tensor(item.edge_features, dtype=torch.float32, device=device)
        mask_t[i, :k] = True
        role_t[i] = item.role
        sel_t[i] = item.selected_index
        pol_t[i, :k] = torch.tensor(item.policy_target, dtype=torch.float32, device=device)
        q_t[i] = item.q_target
        aux_q_t[i, :k] = torch.tensor(item.aux_q_values, dtype=torch.float32, device=device)
        aux_m_t[i, :k] = torch.tensor(item.aux_q_mask, dtype=torch.bool, device=device)

    return {
        "req_chars": req_t,
        "target_chars": tgt_t,
        "edge_features": feat_t,
        "candidate_mask": mask_t,
        "roles": role_t,
        "selected_indices": sel_t,
        "policy_targets": pol_t,
        "q_targets": q_t,
        "aux_q_targets": aux_q_t,
        "aux_q_mask": aux_m_t,
    }


def build_network_from_config(config: dict[str, Any], dictionary: IdiomDictionary) -> GumbelGraphNetwork:
    shape = shape_from_config(config, dictionary.word_count, dictionary.char_count)
    return GumbelGraphNetwork(shape)
