"""汉字有向图候选边策略-价值网络（GumbelGraphNetwork）：字嵌入 + 12 维拓扑边特征 + 候选集上下文池化 + 双角色独立头。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from . import EDGE_FEATURE_DIM
from .env import GameState, IdiomDictionary, remaining_steps_utility


@dataclass(frozen=True)
class NetworkShape:
    wordCount: int
    characterCount: int
    featureDim: int = EDGE_FEATURE_DIM
    embedDim: int = 48
    hiddenDim: int = 128

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch": "gumbel-graph-v1",
            "wordCount": self.wordCount,
            "characterCount": self.characterCount,
            "featureDim": self.featureDim,
            "embedDim": self.embedDim,
            "hiddenDim": self.hiddenDim,
            "dualRoleHeads": True,
        }


def shape_from_config(config: dict[str, Any], word_count: int, character_count: int) -> NetworkShape:
    network = config.get("network", config)
    embed_dim = int(network.get("embedDim", 48))
    hidden_dim = int(network.get("hiddenDim", 128))
    feature_dim = int(network.get("featureDim", EDGE_FEATURE_DIM))
    if min(embed_dim, hidden_dim, feature_dim) <= 0:
        raise ValueError("embedDim、hiddenDim、featureDim 必须为正整数")
    if feature_dim != EDGE_FEATURE_DIM:
        raise ValueError(f"featureDim 必须等于 {EDGE_FEATURE_DIM}")
    return NetworkShape(
        wordCount=word_count,
        characterCount=character_count,
        featureDim=feature_dim,
        embedDim=embed_dim,
        hiddenDim=hidden_dim,
    )


class GumbelGraphNetwork(nn.Module):
    """对任意局面的合法候选成语集合打分，天然在全词表同末字与相似图结构间共享参数，并彻底隔离双角色输出头。"""

    def __init__(self, shape: NetworkShape):
        super().__init__()
        self.shape = shape
        self.char_emb = nn.Embedding(shape.characterCount, shape.embedDim)
        in_dim = shape.embedDim * 2 + shape.featureDim
        h_dim = shape.hiddenDim
        self.edge_encoder = nn.Sequential(
            nn.Linear(in_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.SiLU(),
        )
        pair_dim = h_dim * 2
        # 角色 0（挑战/缩短方）与角色 1（电脑/延长方）使用完全独立的策略与动作价值输出头，消除角色塌缩
        self.policy_challenger = nn.Linear(pair_dim, 1)
        self.q_challenger = nn.Linear(pair_dim, 1)
        self.policy_extender = nn.Linear(pair_dim, 1)
        self.q_extender = nn.Linear(pair_dim, 1)

    def forward(
        self,
        req_chars: torch.Tensor,
        target_chars: torch.Tensor,
        edge_features: torch.Tensor,
        candidate_mask: torch.Tensor,
        roles: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if candidate_mask.ndim != 2 or candidate_mask.dtype != torch.bool:
            raise ValueError("candidate_mask 必须是二维 bool 张量 [B, K]")
        if not torch.any(candidate_mask, dim=1).all():
            raise ValueError("每个非终局状态至少需要一个合法候选动作")

        bsz, k_max = target_chars.shape
        if req_chars.shape != (bsz,) or roles.shape != (bsz,):
            raise ValueError("req_chars 和 roles 形状必须为 [B]")
        if edge_features.shape != (bsz, k_max, self.shape.featureDim):
            raise ValueError("edge_features 形状必须为 [B, K, featureDim]")

        req_e = self.char_emb(req_chars).unsqueeze(1).expand(-1, k_max, -1)
        tgt_e = self.char_emb(target_chars)
        x = torch.cat([req_e, tgt_e, edge_features], dim=-1)
        h = self.edge_encoder(x)

        # DeepSets 同局面候选集全局最大值上下文对比，让每个动作感知与当前最佳替代候选的相对差距
        masked_h = h.masked_fill(~candidate_mask.unsqueeze(-1), -1e9)
        ctx_max = masked_h.max(dim=1, keepdim=True).values
        pair = torch.cat([h, h - ctx_max], dim=-1)

        is_extender = (roles == 1).unsqueeze(1)
        logits_0 = self.policy_challenger(pair).squeeze(-1)
        logits_1 = self.policy_extender(pair).squeeze(-1)
        q_0 = torch.tanh(self.q_challenger(pair).squeeze(-1))
        q_1 = torch.tanh(self.q_extender(pair).squeeze(-1))

        logits = torch.where(is_extender, logits_1, logits_0)
        action_q = torch.where(is_extender, q_1, q_0)

        logits = logits.masked_fill(~candidate_mask, float("-inf"))
        action_q = torch.where(candidate_mask, action_q, torch.zeros_like(action_q))
        return logits, action_q


def evaluate_states_batch(
    model: GumbelGraphNetwork,
    dictionary: IdiomDictionary,
    states: list[GameState],
    device: torch.device,
) -> list[tuple[list[int], torch.Tensor, torch.Tensor]]:
    """批量编码若干非终局状态并一次前向输出各自的 (legal_ids, logits_1d, q_1d)。"""
    if not states:
        return []
    encoded = []
    max_k = 0
    for st in states:
        legal = dictionary.legal_actions(st)
        req_idx, tgt_ids, feats = dictionary.encode_candidates(st, legal)
        encoded.append((legal, req_idx, tgt_ids, feats, st.toPlay))
        if len(legal) > max_k:
            max_k = len(legal)

    bsz = len(encoded)
    f_dim = model.shape.featureDim
    req_t = torch.zeros(bsz, dtype=torch.long, device=device)
    tgt_t = torch.zeros((bsz, max_k), dtype=torch.long, device=device)
    feat_t = torch.zeros((bsz, max_k, f_dim), dtype=torch.float32, device=device)
    mask_t = torch.zeros((bsz, max_k), dtype=torch.bool, device=device)
    role_t = torch.zeros(bsz, dtype=torch.long, device=device)

    for i, (legal, req_idx, tgt_ids, feats, role) in enumerate(encoded):
        k = len(legal)
        req_t[i] = req_idx
        tgt_t[i, :k] = torch.tensor(tgt_ids, dtype=torch.long, device=device)
        feat_t[i, :k] = torch.tensor(feats, dtype=torch.float32, device=device)
        mask_t[i, :k] = True
        role_t[i] = role

    logits_batch, q_batch = model(req_t, tgt_t, feat_t, mask_t, role_t)
    outputs: list[tuple[list[int], torch.Tensor, torch.Tensor]] = []
    for i, (legal, *_rest) in enumerate(encoded):
        k = len(legal)
        outputs.append((legal, logits_batch[i, :k], q_batch[i, :k]))
    return outputs


@torch.no_grad()
def select_gumbel_action(
    model: GumbelGraphNetwork,
    dictionary: IdiomDictionary,
    state: GameState,
    device: torch.device,
    *,
    top_m: int = 8,
    c_visit: float = 8.0,
    c_scale: float = 1.0,
) -> tuple[int, dict[str, float]]:
    """部署期两阶段确定性 Sequential Halving 前瞻优选（无噪声 Gumbel 规划），单步总耗时约 3~8 ms。"""
    legal, logits, action_q = evaluate_states_batch(model, dictionary, [state], device)[0]
    if len(legal) == 1:
        return legal[0], {"candidates": 1, "halvingEvaluated": 1, "topQ": float(action_q[0].item())}

    # 阶段 1：按策略先验 + 价值综合得分筛出前 m1 个候选，批量推演 1 步后继
    m1 = min(len(legal), max(2, top_m * 2))
    prior_score = logits + (c_visit * 0.5 * c_scale) * action_q
    pool1 = torch.topk(prior_score, k=m1).indices.tolist()

    transitions_1: dict[int, Any] = {}
    non_terminal_states: list[GameState] = []
    non_terminal_slots: list[int] = []
    lookahead_q = action_q.clone()
    visits = torch.zeros_like(action_q)

    for idx in pool1:
        tr = dictionary.step(state, legal[idx])
        transitions_1[idx] = tr
        visits[idx] = 1.0
        if tr.done:
            lookahead_q[idx] = remaining_steps_utility(1.0, state.toPlay)
        else:
            non_terminal_slots.append(idx)
            non_terminal_states.append(tr.state)

    child_eval_map: dict[int, tuple[list[int], torch.Tensor, torch.Tensor]] = {}
    if non_terminal_states:
        child_evals = evaluate_states_batch(model, dictionary, non_terminal_states, device)
        for slot_idx, ev in zip(non_terminal_slots, child_evals):
            child_eval_map[slot_idx] = ev
            _c_legal, c_logits, c_q = ev
            c_probs = torch.softmax(c_logits, dim=0)
            v_opp = 0.5 * torch.sum(c_probs * c_q) + 0.5 * torch.mean(c_q)
            lookahead_q[slot_idx] = 0.3 * action_q[slot_idx] + 0.7 * (-v_opp)

    # 阶段 2（Sequential Halving 减半）：保留前 ceil(m1/2) 个幸存候选，再推演对手最强应对后的第 2 步价值
    survivors = pool1
    if m1 >= 4:
        keep = max(2, (m1 + 1) // 2)
        s1 = logits + (c_visit + 1.0) * c_scale * lookahead_q
        survivors = sorted(pool1, key=lambda idx: (float(s1[idx].item()), -legal[idx]), reverse=True)[:keep]

        non_term_2_states: list[GameState] = []
        non_term_2_slots: list[int] = []
        for idx in survivors:
            visits[idx] = 2.0
            if idx not in child_eval_map:
                continue
            c_state = transitions_1[idx].state
            c_legal, c_logits, c_q = child_eval_map[idx]
            opp_best = int(torch.argmax(c_logits + 4.0 * c_q).item())
            tr2 = dictionary.step(c_state, c_legal[opp_best])
            if tr2.done:
                lookahead_q[idx] = 0.4 * lookahead_q[idx] + 0.6 * remaining_steps_utility(2.0, state.toPlay)
            else:
                non_term_2_slots.append(idx)
                non_term_2_states.append(tr2.state)

        if non_term_2_states:
            evals_2 = evaluate_states_batch(model, dictionary, non_term_2_states, device)
            for slot_idx, (_g_legal, g_logits, g_q) in zip(non_term_2_slots, evals_2):
                g_probs = torch.softmax(g_logits, dim=0)
                v_self = torch.sum(g_probs * g_q)
                lookahead_q[slot_idx] = 0.45 * lookahead_q[slot_idx] + 0.55 * v_self

    sigma_q = (c_visit + torch.max(visits)) * c_scale * lookahead_q
    final_scores = logits + sigma_q
    best_local = max(survivors, key=lambda idx: (float(final_scores[idx].item()), -legal[idx]))
    return legal[best_local], {
        "candidates": len(legal),
        "halvingEvaluated": m1,
        "topQ": round(float(lookahead_q[best_local].item()), 4),
    }
