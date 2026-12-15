"""成语接龙规则、冻结词库映射、汉字有向图拓扑分解与候选边动态特征提取；本模块不依赖 PyTorch。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import COMPUTER_ROLE, EDGE_FEATURE_DIM, HUMAN_ROLE, RULES_VERSION
from .prepare_data import sequence_hash

MAX_CORE_LEVEL = 16
LOG_DEG_NORM = math.log1p(600.0)


class InvalidOpeningError(ValueError):
    """指定开局没有任何合法后继。"""


class InvalidStateError(ValueError):
    """状态身份、编号或历史不合法。"""


@dataclass(frozen=True)
class GameState:
    requiredChar: str
    usedIds: tuple[int, ...]
    toPlay: int
    rulesVersion: str
    vocabHash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "requiredChar": self.requiredChar,
            "usedIds": list(self.usedIds),
            "toPlay": self.toPlay,
            "rulesVersion": self.rulesVersion,
            "vocabHash": self.vocabHash,
        }


@dataclass(frozen=True)
class Transition:
    state: GameState
    reward: float
    done: bool


def terminal_length_value(legal_plies: int, actor: int) -> float:
    """将接龙总步数以 16 步为中性零点映射为行动方有界效用 (-1, 1)。"""
    score = (legal_plies - 16.0) / (legal_plies + 16.0)
    return score if actor == COMPUTER_ROLE else -score


def remaining_steps_utility(remaining_plies: float, actor: int) -> float:
    """马尔可夫时齐剩余步数效用：无论当前已走多少步，一步即死(rem=1)对电脑恒为强负值(-0.846)，长续航恒为强正值。"""
    rem = max(0.0, float(remaining_plies))
    score = (rem - 12.0) / (rem + 12.0)
    return score if actor == COMPUTER_ROLE else -score


class IdiomDictionary:
    """Node 与 Python 共用的有序词库映射，附带离线 Tarjan SCC 与死胡同剥离核分解。"""

    def __init__(self, profile_dir: str | Path):
        self.profile_dir = Path(profile_dir).resolve()
        self.manifest = self._read_json("manifest.json")
        self.words: tuple[str, ...] = tuple(self._read_json("words.json"))
        self.characters: tuple[str, ...] = tuple(self._read_json("characters.json"))
        self._validate_manifest()

        self.word_to_id = {word: index for index, word in enumerate(self.words)}
        self.char_to_id = {char: index for index, char in enumerate(self.characters)}
        mutable: dict[str, list[int]] = {}
        for word_id, word in enumerate(self.words):
            mutable.setdefault(word[0], []).append(word_id)
        self.by_first: dict[str, tuple[int, ...]] = {key: tuple(value) for key, value in mutable.items()}

        self._build_graph_index()

    def _read_json(self, filename: str) -> Any:
        with (self.profile_dir / filename).open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _validate_manifest(self) -> None:
        manifest = self.manifest
        if manifest.get("rulesVersion") != RULES_VERSION:
            raise InvalidStateError("词库 rulesVersion 不受支持")
        if not self.words or any(not isinstance(word, str) or len(word) != 4 for word in self.words):
            raise InvalidStateError("words.json 必须是非空四字词组数组")
        if len(set(self.words)) != len(self.words):
            raise InvalidStateError("words.json 含重复词")
        if not self.characters or any(not isinstance(char, str) or len(char) != 1 for char in self.characters):
            raise InvalidStateError("characters.json 必须是单字符数组")
        if set(self.characters) != {char for word in self.words for char in word}:
            raise InvalidStateError("字符表与词表不一致")
        expected_fields = {
            "wordCount": len(self.words),
            "entryCount": len(self.words),
            "characterCount": len(self.characters),
            "vocabHash": sequence_hash(self.words),
            "charHash": sequence_hash(self.characters),
        }
        for field, expected in expected_fields.items():
            if manifest.get(field) != expected:
                raise InvalidStateError(f"manifest.{field} 与冻结映射不一致")

    def _build_graph_index(self) -> None:
        char_count = len(self.characters)
        word_count = len(self.words)
        word_first_idx = [0] * word_count
        word_last_idx = [0] * word_count
        out_words_by_char: list[list[int]] = [[] for _ in range(char_count)]
        out_targets: list[list[int]] = [[] for _ in range(char_count)]
        in_sources: list[list[int]] = [[] for _ in range(char_count)]

        for wid, word in enumerate(self.words):
            u = self.char_to_id[word[0]]
            v = self.char_to_id[word[-1]]
            word_first_idx[wid] = u
            word_last_idx[wid] = v
            out_words_by_char[u].append(wid)
            out_targets[u].append(v)
            in_sources[v].append(u)

        self.word_first_idx = tuple(word_first_idx)
        self.word_last_idx = tuple(word_last_idx)
        self.out_words_by_char = tuple(tuple(items) for items in out_words_by_char)
        self.out_targets_by_char = tuple(tuple(items) for items in out_targets)
        init_out_deg = [len(items) for items in out_words_by_char]
        self.init_out_deg = tuple(init_out_deg)

        # 1. 迭代剥离死胡同（Peeling Core）
        rem_out = list(init_out_deg)
        core_level = [MAX_CORE_LEVEL] * char_count
        frontier = [u for u in range(char_count) if rem_out[u] == 0]
        for u in frontier:
            core_level[u] = 0
        level = 1
        while frontier and level < MAX_CORE_LEVEL:
            next_frontier: list[int] = []
            for dead_char in frontier:
                for prev in in_sources[dead_char]:
                    if core_level[prev] != MAX_CORE_LEVEL:
                        continue
                    rem_out[prev] -= 1
                    if rem_out[prev] <= 0:
                        core_level[prev] = level
                        next_frontier.append(prev)
            frontier = next_frontier
            level += 1
        self.core_level = tuple(core_level)

        # 2. 非递归 Tarjan 强连通分量（SCC）分解
        index = [-1] * char_count
        lowlink = [0] * char_count
        on_stack = [False] * char_count
        scc_id = [-1] * char_count
        scc_sizes: list[int] = []
        tarjan_stack: list[int] = []
        call_stack: list[list[int]] = []
        cur_idx = 0

        for start in range(char_count):
            if index[start] != -1:
                continue
            index[start] = lowlink[start] = cur_idx
            cur_idx += 1
            on_stack[start] = True
            tarjan_stack.append(start)
            call_stack.append([start, 0])

            while call_stack:
                u, edge_i = call_stack[-1]
                targets = out_targets[u]
                if edge_i < len(targets):
                    call_stack[-1][1] = edge_i + 1
                    v = targets[edge_i]
                    if index[v] == -1:
                        index[v] = lowlink[v] = cur_idx
                        cur_idx += 1
                        on_stack[v] = True
                        tarjan_stack.append(v)
                        call_stack.append([v, 0])
                    elif on_stack[v] and index[v] < lowlink[u]:
                        lowlink[u] = index[v]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[u] < lowlink[parent]:
                            lowlink[parent] = lowlink[u]
                    if lowlink[u] == index[u]:
                        cid = len(scc_sizes)
                        size = 0
                        while True:
                            w = tarjan_stack.pop()
                            on_stack[w] = False
                            scc_id[w] = cid
                            size += 1
                            if w == u:
                                break
                        scc_sizes.append(size)

        main_scc_id = max(range(len(scc_sizes)), key=scc_sizes.__getitem__) if scc_sizes else -1
        main_scc_size = scc_sizes[main_scc_id] if main_scc_id >= 0 else 0
        self.in_main_scc = tuple(
            1.0 if (main_scc_size > 1 and scc_id[u] == main_scc_id) else 0.0
            for u in range(char_count)
        )

    @property
    def rulesVersion(self) -> str:
        return self.manifest["rulesVersion"]

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def char_count(self) -> int:
        return len(self.characters)

    @property
    def vocab_hash(self) -> str:
        return self.manifest["vocabHash"]

    @property
    def dictionary_id(self) -> str:
        return self.manifest["dictionaryId"]

    def load_openings(self, split: str) -> tuple[int, ...]:
        if split not in ("train", "validation", "test"):
            raise ValueError("split 必须是 train、validation 或 test")
        info = self.manifest.get("openingSplits", {}).get(split)
        if not isinstance(info, dict) or not isinstance(info.get("file"), str):
            raise InvalidStateError(f"manifest 缺少 {split} 开局划分")
        if Path(info["file"]).name != info["file"]:
            raise InvalidStateError("开局划分文件名不能含目录")
        ids = tuple(self._read_json(info["file"]))
        if len(ids) != info.get("count") or len(set(ids)) != len(ids):
            raise InvalidStateError(f"{split} 开局数量或唯一性不符")
        for opening_id in ids:
            self.initial_state(opening_id)
        return ids

    def initial_state(self, opening_id: int, to_play: int = HUMAN_ROLE) -> GameState:
        if isinstance(opening_id, bool) or not isinstance(opening_id, int) or not 0 <= opening_id < self.word_count:
            raise InvalidOpeningError(f"开局 wordId 越界: {opening_id!r}")
        if to_play not in (0, 1):
            raise InvalidOpeningError("toPlay 必须为 0 或 1")
        state = GameState(
            requiredChar=self.words[opening_id][-1],
            usedIds=(opening_id,),
            toPlay=to_play,
            rulesVersion=RULES_VERSION,
            vocabHash=self.vocab_hash,
        )
        if not self.legal_actions(state):
            raise InvalidOpeningError(f"开局词无合法后继: {self.words[opening_id]}")
        return state

    def state_from_dict(self, raw: dict[str, Any]) -> GameState:
        if not isinstance(raw, dict):
            raise InvalidStateError("state 必须是对象")
        if raw.get("rulesVersion") != RULES_VERSION or raw.get("vocabHash") != self.vocab_hash:
            raise InvalidStateError("状态规则或 vocabHash 与当前词库不符")
        required_char = raw.get("requiredChar")
        used_ids = raw.get("usedIds")
        to_play = raw.get("toPlay")
        if not isinstance(required_char, str) or required_char not in self.char_to_id:
            raise InvalidStateError("requiredChar 不在当前字符表")
        if not isinstance(used_ids, list) or not used_ids:
            raise InvalidStateError("usedIds 必须包含按顺序排列的开局及已用词")
        if any(isinstance(value, bool) or not isinstance(value, int) for value in used_ids):
            raise InvalidStateError("usedIds 只能含整数 wordId")
        if len(set(used_ids)) != len(used_ids):
            raise InvalidStateError("usedIds 不能重复")
        if any(not 0 <= word_id < self.word_count for word_id in used_ids):
            raise InvalidStateError("usedIds 含越界 wordId")
        if to_play not in (0, 1) or isinstance(to_play, bool):
            raise InvalidStateError("toPlay 必须为 0 或 1")
        if (len(used_ids) - 1) % 2 != to_play:
            raise InvalidStateError("toPlay 与已执行动作数不一致")
        if not any(self.words[word_id][-1] == required_char for word_id in used_ids):
            raise InvalidStateError("requiredChar 与已用词集合中的任何尾字均不一致")
        if self.words[used_ids[-1]][-1] == required_char:
            try:
                replay = self.initial_state(used_ids[0], to_play=0)
                valid_chronological = True
                for action in used_ids[1:]:
                    if action not in self.legal_actions(replay):
                        valid_chronological = False
                        break
                    replay = self.step(replay, action).state
                if valid_chronological:
                    return replay
            except InvalidOpeningError:
                pass
        return GameState(required_char, tuple(sorted(used_ids)), to_play, RULES_VERSION, self.vocab_hash)

    def legal_actions(self, state: GameState) -> list[int]:
        self._check_state_identity(state)
        used = set(state.usedIds)
        return [
            word_id for word_id in self.by_first.get(state.requiredChar, ())
            if word_id not in used
        ]

    def legal_mask(self, state: GameState) -> list[bool]:
        mask = [False] * self.word_count
        for word_id in self.legal_actions(state):
            mask[word_id] = True
        return mask

    def step(self, state: GameState, action_id: int) -> Transition:
        if action_id not in self.legal_actions(state):
            raise InvalidStateError(f"非法动作: {action_id}")
        next_state = GameState(
            requiredChar=self.words[action_id][-1],
            usedIds=state.usedIds + (action_id,),
            toPlay=1 - state.toPlay,
            rulesVersion=RULES_VERSION,
            vocabHash=self.vocab_hash,
        )
        done = not self.legal_actions(next_state)
        reward = terminal_length_value(len(next_state.usedIds) - 1, state.toPlay) if done else 0.0
        return Transition(next_state, reward, done)

    def encode_candidates(
        self, state: GameState, legal: list[int] | None = None
    ) -> tuple[int, list[int], list[list[float]]]:
        """为当前状态的所有合法动作提取末字编号与 12 维动态有向图拓扑特征。"""
        self._check_state_identity(state)
        actions = self.legal_actions(state) if legal is None else legal
        if not actions:
            raise InvalidStateError("终局状态无候选动作可编码")

        req_char_idx = self.char_to_id[state.requiredChar]
        used_set = set(state.usedIds)
        used_by_first: dict[int, int] = {}
        for uid in state.usedIds:
            fc = self.word_first_idx[uid]
            used_by_first[fc] = used_by_first.get(fc, 0) + 1

        game_progress = min(1.0, (len(state.usedIds) - 1) / 256.0)
        init_out_deg = self.init_out_deg
        word_first_idx = self.word_first_idx
        word_last_idx = self.word_last_idx
        out_words_by_char = self.out_words_by_char
        in_main_scc = self.in_main_scc
        core_level = self.core_level

        # 按目标末字缓存同一局面下的后继拓扑特征，同末字成语无需重复扫描后继表
        char_feature_cache: dict[int, list[float]] = {}
        target_char_ids: list[int] = []
        edge_features: list[list[float]] = []

        for action_id in actions:
            c = word_last_idx[action_id]
            target_char_ids.append(c)
            cached = char_feature_cache.get(c)
            if cached is not None:
                edge_features.append(cached)
                continue

            # 执行 action_id 后，以 c 为首字的剩余合法词数
            self_loop_deduct = 1 if req_char_idx == c else 0
            rem_deg = init_out_deg[c] - used_by_first.get(c, 0) - self_loop_deduct
            if rem_deg <= 0:
                feats = [
                    1.0,  # 0: is_dead_end
                    0.0,  # 1: log_rem_deg
                    0.0,  # 2: zero_dead_replies
                    1.0,  # 3: dead_reply_ratio
                    0.0,  # 4: is_forcing_safe
                    0.0,  # 5: log_safe_replies
                    0.0,  # 6: log_min_2step
                    0.0,  # 7: log_mean_2step
                    in_main_scc[c],  # 8: in_main_scc
                    core_level[c] / MAX_CORE_LEVEL,  # 9: core_norm
                    1.0 if init_out_deg[c] > 0 else 0.0,  # 10: char_depletion
                    game_progress,  # 11: game_progress
                ]
            else:
                replies = out_words_by_char[c]
                # 对超大出度字均匀抽查最多 48 条边以控制常数时间，普通出度精确全扫
                step_stride = max(1, len(replies) // 48)
                inspected = 0
                dead_replies = 0
                min_2step = 1000000
                sum_2step = 0
                for idx in range(0, len(replies), step_stride):
                    rid = replies[idx]
                    if rid == action_id or rid in used_set:
                        continue
                    inspected += 1
                    nc = word_last_idx[rid]
                    deduct = (1 if req_char_idx == nc else 0) + (1 if c == nc else 0)
                    deg2 = max(0, init_out_deg[nc] - used_by_first.get(nc, 0) - deduct)
                    if deg2 == 0:
                        dead_replies += 1
                    if deg2 < min_2step:
                        min_2step = deg2
                    sum_2step += deg2

                if inspected == 0:
                    min_2step = 0
                    mean_2step = 0.0
                    dead_ratio = 1.0
                else:
                    mean_2step = sum_2step / inspected
                    dead_ratio = dead_replies / inspected

                est_dead_total = round(dead_ratio * rem_deg)
                safe_replies = max(0, rem_deg - est_dead_total)
                zero_dead = 1.0 if dead_replies == 0 else 0.0
                forcing_safe = 1.0 if (1 <= rem_deg <= 4 and dead_replies == 0) else 0.0
                depletion = min(1.0, (init_out_deg[c] - rem_deg) / max(1, init_out_deg[c]))

                feats = [
                    0.0,
                    math.log1p(rem_deg) / LOG_DEG_NORM,
                    zero_dead,
                    dead_ratio,
                    forcing_safe,
                    math.log1p(safe_replies) / LOG_DEG_NORM,
                    math.log1p(min_2step) / LOG_DEG_NORM,
                    math.log1p(mean_2step) / LOG_DEG_NORM,
                    in_main_scc[c],
                    core_level[c] / MAX_CORE_LEVEL,
                    depletion,
                    game_progress,
                ]

            if len(feats) != EDGE_FEATURE_DIM:
                raise AssertionError("边特征维度不匹配")
            char_feature_cache[c] = feats
            edge_features.append(feats)

        return req_char_idx, target_char_ids, edge_features

    def _check_state_identity(self, state: GameState) -> None:
        if state.rulesVersion != RULES_VERSION or state.vocabHash != self.vocab_hash:
            raise InvalidStateError("状态规则或词库身份不匹配")
        if state.toPlay not in (0, 1):
            raise InvalidStateError("toPlay 必须为 0 或 1")
