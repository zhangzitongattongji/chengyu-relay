"""成语接龙规则、冻结词库映射和完整状态编码；本模块不依赖 PyTorch。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import RULES_VERSION
from .prepare_data import sequence_hash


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


class IdiomDictionary:
    """Node 与 Python 共用的有序 words.json 映射。"""

    def __init__(self, profile_dir: str | Path):
        self.profile_dir = Path(profile_dir).resolve()
        self.manifest = self._read_json("manifest.json")
        self.words = tuple(self._read_json("words.json"))
        self.characters = tuple(self._read_json("characters.json"))
        self._validate_manifest()
        self.word_to_id = {word: index for index, word in enumerate(self.words)}
        self.char_to_id = {char: index for index, char in enumerate(self.characters)}
        self.by_first: dict[str, tuple[int, ...]] = {}
        mutable: dict[str, list[int]] = {}
        for word_id, word in enumerate(self.words):
            mutable.setdefault(word[0], []).append(word_id)
        self.by_first = {key: tuple(value) for key, value in mutable.items()}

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

    def initial_state(self, opening_id: int, to_play: int = 0) -> GameState:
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
        # 兼容按时间顺序或按 wordId 升序归一化的完整 usedIds 集合。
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
        # 奖励属于刚执行动作的一方；换手负号在 lambda 回报中处理。
        reward = 1.0 if done else 0.0
        return Transition(next_state, reward, done)

    def winner(self, state: GameState) -> int | None:
        if self.legal_actions(state):
            return None
        return 1 - state.toPlay

    def encode_state(self, state: GameState) -> list[float]:
        self._check_state_identity(state)
        observation = [0.0] * (self.word_count + self.char_count + 1)
        for word_id in state.usedIds:
            if isinstance(word_id, bool) or not isinstance(word_id, int) or not 0 <= word_id < self.word_count:
                raise InvalidStateError("usedIds 含无效 wordId")
            observation[word_id] = 1.0
        char_id = self.char_to_id.get(state.requiredChar)
        if char_id is None:
            raise InvalidStateError("requiredChar 不在字符表")
        observation[self.word_count + char_id] = 1.0
        observation[-1] = float(state.toPlay)
        return observation

    def _check_state_identity(self, state: GameState) -> None:
        if state.rulesVersion != RULES_VERSION or state.vocabHash != self.vocab_hash:
            raise InvalidStateError("状态规则或词库身份不匹配")
        if state.toPlay not in (0, 1):
            raise InvalidStateError("toPlay 必须为 0 或 1")


def observations_for_states(dictionary: IdiomDictionary, states: Iterable[GameState]) -> list[list[float]]:
    return [dictionary.encode_state(state) for state in states]
