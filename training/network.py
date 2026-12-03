"""共享 MLP 主干与 policy/action-Q 双 N 维输出头。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass(frozen=True)
class NetworkShape:
    wordCount: int
    characterCount: int
    hiddenLayers: tuple[int, ...]
    activation: str = "relu"

    @property
    def inputSize(self) -> int:
        return self.wordCount + self.characterCount + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "wordCount": self.wordCount,
            "characterCount": self.characterCount,
            "inputSize": self.inputSize,
            "hiddenLayers": list(self.hiddenLayers),
            "activation": self.activation,
            "policyHead": "linear-logits",
            "qHead": "tanh-action-q",
        }


def shape_from_config(config: dict[str, Any], word_count: int, character_count: int) -> NetworkShape:
    network = config.get("network", config)
    hidden = network.get("hiddenLayers", [256, 256])
    if (
        not isinstance(hidden, list)
        or not hidden
        or any(isinstance(width, bool) or not isinstance(width, int) or width <= 0 for width in hidden)
    ):
        raise ValueError("network.hiddenLayers 必须是非空正整数数组")
    activation = network.get("activation", "relu")
    if activation != "relu":
        raise ValueError("首版 network.activation 仅支持 relu")
    return NetworkShape(word_count, character_count, tuple(hidden), activation)


class KLENTNetwork(nn.Module):
    def __init__(self, shape: NetworkShape):
        super().__init__()
        self.shape = shape
        layers: list[nn.Module] = []
        input_size = shape.inputSize
        for width in shape.hiddenLayers:
            layers.extend((nn.Linear(input_size, width), nn.ReLU()))
            input_size = width
        self.trunk = nn.Sequential(*layers)
        self.policy = nn.Linear(input_size, shape.wordCount)
        self.action_q = nn.Linear(input_size, shape.wordCount)

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if observations.ndim != 2 or observations.shape[1] != self.shape.inputSize:
            raise ValueError(
                f"观察形状应为 [batch, {self.shape.inputSize}]，实际为 {tuple(observations.shape)}"
            )
        features = self.trunk(observations)
        policy_logits = self.policy(features)
        # 每个动作都有当前行动方视角的 Q，范围严格位于 [-1, 1]。
        action_q = torch.tanh(self.action_q(features))
        return policy_logits, action_q


def masked_policy_logits(policy_logits: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    if policy_logits.shape != legal_mask.shape:
        raise ValueError("policy logits 与合法掩码形状不一致")
    if legal_mask.ndim != 2 or not torch.any(legal_mask, dim=1).all():
        raise ValueError("每个非终局状态至少需要一个合法动作")
    return policy_logits.masked_fill(~legal_mask, float("-inf"))


def greedy_legal_action(policy_logits: torch.Tensor, legal_mask: torch.Tensor) -> int:
    """合法 logits 的 argmax；torch.argmax 在同分时返回最小 wordId。"""
    if policy_logits.ndim != 1:
        raise ValueError("单状态 greedy_legal_action 需要一维 logits")
    masked = masked_policy_logits(policy_logits.unsqueeze(0), legal_mask.unsqueeze(0))[0]
    return int(torch.argmax(masked).item())
