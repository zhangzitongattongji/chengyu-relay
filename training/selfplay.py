"""自我对弈：冻结行为网络采集完整 episode 与目标，供训练网络更新。"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import torch

from .env import IdiomDictionary, GameState, Transition
from .network import KLENTNetwork, NetworkShape, shape_from_config
from .targets import improved_policy_and_value, compute_lambda_returns


@dataclass
class Episode:
    states: list[GameState]
    actions: list[int]
    rewards: list[float]
    terminals: list[bool]
    policy_targets: list[list[float]]
    next_values: list[float]


def sample_action(probabilities: list[float], rng: random.Random) -> int:
    """按离散概率采样一个合法动作索引。"""
    total = sum(probabilities)
    if total <= 0:
        raise ValueError("合法动作概率和必须大于 0")
    threshold = rng.random() * total
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if threshold <= cumulative:
            return index
    return len(probabilities) - 1


def rollout_episode(
    dictionary: IdiomDictionary,
    opening_id: int,
    behavior: KLENTNetwork,
    device: torch.device,
    alpha: float,
    beta: float,
    rng: random.Random,
    max_steps: int = 256,
) -> Episode:
    """冻结行为网络，采集一条完整自我对弈轨迹并计算改进策略与价值目标。"""
    behavior.eval()
    states: list[GameState] = []
    actions: list[int] = []
    rewards: list[float] = []
    terminals: list[bool] = []
    policy_targets: list[list[float]] = []
    next_values: list[float] = []

    state = dictionary.initial_state(opening_id)
    with torch.no_grad():
        for _ in range(max_steps):
            legal = dictionary.legal_actions(state)
            if not legal:
                break
            mask = dictionary.legal_mask(state)
            observation = torch.tensor(
                [dictionary.encode_state(state)], dtype=torch.float32, device=device
            )
            policy_logits, action_q = behavior(observation)
            mask_tensor = torch.tensor([mask], dtype=torch.bool, device=device)
            p_bar, v_bar = improved_policy_and_value(
                policy_logits, action_q, mask_tensor, alpha, beta
            )
            probabilities = p_bar[0].detach().cpu().tolist()
            # p_bar 覆盖完整 N 维动作空间；只在合法动作内采样，再映射回合法列表。
            legal_probabilities = [probabilities[action_id] for action_id in legal]
            action_index = sample_action(legal_probabilities, rng)
            action_id = legal[action_index]

            states.append(state)
            actions.append(action_id)
            policy_targets.append(probabilities)
            # 记录 v_bar(s_{t+1})：先占位，终止时置 0，后续统一后移。
            next_values.append(float(v_bar[0].detach().cpu().item()))

            transition: Transition = dictionary.step(state, action_id)
            rewards.append(transition.reward)
            terminals.append(transition.done)
            state = transition.state
            if transition.done:
                break

    if not states:
        raise ValueError("自我对弈没有产生任何动作")

    # next_values[t] 应为 v_bar(s_{t+1})；最后一步之后是终局，价值为 0。
    next_values = next_values[1:] + [0.0]

    return Episode(
        states=states,
        actions=actions,
        rewards=rewards,
        terminals=terminals,
        policy_targets=policy_targets,
        next_values=next_values,
    )


def collect_episodes(
    dictionary: IdiomDictionary,
    openings: list[int],
    behavior: KLENTNetwork,
    device: torch.device,
    alpha: float,
    beta: float,
    lambda_: float,
    seed: int,
    max_steps: int = 256,
) -> tuple[list[Any], dict[str, Any]]:
    """采集若干完整 episode，并计算 lambda 回报目标（目标 detach）。"""
    rng = random.Random(seed)
    episodes: list[Episode] = []
    truncated_count = 0
    for opening_id in openings:
        episode = rollout_episode(
            dictionary, opening_id, behavior, device, alpha, beta, rng, max_steps
        )
        # 只保留真实终局的 episode；达到步数上限被截断的不参与训练目标。
        if not episode.terminals[-1]:
            truncated_count += 1
            continue
        episodes.append(episode)

    if not episodes:
        # 全部截断时用空批次，返回空张量，训练循环会跳过。
        observations = torch.zeros(0, dictionary.word_count + dictionary.char_count + 1, device=device)
        return (observations, torch.zeros(0, dtype=torch.long, device=device),
                torch.zeros(0, dictionary.word_count, device=device),
                torch.zeros(0, device=device)), {
            "episodes": 0, "steps": 0, "mean_steps": 0.0, "truncated": truncated_count,
        }

    # 合并为训练批次张量。
    all_states: list[GameState] = []
    all_actions: list[int] = []
    all_policy_targets: list[list[float]] = []
    all_q_targets: list[float] = []
    for episode in episodes:
        rewards = torch.tensor(episode.rewards, dtype=torch.float32, device=device)
        next_values = torch.tensor(episode.next_values, dtype=torch.float32, device=device)
        terminals = torch.tensor(episode.terminals, dtype=torch.bool, device=device)
        q_targets = compute_lambda_returns(rewards, next_values, terminals, lambda_)
        all_states.extend(episode.states)
        all_actions.extend(episode.actions)
        all_policy_targets.extend(episode.policy_targets)
        all_q_targets.extend(q_targets.detach().cpu().tolist())

    observations = torch.tensor(
        [dictionary.encode_state(state) for state in all_states],
        dtype=torch.float32,
        device=device,
    )
    metrics = {
        "episodes": len(episodes),
        "steps": len(all_actions),
        "mean_steps": len(all_actions) / max(1, len(episodes)),
        "truncated": truncated_count,
    }
    return (
        observations,
        torch.tensor(all_actions, dtype=torch.long, device=device),
        torch.tensor(all_policy_targets, dtype=torch.float32, device=device),
        torch.tensor(all_q_targets, dtype=torch.float32, device=device),
    ), metrics


def build_network_from_config(config: dict[str, Any], dictionary: IdiomDictionary) -> KLENTNetwork:
    shape = shape_from_config(config, dictionary.word_count, dictionary.char_count)
    return KLENTNetwork(shape)
