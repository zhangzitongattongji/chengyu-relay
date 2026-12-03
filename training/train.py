"""KLENT 训练入口：冻结行为网络、采集、更新、周期/中断保存与续训。"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

from . import PROTOCOL_VERSION, RULES_VERSION, ENCODER_VERSION
from .env import IdiomDictionary
from .network import KLENTNetwork
from .selfplay import build_network_from_config, collect_episodes
from .targets import klent_losses

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_configPath"] = str(config_path.resolve())
    return config


def resolve_device(config: dict[str, Any]) -> torch.device:
    requested = config.get("device", "cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("配置要求 CUDA，但当前环境没有可用 GPU；请改用 cpu 或安装 CUDA 版 PyTorch。")
        return torch.device("cuda")
    if requested != "cpu":
        raise ValueError("device 必须是 cpu 或 cuda")
    return torch.device("cpu")


def build_dictionary(config: dict[str, Any]) -> IdiomDictionary:
    dictionary_id = config.get("dictionaryId", "tiny")
    profile_dir = _resolve_project_path(config.get("profileDir", f"data/profiles/{dictionary_id}"))
    return IdiomDictionary(profile_dir)


def save_checkpoint(
    output_dir: Path,
    model: KLENTNetwork,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    step: int,
    rng_state: Any,
    torch_rng_state: torch.Tensor,
    config: dict[str, Any],
    epoch_metrics: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "iteration": iteration,
            "step": step,
            "rng_state": rng_state,
            "torch_rng_state": torch_rng_state,
            "config": config,
            "metrics": epoch_metrics,
            "network_shape": model.shape.to_dict(),
            "rulesVersion": RULES_VERSION,
            "encoderVersion": ENCODER_VERSION,
            "protocolVersion": PROTOCOL_VERSION,
        },
        output_dir / "training_state.pt",
    )


def load_checkpoint(path: Path, model: KLENTNetwork, optimizer: torch.optim.Optimizer, device: torch.device) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"续训文件不存在: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def run_training(config: dict[str, Any] | None, output_dir: Path | None, resume: Path | None = None) -> None:
    raw_checkpoint: dict[str, Any] | None = None
    if resume is not None:
        if not resume.exists():
            raise FileNotFoundError(f"续训文件不存在: {resume}")
        raw_checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        if config is None:
            saved_cfg = raw_checkpoint.get("config")
            if not isinstance(saved_cfg, dict):
                raise ValueError("checkpoint 缺少 config，续训时请显式传入 --config")
            config = saved_cfg
        if output_dir is None:
            output_dir = resume.parent

    if config is None:
        config = load_config(PROJECT_ROOT / "training/configs/user_train.json")
    if output_dir is None:
        output_dir = PROJECT_ROOT / "runs/my_run"

    device = resolve_device(config)
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    random.seed(seed)

    dictionary = build_dictionary(config)
    train_openings = list(dictionary.load_openings("train"))

    model = build_network_from_config(config, dictionary).to(device)
    learning_rate = float(config.get("learningRate", 1e-3))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    iterations = int(config.get("iterations", 1))
    alpha = float(config.get("alpha", 0.03))
    beta = float(config.get("beta", 0.1))
    lambda_ = float(config.get("lambda", 0.0))
    episodes_per_iter = int(config.get("episodesPerIteration", 8))
    batch_size = int(config.get("batchSize", 64))
    max_steps = int(config.get("maxSteps", 256))
    save_interval = int(config.get("saveInterval", 1))
    selfplay_seed = seed

    start_iteration = 0
    step = 0
    rng_state = random.getstate()
    torch_rng_state = torch.get_rng_state()
    if resume is not None:
        checkpoint = load_checkpoint(resume, model, optimizer, device)
        start_iteration = int(checkpoint.get("iteration", 0))
        step = int(checkpoint.get("step", 0))
        if checkpoint.get("rng_state") is not None:
            random.setstate(checkpoint["rng_state"])
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        rng_state = random.getstate()
        torch_rng_state = torch.get_rng_state()

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics_path = output_dir / "metrics.jsonl"
    if resume is None:
        metrics_path.write_text("", encoding="utf-8")

    completed_iteration = start_iteration
    try:
        for iteration in range(start_iteration, iterations):
            # 冻结行为网络：深拷贝当前参数。
            behavior = build_network_from_config(config, dictionary).to(device)
            behavior.load_state_dict(model.state_dict())
            behavior.eval()

            t0 = time.time()
            openings = random.Random(selfplay_seed + iteration).sample(
                train_openings, min(episodes_per_iter, len(train_openings))
            )
            (observations, actions, policy_targets, q_targets), selfplay_metrics = collect_episodes(
                dictionary, openings, behavior, device, alpha, beta, lambda_,
                seed=selfplay_seed + iteration, max_steps=max_steps,
            )
            t1 = time.time()

            # 训练网络更新。
            model.train()
            total_loss = 0.0
            policy_loss = 0.0
            q_loss = 0.0
            updates = 0
            non_finite = 0
            data_size = observations.shape[0]
            for start in range(0, data_size, batch_size):
                end = min(start + batch_size, data_size)
                policy_logits, action_q = model(observations[start:end])
                losses = klent_losses(
                    policy_logits, action_q,
                    policy_targets[start:end], actions[start:end], q_targets[start:end],
                )
                optimizer.zero_grad()
                losses["total"].backward()
                for param in model.parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        non_finite += 1
                        raise ValueError("训练梯度出现非有限数值")
                optimizer.step()
                total_loss += float(losses["total"].item())
                policy_loss += float(losses["policy"].item())
                q_loss += float(losses["q"].item())
                updates += 1
                step += 1
            t2 = time.time()

            epoch_metrics = {
                "seed": seed,
                "iteration": iteration,
                "step": step,
                "episodes": selfplay_metrics["episodes"],
                "selfplaySteps": selfplay_metrics["steps"],
                "meanSteps": selfplay_metrics["mean_steps"],
                "truncatedEpisodes": selfplay_metrics["truncated"],
                "totalLoss": total_loss / max(1, updates),
                "policyLoss": policy_loss / max(1, updates),
                "qLoss": q_loss / max(1, updates),
                "sampleSeconds": round(t1 - t0, 4),
                "updateSeconds": round(t2 - t1, 4),
                "nonFiniteCount": non_finite,
                "illegalActionCount": 0,
                "device": str(device),
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_metrics, ensure_ascii=False) + "\n")

            completed_iteration = iteration + 1
            rng_state = random.getstate()
            torch_rng_state = torch.get_rng_state()
            if completed_iteration % save_interval == 0 or iteration == iterations - 1:
                save_checkpoint(
                    output_dir, model, optimizer, completed_iteration, step,
                    rng_state, torch_rng_state, config, epoch_metrics,
                )

            print(json.dumps(epoch_metrics, ensure_ascii=False))
    except KeyboardInterrupt:
        rng_state = random.getstate()
        torch_rng_state = torch.get_rng_state()
        save_checkpoint(
            output_dir, model, optimizer, completed_iteration, step,
            rng_state, torch_rng_state, config, {"interrupted": True},
        )
        print("收到中断信号，已保存当前训练状态到 training_state.pt。", file=sys.stderr)
        return

    if iterations > 0 and completed_iteration == start_iteration:
        save_checkpoint(
            output_dir, model, optimizer, completed_iteration, step,
            rng_state, torch_rng_state, config, {},
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", type=Path, help="从 training_state.pt 续训")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    resume = args.resume.resolve() if args.resume else None
    if args.config is not None:
        config = load_config(args.config.resolve())
    elif resume is None:
        config = load_config(PROJECT_ROOT / "training/configs/user_train.json")
    else:
        config = None
    output_dir = args.output.resolve() if args.output is not None else (None if resume is not None else PROJECT_ROOT / "runs/my_run")
    run_training(config, output_dir, resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
