"""验证/评估入口：用 validation 开局评估模型，输出真实统计并写入 validation.jsonl。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from .env import IdiomDictionary
from .selfplay import build_network_from_config, collect_episodes

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_model(
    run_dir: Path,
    device: torch.device,
    config: dict[str, Any],
) -> tuple[Any, IdiomDictionary, dict[str, Any]]:
    checkpoint_path = run_dir / "training_state.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到训练状态: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    effective_config = {**(checkpoint.get("config") or {}), **config}
    dictionary_id = effective_config.get("dictionaryId", "tiny")
    profile_dir = _resolve_project_path(effective_config.get("profileDir", f"data/profiles/{dictionary_id}"))
    dictionary = IdiomDictionary(profile_dir)
    model = build_network_from_config(effective_config, dictionary).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, dictionary, checkpoint


def run_evaluation(config: dict[str, Any], run_dir: Path, output_path: Path | None = None) -> dict[str, Any]:
    requested_device = config.get("device", "cpu")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前环境没有可用 GPU；请改用 cpu。")
    device = torch.device("cuda" if requested_device == "cuda" else "cpu")

    t0 = time.time()
    model, dictionary, checkpoint = load_model(run_dir, device, config)
    validation_openings = list(dictionary.load_openings("validation"))
    alpha = float(config.get("alpha", 0.03))
    beta = float(config.get("beta", 0.1))
    lambda_ = float(config.get("lambda", 0.0))
    seed = int(config.get("seed", 0))
    max_steps = int(config.get("maxSteps", 256))

    (_, _, _, _), metrics = collect_episodes(
        dictionary, validation_openings, model, device, alpha, beta, lambda_,
        seed=seed, max_steps=max_steps,
    )
    result = {
        "run": str(run_dir),
        "dictionaryId": dictionary.dictionary_id,
        "iteration": checkpoint.get("iteration"),
        "step": checkpoint.get("step"),
        "validationOpenings": len(validation_openings),
        "episodes": metrics["episodes"],
        "truncatedEpisodes": metrics["truncated"],
        "steps": metrics["steps"],
        "meanSteps": metrics["mean_steps"],
        "elapsedSeconds": round(time.time() - t0, 4),
        "device": str(device),
    }
    log_file = output_path or (run_dir / "validation.jsonl")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training/configs/eval.json")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "runs/my_run")
    parser.add_argument("--output", type=Path, default=None, help="可选 validation.jsonl 输出路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = args.config.resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    output_path = args.output.resolve() if args.output else None
    result = run_evaluation(config, args.model.resolve(), output_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
