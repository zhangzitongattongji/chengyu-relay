"""导出模型权重与 manifest，严格绑定词库、规则、编码和网络形状。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from . import PROTOCOL_VERSION, RULES_VERSION, ENCODER_VERSION
from .env import IdiomDictionary
from .selfplay import build_network_from_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def export_model(run_dir: Path, output_dir: Path) -> dict[str, Any]:
    checkpoint_path = run_dir / "training_state.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到训练状态: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("训练 checkpoint 缺少配置，无法导出")

    dictionary_id = config.get("dictionaryId", "tiny")
    profile_dir = _resolve_project_path(config.get("profileDir", f"data/profiles/{dictionary_id}"))
    dictionary = IdiomDictionary(profile_dir)

    model = build_network_from_config(config, dictionary)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    # 严格校验 checkpoint 身份，拒绝跨词库/规则/编码/形状混用。
    if checkpoint.get("rulesVersion") != RULES_VERSION:
        raise ValueError("checkpoint 规则版本与当前工具不符")
    if checkpoint.get("encoderVersion") != ENCODER_VERSION:
        raise ValueError("checkpoint 编码版本与当前工具不符")
    if checkpoint.get("protocolVersion") != PROTOCOL_VERSION:
        raise ValueError("checkpoint 协议版本与当前工具不符")

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "model_weights.pt")

    manifest = {
        "formatVersion": 1,
        "modelId": config.get("modelId", f"klent-{dictionary_id}"),
        "protocolVersion": PROTOCOL_VERSION,
        "encoderVersion": ENCODER_VERSION,
        "rulesVersion": RULES_VERSION,
        "dictionaryId": dictionary.dictionary_id,
        "vocabHash": dictionary.vocab_hash,
        "charHash": dictionary.manifest["charHash"],
        "wordCount": dictionary.word_count,
        "characterCount": dictionary.char_count,
        "network": model.shape.to_dict(),
        "trainedIteration": checkpoint.get("iteration"),
        "trainedStep": checkpoint.get("step"),
    }
    with (output_dir / "model_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    # 复制训练配置、指标和验证日志供审计。
    if (run_dir / "metrics.jsonl").exists():
        (output_dir / "metrics.jsonl").write_bytes((run_dir / "metrics.jsonl").read_bytes())
    if (run_dir / "validation.jsonl").exists():
        (output_dir / "validation.jsonl").write_bytes((run_dir / "validation.jsonl").read_bytes())
    (output_dir / "train_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PROJECT_ROOT / "runs/my_run")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/my_model")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = export_model(args.run.resolve(), args.output.resolve())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
