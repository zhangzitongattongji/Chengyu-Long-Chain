"""导出 Gumbel 图策略网络模型权重与 manifest，严格绑定词库、规则、编码与网络结构参数。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from . import ENCODER_VERSION, OBJECTIVE_VERSION, PROTOCOL_VERSION, RULES_VERSION
from .selfplay import build_network_from_config
from .train import PROJECT_ROOT, build_dictionary, validate_checkpoint_identity


def export_model(run_dir: Path, output_dir: Path) -> dict[str, Any]:
    checkpoint_path = run_dir / "training_state.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到训练状态: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("训练 checkpoint 缺少配置，无法导出")

    dictionary = build_dictionary(config)
    model = build_network_from_config(config, dictionary)
    validate_checkpoint_identity(checkpoint, dictionary, model)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "model_weights.pt")

    manifest = {
        "formatVersion": 2,
        "modelId": config.get("modelId", f"gumbel-graph-{dictionary.dictionary_id}"),
        "objectiveVersion": OBJECTIVE_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "encoderVersion": ENCODER_VERSION,
        "rulesVersion": RULES_VERSION,
        "dictionaryId": dictionary.dictionary_id,
        "vocabHash": dictionary.vocab_hash,
        "charHash": dictionary.manifest["charHash"],
        "wordCount": dictionary.word_count,
        "characterCount": dictionary.char_count,
        "network": model.shape.to_dict(),
        "planning": {
            "halvingTopM": int(config.get("halvingTopM", 6)),
            "cVisit": float(config.get("cVisit", 8.0)),
            "cScale": float(config.get("cScale", 1.0)),
        },
        "trainedIteration": checkpoint.get("iteration"),
        "trainedStep": checkpoint.get("step"),
    }
    with (output_dir / "model_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    for log_name in ("metrics.jsonl", "validation.jsonl", "test.jsonl"):
        log_path = run_dir / log_name
        if log_path.is_file():
            (output_dir / log_name).write_bytes(log_path.read_bytes())
    (output_dir / "train_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PROJECT_ROOT / "runs/my_run")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models/gumbel-graph")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = export_model(args.run.resolve(), args.output.resolve())
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
