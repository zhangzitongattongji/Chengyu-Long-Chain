"""用 Gumbel 图策略网络部署策略对阵种子固定的随机玩家，计算接龙长度及同批开局随机基线。"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from . import COMPUTER_ROLE, OBJECTIVE_VERSION
from .env import IdiomDictionary
from .network import GumbelGraphNetwork, select_gumbel_action
from .selfplay import build_network_from_config
from .train import PROJECT_ROOT, build_dictionary, load_config, resolve_device, validate_checkpoint_identity


def load_model(
    run_dir: Path, device: torch.device
) -> tuple[GumbelGraphNetwork, IdiomDictionary, dict[str, Any]]:
    checkpoint_path = run_dir / "training_state.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"找不到训练状态: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("训练 checkpoint 缺少配置，无法评估")
    dictionary = build_dictionary(config)
    model = build_network_from_config(config, dictionary)
    validate_checkpoint_identity(checkpoint, dictionary, model)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), dictionary, checkpoint


def play_game(
    dictionary: IdiomDictionary,
    opening: int,
    model: GumbelGraphNetwork | None,
    device: torch.device,
    seed: int,
    max_steps: int,
    *,
    top_m: int = 6,
    c_visit: float = 8.0,
    c_scale: float = 1.0,
) -> tuple[int, bool]:
    """返回开局词之后的合法步数，以及是否因达到评估上限而截断。"""
    human_random = random.Random(f"human:{seed}:{opening}")
    computer_random = random.Random(f"computer:{seed}:{opening}")
    state = dictionary.initial_state(opening)
    with torch.inference_mode():
        for step in range(1, max_steps + 1):
            legal = dictionary.legal_actions(state)
            if state.toPlay != COMPUTER_ROLE:
                action = human_random.choice(legal)
            elif model is None:
                action = computer_random.choice(legal)
            else:
                action, _meta = select_gumbel_action(
                    model,
                    dictionary,
                    state,
                    device,
                    top_m=top_m,
                    c_visit=c_visit,
                    c_scale=c_scale,
                )
            transition = dictionary.step(state, action)
            state = transition.state
            if transition.done:
                return step, False
    return max_steps, True


def summarize(games: list[tuple[int, bool]]) -> dict[str, Any]:
    lengths = [length for length, _ in games]
    completed = [length for length, truncated in games if not truncated]
    short_count = sum(length <= 4 for length in completed)
    return {
        "episodes": len(lengths),
        "completedEpisodes": len(completed),
        "truncatedEpisodes": len(lengths) - len(completed),
        "steps": sum(lengths),
        "meanSteps": statistics.mean(lengths),
        "medianSteps": statistics.median(lengths),
        "shortGameCount": short_count,
        "shortGameRate": short_count / len(completed) if completed else None,
    }


def run_evaluation(
    config: dict[str, Any],
    run_dir: Path,
    output_path: Path | None = None,
    *,
    split: str = "validation",
    limit: int | None = None,
) -> dict[str, Any]:
    device = resolve_device(config)
    if device.type == "cpu":
        torch.set_num_threads(int(config.get("cpuThreads", 2)))
    seed = int(config.get("seed", 20261202))
    max_steps = int(config.get("maxSteps", 256))
    if max_steps <= 0 or (limit is not None and limit <= 0):
        raise ValueError("maxSteps 和 limit 必须为正")

    t0 = time.perf_counter()
    model, dictionary, checkpoint = load_model(run_dir, device)
    saved_cfg = checkpoint.get("config", {})
    top_m = int(saved_cfg.get("halvingTopM", 6))
    c_visit = float(saved_cfg.get("cVisit", 8.0))
    c_scale = float(saved_cfg.get("cScale", 1.0))

    openings = list(dictionary.load_openings(split))
    if not openings:
        raise ValueError(f"{split} 没有可供评估的开局")
    if limit is not None and limit < len(openings):
        openings = random.Random(seed).sample(openings, limit)

    policy_games = [
        play_game(dictionary, opening, model, device, seed, max_steps, top_m=top_m, c_visit=c_visit, c_scale=c_scale)
        for opening in openings
    ]
    baseline_games = [play_game(dictionary, opening, None, device, seed, max_steps) for opening in openings]
    result = {
        "run": str(run_dir),
        "dictionaryId": dictionary.dictionary_id,
        "objectiveVersion": OBJECTIVE_VERSION,
        "iteration": checkpoint.get("iteration"),
        "step": checkpoint.get("step"),
        "split": split,
        "openingCount": len(openings),
        "seed": seed,
        "maxSteps": max_steps,
        "shortGameMaxSteps": 4,
        "computerPolicy": "gumbel_sequential_halving",
        "humanPolicy": "uniform_legal_random",
        **summarize(policy_games),
        "randomBaseline": summarize(baseline_games),
        "elapsedSeconds": round(time.perf_counter() - t0, 4),
        "device": str(device),
    }
    log_file = output_path or (run_dir / f"{split}.jsonl")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training/configs/eval.json")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "runs/my_run", help="训练输出目录")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, help="用相同种子抽取指定数量的开局")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, help="可选评估日志路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config.resolve())
    if args.seed is not None:
        config["seed"] = args.seed
    if args.device is not None:
        config["device"] = args.device
    output_path = args.output.resolve() if args.output else None
    result = run_evaluation(config, args.model.resolve(), output_path, split=args.split, limit=args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
