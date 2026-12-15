"""Gumbel 图策略网络训练入口：冻结行为网络、Gumbel Sequential Halving 采样、经验回放池更新、检查点保存与自动续训。"""

from __future__ import annotations

import argparse
from collections import deque
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

from . import ENCODER_VERSION, OBJECTIVE_VERSION, PROTOCOL_VERSION, RULES_VERSION
from .env import IdiomDictionary
from .network import GumbelGraphNetwork
from .selfplay import SampleRecord, build_network_from_config, collate_sample_batch, collect_episodes
from .targets import gumbel_graph_losses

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
            raise RuntimeError("配置要求 CUDA，但当前环境没有可用 GPU；请改用 cpu 或在 Colab 切换到 GPU 运行时。")
        return torch.device("cuda")
    if requested != "cpu":
        raise ValueError("device 必须是 cpu 或 cuda")
    return torch.device("cpu")


def build_dictionary(config: dict[str, Any]) -> IdiomDictionary:
    dictionary_id = config.get("dictionaryId", "tiny")
    profile_dir = _resolve_project_path(config.get("profileDir", f"data/profiles/{dictionary_id}"))
    return IdiomDictionary(profile_dir)


def checkpoint_identity(dictionary: IdiomDictionary, model: GumbelGraphNetwork) -> dict[str, Any]:
    return {
        "objectiveVersion": OBJECTIVE_VERSION,
        "rulesVersion": RULES_VERSION,
        "encoderVersion": ENCODER_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "vocabHash": dictionary.vocab_hash,
        "charHash": dictionary.manifest["charHash"],
        "network_shape": model.shape.to_dict(),
    }


def validate_checkpoint_identity(
    checkpoint: dict[str, Any], dictionary: IdiomDictionary, model: GumbelGraphNetwork
) -> None:
    for field, expected in checkpoint_identity(dictionary, model).items():
        if checkpoint.get(field) != expected:
            raise ValueError(f"checkpoint.{field} 与当前目标、词库或网络不兼容")


def save_checkpoint(
    output_dir: Path,
    dictionary: IdiomDictionary,
    model: GumbelGraphNetwork,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    step: int,
    rng_state: Any,
    torch_rng_state: torch.Tensor,
    cuda_rng_state: torch.Tensor | None,
    config: dict[str, Any],
    epoch_metrics: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = output_dir / "training_state.pt.tmp"
    torch.save(
        {
            **checkpoint_identity(dictionary, model),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "iteration": iteration,
            "step": step,
            "rng_state": rng_state,
            "torch_rng_state": torch_rng_state,
            "cuda_rng_state": cuda_rng_state,
            "config": config,
            "metrics": epoch_metrics,
        },
        temporary_path,
    )
    temporary_path.replace(output_dir / "training_state.pt")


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
    if config.get("objectiveVersion", OBJECTIVE_VERSION) != OBJECTIVE_VERSION:
        raise ValueError(f"训练配置 objectiveVersion 应为 {OBJECTIVE_VERSION}")
    config = {**config, "objectiveVersion": OBJECTIVE_VERSION}
    if output_dir is None:
        output_dir = PROJECT_ROOT / "runs/my_run"

    device = resolve_device(config)
    if device.type == "cpu" and "cpuThreads" in config:
        torch.set_num_threads(int(config["cpuThreads"]))
    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    random.seed(seed)

    dictionary = build_dictionary(config)
    train_openings = list(dictionary.load_openings("train"))

    model = build_network_from_config(config, dictionary).to(device)
    learning_rate = float(config.get("learningRate", 1.5e-3))
    weight_decay = float(config.get("weightDecay", 1e-4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    iterations = int(config.get("iterations", 1))
    c_visit = float(config.get("cVisit", 8.0))
    c_scale = float(config.get("cScale", 1.0))
    halving_top_m = int(config.get("halvingTopM", 6))
    lambda_ = float(config.get("lambda", 0.85))
    random_opp_ratio = float(config.get("randomOpponentRatio", 0.5))
    episodes_per_iter = int(config.get("episodesPerIteration", 8))
    batch_size = int(config.get("batchSize", 64))
    replay_capacity = int(config.get("replayCapacity", 20000))
    updates_per_iter = int(config.get("updatesPerIteration", 12))
    max_steps = int(config.get("maxSteps", 256))
    save_interval = int(config.get("saveInterval", 1))
    if min(iterations, episodes_per_iter, batch_size, replay_capacity, updates_per_iter, max_steps, save_interval) <= 0:
        raise ValueError("训练轮数、每轮局数、批量大小、回放容量、更新步数、最大步数与保存间隔均须为正整数")

    start_iteration = 0
    step = 0
    if raw_checkpoint is not None:
        checkpoint = raw_checkpoint
        validate_checkpoint_identity(checkpoint, dictionary, model)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_iteration = int(checkpoint.get("iteration", 0))
        step = int(checkpoint.get("step", 0))
        if checkpoint.get("rng_state") is not None:
            random.setstate(checkpoint["rng_state"])
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu(), device)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics_path = output_dir / "metrics.jsonl"
    if resume is None:
        metrics_path.write_text("", encoding="utf-8")
    elif metrics_path.exists():
        saved_lines = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            try:
                if int(json.loads(line)["iteration"]) < start_iteration:
                    saved_lines.append(line)
            except (KeyError, ValueError):
                continue
        metrics_path.write_text("".join(line + "\n" for line in saved_lines), encoding="utf-8")

    replay_buffer: deque[SampleRecord] = deque(maxlen=replay_capacity)
    batch_rng = random.Random(seed + 9973 + start_iteration)

    try:
        for iteration in range(start_iteration, iterations):
            behavior = build_network_from_config(config, dictionary).to(device)
            behavior.load_state_dict(model.state_dict())
            behavior.eval()

            t0 = time.time()
            openings = random.Random(seed + iteration).sample(
                train_openings, min(episodes_per_iter, len(train_openings))
            )
            new_samples, selfplay_metrics = collect_episodes(
                dictionary,
                openings,
                behavior,
                device,
                c_visit=c_visit,
                c_scale=c_scale,
                halving_top_m=halving_top_m,
                lambda_=lambda_,
                random_opponent_ratio=random_opp_ratio,
                seed=seed + iteration,
                max_steps=max_steps,
            )
            replay_buffer.extend(new_samples)
            t1 = time.time()

            model.train()
            total_loss = 0.0
            policy_loss = 0.0
            q_loss = 0.0
            updates = 0
            non_finite = 0
            buffer_list = list(replay_buffer)

            if buffer_list:
                actual_updates = max(1, min(updates_per_iter, max(1, (len(buffer_list) * 2) // batch_size + 1)))
                for _ in range(actual_updates):
                    chosen = (
                        batch_rng.sample(buffer_list, batch_size)
                        if len(buffer_list) >= batch_size
                        else buffer_list
                    )
                    batch = collate_sample_batch(chosen, model.shape.featureDim, device)
                    logits, action_q = model(
                        batch["req_chars"],
                        batch["target_chars"],
                        batch["edge_features"],
                        batch["candidate_mask"],
                        batch["roles"],
                    )
                    losses = gumbel_graph_losses(
                        logits,
                        action_q,
                        batch["candidate_mask"],
                        batch["policy_targets"],
                        batch["selected_indices"],
                        batch["q_targets"],
                        batch["aux_q_targets"],
                        batch["aux_q_mask"],
                    )
                    optimizer.zero_grad()
                    losses["total"].backward()
                    for param in model.parameters():
                        if param.grad is not None and not torch.isfinite(param.grad).all():
                            non_finite += 1
                            raise ValueError("训练梯度出现非有限数值")
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                    optimizer.step()
                    total_loss += float(losses["total"].item())
                    policy_loss += float(losses["policy"].item())
                    q_loss += float(losses["q"].item())
                    updates += 1
                    step += 1
            t2 = time.time()

            epoch_metrics = {
                "seed": seed,
                "objectiveVersion": OBJECTIVE_VERSION,
                "iteration": iteration,
                "step": step,
                "episodes": selfplay_metrics["episodes"],
                "selfplaySteps": selfplay_metrics["steps"],
                "replaySize": len(replay_buffer),
                "meanSteps": round(selfplay_metrics["mean_steps"], 2),
                "truncatedEpisodes": selfplay_metrics["truncated"],
                "totalLoss": round(total_loss / max(1, updates), 4),
                "policyLoss": round(policy_loss / max(1, updates), 4),
                "qLoss": round(q_loss / max(1, updates), 4),
                "sampleSeconds": round(t1 - t0, 4),
                "updateSeconds": round(t2 - t1, 4),
                "nonFiniteCount": non_finite,
                "illegalActionCount": 0,
                "device": str(device),
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_metrics, ensure_ascii=False) + "\n")

            completed_iteration = iteration + 1
            if completed_iteration % save_interval == 0 or iteration == iterations - 1:
                save_checkpoint(
                    output_dir,
                    dictionary,
                    model,
                    optimizer,
                    completed_iteration,
                    step,
                    random.getstate(),
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                    config,
                    epoch_metrics,
                )

            print(json.dumps(epoch_metrics, ensure_ascii=False))
    except KeyboardInterrupt:
        if (output_dir / "training_state.pt").exists():
            print("收到中断信号，可从最近保存的 training_state.pt 继续。", file=sys.stderr)
        else:
            print("收到中断信号，首次保存前请重新启动训练。", file=sys.stderr)
        return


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
    output_dir = (
        args.output.resolve()
        if args.output is not None
        else (None if resume is not None else PROJECT_ROOT / "runs/my_run")
    )
    run_training(config, output_dir, resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
