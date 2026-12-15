"""仅使用标准库，从原始成语表确定性生成冻结词库和开局划分。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from . import PREPARE_SCRIPT_VERSION, RULES_VERSION

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLIT_NAMES = ("train", "validation", "test")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sequence_hash(values: Iterable[str]) -> str:
    text = "\n".join(values) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_source(path: Path) -> list[str]:
    raw = read_json(path)
    if not isinstance(raw, list) or not raw:
        raise ValueError("源词库必须是非空 JSON 数组")
    words: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        word = entry.get("word") if isinstance(entry, dict) else None
        if not isinstance(word, str) or len(word) != 4:
            raise ValueError(f"源条目 {index} 不是四字成语: {word!r}")
        if word in seen:
            raise ValueError(f"源词库含重复成语: {word}")
        seen.add(word)
        words.append(word)
    return words


def _successor_ids(words: list[str], word_id: int, by_first: dict[str, list[int]]) -> list[int]:
    return [candidate for candidate in by_first.get(words[word_id][-1], []) if candidate != word_id]


def _opening_statistics(words: list[str]) -> tuple[dict[str, Any], list[int], list[int]]:
    by_first: dict[str, list[int]] = {}
    for word_id, word in enumerate(words):
        by_first.setdefault(word[0], []).append(word_id)

    counts: list[int] = []
    branching: list[int] = []
    multistep: list[int] = []
    for word_id in range(len(words)):
        successors = _successor_ids(words, word_id, by_first)
        counts.append(len(successors))
        if len(successors) >= 2:
            branching.append(word_id)
        for action in successors:
            opponent_actions = [
                candidate
                for candidate in by_first.get(words[action][-1], [])
                if candidate != word_id and candidate != action
            ]
            if opponent_actions:
                multistep.append(word_id)
                break

    legal = [word_id for word_id, count in enumerate(counts) if count > 0]
    histogram = Counter(counts)
    distribution = {
        "min": min(counts),
        "max": max(counts),
        "mean": sum(counts) / len(counts),
        "histogram": {str(key): histogram[key] for key in sorted(histogram)},
    }
    stats = {
        "openingCount": len(words),
        "legalOpeningCount": len(legal),
        "deadEndOpeningCount": len(words) - len(legal),
        "deadEndRatio": (len(words) - len(legal)) / len(words),
        "branchingOpeningCount": len(branching),
        "multiStepOpeningCount": len(multistep),
        "successorCount": distribution,
    }
    return stats, branching, multistep


def _select_tiny(
    source_words: list[str],
    word_count: int,
    seed: int,
    min_playable_openings: int,
) -> list[str]:
    if word_count < 4 or word_count > len(source_words):
        raise ValueError(f"tiny.wordCount 必须在 4..{len(source_words)} 之间")

    by_first: dict[str, list[int]] = {}
    for source_id, word in enumerate(source_words):
        by_first.setdefault(word[0], []).append(source_id)
    viable_starts = [
        source_id
        for source_id, word in enumerate(source_words)
        if len(by_first.get(word[-1], [])) >= 3
    ]
    if not viable_starts:
        raise ValueError("源词库没有可用于 tiny 的分支开局")

    # 多次确定性尝试避免随机截断恰好产生一组一步终局开局。
    for attempt in range(128):
        rng = random.Random(seed + attempt * 1_000_003)
        start = rng.choice(viable_starts)
        selected = {start}
        frontier = list(by_first.get(source_words[start][-1], []))
        rng.shuffle(frontier)

        while len(selected) < word_count:
            while frontier and frontier[-1] in selected:
                frontier.pop()
            if frontier:
                source_id = frontier.pop()
            else:
                remaining = [index for index in range(len(source_words)) if index not in selected]
                source_id = rng.choice(remaining)
            selected.add(source_id)
            successors = list(by_first.get(source_words[source_id][-1], []))
            rng.shuffle(successors)
            frontier.extend(successors)

        words = [source_words[index] for index in sorted(selected)]
        stats, branching, multistep = _opening_statistics(words)
        playable = set(branching).intersection(multistep)
        if len(playable) >= min_playable_openings:
            return words

    raise ValueError(
        "无法在给定 tiny.wordCount 下得到足够的分支且多步开局；"
        "请增大 wordCount 或调整 seed"
    )


def _split_openings(
    opening_ids: list[int], ratios: dict[str, float], seed: int, profile: str
) -> dict[str, list[int]]:
    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError("split 必须且只能包含 train、validation、test")
    if any(not isinstance(ratios[name], (int, float)) or ratios[name] <= 0 for name in SPLIT_NAMES):
        raise ValueError("三个划分比例必须均为正数")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("三个划分比例之和必须为 1")
    if not opening_ids:
        raise ValueError(f"profile {profile} 没有可划分的合法开局")
    if len(opening_ids) < 3:
        raise ValueError(f"profile {profile} 至少需要 3 个可划分开局")

    shuffled = list(opening_ids)
    random.Random(f"{seed}:{profile}:opening-split-v1").shuffle(shuffled)
    count = len(shuffled)
    validation_count = max(1, int(count * ratios["validation"]))
    test_count = max(1, int(count * ratios["test"]))
    train_count = count - validation_count - test_count
    while train_count < 1:
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            raise ValueError("开局数量不足以建立三个非空划分")
        train_count = count - validation_count - test_count

    train_end = train_count
    validation_end = train_end + validation_count
    return {
        "train": sorted(shuffled[:train_end]),
        "validation": sorted(shuffled[train_end:validation_end]),
        "test": sorted(shuffled[validation_end:]),
    }


def generate_profile(
    source_words: list[str],
    source_path: Path,
    output_dir: Path,
    profile: str,
    profile_config: dict[str, Any],
    split_ratios: dict[str, float],
    seed: int,
) -> dict[str, Any]:
    if profile == "full":
        words = list(source_words)
    else:
        words = _select_tiny(
            source_words,
            int(profile_config.get("wordCount", 512)),
            seed,
            int(profile_config.get("minPlayableOpenings", 12)),
        )

    characters = sorted({character for word in words for character in word})
    stats, branching, multistep = _opening_statistics(words)
    # 合法开局直接由统计所用的同一规则重算，避免把末字死端放入训练。
    by_first: dict[str, list[int]] = {}
    for word_id, word in enumerate(words):
        by_first.setdefault(word[0], []).append(word_id)
    legal_ids = [
        word_id for word_id in range(len(words))
        if _successor_ids(words, word_id, by_first)
    ]
    if profile == "full":
        eligible = legal_ids
    else:
        eligible = set(legal_ids)
        if profile_config.get("requireBranching", True):
            eligible.intersection_update(branching)
        if profile_config.get("requireMultiStep", True):
            eligible.intersection_update(multistep)
        eligible = sorted(eligible)
        minimum = int(profile_config.get("minPlayableOpenings", 12))
        if len(eligible) < minimum:
            raise ValueError(f"profile {profile} 仅有 {len(eligible)} 个合格开局，要求 {minimum}")

    splits = _split_openings(eligible, split_ratios, seed, profile)
    stats["splitEligibleOpeningCount"] = len(eligible)
    stats["splitEligibility"] = (
        "legal" if profile == "full" else "legal+branching+multi-step"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "words.json", words)
    write_json(output_dir / "characters.json", characters)
    split_manifest: dict[str, Any] = {}
    for split_name, ids in splits.items():
        filename = f"openings_{split_name}.json"
        write_json(output_dir / filename, ids)
        split_manifest[split_name] = {"file": filename, "count": len(ids)}

    manifest = {
        "formatVersion": 1,
        "dictionaryId": profile,
        "profile": profile,
        "entryCount": len(words),
        "wordCount": len(words),
        "characterCount": len(characters),
        "vocabHash": sequence_hash(words),
        "charHash": sequence_hash(characters),
        "rulesVersion": RULES_VERSION,
        "sourceFile": "data/idioms.json",
        "sourceSha256": sha256_file(source_path),
        "prepareScriptVersion": PREPARE_SCRIPT_VERSION,
        "seed": seed,
        "openingStats": stats,
        "openingSplits": split_manifest,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def prepare(config_path: Path, only_profile: str | None = None, output_override: Path | None = None) -> dict[str, Any]:
    config = read_json(config_path)
    source_path = resolve_project_path(config.get("source", "data/idioms.json"))
    output_root = output_override or resolve_project_path(config.get("outputDir", "data/profiles"))
    seed = int(config["seed"])
    profiles = config["profiles"]
    source_words = load_source(source_path)
    results: dict[str, Any] = {}

    selected_profiles = [only_profile] if only_profile else list(profiles)
    for profile in selected_profiles:
        if profile not in profiles:
            raise ValueError(f"未知 profile: {profile}")
        profile_config = profiles[profile]
        if not profile_config.get("enabled", True):
            continue
        if profile != "full" and profile != "tiny":
            raise ValueError("首版仅支持 full 和 tiny profile")
        manifest = generate_profile(
            source_words,
            source_path,
            output_root / profile,
            profile,
            profile_config,
            config["split"],
            seed,
        )
        results[profile] = {
            "wordCount": manifest["wordCount"],
            "characterCount": manifest["characterCount"],
            "vocabHash": manifest["vocabHash"],
            "charHash": manifest["charHash"],
            "openingSplits": manifest["openingSplits"],
            "openingStats": manifest["openingStats"],
        }
    if not results:
        raise ValueError("没有启用或选中任何 profile")
    return results


def verify_rebuild(config_path: Path, only_profile: str | None = None) -> dict[str, Any]:
    config = read_json(config_path)
    actual_root = resolve_project_path(config.get("outputDir", "data/profiles"))
    with tempfile.TemporaryDirectory(prefix="klent-data-verify-") as temporary:
        expected = prepare(config_path, only_profile, Path(temporary))
        for profile in expected:
            actual_files = sorted((actual_root / profile).glob("*.json"))
            expected_files = sorted((Path(temporary) / profile).glob("*.json"))
            if [path.name for path in actual_files] != [path.name for path in expected_files]:
                raise ValueError(f"profile {profile} 文件集合与重建结果不同")
            for expected_file in expected_files:
                actual_file = actual_root / profile / expected_file.name
                if actual_file.read_bytes() != expected_file.read_bytes():
                    raise ValueError(f"文件重建不一致: {actual_file}")
    return expected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training/configs/data.json")
    parser.add_argument("--profile", choices=("full", "tiny"), help="只重建指定 profile")
    parser.add_argument("--verify", action="store_true", help="在临时目录重建并逐字节比较现有文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = args.config.resolve()
    if args.verify:
        result = verify_rebuild(config_path, args.profile)
        print(json.dumps({"verified": True, "profiles": result}, ensure_ascii=False, indent=2))
    else:
        result = prepare(config_path, args.profile)
        print(json.dumps({"profiles": result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
