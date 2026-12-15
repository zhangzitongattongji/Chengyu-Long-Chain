"""常驻本机 Python 推理进程：stdin/stdout 走 UTF-8 JSON Lines，执行 Gumbel 图策略网络 + Sequential Halving 决策。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from . import EDGE_FEATURE_DIM, ENCODER_VERSION, OBJECTIVE_VERSION, PROTOCOL_VERSION, RULES_VERSION
from .env import GameState, IdiomDictionary
from .network import GumbelGraphNetwork, NetworkShape, select_gumbel_action

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ModelLoadError(RuntimeError):
    pass


class InferenceRuntime:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.manifest_path = model_dir / "model_manifest.json"
        self.weights_path = model_dir / "model_weights.pt"
        self.manifest: dict[str, Any] | None = None
        self.dictionary: IdiomDictionary | None = None
        self.model: GumbelGraphNetwork | None = None
        self.top_m: int = 6
        self.c_visit: float = 8.0
        self.c_scale: float = 1.0

    def _fail(self, message: str) -> ModelLoadError:
        return ModelLoadError(message)

    def load(self) -> None:
        if not self.manifest_path.exists():
            raise self._fail("missing_weights: 找不到 model_manifest.json")
        if not self.weights_path.exists():
            raise self._fail("missing_weights: 找不到 model_weights.pt")
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            self.manifest = json.load(handle)

        if self.manifest.get("protocolVersion") != PROTOCOL_VERSION:
            raise self._fail(f"incompatible: protocolVersion 应为 {PROTOCOL_VERSION}")
        if self.manifest.get("encoderVersion") != ENCODER_VERSION:
            raise self._fail(f"incompatible: encoderVersion 应为 {ENCODER_VERSION}")
        if self.manifest.get("rulesVersion") != RULES_VERSION:
            raise self._fail(f"incompatible: rulesVersion 应为 {RULES_VERSION}")
        if self.manifest.get("objectiveVersion") != OBJECTIVE_VERSION:
            raise self._fail(f"incompatible: objectiveVersion 应为 {OBJECTIVE_VERSION}")

        dictionary_id = self.manifest.get("dictionaryId")
        if not dictionary_id:
            raise self._fail("incompatible: manifest 缺少 dictionaryId")
        profile_dir = PROJECT_ROOT / "data" / "profiles" / dictionary_id
        if not profile_dir.exists():
            raise self._fail(f"incompatible: 找不到词库 profile {dictionary_id}")
        self.dictionary = IdiomDictionary(profile_dir)

        if self.manifest.get("vocabHash") != self.dictionary.vocab_hash:
            raise self._fail("incompatible: vocabHash 与当前词库不符")
        if self.manifest.get("charHash") != self.dictionary.manifest["charHash"]:
            raise self._fail("incompatible: charHash 与当前词库不符")
        if (
            self.manifest.get("wordCount") != self.dictionary.word_count
            or self.manifest.get("characterCount") != self.dictionary.char_count
        ):
            raise self._fail("incompatible: 模型词表或字符表规模与词库不符")

        shape = self._shape_from_manifest()
        self.model = GumbelGraphNetwork(shape)
        try:
            state_dict = torch.load(self.weights_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state_dict)
        except Exception as error:  # noqa: BLE001
            raise self._fail(f"load_error: 权重加载失败: {error}") from error
        self.model.eval()

        planning = self.manifest.get("planning") or {}
        self.top_m = int(planning.get("halvingTopM", 6))
        self.c_visit = float(planning.get("cVisit", 8.0))
        self.c_scale = float(planning.get("cScale", 1.0))

    def _shape_from_manifest(self) -> NetworkShape:
        network = self.manifest.get("network") or {}
        word_count = int(self.manifest.get("wordCount", 0))
        character_count = int(self.manifest.get("characterCount", 0))
        feature_dim = int(network.get("featureDim", 0))
        embed_dim = int(network.get("embedDim", 0))
        hidden_dim = int(network.get("hiddenDim", 0))
        if (
            not word_count
            or not character_count
            or feature_dim != EDGE_FEATURE_DIM
            or embed_dim <= 0
            or hidden_dim <= 0
        ):
            raise self._fail("incompatible: manifest 网络形状不完整或不兼容")
        return NetworkShape(
            wordCount=word_count,
            characterCount=character_count,
            featureDim=feature_dim,
            embedDim=embed_dim,
            hiddenDim=hidden_dim,
        )

    def handshake(self) -> dict[str, Any]:
        return {
            "protocolVersion": PROTOCOL_VERSION,
            "modelId": self.manifest["modelId"],
            "vocabHash": self.dictionary.vocab_hash,
            "charHash": self.dictionary.manifest["charHash"],
            "rulesVersion": RULES_VERSION,
            "encoderVersion": ENCODER_VERSION,
            "objectiveVersion": OBJECTIVE_VERSION,
        }

    def infer(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.model is None or self.dictionary is None:
            raise self._fail("load_error: 模型未加载")
        state_raw = request.get("state")
        try:
            state: GameState = self.dictionary.state_from_dict(state_raw)
        except Exception as error:  # noqa: BLE001
            raise self._fail(f"invalid_state: {error}") from error

        t0 = time.perf_counter()
        legal = self.dictionary.legal_actions(state)
        if not legal:
            return {
                "requestId": request.get("requestId"),
                "gameId": request.get("gameId"),
                "revision": request.get("revision"),
                "actionId": None,
                "word": None,
                "modelId": self.manifest["modelId"],
                "status": "no_action",
                "inferMs": round((time.perf_counter() - t0) * 1000, 3),
            }

        action_id, meta = select_gumbel_action(
            self.model,
            self.dictionary,
            state,
            torch.device("cpu"),
            top_m=self.top_m,
            c_visit=self.c_visit,
            c_scale=self.c_scale,
        )
        if action_id not in legal:
            raise self._fail(f"infer_illegal_action: 模型输出了非法 wordId {action_id}")
        return {
            "requestId": request.get("requestId"),
            "gameId": request.get("gameId"),
            "revision": request.get("revision"),
            "actionId": action_id,
            "word": self.dictionary.words[action_id],
            "modelId": self.manifest["modelId"],
            "status": "ok",
            "inferMs": round((time.perf_counter() - t0) * 1000, 3),
            "halvingEvaluated": meta.get("halvingEvaluated", 1),
            "topQ": meta.get("topQ"),
        }


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _send_error(request_id: Any, code: str, message: str) -> None:
    _send({"requestId": request_id, "error": {"code": code, "message": message}})


def run(model_dir: Path) -> int:
    runtime = InferenceRuntime(model_dir)
    try:
        runtime.load()
    except ModelLoadError as error:
        _send({"type": "handshake_error", "error": {"code": error.args[0].split(":")[0], "message": error.args[0]}})
        return 2

    _send({"type": "handshake", "ready": True, "info": runtime.handshake()})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as error:
            _send_error(None, "BAD_JSON", f"无法解析 JSON: {error}")
            continue

        request_id = request.get("requestId")
        if request.get("type") == "shutdown":
            _send({"requestId": request_id, "type": "shutdown_ack"})
            break
        if request.get("type") == "handshake":
            _send({"requestId": request_id, "type": "handshake", "ready": True, "info": runtime.handshake()})
            continue
        if request.get("type") != "infer":
            _send_error(request_id, "BAD_REQUEST", "未知请求类型")
            continue
        try:
            result = runtime.infer(request)
            _send(result)
        except ModelLoadError as error:
            code = error.args[0].split(":")[0]
            _send_error(request_id, code, error.args[0])
        except Exception as error:  # noqa: BLE001
            _send_error(request_id, "INFER_ERROR", f"推理失败: {error}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models/gumbel-graph")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args.model_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
