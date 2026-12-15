"""Gumbel 图策略网络代码级验证：有向图拓扑编码、双角色非塌缩网络、Gumbel 目标、训练续训、评估导出与常驻推理。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from training import (
    COMPUTER_ROLE,
    EDGE_FEATURE_DIM,
    ENCODER_VERSION,
    HUMAN_ROLE,
    OBJECTIVE_VERSION,
    PROTOCOL_VERSION,
    RULES_VERSION,
)
from training.env import IdiomDictionary, InvalidOpeningError, remaining_steps_utility, terminal_length_value
from training.evaluate import run_evaluation, summarize
from training.export_model import export_model
from training.infer import InferenceRuntime, ModelLoadError
from training.network import GumbelGraphNetwork, NetworkShape, select_gumbel_action
from training.targets import completed_q_policy_target, compute_lambda_returns, gumbel_graph_losses
from training.train import run_training

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def make_dictionary() -> IdiomDictionary:
    return IdiomDictionary(PROJECT_ROOT / "data" / "profiles" / "tiny")


class EnvAndGraphFeatureTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dictionary = make_dictionary()

    def test_manifest_identity_and_scc(self) -> None:
        self.assertEqual(self.dictionary.rulesVersion, RULES_VERSION)
        self.assertEqual(self.dictionary.word_count, self.dictionary.manifest["wordCount"])
        self.assertEqual(len(self.dictionary.in_main_scc), self.dictionary.char_count)
        self.assertTrue(any(v == 1.0 for v in self.dictionary.in_main_scc))

    def test_initial_state_and_candidate_graph_features(self) -> None:
        for opening_id in self.dictionary.load_openings("train")[:5]:
            state = self.dictionary.initial_state(opening_id)
            legal = self.dictionary.legal_actions(state)
            self.assertTrue(legal)
            req_idx, tgt_ids, feats = self.dictionary.encode_candidates(state, legal)
            self.assertTrue(0 <= req_idx < self.dictionary.char_count)
            self.assertEqual(len(tgt_ids), len(legal))
            self.assertEqual(len(feats), len(legal))
            self.assertTrue(all(len(row) == EDGE_FEATURE_DIM for row in feats))

    def test_invalid_opening_rejected(self) -> None:
        dead = next(
            i for i in range(self.dictionary.word_count)
            if not self.dictionary.by_first.get(self.dictionary.words[i][-1], ())
        )
        with self.assertRaises(InvalidOpeningError):
            self.dictionary.initial_state(dead)

    def test_step_and_sorted_used_ids_compat(self) -> None:
        opening_id = self.dictionary.load_openings("train")[0]
        state = self.dictionary.initial_state(opening_id)
        action = self.dictionary.legal_actions(state)[-1]
        transition = self.dictionary.step(state, action)
        self.assertEqual(transition.state.toPlay, 1)
        node_style = {
            "requiredChar": transition.state.requiredChar,
            "usedIds": sorted(transition.state.usedIds),
            "toPlay": transition.state.toPlay,
            "rulesVersion": RULES_VERSION,
            "vocabHash": self.dictionary.vocab_hash,
        }
        parsed = self.dictionary.state_from_dict(node_style)
        self.assertEqual(self.dictionary.legal_actions(parsed), self.dictionary.legal_actions(transition.state))

    def test_markov_remaining_utility_and_terminal_reward(self) -> None:
        self.assertLess(remaining_steps_utility(1, COMPUTER_ROLE), -0.5)
        self.assertGreater(remaining_steps_utility(1, HUMAN_ROLE), 0.5)
        self.assertGreater(remaining_steps_utility(80, COMPUTER_ROLE), 0.5)
        self.assertEqual(
            remaining_steps_utility(10, COMPUTER_ROLE),
            -remaining_steps_utility(10, HUMAN_ROLE),
        )
        self.assertGreater(terminal_length_value(32, COMPUTER_ROLE), terminal_length_value(2, COMPUTER_ROLE))
        self.assertLess(terminal_length_value(32, HUMAN_ROLE), terminal_length_value(2, HUMAN_ROLE))


class EvaluationSummaryTest(unittest.TestCase):
    def test_metrics_count_truncated_games_separately(self) -> None:
        result = summarize([(2, False), (8, False), (256, True)])
        self.assertEqual(result["meanSteps"], (2 + 8 + 256) / 3)
        self.assertEqual(result["medianSteps"], 8)
        self.assertEqual(result["truncatedEpisodes"], 1)
        self.assertEqual(result["shortGameRate"], 0.5)


class GumbelTargetsAndDualHeadNetworkTest(unittest.TestCase):
    def test_completed_q_policy_improvement(self) -> None:
        logits = torch.tensor([0.0, 0.0, 0.0])
        prior_q = torch.tensor([0.1, 0.1, 0.1])
        empirical_q = torch.tensor([-0.7, 0.8, 0.1])
        visits = torch.tensor([2.0, 2.0, 0.0])
        p_imp, v_imp = completed_q_policy_target(logits, prior_q, empirical_q, visits)
        self.assertTrue(torch.allclose(p_imp.sum(), torch.tensor(1.0), atol=1e-5))
        self.assertGreater(float(p_imp[1].item()), 0.8)
        self.assertGreater(float(v_imp.item()), 0.5)

    def test_lambda_returns_support_truncated_bootstrap(self) -> None:
        natural = compute_lambda_returns(
            torch.tensor([0.0, 0.8]), torch.tensor([0.0, 0.0]), torch.tensor([False, True]), 1.0
        )
        self.assertTrue(torch.allclose(natural, torch.tensor([-0.8, 0.8])))
        truncated = compute_lambda_returns(
            torch.tensor([0.0, 0.0]), torch.tensor([0.0, -0.75]), torch.tensor([False, False]), 1.0
        )
        self.assertTrue(torch.allclose(truncated, torch.tensor([-0.75, 0.75])))

    def test_masked_losses_and_dual_role_heads_distinct(self) -> None:
        torch.manual_seed(7)
        shape = NetworkShape(512, 813, EDGE_FEATURE_DIM, 24, 64)
        model = GumbelGraphNetwork(shape)
        req = torch.tensor([3, 3], dtype=torch.long)
        tgt = torch.tensor([[5, 9, 0], [5, 9, 0]], dtype=torch.long)
        feats = torch.randn(2, 3, EDGE_FEATURE_DIM)
        mask = torch.tensor([[True, True, False], [True, True, False]])
        roles = torch.tensor([0, 1], dtype=torch.long)
        logits, q = model(req, tgt, feats, mask, roles)
        self.assertEqual(logits.shape, (2, 3))
        self.assertFalse(torch.isfinite(logits[0, 2]))
        # 双角色独立输出头在同一特征输入下天然分离，不会发生角色塌缩
        self.assertFalse(torch.allclose(logits[0, :2], logits[1, :2]))
        self.assertFalse(torch.allclose(q[0, :2], q[1, :2]))

        p_tar = torch.tensor([[0.3, 0.7, 0.0], [0.8, 0.2, 0.0]])
        sel = torch.tensor([1, 0], dtype=torch.long)
        q_tar = torch.tensor([-0.4, 0.6])
        losses = gumbel_graph_losses(logits, q, mask, p_tar, sel, q_tar)
        self.assertTrue(torch.isfinite(losses["total"]))


class SaveLoadResumeInferTest(unittest.TestCase):
    def test_training_resume_eval_export_and_infer_runtime(self) -> None:
        config = {
            "dictionaryId": "tiny",
            "profileDir": "data/profiles/tiny",
            "device": "cpu",
            "cpuThreads": 2,
            "seed": 1,
            "network": {"embedDim": 16, "hiddenDim": 48, "featureDim": EDGE_FEATURE_DIM},
            "learningRate": 2e-3,
            "cVisit": 8.0,
            "cScale": 1.0,
            "halvingTopM": 4,
            "lambda": 0.85,
            "randomOpponentRatio": 0.5,
            "iterations": 1,
            "episodesPerIteration": 2,
            "batchSize": 8,
            "replayCapacity": 500,
            "updatesPerIteration": 2,
            "maxSteps": 64,
            "saveInterval": 1,
            "modelId": "test-gumbel-fixture",
        }
        dictionary = make_dictionary()
        with tempfile.TemporaryDirectory(prefix="gumbel-test-") as temporary:
            run_dir = Path(temporary) / "run"
            run_training(config, run_dir)
            ckpt_path = run_dir / "training_state.pt"
            self.assertTrue(ckpt_path.exists())
            self.assertTrue((run_dir / "metrics.jsonl").exists())

            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["objectiveVersion"], OBJECTIVE_VERSION)
            self.assertEqual(ckpt["vocabHash"], dictionary.vocab_hash)
            ckpt["config"]["iterations"] = 2
            torch.save(ckpt, ckpt_path)
            run_training(None, None, resume=ckpt_path)
            ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt2["iteration"], 2)

            eval_res = run_evaluation({"device": "cpu", "seed": 2, "maxSteps": 64}, run_dir)
            self.assertEqual(eval_res["dictionaryId"], "tiny")
            self.assertTrue((run_dir / "validation.jsonl").exists())
            test_result = run_evaluation({"seed": 2}, run_dir, split="test", limit=3)
            self.assertEqual(test_result["openingCount"], 3)
            self.assertTrue((run_dir / "test.jsonl").exists())

            out_dir = Path(temporary) / "model"
            manifest = export_model(run_dir, out_dir)
            self.assertEqual(manifest["dictionaryId"], "tiny")
            self.assertEqual(manifest["protocolVersion"], PROTOCOL_VERSION)
            self.assertEqual(manifest["encoderVersion"], ENCODER_VERSION)
            self.assertEqual(manifest["objectiveVersion"], OBJECTIVE_VERSION)

            runtime = InferenceRuntime(out_dir)
            runtime.load()
            hs = runtime.handshake()
            self.assertEqual(hs["vocabHash"], dictionary.vocab_hash)

            opening_id = dictionary.load_openings("validation")[0]
            st = dictionary.initial_state(opening_id)
            action_direct, _ = select_gumbel_action(runtime.model, dictionary, st, torch.device("cpu"), top_m=4)
            resp = runtime.infer({
                "requestId": "r-1",
                "gameId": "g-1",
                "revision": 2,
                "state": st.to_dict(),
            })
            self.assertEqual(resp["status"], "ok")
            self.assertEqual(resp["actionId"], action_direct)
            self.assertIn(resp["actionId"], dictionary.legal_actions(st))
            self.assertEqual(resp["word"], dictionary.words[resp["actionId"]])

            bad_manifest = json.loads((out_dir / "model_manifest.json").read_text(encoding="utf-8"))
            bad_manifest["vocabHash"] = "f" * 64
            (out_dir / "model_manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaises(ModelLoadError):
                InferenceRuntime(out_dir).load()


if __name__ == "__main__":
    unittest.main()
