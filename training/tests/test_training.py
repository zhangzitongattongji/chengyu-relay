"""KLENT 代码级验证：环境、目标、网络、训练、续训、评估、导出与推理协议。

这些测试只验证程序能否运行，不使用正式权重，不宣称棋力或训练效果。
临时随机网络属于测试夹具，不安装为正式模型。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from training import PROTOCOL_VERSION, RULES_VERSION, ENCODER_VERSION
from training.env import IdiomDictionary, InvalidOpeningError
from training.evaluate import run_evaluation
from training.export_model import export_model
from training.infer import InferenceRuntime, ModelLoadError
from training.network import KLENTNetwork, NetworkShape, greedy_legal_action
from training.targets import improved_policy_and_value, compute_lambda_returns, klent_losses
from training.train import run_training

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def make_dictionary() -> IdiomDictionary:
    return IdiomDictionary(PROJECT_ROOT / "data" / "profiles" / "tiny")


class EnvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dictionary = make_dictionary()

    def test_manifest_identity(self) -> None:
        self.assertEqual(self.dictionary.rulesVersion, RULES_VERSION)
        self.assertEqual(self.dictionary.word_count, self.dictionary.manifest["wordCount"])

    def test_initial_state_and_legal_actions(self) -> None:
        for opening_id in self.dictionary.load_openings("train")[:5]:
            state = self.dictionary.initial_state(opening_id)
            self.assertTrue(self.dictionary.legal_actions(state))
            self.assertEqual(state.toPlay, 0)
            self.assertEqual(state.usedIds, (opening_id,))

    def test_invalid_opening_rejected(self) -> None:
        dead = next(
            i for i in range(self.dictionary.word_count)
            if not self.dictionary.by_first.get(self.dictionary.words[i][-1], ())
        )
        with self.assertRaises(InvalidOpeningError):
            self.dictionary.initial_state(dead)

    def test_legal_mask_and_encoding(self) -> None:
        opening_id = self.dictionary.load_openings("train")[0]
        state = self.dictionary.initial_state(opening_id)
        mask = self.dictionary.legal_mask(state)
        self.assertEqual(sum(mask), len(self.dictionary.legal_actions(state)))
        observation = self.dictionary.encode_state(state)
        self.assertEqual(len(observation), self.dictionary.word_count + self.dictionary.char_count + 1)
        self.assertEqual(sum(observation[: self.dictionary.word_count]), len(state.usedIds))

    def test_step_and_sorted_used_ids_compat(self) -> None:
        opening_id = self.dictionary.load_openings("train")[0]
        state = self.dictionary.initial_state(opening_id)
        action = self.dictionary.legal_actions(state)[-1]
        transition = self.dictionary.step(state, action)
        self.assertEqual(transition.state.toPlay, 1)
        # 模拟 Node 端按升序归一化的 usedIds 字典
        node_style = {
            "requiredChar": transition.state.requiredChar,
            "usedIds": sorted(transition.state.usedIds),
            "toPlay": transition.state.toPlay,
            "rulesVersion": RULES_VERSION,
            "vocabHash": self.dictionary.vocab_hash,
        }
        parsed = self.dictionary.state_from_dict(node_style)
        self.assertEqual(self.dictionary.legal_actions(parsed), self.dictionary.legal_actions(transition.state))


class TargetsTest(unittest.TestCase):
    def test_improved_policy_probability_and_illegal_zero(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(1, 8)
        action_q = torch.randn(1, 8) * 0.5
        legal = torch.tensor([[True] * 5 + [False] * 3])
        p_bar, _ = improved_policy_and_value(logits, action_q, legal, alpha=0.03, beta=0.1)
        self.assertTrue(torch.allclose(p_bar[0].sum(), torch.tensor(1.0), atol=1e-5))
        self.assertEqual(p_bar[0][5:].abs().sum().item(), 0.0)
        self.assertFalse(p_bar.requires_grad)

    def test_all_masked_rejected(self) -> None:
        logits = torch.randn(1, 8)
        action_q = torch.randn(1, 8)
        legal = torch.zeros(1, 8, dtype=torch.bool)
        with self.assertRaises(ValueError):
            improved_policy_and_value(logits, action_q, legal, 0.03, 0.1)

    def test_lambda_returns_signs(self) -> None:
        one = compute_lambda_returns(
            torch.tensor([1.0]), torch.tensor([0.0]), torch.tensor([True]), 1.0
        )
        self.assertEqual(one.tolist(), [1.0])
        two = compute_lambda_returns(
            torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.0]), torch.tensor([False, True]), 1.0
        )
        self.assertEqual(two.tolist(), [-1.0, 1.0])
        three = compute_lambda_returns(
            torch.tensor([0.0, 0.0, 1.0]), torch.tensor([0.0, 0.0, 0.0]), torch.tensor([False, False, True]), 1.0
        )
        self.assertEqual(three.tolist(), [1.0, -1.0, 1.0])

    def test_lambda_zero_bootstrap(self) -> None:
        rewards = torch.tensor([0.0, 0.0])
        next_values = torch.tensor([0.5, 0.0])
        terminals = torch.tensor([False, True])
        targets = compute_lambda_returns(rewards, next_values, terminals, 0.0)
        self.assertEqual(targets.tolist(), [-0.5, 0.0])

    def test_losses_finite(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4, 8)
        action_q = torch.randn(4, 8) * 0.5
        policy_targets = torch.softmax(torch.randn(4, 8), dim=1)
        actions = torch.randint(0, 8, (4,))
        q_targets = torch.randn(4)
        losses = klent_losses(logits, action_q, policy_targets, actions, q_targets)
        self.assertTrue(torch.isfinite(losses["total"]))


class NetworkTest(unittest.TestCase):
    def test_shape_and_greedy(self) -> None:
        shape = NetworkShape(512, 813, (64,))
        model = KLENTNetwork(shape)
        obs = torch.zeros(1, shape.inputSize)
        logits, action_q = model(obs)
        self.assertEqual(logits.shape, (1, 512))
        self.assertEqual(action_q.shape, (1, 512))
        self.assertTrue(torch.all(action_q >= -1) and torch.all(action_q <= 1))
        mask = torch.zeros(512, dtype=torch.bool)
        mask[3] = True
        mask[7] = True
        self.assertEqual(greedy_legal_action(logits[0], mask), 3 if logits[0, 3] >= logits[0, 7] else 7)


class SaveLoadResumeInferTest(unittest.TestCase):
    def test_training_resume_eval_export_and_infer_runtime(self) -> None:
        config = {
            "dictionaryId": "tiny",
            "profileDir": "data/profiles/tiny",
            "device": "cpu",
            "seed": 1,
            "network": {"hiddenLayers": [32], "activation": "relu"},
            "learningRate": 1e-3,
            "alpha": 0.03,
            "beta": 0.1,
            "lambda": 0.0,
            "iterations": 1,
            "episodesPerIteration": 2,
            "batchSize": 8,
            "maxSteps": 64,
            "saveInterval": 1,
            "modelId": "test-fixture",
        }
        dictionary = make_dictionary()
        with tempfile.TemporaryDirectory(prefix="klent-test-") as temporary:
            run_dir = Path(temporary) / "run"
            run_training(config, run_dir)
            ckpt_path = run_dir / "training_state.pt"
            self.assertTrue(ckpt_path.exists())
            self.assertTrue((run_dir / "metrics.jsonl").exists())

            # 短步续训（验证仅传 resume 路径并覆盖更新迭代计数）
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            ckpt["config"]["iterations"] = 2
            torch.save(ckpt, ckpt_path)
            run_training(None, None, resume=ckpt_path)
            ckpt2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt2["iteration"], 2)

            # 验证评估日志写出 validation.jsonl
            eval_res = run_evaluation({"device": "cpu", "seed": 2, "maxSteps": 64}, run_dir)
            self.assertEqual(eval_res["dictionaryId"], "tiny")
            self.assertTrue((run_dir / "validation.jsonl").exists())

            # 导出并运行真实 InferenceRuntime 握手与推理（包括高索引合法 wordId，防止二次索引越界）
            out_dir = Path(temporary) / "model"
            manifest = export_model(run_dir, out_dir)
            self.assertEqual(manifest["dictionaryId"], "tiny")
            self.assertEqual(manifest["protocolVersion"], PROTOCOL_VERSION)
            self.assertEqual(manifest["encoderVersion"], ENCODER_VERSION)

            runtime = InferenceRuntime(out_dir)
            runtime.load()
            hs = runtime.handshake()
            self.assertEqual(hs["vocabHash"], dictionary.vocab_hash)

            opening_id = next(
                oid for oid in dictionary.load_openings("validation")
                if max(dictionary.legal_actions(dictionary.initial_state(oid))) >= 10
            )
            st = dictionary.initial_state(opening_id)
            resp = runtime.infer({
                "requestId": "r-1",
                "gameId": "g-1",
                "revision": 2,
                "state": st.to_dict(),
            })
            self.assertEqual(resp["status"], "ok")
            self.assertIn(resp["actionId"], dictionary.legal_actions(st))
            self.assertEqual(resp["word"], dictionary.words[resp["actionId"]])

            # 篡改 vocabHash 必须被 InferenceRuntime 拒绝
            bad_manifest = json.loads((out_dir / "model_manifest.json").read_text(encoding="utf-8"))
            bad_manifest["vocabHash"] = "f" * 64
            (out_dir / "model_manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaises(ModelLoadError):
                InferenceRuntime(out_dir).load()

    def test_export_rejects_missing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="klent-test-") as temporary:
            with self.assertRaises(FileNotFoundError):
                export_model(Path(temporary) / "nonexistent", Path(temporary) / "out")


if __name__ == "__main__":
    unittest.main()
