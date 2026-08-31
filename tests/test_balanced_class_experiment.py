from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, SequentialSampler, WeightedRandomSampler


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_balanced_class_experiment.py"
SPEC = importlib.util.spec_from_file_location("balanced_class_experiment", SCRIPT)
balanced = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(balanced)


class TinyDataset(Dataset):
    def __init__(self, targets: np.ndarray) -> None:
        self.targets = targets.astype(np.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return {
            "signal": torch.zeros(12, 8),
            "target": torch.from_numpy(self.targets[index]),
        }


class BalancedClassExperimentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = balanced.load_config(ROOT / "configs" / "balanced_class_ptbxl_gru.yaml")
        self.targets = np.array(
            [
                [1, 0, 0],
                [1, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0, 1, 1],
                [0, 0, 0],
            ],
            dtype=np.float64,
        )

    def test_balancing_uses_train_targets_only_and_preserves_label_vectors(self) -> None:
        original = self.targets.copy()
        weights, _ = balanced.compute_sample_weights(self.targets)
        np.testing.assert_array_equal(self.targets, original)
        self.assertEqual(weights.shape, (len(self.targets),))
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights > 0).all())

    def test_val_and_test_loaders_are_natural_and_train_is_weighted(self) -> None:
        dataset = TinyDataset(self.targets)
        weights, _ = balanced.compute_sample_weights(self.targets)
        train = balanced.make_train_loader(dataset, weights, self.config, epoch=1)
        natural = balanced.make_natural_loader(dataset, self.config)
        self.assertIsInstance(train.sampler, WeightedRandomSampler)
        self.assertIsInstance(natural.sampler, SequentialSampler)
        self.assertEqual(len(train.sampler), len(dataset))

    def test_sampling_is_deterministic_for_seed_42_and_epoch(self) -> None:
        weights, _ = balanced.compute_sample_weights(self.targets)
        first = balanced.sampled_indices(weights, seed=42, epoch=3)
        second = balanced.sampled_indices(weights, seed=42, epoch=3)
        different = balanced.sampled_indices(weights, seed=42, epoch=4)
        self.assertEqual(first, second)
        self.assertNotEqual(first, different)
        self.assertEqual(len(first), len(self.targets))

    def test_minority_label_has_higher_expected_sampling_exposure(self) -> None:
        targets = np.array([[1, 0]] * 90 + [[0, 1]] * 10, dtype=np.float64)
        weights, details = balanced.compute_sample_weights(targets)
        self.assertGreater(weights[-1], weights[0])
        expected = details["expected_sampled_prevalence"]
        self.assertLess(expected[0], 0.9)
        self.assertGreater(expected[1], 0.1)

    def test_malformed_labels_are_rejected(self) -> None:
        malformed = self.targets.copy()
        malformed[0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "non-binary"):
            balanced.compute_sample_weights(malformed)

    def test_output_isolation_is_enforced(self) -> None:
        bad = deepcopy(self.config)
        bad["experiment"]["output_dir"] = "runs/phase2/ptbxl/gru"
        with self.assertRaisesRegex(ValueError, "isolated"):
            balanced.validate_config(bad)

    def test_checkpoint_resume_restores_model_optimizer_epoch_history_and_rng(self) -> None:
        balanced.seed_everything(42)
        model = nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        loss = model(torch.ones(1, 3)).sum()
        loss.backward()
        optimizer.step()
        history = [{"epoch": 1, "val_macro_auroc": 0.7}]
        payload = balanced.checkpoint_payload(
            model, optimizer, self.config, 1, 0.7, {"macro_auroc": 0.7}, history
        )
        expected_python = random.random()
        expected_numpy = np.random.random()
        expected_torch = torch.rand(1)

        restored_model = nn.Linear(3, 2)
        restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.001)
        epoch, best, restored_history = balanced.restore_checkpoint(
            payload, restored_model, restored_optimizer, self.config
        )
        self.assertEqual(epoch, 1)
        self.assertEqual(best, 0.7)
        self.assertEqual(restored_history, history)
        for expected, actual in zip(model.parameters(), restored_model.parameters()):
            torch.testing.assert_close(expected, actual)
        self.assertEqual(random.random(), expected_python)
        self.assertEqual(np.random.random(), expected_numpy)
        torch.testing.assert_close(torch.rand(1), expected_torch)

    def test_metric_contract_matches_existing_pipeline(self) -> None:
        from src.training.metrics import multilabel_metrics

        targets = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float64)
        logits = np.array([[2, -2], [-2, 2], [2, 2]], dtype=np.float64)
        metrics = multilabel_metrics(targets, logits, threshold=0.5)
        self.assertTrue({"macro_f1", "micro_f1", "macro_auroc", "macro_auprc"}.issubset(metrics))

    def test_config_matches_original_phase2_gru(self) -> None:
        checkpoint = balanced._torch_load(ROOT / "runs" / "phase2" / "ptbxl" / "gru" / "best.pt", "cpu")
        self.assertEqual(self.config["models"]["gru"], checkpoint["config"]["models"]["gru"])
        for key in ("batch_size", "epochs", "learning_rate", "weight_decay", "threshold"):
            self.assertEqual(self.config["training"][key], checkpoint["config"]["training"][key])

    def test_baseline_artifacts_are_outside_balanced_output(self) -> None:
        baseline = ROOT / self.config["experiment"]["baseline_result"]
        output = ROOT / self.config["experiment"]["output_dir"]
        self.assertTrue(baseline.is_file())
        self.assertNotEqual(baseline.parent.resolve(), output.resolve())
        before = hashlib.sha256(baseline.read_bytes()).hexdigest()
        balanced.compute_sample_weights(self.targets)
        after = hashlib.sha256(baseline.read_bytes()).hexdigest()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
