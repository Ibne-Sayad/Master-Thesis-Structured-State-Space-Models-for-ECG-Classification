"""Tests for the four serial ECG hybrid architectures."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import unittest

import torch
from torch import nn
import yaml

from src.training.phase4 import (
    config_with_checkpoint_architecture,
    load_pretrained_weights,
)
from src.training.train import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HYBRID_MODELS = (
    "gru_mamba",
    "mamba_gru",
    "resnet1d_mamba",
    "mamba_resnet1d",
)
EXPECTED_PARAMETER_COUNTS = {
    "gru_mamba": 507_398,
    "mamba_gru": 566_534,
    "resnet1d_mamba": 9_168_518,
    "mamba_resnet1d": 9_218_182,
}


def load_config() -> dict:
    with (PROJECT_ROOT / "configs" / "ecg_3_datasets.yaml").open(
        "r", encoding="utf-8"
    ) as file:
        return yaml.safe_load(file)


class HybridModelTests(unittest.TestCase):
    def test_default_forward_output_shapes_and_single_classification_head(self) -> None:
        config = load_config()
        signals = torch.randn(2, config["data"]["channels"], 64)

        for model_name in HYBRID_MODELS:
            with self.subTest(model=model_name):
                model = build_model(config, model_name).eval()
                with torch.no_grad():
                    logits = model(signals)
                self.assertEqual(logits.shape, (2, config["data"]["num_classes"]))
                output_layers = [
                    module
                    for module in model.modules()
                    if isinstance(module, nn.Linear)
                    and module.out_features == config["data"]["num_classes"]
                ]
                self.assertEqual(len(output_layers), 1)

    def test_default_parameter_counts(self) -> None:
        config = load_config()

        for model_name, expected in EXPECTED_PARAMETER_COUNTS.items():
            with self.subTest(model=model_name):
                model = build_model(config, model_name)
                actual = sum(parameter.numel() for parameter in model.parameters())
                self.assertEqual(actual, expected)

    def test_checkpoint_config_reconstruction_and_strict_state_dict_loading(self) -> None:
        checkpoint_config = load_config()

        for model_name in HYBRID_MODELS:
            with self.subTest(model=model_name):
                source = build_model(checkpoint_config, model_name)
                checkpoint = {
                    "model": source.state_dict(),
                    "model_name": model_name,
                    "config": checkpoint_config,
                }
                requested = deepcopy(checkpoint_config)
                requested["models"][model_name]["dropout"] = 0.0
                requested["phase4"] = {"model": model_name}

                resolved = config_with_checkpoint_architecture(
                    requested, checkpoint, model_name
                )
                target = build_model(resolved, model_name)
                load_pretrained_weights(target, checkpoint)

                self.assertEqual(
                    resolved["models"][model_name],
                    checkpoint_config["models"][model_name],
                )
                self.assertEqual(
                    set(target.state_dict()),
                    set(source.state_dict()),
                )
                for key, value in source.state_dict().items():
                    self.assertTrue(torch.equal(value, target.state_dict()[key]))

    def test_phase2_hybrid_experiment_matrix_is_complete_and_unique(self) -> None:
        config = load_config()
        datasets = tuple(config["phase2"]["datasets"])
        configured_models = set(config["phase2"]["models"])
        experiments = {
            (model_name, dataset)
            for model_name in HYBRID_MODELS
            for dataset in datasets
        }

        self.assertTrue(set(HYBRID_MODELS).issubset(configured_models))
        self.assertEqual(
            set(datasets),
            {"ptbxl", "cpsc2018", "chapman_shaoxing"},
        )
        self.assertEqual(len(experiments), 12)


if __name__ == "__main__":
    unittest.main()
