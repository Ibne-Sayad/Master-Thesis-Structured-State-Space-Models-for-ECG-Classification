"""Lightweight tests for Phase 4 infrastructure."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn

from src.training.phase4 import (
    LABEL_EFFICIENCY_FRACTIONS,
    checkpoint_state_dict,
    checkpoint_payload,
    config_with_checkpoint_architecture,
    experiment_output_dir,
    load_pretrained_weights,
    restore_optimizer_state,
    run_finetuning,
    nested_target_indices,
    save_nested_subset_manifests,
    select_target_indices,
    split_output_dir,
    target_master_permutation,
    validate_phase4_config,
    write_history,
)
from src.training.train import build_model


class Phase4InfrastructureTests(unittest.TestCase):
    @staticmethod
    def _resume_config(output_root: str, epochs: int = 3) -> dict:
        return {
            "data": {"channels": 1, "num_classes": 1},
            "models": {"gru": {"test_architecture": True}},
            "training": {
                "epochs": epochs,
                "batch_size": 2,
                "num_workers": 0,
                "learning_rate": 0.01,
                "weight_decay": 0.0,
                "threshold": 0.5,
                "device": "cpu",
            },
            "phase4": {
                "mode": "finetune",
                "model": "gru",
                "source_dataset": "ptbxl",
                "target_dataset": "cpsc2018",
                "pretrained_checkpoint": "unused-for-resume.pt",
                "target_fraction": 100,
                "random_seed": 42,
                "output_root": output_root,
            },
        }

    def test_subset_selection_is_reproducible_and_unique(self) -> None:
        first = select_target_indices(1000, 10, 42)
        second = select_target_indices(1000, 10, 42)
        other_seed = select_target_indices(1000, 10, 43)

        self.assertEqual(first, second)
        self.assertNotEqual(first, other_seed)
        self.assertEqual(len(first), 100)
        self.assertEqual(len(set(first)), 100)

    def test_resnet1d_is_accepted_by_phase4_validation(self) -> None:
        config = {
            "phase4": {
                "mode": "finetune",
                "model": "resnet1d",
                "source_dataset": "ptbxl",
                "target_dataset": "cpsc2018",
                "pretrained_checkpoint": "runs/phase2/ptbxl/resnet1d/best.pt",
                "target_fraction": 10,
                "random_seed": 42,
            }
        }

        validate_phase4_config(config)

    def test_canonical_subsets_are_nested_ordered_prefixes(self) -> None:
        subsets = nested_target_indices(1000, 42)

        self.assertEqual(tuple(subsets), LABEL_EFFICIENCY_FRACTIONS)
        for smaller, larger in zip(
            LABEL_EFFICIENCY_FRACTIONS[:-1],
            LABEL_EFFICIENCY_FRACTIONS[1:],
            strict=True,
        ):
            self.assertEqual(
                subsets[smaller],
                subsets[larger][: len(subsets[smaller])],
            )
            self.assertLess(set(subsets[smaller]), set(subsets[larger]))

    def test_changing_seed_changes_master_ordering(self) -> None:
        first = target_master_permutation(1000, 42)
        second = target_master_permutation(1000, 43)

        self.assertNotEqual(first, second)
        self.assertEqual(set(first), set(range(1000)))
        self.assertEqual(set(second), set(range(1000)))

    def test_small_fraction_rounds_up_and_full_fraction_selects_all(self) -> None:
        self.assertEqual(len(select_target_indices(12, 1, 7)), 1)
        full_subset = select_target_indices(12, 100, 7)
        self.assertEqual(full_subset, target_master_permutation(12, 7))
        self.assertEqual(set(full_subset), set(range(12)))

    def test_output_directory_encodes_transfer_model_fraction_and_seed(self) -> None:
        config = {
            "phase4": {
                "source_dataset": "ptbxl",
                "target_dataset": "cpsc2018",
                "model": "mamba",
                "target_fraction": 10,
                "random_seed": 42,
                "output_root": "runs/phase4",
            }
        }
        output = experiment_output_dir(config)
        self.assertTrue(
            output.as_posix().endswith(
                "runs/phase4/ptbxl_to_cpsc2018/mamba/frac_10/seed_42"
            )
        )

    def test_split_directory_is_transfer_and_seed_specific(self) -> None:
        config = {
            "phase4": {
                "source_dataset": "ptbxl",
                "target_dataset": "cpsc2018",
                "random_seed": 42,
                "output_root": "runs/phase4",
            }
        }
        output = split_output_dir(config)
        self.assertTrue(
            output.as_posix().endswith(
                "runs/phase4/splits/ptbxl_to_cpsc2018/seed_42"
            )
        )

    def test_nested_subset_csvs_and_metadata_are_saved(self) -> None:
        class FakeDataset:
            def __init__(self, manifest: pd.DataFrame, labels: list[str]) -> None:
                self.manifest = manifest
                self.labels = labels

            def __len__(self) -> int:
                return len(self.manifest)

        manifest = pd.DataFrame(
            {
                "record_id": [f"record_{index}" for index in range(100)],
                "patient_id": [f"patient_{index}" for index in range(100)],
                "diagnostic_superclass__NORM": [index % 2 for index in range(100)],
                "diagnostic_superclass__MI": [(index + 1) % 2 for index in range(100)],
            }
        )
        dataset = FakeDataset(
            manifest,
            [
                "diagnostic_superclass__NORM",
                "diagnostic_superclass__MI",
            ],
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            config = {
                "phase4": {
                    "source_dataset": "ptbxl",
                    "target_dataset": "cpsc2018",
                    "target_fraction": 10,
                    "random_seed": 42,
                    "output_root": temporary_directory,
                }
            }
            subsets = save_nested_subset_manifests(dataset, config)
            directory = Path(temporary_directory) / "splits" / "ptbxl_to_cpsc2018" / "seed_42"

            for fraction in LABEL_EFFICIENCY_FRACTIONS:
                csv_path = directory / f"{fraction}_percent.csv"
                self.assertTrue(csv_path.exists())
                with csv_path.open("r", encoding="utf-8", newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(
                    [int(row["dataset_index"]) for row in rows],
                    subsets[fraction],
                )
                self.assertEqual(
                    set(rows[0]),
                    {"record_id", "patient_id", "dataset_index", "label_vector"},
                )

            with (directory / "metadata.json").open("r", encoding="utf-8") as file:
                metadata = json.load(file)
            self.assertEqual(metadata["total_training_size"], 100)
            self.assertEqual(metadata["random_seed"], 42)
            self.assertEqual(metadata["split"], "train")
            self.assertEqual(
                metadata["available_subset_sizes"],
                {"1": 1, "5": 5, "10": 10, "25": 25, "100": 100},
            )
            self.assertNotIn("fraction", metadata)
            self.assertNotIn("subset_size", metadata)

            first_metadata = (directory / "metadata.json").read_text(encoding="utf-8")
            reused = save_nested_subset_manifests(dataset, config)
            self.assertEqual(reused, subsets)
            self.assertEqual(
                (directory / "metadata.json").read_text(encoding="utf-8"),
                first_metadata,
            )

    def test_existing_model_checkpoint_format_loads_strictly(self) -> None:
        config = {
            "data": {"channels": 12, "num_classes": 6},
            "models": {
                "gru": {
                    "hidden_size": 8,
                    "num_layers": 1,
                    "dropout": 0.0,
                    "bidirectional": True,
                }
            },
        }
        source = build_model(config, "gru")
        target = build_model(config, "gru")
        checkpoint = {"model": source.state_dict(), "model_name": "gru", "config": config}

        self.assertEqual(set(checkpoint_state_dict(checkpoint)), set(source.state_dict()))
        load_pretrained_weights(target, checkpoint)
        for source_parameter, target_parameter in zip(
            source.parameters(), target.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(source_parameter, target_parameter))

    def test_checkpoint_architecture_replaces_current_default(self) -> None:
        phase4_config = {
            "data": {"channels": 12, "num_classes": 6},
            "training": {},
            "models": {
                "gru": {
                    "hidden_size": 128,
                    "num_layers": 2,
                    "dropout": 0.2,
                    "bidirectional": True,
                }
            },
            "phase4": {"model": "gru"},
        }
        checkpoint = {
            "model_name": "gru",
            "config": {
                "models": {
                    "gru": {
                        "hidden_size": 256,
                        "num_layers": 2,
                        "dropout": 0.2,
                        "bidirectional": True,
                    }
                }
            },
        }
        resolved = config_with_checkpoint_architecture(
            phase4_config, checkpoint, "gru"
        )
        self.assertEqual(resolved["models"]["gru"]["hidden_size"], 256)
        self.assertEqual(phase4_config["models"]["gru"]["hidden_size"], 128)

    def test_resnet1d_checkpoint_architecture_restores_and_loads_strictly(self) -> None:
        phase4_config = {
            "data": {"channels": 12, "num_classes": 6},
            "training": {},
            "models": {
                "resnet1d": {
                    "base_channels": 32,
                    "blocks_per_stage": [1, 1],
                    "dropout": 0.1,
                }
            },
            "phase4": {"model": "resnet1d"},
        }
        checkpoint_config = {
            "data": {"channels": 12, "num_classes": 6},
            "models": {
                "resnet1d": {
                    "base_channels": 64,
                    "blocks_per_stage": [2, 2, 2, 2],
                    "dropout": 0.2,
                }
            },
        }
        source = build_model(checkpoint_config, "resnet1d")
        checkpoint = {
            "model": source.state_dict(),
            "model_name": "resnet1d",
            "config": checkpoint_config,
        }

        resolved = config_with_checkpoint_architecture(
            phase4_config, checkpoint, "resnet1d"
        )
        target = build_model(resolved, "resnet1d")
        load_pretrained_weights(target, checkpoint)

        self.assertEqual(
            resolved["models"]["resnet1d"],
            checkpoint_config["models"]["resnet1d"],
        )
        for source_parameter, target_parameter in zip(
            source.parameters(), target.parameters(), strict=True
        ):
            self.assertTrue(torch.equal(source_parameter, target_parameter))

    def test_normal_run_does_not_implicitly_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config = self._resume_config(temporary_directory)
            output = experiment_output_dir(config)
            output.mkdir(parents=True)
            torch.save({"epoch": 2}, output / "last.pt")

            with self.assertRaisesRegex(FileNotFoundError, "Missing pretrained checkpoint"):
                run_finetuning(config, resume=False)

    def test_resume_requires_existing_last_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            config = self._resume_config(temporary_directory)
            with self.assertRaisesRegex(
                FileNotFoundError, "--resume was requested, but last.pt does not exist"
            ):
                run_finetuning(config, resume=True)

    def test_resume_continues_next_epoch_and_preserves_history_and_best(self) -> None:
        class FakeDataset:
            def __init__(self) -> None:
                self.manifest = pd.DataFrame(
                    {
                        "record_id": [f"record_{index}" for index in range(4)],
                        "patient_id": [f"patient_{index}" for index in range(4)],
                        "dataset": ["cpsc2018"] * 4,
                        "tar_member": [f"member_{index}" for index in range(4)],
                    }
                )

            def __len__(self) -> int:
                return 4

        metrics = lambda score: {
            "loss": 0.4,
            "macro_f1": 0.5,
            "macro_auroc": score,
            "macro_auprc": 0.6,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            config = self._resume_config(temporary_directory)
            output = experiment_output_dir(config)
            output.mkdir(parents=True)
            model = nn.Linear(1, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            history = [
                {"epoch": 1, "train_loss": 0.9, **{f"val_{key}": value for key, value in metrics(0.8).items()}},
                {"epoch": 2, "train_loss": 0.8, **{f"val_{key}": value for key, value in metrics(0.7).items()}},
            ]
            best = checkpoint_payload(model, config, 1, metrics(0.8))
            last = checkpoint_payload(
                model, config, 2, metrics(0.7), optimizer=optimizer, history=history
            )
            torch.save(best, output / "best.pt")
            torch.save(last, output / "last.pt")
            write_history(history, output)
            indices = select_target_indices(4, 100, 42)
            with (output / "selected_target_train_samples.csv").open(
                "w", encoding="utf-8", newline=""
            ) as file:
                writer = csv.DictWriter(file, fieldnames=["target_train_index"])
                writer.writeheader()
                writer.writerows(
                    {"target_train_index": index} for index in indices
                )

            train_epochs: list[int] = []

            def fake_train(*args):
                train_epochs.append(len(train_epochs) + 3)
                return 0.5

            with (
                patch("src.training.phase4.make_target_dataset", return_value=FakeDataset()),
                patch("src.training.phase4.make_loader", return_value=object()),
                patch("src.training.phase4.build_model", return_value=nn.Linear(1, 1)),
                patch("src.training.phase4.train_one_epoch", side_effect=fake_train),
                patch(
                    "src.training.phase4.evaluate",
                    side_effect=[metrics(0.75), metrics(0.65)],
                ),
            ):
                run_finetuning(config, resume=True)

            resumed_history = json.loads(
                (output / "history.json").read_text(encoding="utf-8")
            )
            resumed_last = torch.load(
                output / "last.pt", map_location="cpu", weights_only=False
            )
            resumed_best = torch.load(
                output / "best.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(train_epochs, [3])
            self.assertEqual(resumed_history[:2], history)
            self.assertEqual([row["epoch"] for row in resumed_history], [1, 2, 3])
            self.assertEqual(resumed_last["epoch"], 3)
            self.assertIn("optimizer", resumed_last)
            self.assertIn("loader_generator_state", resumed_last)
            self.assertIn("random_state", resumed_last)
            self.assertEqual(resumed_best["epoch"], 1)
            self.assertEqual(resumed_best["val_metrics"]["macro_auroc"], 0.8)

    def test_optimizer_state_restore_and_legacy_checkpoint_compatibility(self) -> None:
        source = nn.Linear(2, 1)
        source_optimizer = torch.optim.AdamW(source.parameters(), lr=0.0123)
        loss = source(torch.ones(1, 2)).sum()
        loss.backward()
        source_optimizer.step()

        target = nn.Linear(2, 1)
        target_optimizer = torch.optim.AdamW(target.parameters(), lr=0.9)
        restored = restore_optimizer_state(
            {"optimizer": source_optimizer.state_dict()}, target_optimizer
        )
        self.assertTrue(restored)
        self.assertEqual(target_optimizer.param_groups[0]["lr"], 0.0123)
        self.assertTrue(target_optimizer.state)

        legacy_optimizer = torch.optim.AdamW(target.parameters(), lr=0.5)
        self.assertFalse(restore_optimizer_state({"epoch": 9}, legacy_optimizer))

    def test_resume_at_configured_maximum_does_not_retrain(self) -> None:
        metrics = {
            "loss": 0.4,
            "macro_f1": 0.5,
            "macro_auroc": 0.8,
            "macro_auprc": 0.6,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            config = self._resume_config(temporary_directory, epochs=1)
            output = experiment_output_dir(config)
            output.mkdir(parents=True)
            model = nn.Linear(1, 1)
            checkpoint = checkpoint_payload(model, config, 1, metrics)
            torch.save(checkpoint, output / "best.pt")
            torch.save(checkpoint, output / "last.pt")
            write_history(
                [
                    {
                        "epoch": 1,
                        "train_loss": 0.9,
                        **{f"val_{key}": value for key, value in metrics.items()},
                    }
                ],
                output,
            )

            with patch("src.training.phase4.train_one_epoch") as train:
                self.assertEqual(run_finetuning(config, resume=True), output)
            train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
