"""Lightweight tests for Phase 4 infrastructure."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import torch

from src.training.phase4 import (
    LABEL_EFFICIENCY_FRACTIONS,
    checkpoint_state_dict,
    config_with_checkpoint_architecture,
    experiment_output_dir,
    load_pretrained_weights,
    nested_target_indices,
    save_nested_subset_manifests,
    select_target_indices,
    split_output_dir,
    target_master_permutation,
)
from src.training.train import build_model


class Phase4InfrastructureTests(unittest.TestCase):
    def test_subset_selection_is_reproducible_and_unique(self) -> None:
        first = select_target_indices(1000, 10, 42)
        second = select_target_indices(1000, 10, 42)
        other_seed = select_target_indices(1000, 10, 43)

        self.assertEqual(first, second)
        self.assertNotEqual(first, other_seed)
        self.assertEqual(len(first), 100)
        self.assertEqual(len(set(first)), 100)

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


if __name__ == "__main__":
    unittest.main()
