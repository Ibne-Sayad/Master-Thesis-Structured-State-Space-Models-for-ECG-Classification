"""Tests for the parameterized Phase 4 HPC support layer."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import yaml

from scripts.run_phase4_batch import load_experiments
from scripts.phase4_hpc import (
    migrate_legacy_metadata,
    output_root_from_template,
    resolve_checkpoint,
    runtime_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Phase4HpcTests(unittest.TestCase):
    def test_checkpoint_registry_resolves_model_and_source(self) -> None:
        registry = PROJECT_ROOT / "configs" / "phase4_checkpoints.yaml"
        self.assertEqual(
            resolve_checkpoint(registry, "mamba", "ptbxl"),
            "results/architecture_search/ptbxl/mamba_d128_l6/best.pt",
        )
        self.assertEqual(
            resolve_checkpoint(registry, "gru", "cpsc2018"),
            "results/architecture_search/cpsc2018/gru_h128_l3/best.pt",
        )
        expected = {
            "ptbxl": "runs/phase2/ptbxl/resnet1d/best.pt",
            "cpsc2018": "runs/phase2/cpsc2018/resnet1d/best.pt",
            "chapman_shaoxing": "runs/phase2/chapman_shaoxing/resnet1d/best.pt",
        }
        for source, checkpoint in expected.items():
            with self.subTest(source=source):
                self.assertEqual(
                    resolve_checkpoint(registry, "resnet1d", source), checkpoint
                )

    def test_resnet1d_single_experiment_batch_manifests_are_accepted(self) -> None:
        batch_directory = PROJECT_ROOT / "configs" / "phase4_batches"
        paths = sorted(batch_directory.glob("resnet1d_*percent.yaml"))
        accepted_datasets = frozenset(
            {"ptbxl", "cpsc2018", "chapman_shaoxing"}
        )

        self.assertEqual(len(paths), 12)
        experiments = []
        for path in paths:
            loaded = load_experiments(path, accepted_datasets)
            self.assertEqual(len(loaded), 1, path.name)
            experiments.extend(loaded)

        identities = {
            (
                experiment["model"],
                experiment["source"],
                experiment["target"],
                experiment["fraction"],
                experiment["seed"],
            )
            for experiment in experiments
        }
        self.assertEqual(len(identities), 12)
        self.assertEqual({item[0] for item in identities}, {"resnet1d"})
        self.assertEqual({item[3] for item in identities}, {10, 100})
        self.assertEqual({item[4] for item in identities}, {42})

    def test_runtime_config_overrides_every_experiment_dimension(self) -> None:
        template = PROJECT_ROOT / "configs" / "phase4_finetune.yaml"
        result = runtime_config(
            template,
            model="gru",
            source="cpsc2018",
            target="ptbxl",
            fraction=25,
            seed=7,
            checkpoint="checkpoints/source.pt",
        )
        self.assertEqual(
            result["phase4"],
            {
                "mode": "finetune",
                "model": "gru",
                "source_dataset": "cpsc2018",
                "target_dataset": "ptbxl",
                "pretrained_checkpoint": "checkpoints/source.pt",
                "target_fraction": 25,
                "random_seed": 7,
                "output_root": "runs/phase4",
            },
        )
        self.assertEqual(output_root_from_template(template), "runs/phase4")

    def test_legacy_split_metadata_becomes_fraction_neutral(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "metadata.json"
            path.write_text(
                json.dumps(
                    {
                        "source_dataset": "ptbxl",
                        "target_dataset": "cpsc2018",
                        "fraction": 10,
                        "subset_size": 10,
                        "total_training_size": 100,
                        "random_seed": 42,
                        "split": "train",
                        "available_subset_sizes": {
                            "1": 1,
                            "5": 5,
                            "10": 10,
                            "25": 25,
                            "100": 100,
                        },
                    }
                ),
                encoding="utf-8",
            )
            metadata = migrate_legacy_metadata(path)
            self.assertNotIn("fraction", metadata)
            self.assertNotIn("subset_size", metadata)
            self.assertIn("schema_note", metadata)
            self.assertEqual(
                yaml.safe_load(path.read_text(encoding="utf-8"))[
                    "available_subset_sizes"
                ]["25"],
                25,
            )


if __name__ == "__main__":
    unittest.main()
