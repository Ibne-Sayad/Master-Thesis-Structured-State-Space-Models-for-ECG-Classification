"""Tests for the external-only Phase 3 extension driver."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.run_phase3_extension_eval import (
    CHECKPOINTS,
    DATASETS,
    LEGACY_OUTPUT_ROOT,
    METRICS,
    MODELS,
    evaluation_plan,
    result_path,
    run_evaluation,
    validate_output_root,
    write_combined_summary,
)


class Phase3ExtensionTests(unittest.TestCase):
    def test_slurm_array_runs_one_cuda_evaluation_without_training(self) -> None:
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts/slurm/phase3_extension_eval.slurm"
        ).read_text(encoding="utf-8")
        self.assertIn("SLURM_ARRAY_TASK_ID", script)
        self.assertIn('--task-index "${TASK_INDEX}"', script)
        self.assertIn("--device cuda", script)
        self.assertIn("#SBATCH --time=01:00:00", script)
        self.assertNotIn("#SBATCH --mem", script)
        self.assertNotIn("src/training/train.py", script)

    def test_plan_has_exactly_six_external_directions_per_architecture(self) -> None:
        plan = evaluation_plan()
        self.assertEqual(len(plan), 30)
        self.assertEqual([item.index for item in plan], list(range(30)))
        for model in MODELS:
            model_plan = [item for item in plan if item.model == model]
            self.assertEqual(len(model_plan), 6)
            self.assertTrue(
                all(item.source_dataset != item.target_dataset for item in model_plan)
            )
            self.assertEqual(
                {(item.source_dataset, item.target_dataset) for item in model_plan},
                {
                    (source, target)
                    for source in DATASETS
                    for target in DATASETS
                    if source != target
                },
            )

    def test_checkpoint_mapping_uses_only_approved_source_best_files(self) -> None:
        for dataset in DATASETS:
            self.assertEqual(
                CHECKPOINTS["resnet1d"][dataset],
                Path("runs/phase2") / dataset / "resnet1d/best.pt",
            )
        for model in MODELS[1:]:
            for dataset in DATASETS:
                self.assertEqual(
                    CHECKPOINTS[model][dataset],
                    Path("runs/Phase 4.1/hybrids") / dataset / model / "best.pt",
                )
        self.assertTrue(
            all(
                path.name == "best.pt"
                for mapping in CHECKPOINTS.values()
                for path in mapping.values()
            )
        )

    def test_outputs_are_isolated_from_existing_phase3_results(self) -> None:
        with self.assertRaises(ValueError):
            validate_output_root(LEGACY_OUTPUT_ROOT)
        with self.assertRaises(ValueError):
            validate_output_root(LEGACY_OUTPUT_ROOT / "extension")

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = validate_output_root(Path(temporary_directory))
            paths = [result_path(root, item) for item in evaluation_plan()]
            self.assertEqual(len(set(paths)), 30)
            self.assertTrue(all(path.is_relative_to(root) for path in paths))
            self.assertFalse(
                any("phase3_cross_dataset/gru" in path.as_posix() for path in paths)
            )
            self.assertFalse(
                any("phase3_cross_dataset/mamba" in path.as_posix() for path in paths)
            )

    def test_valid_existing_result_is_skipped_without_subprocess(self) -> None:
        evaluation = evaluation_plan()[0]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = result_path(root, evaluation)
            path.parent.mkdir(parents=True)
            result = {
                "model": evaluation.model,
                "dataset": evaluation.target_dataset,
                "split": "test",
                "checkpoint": str(evaluation.checkpoint),
                **{f"test_{metric}": 0.5 for metric in METRICS},
            }
            path.write_text(json.dumps(result), encoding="utf-8")
            with patch("scripts.run_phase3_extension_eval.subprocess.run") as process:
                status = run_evaluation(
                    evaluation,
                    root,
                    "configs/ecg_3_datasets.yaml",
                    64,
                    "python",
                    "cuda",
                )
            self.assertEqual(status, "skipped")
            process.assert_not_called()

    def test_combined_summary_always_has_the_full_30_row_plan(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            summary = write_combined_summary(root, evaluation_plan())
            with summary.open("r", encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 30)
            self.assertEqual({row["status"] for row in rows}, {"missing"})
            self.assertEqual(
                len(
                    {
                        (row["model"], row["source_dataset"], row["target_dataset"])
                        for row in rows
                    }
                ),
                30,
            )


if __name__ == "__main__":
    unittest.main()
