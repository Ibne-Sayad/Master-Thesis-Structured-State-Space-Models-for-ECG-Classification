"""Validation tests for the thesis result consolidation pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_thesis_results import table_frames  # noqa: E402
from thesis_results_common import (  # noqa: E402
    FIGURES_DIR,
    METRICS,
    OUTPUT_ROOT,
    TABLES_DIR,
    external_directions,
)


class ThesisResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frames = table_frames()

    def test_expected_table_counts(self) -> None:
        expected = {
            "master_results_long.csv": 392,
            "in_domain_results.csv": 31,
            "zero_shot_results.csv": 18,
            "fine_tuning_results.csv": 42,
            "adaptation_results.csv": 54,
            "adaptation_deltas.csv": 18,
            "hybrid_results.csv": 12,
            "tirex_zero_shot_results.csv": 6,
            "balanced_class_comparison.csv": 2,
        }
        self.assertEqual(set(self.frames), set(expected))
        for filename, row_count in expected.items():
            with self.subTest(filename=filename):
                self.assertEqual(len(self.frames[filename]), row_count)

    def test_master_long_is_unique_and_finite(self) -> None:
        master = self.frames["master_results_long.csv"]
        self.assertFalse(master.duplicated(["experiment_id", "metric"]).any())
        self.assertEqual(set(master["metric"]), set(METRICS))
        self.assertTrue(np.isfinite(master["metric_value"].to_numpy(dtype=float)).all())
        self.assertTrue(master["metric_value"].between(0.0, 1.0).all())

    def test_all_wide_metric_values_are_finite(self) -> None:
        for filename, frame in self.frames.items():
            metric_columns = [column for column in METRICS if column in frame.columns]
            if not metric_columns:
                continue
            with self.subTest(filename=filename):
                values = frame[metric_columns].to_numpy(dtype=float)
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue(((values >= 0.0) & (values <= 1.0)).all())

    def test_zero_shot_has_exactly_six_external_directions_per_model(self) -> None:
        zero = self.frames["zero_shot_results.csv"]
        expected = set(external_directions())
        self.assertFalse((zero["source_dataset"] == zero["target_dataset"]).any())
        self.assertEqual(set(zip(zero["source_dataset"], zero["target_dataset"])), expected)
        self.assertEqual(set(zero["model"]), {"gru", "mamba", "resnet1d"})
        for model, group in zero.groupby("model"):
            with self.subTest(model=model):
                self.assertEqual(len(group), 6)
                self.assertEqual(
                    set(zip(group["source_dataset"], group["target_dataset"])), expected
                )
        self.assertFalse(zero["artifact_path"].str.contains("dry_run", case=False).any())

    def test_adaptation_linkage_is_complete_and_correct(self) -> None:
        adaptation = self.frames["adaptation_results.csv"]
        expected = set(external_directions())
        self.assertEqual(set(adaptation["model"]), {"gru", "mamba", "resnet1d"})
        self.assertEqual(
            set(zip(adaptation["source_dataset"], adaptation["target_dataset"])), expected
        )
        for key, group in adaptation.groupby(["model", "source_dataset", "target_dataset"]):
            with self.subTest(link=key):
                percentages = group["fine_tuning_fraction"].astype(float).round().astype(int)
                self.assertEqual(set(percentages), {0, 10, 100})
                self.assertEqual(len(group), 3)
                labels = dict(zip(percentages, group["fine_tuning_label"]))
                self.assertEqual(labels[100], "100% target-data fine-tuning")
                self.assertIn("zero-shot", labels[0].lower())

    def test_adaptation_delta_rows_are_unique(self) -> None:
        deltas = self.frames["adaptation_deltas.csv"]
        key = ["model", "source_dataset", "target_dataset"]
        self.assertFalse(deltas.duplicated(key).any())
        self.assertEqual(len(deltas), 18)
        for column in ("artifact_path_0pct", "artifact_path_10pct", "artifact_path_100pct"):
            self.assertTrue(deltas[column].notna().all())

    def test_provenance_paths_exist_and_are_relative(self) -> None:
        for filename, frame in self.frames.items():
            path_columns = [column for column in frame.columns if column == "artifact_path" or column.endswith("_artifact_path")]
            for column in path_columns:
                for raw_path in frame[column].dropna().unique():
                    with self.subTest(filename=filename, column=column, path=raw_path):
                        path = Path(str(raw_path))
                        self.assertFalse(path.is_absolute())
                        self.assertTrue((PROJECT_ROOT / path).is_file())

    def test_output_isolation(self) -> None:
        output = OUTPUT_ROOT.resolve()
        self.assertEqual(output, (PROJECT_ROOT / "thesis_results").resolve())
        self.assertEqual(TABLES_DIR.resolve().parent, output)
        self.assertEqual(FIGURES_DIR.resolve().parent, output)
        for protected in (PROJECT_ROOT / "runs", PROJECT_ROOT / "results", PROJECT_ROOT / "data"):
            self.assertNotEqual(output, protected.resolve())
            self.assertNotIn(protected.resolve(), output.parents)

    def test_methodological_classifications(self) -> None:
        tirex = self.frames["tirex_zero_shot_results.csv"]
        self.assertEqual(len(tirex), 6)
        self.assertTrue(tirex["method_note"].str.contains("frozen", case=False).all())
        balanced = self.frames["balanced_class_comparison.csv"]
        self.assertEqual(set(balanced["comparison_method"]), {"standard_gru", "balanced_gru"})


if __name__ == "__main__":
    unittest.main()
