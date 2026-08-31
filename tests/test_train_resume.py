"""Resume safety tests for the generic Phase 2 trainer and hybrid SLURM job."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from src.training.train import load_resume_state


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TrainResumeTests(unittest.TestCase):
    def _write_run(
        self,
        output_dir: Path,
        model: nn.Module,
        *,
        model_name: str = "gru_mamba",
        completed_epoch: int = 3,
        best_macro_auroc: float = 0.81,
    ) -> list[dict[str, float]]:
        history = [
            {
                "epoch": epoch,
                "train_loss": 1.0 / epoch,
                "val_macro_auroc": 0.5 + epoch / 10,
            }
            for epoch in range(1, completed_epoch + 1)
        ]
        torch.save(
            {
                "model": model.state_dict(),
                "model_name": model_name,
                "epoch": completed_epoch,
                "val_metrics": {"macro_auroc": 0.8},
            },
            output_dir / "last.pt",
        )
        torch.save(
            {
                "model": model.state_dict(),
                "model_name": model_name,
                "epoch": 2,
                "val_metrics": {"macro_auroc": best_macro_auroc},
            },
            output_dir / "best.pt",
        )
        (output_dir / "history.json").write_text(
            json.dumps(history), encoding="utf-8"
        )
        return history

    def test_resume_requires_last_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(FileNotFoundError, "last.pt does not exist"):
                load_resume_state(
                    Path(temporary),
                    "gru_mamba",
                    nn.Linear(2, 1),
                    torch.device("cpu"),
                )

    def test_resume_restores_model_history_start_epoch_and_best_score(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            source = nn.Linear(2, 1)
            with torch.no_grad():
                source.weight.fill_(2.5)
                source.bias.fill_(-0.5)
            history = self._write_run(output_dir, source)
            best_bytes = (output_dir / "best.pt").read_bytes()
            target = nn.Linear(2, 1)

            start_epoch, restored_history, best_score = load_resume_state(
                output_dir, "gru_mamba", target, torch.device("cpu")
            )

            self.assertEqual(start_epoch, 4)
            self.assertEqual(restored_history, history)
            self.assertEqual(best_score, 0.81)
            torch.testing.assert_close(target.weight, source.weight)
            torch.testing.assert_close(target.bias, source.bias)
            self.assertEqual((output_dir / "best.pt").read_bytes(), best_bytes)

    def test_resume_rejects_model_name_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            self._write_run(output_dir, nn.Linear(2, 1), model_name="mamba_gru")
            with self.assertRaisesRegex(ValueError, "does not match requested model"):
                load_resume_state(
                    output_dir,
                    "gru_mamba",
                    nn.Linear(2, 1),
                    torch.device("cpu"),
                )

    def test_resume_rejects_inconsistent_history(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            self._write_run(output_dir, nn.Linear(2, 1), completed_epoch=3)
            (output_dir / "history.json").write_text(
                json.dumps([{"epoch": 1}, {"epoch": 2}]), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "last.pt is epoch 3"):
                load_resume_state(
                    output_dir,
                    "gru_mamba",
                    nn.Linear(2, 1),
                    torch.device("cpu"),
                )

    def test_hybrid_slurm_wires_explicit_resume_flag_safely(self) -> None:
        script = (
            PROJECT_ROOT / "scripts" / "slurm" / "phase2_hybrid.slurm"
        ).read_text(encoding="utf-8")
        self.assertIn('RESUME="${RESUME:-false}"', script)
        self.assertIn('true|false)', script)
        self.assertIn('RESUME=true requires ${OUTPUT_DIR}/last.pt', script)
        self.assertIn('RESUME_ARGS+=(--resume)', script)
        self.assertIn('"${RESUME_ARGS[@]}"', script)


if __name__ == "__main__":
    unittest.main()
