from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.models.tirex_frozen import FrozenTiRexEmbedder, LinearMultilabelHead
from src.training.tirex_zero_shot import (
    DATASETS,
    EmbeddingChunkStore,
    evaluate_cross_dataset,
    evaluate_head,
    extract_dataset,
    load_config,
    preprocessing_metadata,
    require_complete_embedding,
    train_source_head,
)


class FakeOfficialEmbedding(nn.Module):
    def __init__(self, embedding_dim: int = 8) -> None:
        super().__init__()
        self.projection = nn.Linear(12, embedding_dim, bias=False)
        self.calls = 0

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.projection(signals.mean(dim=-1))


class SyntheticECGDataset(Dataset):
    def __init__(self, count: int = 7) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict:
        generator = torch.Generator().manual_seed(index)
        target = torch.zeros(6)
        target[index % 6] = 1.0
        target[(index + 2) % 6] = 1.0
        return {
            "signal": torch.randn(12, 1000, generator=generator),
            "target": target,
            "record_id": f"record-{index:03d}",
            "patient_id": f"patient-{index:03d}",
            "dataset": "ptbxl",
            "fs": 100,
        }


def base_metadata(config: dict, dataset: str, split: str, total: int) -> dict:
    return {
        "dataset": dataset,
        "split": split,
        "total_samples": total,
        "model_identifier": "NX-AI/TiRex",
        "model_path": "NX-AI/TiRex",
        "revision": "test-revision",
        "backend": "torch",
        "data_augmentation": False,
        "embedding_dim": None,
        "preprocessing": preprocessing_metadata(config),
        "manifest": "synthetic.csv",
        "ordering": "manifest_filtered_order_shuffle_false",
        "dtype": "float32",
    }


def write_embedding_split(
    root: Path,
    config: dict,
    dataset: str,
    split: str,
    embeddings: torch.Tensor,
    targets: torch.Tensor,
) -> Path:
    directory = root / "embeddings" / dataset / split
    store = EmbeddingChunkStore(
        directory,
        base_metadata(config, dataset, split, len(embeddings)),
        resume=False,
    )
    midpoint = max(1, len(embeddings) // 2)
    for start, end in ((0, midpoint), (midpoint, len(embeddings))):
        if start == end:
            continue
        store.append(
            start=start,
            embeddings=embeddings[start:end],
            targets=targets[start:end],
            record_ids=[f"{dataset}-{split}-r{i}" for i in range(start, end)],
            patient_ids=[f"{dataset}-{split}-p{i}" for i in range(start, end)],
        )
    store.mark_complete(len(embeddings))
    return directory


class TiRexConfigTests(unittest.TestCase):
    def test_config_and_exact_direction_matrix(self) -> None:
        config = load_config("configs/tirex_zero_shot_classification.yaml")
        directions = {(row["source"], row["target"]) for row in config["directions"]}
        expected = {(source, target) for source in DATASETS for target in DATASETS if source != target}
        self.assertEqual(directions, expected)
        self.assertEqual(len(config["directions"]), 6)
        self.assertEqual(config["experiment"]["seed"], 42)


class FrozenModelTests(unittest.TestCase):
    def test_backbone_is_permanently_frozen_and_head_shape_is_multilabel(self) -> None:
        official = FakeOfficialEmbedding(embedding_dim=9)
        embedder = FrozenTiRexEmbedder(embedding_model=official)
        embedder.train(True)
        embedder.assert_frozen()
        self.assertFalse(official.training)
        self.assertFalse(any(parameter.requires_grad for parameter in official.parameters()))
        embeddings = embedder(torch.randn(3, 12, 1000))
        self.assertEqual(tuple(embeddings.shape), (3, 9))
        self.assertFalse(embeddings.requires_grad)
        head = LinearMultilabelHead(embedder.infer_embedding_dim(torch.randn(12, 1000)), 6)
        self.assertEqual(tuple(head(embeddings).shape), (3, 6))
        self.assertEqual(sum(p.numel() for p in head.parameters()), 9 * 6 + 6)

    def test_optimizer_can_contain_only_head_parameters(self) -> None:
        official = FakeOfficialEmbedding(8)
        embedder = FrozenTiRexEmbedder(embedding_model=official)
        head = LinearMultilabelHead(8, 6)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertEqual(optimized, {id(p) for p in head.parameters()})
        self.assertTrue(all(id(p) not in optimized for p in embedder.parameters()))


class ChunkStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config("configs/tirex_zero_shot_classification.yaml")

    def test_chunking_order_resume_and_completed_chunks_not_recomputed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "embeddings" / "ptbxl" / "train"
            dataset = SyntheticECGDataset(7)
            official = FakeOfficialEmbedding(8)
            embedder = FrozenTiRexEmbedder(embedding_model=official)
            store = EmbeddingChunkStore(
                directory, base_metadata(self.config, "ptbxl", "train", 7), resume=False
            )
            result = extract_dataset(dataset, embedder, store, batch_size=2, chunk_size=3)
            self.assertEqual(result["chunks"], 3)
            _, paths = require_complete_embedding(directory)
            records = []
            for path in paths:
                records.extend(torch.load(path, weights_only=False)["record_ids"])
            self.assertEqual(records, [f"record-{i:03d}" for i in range(7)])
            calls = official.calls
            resumed = EmbeddingChunkStore(
                directory, base_metadata(self.config, "ptbxl", "train", 7), resume=True
            )
            again = extract_dataset(dataset, embedder, resumed, batch_size=2, chunk_size=3)
            self.assertEqual(again["status"], "already_complete")
            self.assertEqual(official.calls, calls)

    def test_resume_continues_after_last_atomic_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "partial"
            metadata = base_metadata(self.config, "ptbxl", "train", 7)
            store = EmbeddingChunkStore(directory, metadata, resume=False)
            store.append(
                start=0,
                embeddings=torch.randn(3, 8),
                targets=torch.zeros(3, 6),
                record_ids=["r0", "r1", "r2"],
                patient_ids=["p0", "p1", "p2"],
            )
            (directory / "chunks" / ".chunk_000001.pt.interrupted.tmp").write_bytes(b"partial")
            resumed = EmbeddingChunkStore(directory, metadata, resume=True)
            start, dimension = resumed.scan()
            self.assertEqual((start, dimension), (3, 8))
            official = FakeOfficialEmbedding(8)
            extract_dataset(
                SyntheticECGDataset(7),
                FrozenTiRexEmbedder(embedding_model=official),
                resumed,
                batch_size=2,
                chunk_size=3,
            )
            self.assertEqual(resumed.scan()[0], 7)
            self.assertEqual(official.calls, 2)

    def test_partial_store_requires_explicit_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "partial"
            metadata = base_metadata(self.config, "ptbxl", "train", 2)
            store = EmbeddingChunkStore(directory, metadata, resume=False)
            store.append(
                start=0,
                embeddings=torch.randn(1, 8),
                targets=torch.zeros(1, 6),
                record_ids=["r0"],
                patient_ids=["p0"],
            )
            with self.assertRaises(FileExistsError):
                EmbeddingChunkStore(directory, metadata, resume=False)


class HeadTrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config("configs/tirex_zero_shot_classification.yaml")
        self.config["head"]["batch_size"] = 4

    def make_data(self, root: Path) -> None:
        generator = torch.Generator().manual_seed(42)
        for dataset in DATASETS:
            for split, count in (("train", 16), ("val", 12), ("test", 12)):
                embeddings = torch.randn(count, 8, generator=generator)
                weights = torch.arange(1, 9, dtype=torch.float32)
                score = embeddings @ weights
                targets = torch.stack(
                    [(score > threshold).float() for threshold in (-5, -3, -1, 1, 3, 5)], dim=1
                )
                write_embedding_split(root, self.config, dataset, split, embeddings, targets)

    def test_bce_training_checkpoint_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_data(root)
            output = root / "heads" / "ptbxl"
            head, first = train_source_head(
                config=self.config,
                source="ptbxl",
                train_dir=root / "embeddings" / "ptbxl" / "train",
                val_dir=root / "embeddings" / "ptbxl" / "val",
                output_dir=output,
                device=torch.device("cpu"),
                resume=False,
                max_epochs=1,
            )
            self.assertEqual(first["epoch"], 1)
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "last.pt").is_file())
            self.assertEqual(tuple(head(torch.randn(2, 8)).shape), (2, 6))
            _, resumed = train_source_head(
                config=self.config,
                source="ptbxl",
                train_dir=root / "embeddings" / "ptbxl" / "train",
                val_dir=root / "embeddings" / "ptbxl" / "val",
                output_dir=output,
                device=torch.device("cpu"),
                resume=True,
                max_epochs=2,
            )
            last = torch.load(output / "last.pt", weights_only=False)
            self.assertEqual(last["epoch"], 2)
            self.assertIn(resumed["epoch"], (1, 2))
            self.assertEqual(len(json.loads((output / "history.json").read_text())), 2)

    def test_metric_compatibility_and_target_test_only_guard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_data(root)
            head, checkpoint = train_source_head(
                config=self.config,
                source="ptbxl",
                train_dir=root / "embeddings" / "ptbxl" / "train",
                val_dir=root / "embeddings" / "ptbxl" / "val",
                output_dir=root / "heads" / "ptbxl",
                device=torch.device("cpu"),
                resume=False,
                max_epochs=1,
            )
            result = evaluate_cross_dataset(
                config=self.config,
                source="ptbxl",
                target="cpsc2018",
                head=head,
                checkpoint=checkpoint,
                target_dir=root / "embeddings" / "cpsc2018" / "test",
                output_dir=root / "evaluations" / "ptbxl_to_cpsc2018",
                device=torch.device("cpu"),
            )
            for key in ("test_macro_f1", "test_micro_f1", "test_macro_auroc", "test_macro_auprc"):
                self.assertIn(key, result)
            self.assertFalse(result["target_adaptation"])
            with self.assertRaises(ValueError):
                evaluate_cross_dataset(
                    config=self.config,
                    source="ptbxl",
                    target="cpsc2018",
                    head=head,
                    checkpoint=checkpoint,
                    target_dir=root / "embeddings" / "cpsc2018" / "train",
                    output_dir=root / "invalid",
                    device=torch.device("cpu"),
                )

    def test_evaluate_head_uses_existing_multilabel_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_data(root)
            _, chunks = require_complete_embedding(root / "embeddings" / "ptbxl" / "test")
            metrics = evaluate_head(
                LinearMultilabelHead(8, 6),
                chunks,
                batch_size=4,
                device=torch.device("cpu"),
                threshold=0.5,
            )
            self.assertEqual(
                set(metrics), {"macro_f1", "micro_f1", "macro_auroc", "macro_auprc", "loss"}
            )


if __name__ == "__main__":
    unittest.main()
