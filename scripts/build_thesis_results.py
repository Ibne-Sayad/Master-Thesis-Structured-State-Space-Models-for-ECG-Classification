"""Build traceable thesis analysis tables from saved TEST result artifacts."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.thesis_results_common import (  # noqa: E402
    BASE_MODEL_ORDER,
    DATASET_ORDER,
    HYBRID_MODEL_ORDER,
    METRICS,
    PROJECT_ROOT,
    TABLES_DIR,
    ensure_output_directories,
    external_directions,
    metric_values,
    read_json,
    relative_artifact_path,
    require_unique,
)


WIDE_COLUMNS = (
    "experiment_id",
    "experiment_group",
    "phase",
    "evaluation_regime",
    "model",
    "model_variant",
    "dataset",
    "source_dataset",
    "target_dataset",
    "fine_tuning_fraction",
    "fine_tuning_label",
    "seed",
    "split",
    *METRICS,
    "best_epoch",
    "checkpoint",
    "artifact_path",
    "method_note",
)


def result_row(
    *,
    artifact: Path,
    document: dict[str, Any],
    experiment_group: str,
    phase: str,
    evaluation_regime: str,
    model: str,
    model_variant: str,
    dataset: str,
    source_dataset: str,
    target_dataset: str,
    fraction: int | None = None,
    fraction_label: str = "",
    seed: int | None = None,
    checkpoint: str = "",
    method_note: str = "",
) -> dict[str, object]:
    metrics = metric_values(document)
    if document.get("split", "test") != "test":
        raise ValueError(f"Non-TEST result is not allowed: {artifact}")
    identity = ":".join(
        str(value)
        for value in (
            experiment_group,
            model,
            source_dataset,
            target_dataset,
            fraction if fraction is not None else "na",
        )
    )
    return {
        "experiment_id": identity,
        "experiment_group": experiment_group,
        "phase": phase,
        "evaluation_regime": evaluation_regime,
        "model": model,
        "model_variant": model_variant,
        "dataset": dataset,
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "fine_tuning_fraction": fraction,
        "fine_tuning_label": fraction_label,
        "seed": seed,
        "split": "test",
        **metrics,
        "best_epoch": document.get("best_epoch", document.get("checkpoint_epoch")),
        "checkpoint": checkpoint,
        "artifact_path": relative_artifact_path(artifact),
        "method_note": method_note,
    }


def load_phase2_in_domain() -> list[dict[str, object]]:
    rows = []
    root = PROJECT_ROOT / "runs/phase2"
    for artifact in sorted(root.glob("*/*/test_metrics.json")):
        dataset = artifact.parents[1].name
        model = artifact.parent.name
        if dataset not in DATASET_ORDER:
            continue
        document = read_json(artifact)
        if document.get("dataset") not in {None, dataset} or document.get("model") not in {None, model}:
            raise ValueError(f"Phase 2 identity mismatch: {artifact}")
        checkpoint_path = artifact.parent / "best.pt"
        checkpoint = relative_artifact_path(checkpoint_path) if checkpoint_path.is_file() else ""
        rows.append(
            result_row(
                artifact=artifact,
                document=document,
                experiment_group="phase2_in_domain",
                phase="Phase 2",
                evaluation_regime="in_domain",
                model=model,
                model_variant="phase2_default_architecture",
                dataset=dataset,
                source_dataset=dataset,
                target_dataset=dataset,
                checkpoint=checkpoint,
                method_note="Trained from scratch on the matching dataset.",
            )
        )
    return rows


def load_hybrids() -> list[dict[str, object]]:
    rows = []
    root = PROJECT_ROOT / "runs/Phase 4.1/hybrids"
    for artifact in sorted(root.glob("*/*/test_metrics.json")):
        dataset = artifact.parents[1].name
        model = artifact.parent.name
        if dataset not in DATASET_ORDER or model not in HYBRID_MODEL_ORDER:
            continue
        document = read_json(artifact)
        if document.get("dataset") != dataset or document.get("model") != model:
            raise ValueError(f"Hybrid identity mismatch: {artifact}")
        rows.append(
            result_row(
                artifact=artifact,
                document=document,
                experiment_group="hybrid_in_domain",
                phase="Phase 2 extension",
                evaluation_regime="in_domain",
                model=model,
                model_variant="hybrid_default_architecture",
                dataset=dataset,
                source_dataset=dataset,
                target_dataset=dataset,
                checkpoint=relative_artifact_path(artifact.parent / "best.pt"),
                method_note="Hybrid trained from scratch on the matching dataset.",
            )
        )
    return rows


def _transfer_from_stem(stem: str, prefix: str) -> tuple[str, str]:
    transfer = stem.removeprefix(prefix)
    source, target = transfer.split("_to_", maxsplit=1)
    return source, target


def load_zero_shot() -> list[dict[str, object]]:
    rows = []
    phase3_root = PROJECT_ROOT / "results/phase3_cross_dataset"
    for model in ("gru", "mamba"):
        for artifact in sorted((phase3_root / model).glob("*.json")):
            source, target = _transfer_from_stem(artifact.stem, f"{model}_")
            if source == target:
                continue
            if (source, target) not in external_directions():
                raise ValueError(f"Unexpected Phase 3 direction: {artifact}")
            document = read_json(artifact)
            if document.get("model") != model or document.get("dataset") != target:
                raise ValueError(f"Phase 3 identity mismatch: {artifact}")
            rows.append(
                result_row(
                    artifact=artifact,
                    document=document,
                    experiment_group="phase3_zero_shot",
                    phase="Phase 3",
                    evaluation_regime="zero_shot",
                    model=model,
                    model_variant="architecture_selected_transfer_model",
                    dataset=target,
                    source_dataset=source,
                    target_dataset=target,
                    fraction=0,
                    fraction_label="Zero-shot (0% target data)",
                    checkpoint=str(document.get("checkpoint", "")),
                    method_note="Architecture-selected source checkpoint; no target adaptation.",
                )
            )

    resnet_root = PROJECT_ROOT / "runs/Phase 4.1/phase3_zero_shot/resnet1d"
    for artifact in sorted(resnet_root.glob("*.json")):
        source, target = _transfer_from_stem(artifact.stem, "resnet1d_")
        if source == target or (source, target) not in external_directions():
            raise ValueError(f"Unexpected ResNet1D Phase 3 direction: {artifact}")
        document = read_json(artifact)
        if document.get("model") != "resnet1d" or document.get("dataset") != target:
            raise ValueError(f"ResNet1D Phase 3 identity mismatch: {artifact}")
        rows.append(
            result_row(
                artifact=artifact,
                document=document,
                experiment_group="phase3_zero_shot",
                phase="Phase 3 extension",
                evaluation_regime="zero_shot",
                model="resnet1d",
                model_variant="phase2_source_checkpoint",
                dataset=target,
                source_dataset=source,
                target_dataset=target,
                fraction=0,
                fraction_label="Zero-shot (0% target data)",
                checkpoint=str(document.get("checkpoint", "")),
                method_note="Phase 2 source checkpoint; no target adaptation.",
            )
        )
    require_unique(rows, ("model", "source_dataset", "target_dataset"), "zero-shot result")
    return rows


def load_fine_tuning() -> list[dict[str, object]]:
    rows = []
    roots = (
        PROJECT_ROOT / "runs/phase4",
        PROJECT_ROOT / "runs/Phase 4.1/resnet1d_phase4",
    )
    for root in roots:
        for artifact in sorted(root.glob("*_to_*/*/frac_*/seed_42/test_metrics.json")):
            document = read_json(artifact)
            source = str(document["source_dataset"])
            target = str(document["target_dataset"])
            model = str(document["model"])
            fraction = int(float(document["target_fraction"]))
            if model not in BASE_MODEL_ORDER or (source, target) not in external_directions():
                raise ValueError(f"Unexpected Phase 4 result: {artifact}")
            if fraction == 100:
                fraction_label = "100% target-data fine-tuning"
            else:
                fraction_label = f"{fraction}% target-data fine-tuning"
            variant = (
                "architecture_selected_transfer_model"
                if model in {"gru", "mamba"}
                else "phase2_source_checkpoint"
            )
            rows.append(
                result_row(
                    artifact=artifact,
                    document=document,
                    experiment_group="phase4_fine_tuning",
                    phase="Phase 4",
                    evaluation_regime="fine_tuning",
                    model=model,
                    model_variant=variant,
                    dataset=target,
                    source_dataset=source,
                    target_dataset=target,
                    fraction=fraction,
                    fraction_label=fraction_label,
                    seed=int(document["random_seed"]),
                    checkpoint=str(document.get("pretrained_checkpoint", "")),
                    method_note="Source checkpoint fine-tuned using target training data.",
                )
            )
    require_unique(
        rows,
        ("model", "source_dataset", "target_dataset", "fine_tuning_fraction", "seed"),
        "fine-tuning result",
    )
    return rows


def load_tirex() -> list[dict[str, object]]:
    rows = []
    root = PROJECT_ROOT / "runs/Phase 4.1/tirex/evaluations"
    for artifact in sorted(root.glob("*_to_*/test_metrics.json")):
        document = read_json(artifact)
        source = str(document["source_dataset"])
        target = str(document["target_dataset"])
        if (source, target) not in external_directions():
            raise ValueError(f"Unexpected TiRex direction: {artifact}")
        if document.get("backbone_frozen") is not True or document.get("target_adaptation") is not False:
            raise ValueError(f"TiRex is not frozen zero-shot: {artifact}")
        head_path = PROJECT_ROOT / "runs/Phase 4.1/tirex/heads" / source / "best.pt"
        rows.append(
            result_row(
                artifact=artifact,
                document=document,
                experiment_group="tirex_zero_shot",
                phase="TiRex extension",
                evaluation_regime="zero_shot",
                model="tirex",
                model_variant="frozen_tirex_source_linear_probe",
                dataset=target,
                source_dataset=source,
                target_dataset=target,
                fraction=0,
                fraction_label="Zero-shot (0% target data)",
                checkpoint=relative_artifact_path(head_path),
                method_note="Frozen TiRex backbone with source-trained linear probe; no target adaptation.",
            )
        )
    require_unique(rows, ("source_dataset", "target_dataset"), "TiRex result")
    return rows


def load_balanced() -> list[dict[str, object]]:
    artifact = PROJECT_ROOT / "runs/Phase 4.1/balanced_class/ptbxl/gru/test_metrics.json"
    document = read_json(artifact)
    if document.get("model") != "gru" or document.get("dataset") != "ptbxl":
        raise ValueError("Balanced-class identity mismatch")
    return [
        result_row(
            artifact=artifact,
            document=document,
            experiment_group="balanced_class",
            phase="Balanced-class extension",
            evaluation_regime="in_domain_balanced",
            model="gru",
            model_variant="phase2_default_gru_weighted_sampling",
            dataset="ptbxl",
            source_dataset="ptbxl",
            target_dataset="ptbxl",
            seed=42,
            checkpoint=relative_artifact_path(artifact.parent / "best.pt"),
            method_note="Multilabel weighted random sampling; natural validation and TEST sets.",
        )
    ]


def build_wide_results() -> pd.DataFrame:
    rows = [
        *load_phase2_in_domain(),
        *load_hybrids(),
        *load_zero_shot(),
        *load_fine_tuning(),
        *load_tirex(),
        *load_balanced(),
    ]
    require_unique(rows, ("experiment_id", "artifact_path"), "master result")
    frame = pd.DataFrame(rows, columns=WIDE_COLUMNS)
    for metric in METRICS:
        if not pd.api.types.is_numeric_dtype(frame[metric]) or not frame[metric].map(pd.notna).all():
            raise ValueError(f"Invalid metric column: {metric}")
    return frame


def build_adaptation_results(
    zero_shot: pd.DataFrame, fine_tuning: pd.DataFrame
) -> pd.DataFrame:
    zero = zero_shot[zero_shot["model"].isin(BASE_MODEL_ORDER)].copy()
    tuned = fine_tuning[fine_tuning["fine_tuning_fraction"].isin((10, 100))].copy()
    columns = list(WIDE_COLUMNS)
    adaptation = pd.concat([zero[columns], tuned[columns]], ignore_index=True)
    expected = {
        (model, source, target, fraction)
        for model in BASE_MODEL_ORDER
        for source, target in external_directions()
        for fraction in (0, 10, 100)
    }
    actual = {
        (row.model, row.source_dataset, row.target_dataset, int(row.fine_tuning_fraction))
        for row in adaptation.itertuples()
    }
    if actual != expected:
        raise ValueError(f"Adaptation linkage mismatch; missing={expected - actual}, extra={actual - expected}")
    return adaptation.sort_values(
        ["source_dataset", "target_dataset", "model", "fine_tuning_fraction"]
    ).reset_index(drop=True)


def build_adaptation_deltas(adaptation: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, source, target), group in adaptation.groupby(
        ["model", "source_dataset", "target_dataset"], sort=False
    ):
        by_fraction = group.set_index("fine_tuning_fraction")
        row: dict[str, object] = {
            "model": model,
            "source_dataset": source,
            "target_dataset": target,
            "artifact_path_0pct": by_fraction.loc[0, "artifact_path"],
            "artifact_path_10pct": by_fraction.loc[10, "artifact_path"],
            "artifact_path_100pct": by_fraction.loc[100, "artifact_path"],
        }
        for metric in METRICS:
            zero = float(by_fraction.loc[0, metric])
            ten = float(by_fraction.loc[10, metric])
            hundred = float(by_fraction.loc[100, metric])
            row.update(
                {
                    f"{metric}_0pct": zero,
                    f"{metric}_10pct": ten,
                    f"{metric}_100pct": hundred,
                    f"{metric}_delta_0_to_10": ten - zero,
                    f"{metric}_delta_10_to_100": hundred - ten,
                    f"{metric}_delta_0_to_100": hundred - zero,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["source_dataset", "target_dataset", "model"]
    ).reset_index(drop=True)


def build_balanced_comparison(wide: pd.DataFrame) -> pd.DataFrame:
    baseline = wide[
        (wide["experiment_group"] == "phase2_in_domain")
        & (wide["model"] == "gru")
        & (wide["dataset"] == "ptbxl")
    ].copy()
    balanced = wide[wide["experiment_group"] == "balanced_class"].copy()
    if len(baseline) != 1 or len(balanced) != 1:
        raise ValueError("Expected one standard and one balanced PTB-XL GRU result")
    baseline["comparison_method"] = "standard_gru"
    balanced["comparison_method"] = "balanced_gru"
    return pd.concat([baseline, balanced], ignore_index=True)


def table_frames() -> dict[str, pd.DataFrame]:
    wide = build_wide_results()
    in_domain = wide[wide["evaluation_regime"] == "in_domain"].copy()
    zero_shot = wide[wide["experiment_group"] == "phase3_zero_shot"].copy()
    fine_tuning = wide[wide["experiment_group"] == "phase4_fine_tuning"].copy()
    hybrids = wide[wide["experiment_group"] == "hybrid_in_domain"].copy()
    tirex = wide[wide["experiment_group"] == "tirex_zero_shot"].copy()
    adaptation = build_adaptation_results(zero_shot, fine_tuning)
    deltas = build_adaptation_deltas(adaptation)
    balanced = build_balanced_comparison(wide)

    id_columns = [column for column in WIDE_COLUMNS if column not in METRICS]
    master_long = wide.melt(
        id_vars=id_columns,
        value_vars=list(METRICS),
        var_name="metric",
        value_name="metric_value",
    )
    return {
        "master_results_long.csv": master_long,
        "in_domain_results.csv": in_domain,
        "zero_shot_results.csv": zero_shot,
        "fine_tuning_results.csv": fine_tuning,
        "adaptation_results.csv": adaptation,
        "adaptation_deltas.csv": deltas,
        "hybrid_results.csv": hybrids,
        "tirex_zero_shot_results.csv": tirex,
        "balanced_class_comparison.csv": balanced,
    }


def write_tables() -> dict[str, Path]:
    ensure_output_directories()
    outputs = {}
    for filename, frame in table_frames().items():
        path = TABLES_DIR / filename
        frame.to_csv(path, index=False, float_format="%.15g")
        outputs[filename] = path
        print(f"wrote {path.relative_to(PROJECT_ROOT)} rows={len(frame)}")
    return outputs


def main() -> None:
    write_tables()


if __name__ == "__main__":
    main()
