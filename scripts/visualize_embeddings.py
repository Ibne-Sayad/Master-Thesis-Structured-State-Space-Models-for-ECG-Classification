"""Create PCA and t-SNE figures from saved ECG latent embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


CLASS_NAMES = ["NORM", "MI", "STTC", "CD", "HYP", "OTHER"]
CLASS_COLORS = {
    "NORM": "#1f77b4",
    "MI": "#d62728",
    "STTC": "#2ca02c",
    "CD": "#9467bd",
    "HYP": "#ff7f0e",
    "OTHER": "#7f7f7f",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render PCA and t-SNE plots for ECG latent embeddings.")
    parser.add_argument("--embedding-dir", default="results/embeddings")
    parser.add_argument("--dataset", default="ptbxl")
    parser.add_argument("--models", nargs="+", default=["mamba", "resnet1d"], choices=["gru", "mamba", "resnet1d"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", default="results/figures")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--tsne-perplexity", type=float, default=30.0)
    parser.add_argument("--tsne-learning-rate", default="auto")
    parser.add_argument("--tsne-iterations", type=int, default=1000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-points", type=int, default=None, help="Optional deterministic subset for quick drafts.")
    return parser.parse_args()


def primary_labels(targets: np.ndarray, class_names: np.ndarray) -> np.ndarray:
    labels = []
    fallback = "OTHER" if "OTHER" in class_names else str(class_names[-1])
    for target in targets:
        active = np.flatnonzero(target > 0.5)
        labels.append(str(class_names[active[0]]) if len(active) else fallback)
    return np.asarray(labels)


def maybe_subset(
    embeddings: np.ndarray,
    targets: np.ndarray,
    max_points: int | None,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if max_points is None or len(embeddings) <= max_points:
        return embeddings, targets
    rng = np.random.default_rng(random_state)
    indices = np.sort(rng.choice(len(embeddings), size=max_points, replace=False))
    return embeddings[indices], targets[indices]


def run_pca(embeddings: np.ndarray, random_state: int) -> tuple[np.ndarray, tuple[str, str]]:
    reducer = PCA(n_components=2, random_state=random_state)
    coords = reducer.fit_transform(embeddings)
    explained = reducer.explained_variance_ratio_ * 100.0
    suffix = f"PC1 ({explained[0]:.1f}% var.)", f"PC2 ({explained[1]:.1f}% var.)"
    return coords, suffix


def run_tsne(
    embeddings: np.ndarray,
    perplexity: float,
    learning_rate: str | float,
    iterations: int,
    random_state: int,
) -> tuple[np.ndarray, tuple[str, str]]:
    effective_perplexity = min(perplexity, max(5.0, (len(embeddings) - 1) / 3.0))
    kwargs = {
        "n_components": 2,
        "perplexity": effective_perplexity,
        "learning_rate": learning_rate,
        "init": "pca",
        "random_state": random_state,
    }
    if "max_iter" in TSNE().get_params():
        kwargs["max_iter"] = iterations
    else:
        kwargs["n_iter"] = iterations
    reducer = TSNE(**kwargs)
    return reducer.fit_transform(embeddings), ("t-SNE 1", "t-SNE 2")


def plot_projection(
    coords: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    dataset: str,
    split: str,
    method: str,
    axis_labels: tuple[str, str],
    output_path: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    for class_name in CLASS_NAMES:
        mask = labels == class_name
        if not np.any(mask):
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=12,
            alpha=0.72,
            c=CLASS_COLORS[class_name],
            label=f"{class_name} (n={mask.sum()})",
            edgecolors="none",
            rasterized=True,
        )

    ax.set_title(f"{model_name.upper()} {method} latent embedding ({dataset}, {split})")
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.grid(True, linewidth=0.5, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True, fontsize=8, markerscale=1.4)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"wrote {output_path}")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    learning_rate: str | float
    try:
        learning_rate = float(args.tsne_learning_rate)
    except ValueError:
        learning_rate = args.tsne_learning_rate

    for model_name in args.models:
        embedding_path = Path(args.embedding_dir) / f"{args.dataset}_{model_name}_{args.split}_embeddings.npz"
        if not embedding_path.exists():
            raise FileNotFoundError(f"Missing embeddings file: {embedding_path}")

        data = np.load(embedding_path, allow_pickle=False)
        embeddings, targets = maybe_subset(
            data["embeddings"],
            data["targets"],
            args.max_points,
            args.random_state,
        )
        class_names = data["class_names"]
        labels = primary_labels(targets, class_names)
        scaled = StandardScaler().fit_transform(embeddings)

        pca_coords, pca_axis_labels = run_pca(scaled, args.random_state)
        plot_projection(
            pca_coords,
            labels,
            model_name,
            args.dataset,
            args.split,
            "PCA",
            pca_axis_labels,
            output_dir / f"{model_name}_pca.png",
            args.dpi,
        )

        tsne_coords, tsne_axis_labels = run_tsne(
            scaled,
            args.tsne_perplexity,
            learning_rate,
            args.tsne_iterations,
            args.random_state,
        )
        plot_projection(
            tsne_coords,
            labels,
            model_name,
            args.dataset,
            args.split,
            "t-SNE",
            tsne_axis_labels,
            output_dir / f"{model_name}_tsne.png",
            args.dpi,
        )


if __name__ == "__main__":
    main()
