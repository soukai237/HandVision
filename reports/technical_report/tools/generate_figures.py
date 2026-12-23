"""Génère les figures du rapport technique à partir des données réelles du projet.

Toutes les figures sont construites à partir du dataset, des matrices de
caractéristiques, des résultats d'évaluation et des captures existants.
Aucune image n'est simulée ni fabriquée.

Usage (depuis la racine du projet) :
    python reports/technical_report/tools/generate_figures.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.feature import hog  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REPORT = Path(__file__).resolve().parents[1]
FIG = REPORT / "figures"
DATASET = ROOT / "dataset"
CLASSES = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]
GESTURE_LABELS = {
    "fist": "Poing\n(fist)",
    "one_finger": "Index\n(one_finger)",
    "two_fingers": "Deux doigts\n(two_fingers)",
    "open_hand": "Main ouverte\n(open_hand)",
    "thumbs_up": "Pouce\n(thumbs_up)",
}
PARTS = ["participant_01", "participant_02", "participant_03"]
SESSIONS = ["s01", "s02"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load_mask(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert image is not None, f"Image illisible : {path}"
    return (image > 0).astype(np.uint8)


def ensure_dirs() -> None:
    for sub in ("dataset", "results", "application", "pipeline", "architecture"):
        (FIG / sub).mkdir(parents=True, exist_ok=True)


def copy_existing_images() -> None:
    results = ROOT / "results"
    mapping = {
        "figures": "results",
        "confusion_matrices": "results",
    }
    for folder in mapping:
        for name in (
            "comparison_metrics.png",
            "comparison_inference_time.png",
            "misclassified_M1.png",
            "misclassified_M2.png",
            "misclassified_M3.png",
            "misclassified_M4.png",
            "confusion_matrix_M1.png",
            "confusion_matrix_M2.png",
            "confusion_matrix_M3.png",
            "confusion_matrix_M4.png",
        ):
            src = results / folder / name
            if src.is_file():
                shutil.copy2(src, FIG / "results" / name)
    for src in sorted((ROOT / "screenshots").glob("pipeline_*.png")):
        shutil.copy2(src, FIG / "pipeline" / src.name)
    for src in sorted((ROOT / "screenshots").glob("app_*.png")):
        shutil.copy2(src, FIG / "application" / src.name)


def dataset_examples() -> None:
    fig, axes = plt.subplots(5, 6, figsize=(7.04, 6.25))
    columns = []
    for part in PARTS:
        for session in SESSIONS:
            columns.append((part, session))
    for row, gesture in enumerate(CLASSES):
        for col, (part, session) in enumerate(columns):
            files = sorted(
                p for p in (DATASET / part / gesture).glob(f"{session}_*.png")
            )
            ax = axes[row, col]
            if files:
                image = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE)
                ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#bbbbbb")
                spine.set_linewidth(0.6)
            if row == 0:
                part_short = part.replace("participant_", "P")
                ax.set_title(f"{part_short} – {session}", fontsize=8, pad=4)
        axes[row, 0].set_ylabel(GESTURE_LABELS[gesture], rotation=0, labelpad=42, fontsize=8)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)
    fig.savefig(FIG / "dataset" / "dataset_examples.png")
    plt.close(fig)


def dataset_fill_ratios() -> None:
    values: list[np.ndarray] = []
    for gesture in CLASSES:
        current = []
        for part in PARTS:
            for path in sorted((DATASET / part / gesture).glob("*.png")):
                current.append(float(load_mask(path).mean() * 100.0))
        values.append(np.asarray(current))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    box = ax.boxplot(
        values,
        patch_artist=True,
        showmeans=True,
        widths=0.55,
        medianprops={"color": "#222222", "linewidth": 1.2},
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#222222", "markersize": 4},
        flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": "#777777", "markeredgecolor": "none", "alpha": 0.5},
    )
    palette = ["#d9e6f2", "#fbe3c8", "#d8ecd4", "#e5d9f0", "#f7d9d9"]
    for patch, color in zip(box["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_edgecolor("#444444")
        patch.set_linewidth(0.8)
    rng = np.random.default_rng(0)
    for index, vals in enumerate(values, start=1):
        jitter = rng.uniform(-0.12, 0.12, size=vals.size)
        ax.scatter(np.full(vals.size, index) + jitter, vals, s=3, color="#555555", alpha=0.22, linewidths=0)
        ax.text(
            index,
            vals.max() + 2.6,
            f"{vals.mean():.1f} %\n± {vals.std():.1f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
        )
    ax.set_xticks(range(1, 6), [GESTURE_LABELS[g] for g in CLASSES])
    ax.set_ylabel("Taux de remplissage (%)")
    ax.set_ylim(20, 86)
    ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "dataset" / "fill_ratios.png")
    plt.close(fig)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    intersection = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return intersection / union if union else 0.0


def nearest_neighbor_iou() -> None:
    train_items = [
        (gesture, load_mask(path))
        for part in PARTS[:2]
        for gesture in CLASSES
        for path in sorted((DATASET / part / gesture).glob("*.png"))
    ]
    test_items = [
        (gesture, load_mask(path))
        for part in PARTS[2:]
        for gesture in CLASSES
        for path in sorted((DATASET / part / gesture).glob("*.png"))
    ]
    nn_any_list, nn_same_list = [], []
    for test_gesture, test_mask in test_items:
        best_any = 0.0
        best_same = 0.0
        for train_gesture, train_mask in train_items:
            value = _iou(test_mask, train_mask)
            if value > best_any:
                best_any = value
            if test_gesture == train_gesture and value > best_same:
                best_same = value
        nn_any_list.append(best_any)
        nn_same_list.append(best_same)
    nn_any = np.asarray(nn_any_list, dtype=np.float64)
    nn_same = np.asarray(nn_same_list, dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.05))
    ax = axes[0]
    ax.hist(nn_any, bins=np.arange(0.60, 0.96, 0.02), color="#4c78a8", edgecolor="white", linewidth=0.6)
    ax.axvline(0.90, color="#e07b00", linestyle="--", linewidth=1.0, label="Seuil 0,90")
    ax.axvline(0.95, color="#b3261e", linestyle=":", linewidth=1.3, label="Seuil 0,95")
    ax.set_xlabel("IoU maximal avec l'ensemble d'entraînement")
    ax.set_ylabel("Nombre d'images de test")
    ax.set_title("(a) Voisin le plus proche (toutes classes)")
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    ax.set_ylim(0, 46)

    ax = axes[1]
    same_means, same_max, maxima_per_class = [], [], []
    for gesture in CLASSES:
        indices = [i for i, name in enumerate([c for c in CLASSES for _ in range(50)]) if name == gesture]
        vals = nn_same[indices]
        same_means.append(vals.mean())
        maxima_per_class.append(vals.max())
    x = np.arange(len(CLASSES))
    width = 0.36
    bars1 = ax.bar(x - width / 2, same_means, width, color="#72b7b2", label="Moyenne", edgecolor="white")
    bars2 = ax.bar(x + width / 2, maxima_per_class, width, color="#f2a541", label="Maximum", edgecolor="white")
    for bars, fmt in ((bars1, "{:.3f}"), (bars2, "{:.3f}")):
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                fmt.format(bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=6.8,
            )
    ax.axhline(0.95, color="#b3261e", linestyle=":", linewidth=1.0, label="Seuil 0,95")
    ax.set_xticks(x, ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"], rotation=18, ha="right")
    ax.set_ylim(0.55, 1.04)
    ax.set_ylabel("IoU avec l'image de même classe")
    ax.set_title("(b) Voisin le plus proche de même classe")
    ax.legend(loc="lower right", frameon=False, fontsize=7, ncol=1)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "dataset" / "nearest_neighbor_iou.png")
    plt.close(fig)


def hog_examples() -> None:
    fig, axes = plt.subplots(5, 2, figsize=(4.6, 9.4))
    for row, gesture in enumerate(CLASSES):
        files = sorted((DATASET / "participant_01" / gesture).glob("s01_*.png"))
        image = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        _, hog_image = hog(
            image.astype(np.float64) / 255.0,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            visualize=True,
        )
        ax = axes[row, 0]
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(gesture, rotation=90, fontsize=8)
        ax2 = axes[row, 1]
        ax2.imshow(hog_image, cmap="gray", interpolation="nearest")
        ax2.set_xticks([])
        ax2.set_yticks([])
        if row == 0:
            ax.set_title("Silhouette 64 × 64", fontsize=8.5)
            ax2.set_title("Image HOG", fontsize=8.5)
        for a in (ax, ax2):
            for spine in a.spines.values():
                spine.set_color("#bbbbbb")
                spine.set_linewidth(0.6)
    fig.subplots_adjust(wspace=0.08, hspace=0.08)
    fig.savefig(FIG / "dataset" / "hog_examples.png")
    plt.close(fig)


def results_figures() -> None:
    metrics = json.loads((ROOT / "results" / "metrics" / "evaluation_metrics.json").read_text(encoding="utf-8"))
    models = ["M1", "M2", "M3", "M4"]
    f1_by_class = {m: {c["class"]: c["f1_score"] for c in metrics["models"][m]["per_class_metrics"]} for m in models}

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    x = np.arange(len(CLASSES))
    width = 0.19
    for index, model in enumerate(models):
        values = [f1_by_class[model][g] for g in CLASSES]
        bars = ax.bar(x + (index - 1.5) * width, values, width, color=COLORS[index], label=model, edgecolor="white", linewidth=0.4)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{value:.2f}".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=5.6,
            )
    ax.set_xticks(x, [GESTURE_LABELS[g] for g in CLASSES])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score par geste et par modèle (participant_03, 50 images par geste)")
    ax.legend(ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "results" / "per_class_f1.png")
    plt.close(fig)

    errors = {}
    for model in models:
        payload = json.loads((ROOT / "results" / "metrics" / f"{model}_misclassified.json").read_text(encoding="utf-8"))
        errors[model] = {g: 0 for g in CLASSES}
        for error in payload["errors"]:
            errors[model][error["true"]] += 1

    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for index, model in enumerate(models):
        values = [errors[model][g] for g in CLASSES]
        bars = ax.bar(x + (index - 1.5) * width, values, width, color=COLORS[index], label=model, edgecolor="white", linewidth=0.4)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(value),
                ha="center",
                va="bottom",
                fontsize=6.2,
            )
    ax.set_xticks(x, [GESTURE_LABELS[g] for g in CLASSES])
    ax.set_ylabel("Nombre d'images mal classées (sur 50)")
    ax.set_title("Répartition des erreurs par geste réel (participant_03)")
    ax.legend(ncol=4, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIG / "results" / "errors_by_true_class.png")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    copy_existing_images()
    dataset_examples()
    dataset_fill_ratios()
    nearest_neighbor_iou()
    hog_examples()
    results_figures()
    print("Figures générées dans", FIG)


if __name__ == "__main__":
    main()
