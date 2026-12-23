"""Extraction des caractéristiques des silhouettes normalisées 64 x 64.

Deux représentations classiques sont construites sur exactement les mêmes
images, dans le même ordre :

* pixels bruts : vecteur de 4 096 valeurs normalisées entre 0 et 1 ;
* HOG (scikit-image) : 9 orientations, cellules 8 x 8, blocs 2 x 2 cellules,
  normalisation L2-Hys, soit 1 764 caractéristiques.

Le module construit et sauvegarde ``X_pixels``, ``X_hog``, ``y`` et le vecteur
des participants, et génère les visualisations HOG des cinq gestes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.feature import hog  # noqa: E402

import config  # noqa: E402
from tracking import opik_tracker  # noqa: E402


def _feature_vector_trace_metadata(silhouette: object, feature_type: str, **kwargs: object) -> dict[str, object]:
    return {
        "feature_type": feature_type,
        "silhouette_shape": list(getattr(silhouette, "shape", ()) or ()),
        "silhouette_dtype": str(getattr(silhouette, "dtype", "")),
    }


def _feature_vector_trace_output(
    result: object, silhouette: object, feature_type: str, **kwargs: object
) -> dict[str, object]:
    shape = getattr(result, "shape", None)
    return {
        "feature_type": feature_type,
        "feature_dim": int(shape[0]) if shape else None,
    }


def _build_feature_matrices_trace_metadata(*args: object, **kwargs: object) -> dict[str, object]:
    dataset_dir = args[0] if args else kwargs.get("dataset_dir", config.DATASET_DIR)
    classes = args[1] if len(args) > 1 else kwargs.get("classes", config.CLASSES)
    return {
        "dataset": Path(dataset_dir).name,
        "classes": list(classes),  # type: ignore[arg-type]
        "feature_types": ["pixels", "hog"],
        "image_size": config.IMAGE_SIZE,
    }


def _build_feature_matrices_trace_output(result: object, *args: object, **kwargs: object) -> dict[str, object]:
    return {
        "num_samples": int(result.y.shape[0]),  # type: ignore[attr-defined]
        "num_participants": int(len(set(result.participants.tolist()))),  # type: ignore[attr-defined]
        "x_pixels_shape": list(result.X_pixels.shape),  # type: ignore[attr-defined]
        "x_hog_shape": list(result.X_hog.shape),  # type: ignore[attr-defined]
        "dataset_fingerprint": result.dataset_fingerprint,  # type: ignore[attr-defined]
    }


class FeatureError(ValueError):
    """Erreur lors de la lecture du dataset ou de l'extraction des caractéristiques."""


@dataclass(frozen=True)
class SampleRecord:
    """Une silhouette du dataset et ses métadonnées alignées."""

    relative_path: str
    path: Path
    participant: str
    label: int
    class_name: str


@dataclass
class FeatureBundle:
    """Matrices de caractéristiques alignées sur les mêmes images."""

    X_pixels: np.ndarray
    X_hog: np.ndarray
    y: np.ndarray
    participants: np.ndarray
    image_paths: np.ndarray
    dataset_fingerprint: str = ""


# ---------------------------------------------------------------------------
# Validation des silhouettes
# ---------------------------------------------------------------------------
def validate_silhouette(silhouette: np.ndarray, name: str = "La silhouette") -> np.ndarray:
    """Vérifie qu'une silhouette est une image binaire uint8 64 x 64."""
    if not isinstance(silhouette, np.ndarray):
        raise FeatureError(f"{name} doit être un tableau NumPy.")
    expected_shape = (config.IMAGE_SIZE, config.IMAGE_SIZE)
    if silhouette.shape != expected_shape:
        raise FeatureError(f"{name} doit avoir la forme {expected_shape} (reçu : {silhouette.shape}).")
    if silhouette.dtype != np.uint8:
        raise FeatureError(f"{name} doit être de type uint8 (reçu : {silhouette.dtype}).")
    if not np.all((silhouette == 0) | (silhouette == 255)):
        raise FeatureError(f"{name} doit être binaire (valeurs 0 et 255 uniquement).")
    if not np.any(silhouette):
        raise FeatureError(f"{name} est vide (aucun pixel de main).")
    return silhouette


def load_silhouette(path: str | Path) -> np.ndarray:
    """Charge une silhouette PNG en niveaux de gris et vérifie son format."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FeatureError(f"Silhouette introuvable : {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FeatureError(f"Image illisible ou corrompue : {image_path}")
    return validate_silhouette(image, f"L'image {image_path.name}")


# ---------------------------------------------------------------------------
# Extracteurs individuels
# ---------------------------------------------------------------------------
def extract_pixels(silhouette: np.ndarray) -> np.ndarray:
    """Convertit une silhouette 64 x 64 en vecteur de 4 096 valeurs dans [0, 1]."""
    image = validate_silhouette(silhouette)
    features = image.flatten().astype(np.float64) / 255.0
    if features.shape != (config.PIXEL_FEATURE_DIM,):
        raise FeatureError(f"Dimension pixels inattendue : {features.shape}.")
    return features


def extract_hog(silhouette: np.ndarray, visualize: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extrait le descripteur HOG (1 764 valeurs) et, si demandé, son image.

    Paramètres imposés : ``orientations=9``, ``pixels_per_cell=(8, 8)``,
    ``cells_per_block=(2, 2)``, ``block_norm='L2-Hys'``.
    """
    image = validate_silhouette(silhouette)
    image_float = image.astype(np.float64) / 255.0
    result = hog(
        image_float,
        orientations=config.HOG_ORIENTATIONS,
        pixels_per_cell=config.HOG_PIXELS_PER_CELL,
        cells_per_block=config.HOG_CELLS_PER_BLOCK,
        block_norm=config.HOG_BLOCK_NORM,
        visualize=visualize,
    )
    if visualize:
        features, hog_image = result  # type: ignore[misc]
        features_array = np.asarray(features, dtype=np.float64)
        if features_array.shape != (config.HOG_FEATURE_DIM,):
            raise FeatureError(f"Dimension HOG inattendue : {features_array.shape}.")
        return features_array, np.asarray(hog_image, dtype=np.float64)

    features_array = np.asarray(result, dtype=np.float64)
    if features_array.shape != (config.HOG_FEATURE_DIM,):
        raise FeatureError(f"Dimension HOG inattendue : {features_array.shape}.")
    return features_array


@opik_tracker.traced(
    "features.extract_feature_vector",
    metadata_fn=_feature_vector_trace_metadata,
    output_fn=_feature_vector_trace_output,
)
def extract_feature_vector(silhouette: np.ndarray, feature_type: str) -> np.ndarray:
    """Extrait le vecteur correspondant au type ``'pixels'`` ou ``'hog'``."""
    if feature_type == "pixels":
        return extract_pixels(silhouette)
    if feature_type == "hog":
        features = extract_hog(silhouette, visualize=False)
        return np.asarray(features, dtype=np.float64)
    raise FeatureError(f"Type de caractéristiques inconnu : {feature_type!r} ('pixels' ou 'hog' attendu).")


def feature_dimension(feature_type: str) -> int:
    """Retourne la dimension attendue pour un type de caractéristiques."""
    if feature_type == "pixels":
        return config.PIXEL_FEATURE_DIM
    if feature_type == "hog":
        return config.HOG_FEATURE_DIM
    raise FeatureError(f"Type de caractéristiques inconnu : {feature_type!r}.")


# ---------------------------------------------------------------------------
# Parcours du dataset et construction des matrices
# ---------------------------------------------------------------------------
def discover_samples(
    dataset_dir: str | Path = config.DATASET_DIR,
    classes: Sequence[str] = config.CLASSES,
) -> list[SampleRecord]:
    """Parcourt ``dataset/participant_XX/<geste>/*.png`` dans un ordre déterministe.

    L'ordre est : participants triés, classes dans l'ordre de ``classes``,
    fichiers PNG triés par nom. Les deux matrices et les vecteurs ``y`` /
    ``participants`` sont construits sur cette liste unique.
    """
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FeatureError(
            f"Dossier dataset introuvable : {root}. Collectez d'abord les silhouettes avec collect_data.py."
        )
    participant_dirs = sorted(
        (path for path in root.iterdir() if path.is_dir() and path.name.startswith("participant_")),
        key=lambda path: path.name,
    )
    if not participant_dirs:
        raise FeatureError(
            f"Aucun dossier participant_XX trouvé dans {root}. Collectez les silhouettes avec collect_data.py."
        )

    records: list[SampleRecord] = []
    for participant_dir in participant_dirs:
        for label, class_name in enumerate(classes):
            class_dir = participant_dir / class_name
            if not class_dir.is_dir():
                raise FeatureError(f"Dossier de classe manquant : {class_dir}")
            image_files = sorted(
                (path for path in class_dir.glob("*.png") if path.is_file()),
                key=lambda path: path.name.lower(),
            )
            if not image_files:
                raise FeatureError(f"Aucune image PNG dans : {class_dir}")
            for image_path in image_files:
                relative = image_path.relative_to(root).as_posix()
                records.append(
                    SampleRecord(
                        relative_path=relative,
                        path=image_path,
                        participant=participant_dir.name,
                        label=label,
                        class_name=class_name,
                    )
                )
    if not records:
        raise FeatureError(f"Dataset vide : {root}")
    return records


def compute_dataset_fingerprint(records: Sequence[SampleRecord]) -> str:
    """Empreinte SHA-256 (chemins relatifs + contenus) pour détecter un cache obsolète."""
    digest = hashlib.sha256()
    for record in records:
        digest.update(record.relative_path.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(record.path.read_bytes())
        except OSError as exc:
            raise FeatureError(f"Lecture impossible pour l'empreinte : {record.path}") from exc
        digest.update(b"\0")
    return digest.hexdigest()


@opik_tracker.traced(
    "features.build_feature_matrices",
    metadata_fn=_build_feature_matrices_trace_metadata,
    output_fn=_build_feature_matrices_trace_output,
)
def build_feature_matrices(
    dataset_dir: str | Path = config.DATASET_DIR,
    classes: Sequence[str] = config.CLASSES,
) -> FeatureBundle:
    """Construit ``X_pixels`` (n, 4096), ``X_hog`` (n, 1764), ``y`` et ``participants``."""
    root = Path(dataset_dir)
    records = discover_samples(root, classes)
    count = len(records)

    x_pixels = np.zeros((count, config.PIXEL_FEATURE_DIM), dtype=np.float64)
    x_hog = np.zeros((count, config.HOG_FEATURE_DIM), dtype=np.float64)
    y = np.zeros(count, dtype=np.int64)
    participant_names: list[str] = []
    image_paths_list: list[str] = []

    for index, record in enumerate(records):
        silhouette = load_silhouette(record.path)
        x_pixels[index] = extract_pixels(silhouette)
        x_hog[index] = np.asarray(extract_hog(silhouette, visualize=False), dtype=np.float64)
        y[index] = record.label
        participant_names.append(record.participant)
        image_paths_list.append(record.relative_path)

    return FeatureBundle(
        X_pixels=x_pixels,
        X_hog=x_hog,
        y=y,
        participants=np.asarray(participant_names, dtype=str),
        image_paths=np.asarray(image_paths_list, dtype=str),
        dataset_fingerprint=compute_dataset_fingerprint(records),
    )


# ---------------------------------------------------------------------------
# Sauvegarde / rechargement des matrices
# ---------------------------------------------------------------------------
def save_feature_matrices(
    bundle: FeatureBundle,
    output_dir: str | Path = config.FEATURES_DIR,
) -> dict[str, Path]:
    """Sauvegarde les matrices ``.npy`` et un fichier ``feature_metadata.json``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "X_pixels": np.asarray(bundle.X_pixels),
        "X_hog": np.asarray(bundle.X_hog),
        "y": np.asarray(bundle.y),
        "participants": np.asarray(bundle.participants),
        "image_paths": np.asarray(bundle.image_paths),
    }
    written: dict[str, Path] = {}
    for name, array in arrays.items():
        path = out / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        written[name] = path

    metadata = {
        "classes": list(config.CLASSES),
        "num_samples": int(arrays["y"].shape[0]),
        "num_participants": int(len(set(arrays["participants"].tolist()))),
        "shapes": {name: list(array.shape) for name, array in arrays.items()},
        "dtypes": {name: str(array.dtype) for name, array in arrays.items()},
        "feature_dims": {
            "pixels": config.PIXEL_FEATURE_DIM,
            "hog": config.HOG_FEATURE_DIM,
        },
        "feature_params": {
            "pixels": {"normalization": "pixel / 255.0", "image_size": config.IMAGE_SIZE},
            "hog": config.HOG_PARAMS,
        },
        "dataset_fingerprint": bundle.dataset_fingerprint,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    metadata_path = out / "feature_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    written["metadata"] = metadata_path
    return written


def load_feature_matrices(features_dir: str | Path = config.FEATURES_DIR) -> FeatureBundle:
    """Recharge les matrices sauvegardées et vérifie leur cohérence."""
    source = Path(features_dir)
    metadata_path = source / "feature_metadata.json"
    if not metadata_path.is_file():
        raise FeatureError(
            f"Métadonnées de caractéristiques introuvables : {metadata_path}. Exécutez d'abord features.py."
        )
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureError(f"Métadonnées illisibles : {metadata_path}") from exc
    if metadata.get("classes") != list(config.CLASSES):
        raise FeatureError("Les classes des caractéristiques sauvegardées ne correspondent pas à config.CLASSES.")

    arrays: dict[str, np.ndarray] = {}
    try:
        for name in ("X_pixels", "X_hog", "y", "participants", "image_paths"):
            arrays[name] = np.load(source / f"{name}.npy", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise FeatureError(f"Matrice de caractéristiques illisible dans {source} : {exc}") from exc

    count = arrays["y"].shape[0]
    expected_shapes = {
        "X_pixels": (count, config.PIXEL_FEATURE_DIM),
        "X_hog": (count, config.HOG_FEATURE_DIM),
        "y": (count,),
        "participants": (count,),
        "image_paths": (count,),
    }
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise FeatureError(f"Forme incohérente pour {name}.npy : {arrays[name].shape} au lieu de {shape}.")
    if count == 0:
        raise FeatureError("Les matrices sauvegardées sont vides.")

    return FeatureBundle(
        X_pixels=arrays["X_pixels"].astype(np.float64, copy=False),
        X_hog=arrays["X_hog"].astype(np.float64, copy=False),
        y=arrays["y"].astype(np.int64, copy=False),
        participants=arrays["participants"],
        image_paths=arrays["image_paths"],
        dataset_fingerprint=str(metadata.get("dataset_fingerprint", "")),
    )


# ---------------------------------------------------------------------------
# Visualisation HOG
# ---------------------------------------------------------------------------
def save_hog_visualization(
    silhouette: np.ndarray,
    output_path: str | Path,
    title: str | None = None,
) -> Path:
    """Sauvegarde côte à côte la silhouette et son image HOG (figure Matplotlib)."""
    image = validate_silhouette(silhouette)
    _, hog_image = extract_hog(image, visualize=True)  # type: ignore[misc]
    max_value = float(hog_image.max()) if hog_image.size else 0.0
    hog_display = hog_image / max_value if max_value > 0 else hog_image

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(6.4, 3.2))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Silhouette 64 x 64")
    axes[0].axis("off")
    axes[1].imshow(hog_display, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Descripteur HOG (1764 valeurs)")
    axes[1].axis("off")
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    try:
        figure.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return path


def generate_hog_visualizations(
    dataset_dir: str | Path = config.DATASET_DIR,
    figures_dir: str | Path = config.FIGURES_DIR,
    screenshots_dir: str | Path = config.SCREENSHOTS_DIR,
    classes: Sequence[str] = (),
) -> list[Path]:
    """Génère une visualisation HOG par geste (une silhouette réelle du dataset).

    La figure est écrite dans ``results/figures/hog_<geste>.png`` puis copiée
    dans ``screenshots/hog_<geste>.png`` pour le rapport.
    """
    class_names = tuple(classes) if classes else config.CLASSES
    records = discover_samples(dataset_dir, class_names)
    first_by_class: dict[str, SampleRecord] = {}
    for record in records:
        first_by_class.setdefault(record.class_name, record)

    figures_path = Path(figures_dir)
    screenshots_path = Path(screenshots_dir)
    figures_path.mkdir(parents=True, exist_ok=True)
    screenshots_path.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    for class_name in class_names:
        record = first_by_class.get(class_name)
        if record is None:
            raise FeatureError(f"Aucune silhouette disponible pour le geste {class_name!r}.")
        silhouette = load_silhouette(record.path)
        figure_path = save_hog_visualization(
            silhouette,
            figures_path / f"hog_{class_name}.png",
            title=f"Caracteristiques HOG - geste {class_name}",
        )
        screenshot_path = screenshots_path / f"hog_{class_name}.png"
        if screenshot_path.resolve() != figure_path.resolve():
            shutil.copy2(figure_path, screenshot_path)
        saved.append(figure_path)
    return saved


# ---------------------------------------------------------------------------
# Interface en ligne de commande
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Construit X_pixels (n, 4096), X_hog (n, 1764), y et participants, "
            "sauvegarde les matrices et les visualisations HOG des cinq gestes."
        )
    )
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR, help="Dossier du dataset.")
    parser.add_argument("--output-dir", type=Path, default=config.FEATURES_DIR, help="Dossier des matrices .npy.")
    parser.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR, help="Dossier des figures HOG.")
    parser.add_argument(
        "--screenshots-dir",
        type=Path,
        default=config.SCREENSHOTS_DIR,
        help="Dossier où copier les visualisations HOG pour le rapport.",
    )
    parser.add_argument("--skip-viz", action="store_true", help="Ne pas générer les visualisations HOG.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI : extraction complète des caractéristiques du dataset."""
    args = _build_parser().parse_args(argv)
    try:
        bundle = build_feature_matrices(args.dataset)
        written = save_feature_matrices(bundle, args.output_dir)
        visuals: list[Path] = []
        if not args.skip_viz:
            visuals = generate_hog_visualizations(args.dataset, args.figures_dir, args.screenshots_dir)
    except FeatureError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    count = int(bundle.y.shape[0])
    print(f"Silhouettes traitées : {count}")
    print(f"X_pixels : {bundle.X_pixels.shape} ({bundle.X_pixels.dtype})")
    print(f"X_hog    : {bundle.X_hog.shape} ({bundle.X_hog.dtype})")
    print(f"y        : {bundle.y.shape} ; participants : {len(set(bundle.participants.tolist()))}")
    print(f"Matrices sauvegardées dans : {Path(args.output_dir)}")
    print(f"Métadonnées : {written['metadata']}")
    if visuals:
        print(f"Visualisations HOG générées : {len(visuals)} (figures + screenshots)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
