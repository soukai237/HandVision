"""Chaîne classique de prétraitement, segmentation et normalisation de la main.

Pipeline implémenté (OpenCV + NumPy uniquement) :

    image BGR -> ROI (slicing NumPy) -> niveaux de gris -> flou gaussien
    -> différence absolue avec l'arrière-plan calibré -> seuillage binaire
    -> ouverture morphologique -> fermeture morphologique
    -> contours externes -> plus grand contour retenu (seuil d'aire)
    -> coupe de l'avant-bras au poignet (orientation libre)
    -> silhouette binaire centrée 64 x 64 (rapport d'aspect conservé)

Toutes les fonctions sont déterministes et n'utilisent aucune méthode
d'apprentissage profond ni détecteur préentraîné.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

import config
from tracking import opik_tracker


def _process_roi_trace_metadata(roi_bgr: object, background: object, **kwargs: object) -> dict[str, object]:
    return {
        "roi_shape": list(getattr(roi_bgr, "shape", ()) or ()),
        "threshold": kwargs.get("threshold", config.THRESHOLD),
        "blur_kernel": kwargs.get("blur_kernel", config.GAUSSIAN_KERNEL),
        "morph_kernel": kwargs.get("morph_kernel", config.MORPH_KERNEL),
        "min_area": kwargs.get("min_area", config.MIN_CONTOUR_AREA),
        "output_size": kwargs.get("output_size", config.IMAGE_SIZE),
        "roi_origin": kwargs.get("roi_origin", (0, 0)),
    }


def _process_frame_trace_metadata(
    frame: object, background: object, *args: object, **kwargs: object
) -> dict[str, object]:
    roi = args[0] if args else kwargs.get("roi", config.ROI)
    return {
        "frame_shape": list(getattr(frame, "shape", ()) or ()),
        "roi": roi,
    }


def _segmentation_trace_output(result: SegmentationResult, *args: object, **kwargs: object) -> dict[str, object]:
    return {
        "hand_detected": bool(result.hand_detected),
        "silhouette_shape": list(result.silhouette.shape) if result.silhouette is not None else None,
        "contour_area": round(float(result.contour_area), 2),
        "forearm_removed": bool(result.forearm_removed),
        "border_runs": int(result.border_runs),
    }


class PreprocessingError(RuntimeError):
    """Erreur liée à la chaîne de prétraitement ou de segmentation."""


class CameraError(PreprocessingError):
    """Erreur d'ouverture ou de lecture de la webcam."""


@dataclass
class ContourExtraction:
    """Résultat de l'extraction du plus grand contour externe."""

    contour_mask: np.ndarray
    largest_contour: np.ndarray | None
    bbox: tuple[int, int, int, int] | None
    area: float
    hand_detected: bool


@dataclass
class SegmentationResult:
    """Toutes les étapes intermédiaires produites pour une image ROI."""

    roi_bgr: np.ndarray
    preprocessed_gray: np.ndarray
    difference: np.ndarray
    mask_before_morphology: np.ndarray
    mask_after_morphology: np.ndarray
    retained_contour_mask: np.ndarray
    largest_contour: np.ndarray | None
    bbox: tuple[int, int, int, int] | None
    contour_area: float
    hand_detected: bool
    silhouette: np.ndarray | None
    roi_origin: tuple[int, int] = (0, 0)

    border_runs: int = 0
    border_contact: int = 0
    palm_radius: float = 0.0
    forearm_removed: bool = False


# ---------------------------------------------------------------------------
# Validation et utilitaires
# ---------------------------------------------------------------------------
def _validate_odd_kernel(kernel_size: int, name: str) -> int:
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, (int, np.integer)):
        raise PreprocessingError(f"{name} doit être un entier impair positif.")
    size = int(kernel_size)
    if size < 1 or size % 2 == 0:
        raise PreprocessingError(f"{name} doit être un entier impair positif (reçu : {kernel_size}).")
    return size


def _validate_roi(roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    if len(roi) != 4:
        raise PreprocessingError("La ROI doit être définie par (x, y, largeur, hauteur).")
    x, y, w, h = (int(v) for v in roi)
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        raise PreprocessingError(f"ROI invalide : {roi!r}.")
    return x, y, w, h


def _validate_binary_mask(mask: np.ndarray, name: str = "masque") -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise PreprocessingError(f"{name} doit être une image binaire 2D.")
    if mask.dtype != np.uint8:
        raise PreprocessingError(f"{name} doit être de type uint8 (reçu : {mask.dtype}).")
    if mask.size and not np.all((mask == 0) | (mask == 255)):
        raise PreprocessingError(f"{name} doit contenir uniquement les valeurs 0 et 255.")
    return mask


def _gray_to_bgr(image: np.ndarray) -> np.ndarray:
    """Convertit une image 2D (uint8) en 3 canaux pour l'affichage."""
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Acquisition webcam
# ---------------------------------------------------------------------------
def open_camera(
    camera_index: int = config.CAMERA_INDEX,
    width: int = config.FRAME_WIDTH,
    height: int = config.FRAME_HEIGHT,
) -> cv2.VideoCapture:
    """Ouvre la webcam et configure sa résolution cible.

    Sous Windows, DirectShow est essayé en priorité puis le backend par défaut.
    Une ``CameraError`` explicite est levée si aucune caméra ne s'ouvre.
    """
    if isinstance(camera_index, bool) or not isinstance(camera_index, (int, np.integer)) or camera_index < 0:
        raise CameraError(f"Indice de caméra invalide : {camera_index!r}.")

    index = int(camera_index)
    capture: cv2.VideoCapture | None = None
    if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not capture.isOpened():
            capture.release()
            capture = None
    if capture is None:
        capture = cv2.VideoCapture(index)

    if not capture.isOpened():
        capture.release()
        raise CameraError(
            f"Impossible d'ouvrir la webcam (index {index}). Vérifiez qu'elle est "
            "branchée, autorisée et non utilisée par une autre application."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return capture


def resize_frame_to_expected(
    frame: np.ndarray, width: int = config.FRAME_WIDTH, height: int = config.FRAME_HEIGHT
) -> np.ndarray:
    """Ramène une image webcam à la résolution de référence 640 x 480."""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise CameraError("Image webcam vide ou invalide.")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise CameraError(f"Format d'image webcam inattendu : {frame.shape}.")
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def read_camera_frame(
    capture: cv2.VideoCapture,
    width: int = config.FRAME_WIDTH,
    height: int = config.FRAME_HEIGHT,
) -> np.ndarray:
    """Lit une frame webcam, vérifie son acquisition et la met au format 640 x 480."""
    if capture is None or not capture.isOpened():
        raise CameraError("La webcam n'est pas ouverte.")
    ok, frame = capture.read()
    if not ok or frame is None:
        raise CameraError("Échec de lecture d'une image depuis la webcam.")
    return resize_frame_to_expected(frame, width, height)


# ---------------------------------------------------------------------------
# ROI et prétraitement
# ---------------------------------------------------------------------------
def extract_roi(frame: np.ndarray, roi: tuple[int, int, int, int] = config.ROI) -> np.ndarray:
    """Extrait la ROI par slicing NumPy, sans aucune annotation préalable.

    Retourne une vue ``frame[y1:y2, x1:x2]`` de forme (hauteur, largeur, 3).
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise PreprocessingError("L'image d'entrée doit être une image BGR à 3 canaux.")
    x, y, w, h = _validate_roi(roi)
    frame_h, frame_w = frame.shape[:2]
    if x + w > frame_w or y + h > frame_h:
        raise PreprocessingError(f"La ROI {roi} dépasse les dimensions de l'image ({frame_w} x {frame_h}).")
    x1, y1, x2, y2 = x, y, x + w, y + h
    return frame[y1:y2, x1:x2]


def draw_roi(
    frame: np.ndarray,
    roi: tuple[int, int, int, int] = config.ROI,
    color: tuple[int, int, int] = (0, 220, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Retourne une copie de l'image avec le rectangle de la ROI dessiné."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise PreprocessingError("L'image doit être une image couleur.")
    x, y, w, h = _validate_roi(roi)
    frame_h, frame_w = frame.shape[:2]
    if x + w > frame_w or y + h > frame_h:
        raise PreprocessingError("La ROI dépasse les dimensions de l'image.")
    annotated = frame.copy()
    cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), color, thickness)
    return annotated


def preprocess_gray_roi(roi_bgr: np.ndarray, blur_kernel: int = config.GAUSSIAN_KERNEL) -> np.ndarray:
    """Convertit la ROI en niveaux de gris puis applique un flou gaussien.

    La même fonction est utilisée pour la calibration de l'arrière-plan et
    pour chaque nouvelle frame (exigence d'identité du prétraitement).
    """
    size = _validate_odd_kernel(blur_kernel, "Le noyau gaussien")
    if not isinstance(roi_bgr, np.ndarray) or roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3:
        raise PreprocessingError("La ROI doit être une image BGR à 3 canaux.")
    if roi_bgr.size == 0:
        raise PreprocessingError("La ROI est vide.")
    if roi_bgr.dtype != np.uint8:
        raise PreprocessingError("La ROI doit être de type uint8.")
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (size, size), 0)


def calibrate_background(roi_bgr: np.ndarray, blur_kernel: int = config.GAUSSIAN_KERNEL) -> np.ndarray:
    """Calibre l'arrière-plan à partir d'une ROI vide (niveaux de gris + flou).

    La touche ``b`` de l'application appelle cette fonction après retrait de la
    main. Aucune segmentation n'est réalisée avant la disponibilité de cet
    arrière-plan.
    """
    try:
        return preprocess_gray_roi(roi_bgr, blur_kernel).copy()
    except PreprocessingError as exc:
        raise PreprocessingError(f"Calibration de l'arrière-plan impossible : {exc}") from exc


# ---------------------------------------------------------------------------
# Segmentation et extraction du contour
# ---------------------------------------------------------------------------
def compute_difference(current_preprocessed: np.ndarray, background_preprocessed: np.ndarray) -> np.ndarray:
    """Calcule la différence absolue entre la ROI prétraitée et l'arrière-plan."""
    if not isinstance(current_preprocessed, np.ndarray) or not isinstance(background_preprocessed, np.ndarray):
        raise PreprocessingError("Les images prétraitées doivent être des tableaux NumPy.")
    if current_preprocessed.ndim != 2 or background_preprocessed.ndim != 2:
        raise PreprocessingError("Les images prétraitées doivent être en niveaux de gris (2D).")
    if current_preprocessed.shape != background_preprocessed.shape:
        raise PreprocessingError(
            "Dimensions incompatibles entre la ROI et l'arrière-plan : "
            f"{current_preprocessed.shape} != {background_preprocessed.shape}."
        )
    if background_preprocessed.size == 0:
        raise PreprocessingError("L'arrière-plan calibré est vide.")
    current_u8 = np.clip(current_preprocessed, 0, 255).astype(np.uint8)
    background_u8 = np.clip(background_preprocessed, 0, 255).astype(np.uint8)
    return cv2.absdiff(current_u8, background_u8)


def threshold_difference(difference: np.ndarray, threshold: int | float = config.THRESHOLD) -> np.ndarray:
    """Seuille la différence : 255 si différence > seuil, 0 sinon."""
    if not isinstance(difference, np.ndarray) or difference.ndim != 2 or difference.size == 0:
        raise PreprocessingError("L'image de différence doit être une image 2D non vide.")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.integer, np.floating)):
        raise PreprocessingError("Le seuil doit être un nombre.")
    if not 0 <= float(threshold) <= 255:
        raise PreprocessingError(f"Le seuil doit être compris entre 0 et 255 (reçu : {threshold}).")
    diff_u8 = np.clip(difference, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(diff_u8, float(threshold), 255, cv2.THRESH_BINARY)
    return mask


def clean_mask(mask_binary: np.ndarray, kernel_size: int = config.MORPH_KERNEL) -> np.ndarray:
    """Nettoie le masque binaire : ouverture (bruit) puis fermeture (trous)."""
    mask = _validate_binary_mask(mask_binary, "Le masque binaire")
    if mask.size == 0:
        raise PreprocessingError("Le masque binaire est vide.")
    size = _validate_odd_kernel(kernel_size, "Le noyau morphologique")
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


def extract_hand_contour(mask_clean: np.ndarray, min_area: float = config.MIN_CONTOUR_AREA) -> ContourExtraction:
    """Sélectionne le plus grand contour externe si son aire dépasse ``min_area``.

    Le masque retourné ne contient que ce contour (les autres régions sont
    exclues). Sans contour suffisant, aucune main n'est détectée.
    """
    mask = _validate_binary_mask(mask_clean, "Le masque nettoyé")
    if mask.size == 0:
        raise PreprocessingError("Le masque nettoyé est vide.")
    if isinstance(min_area, bool) or not isinstance(min_area, (int, float, np.integer, np.floating)) or min_area < 0:
        raise PreprocessingError(f"Aire minimale invalide : {min_area!r}.")

    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    empty_mask = np.zeros_like(mask, dtype=np.uint8)
    if not contours:
        return ContourExtraction(empty_mask, None, None, 0.0, False)

    areas = [float(cv2.contourArea(contour)) for contour in contours]
    best_index = int(np.argmax(areas))
    area = areas[best_index]
    if area < float(min_area):
        return ContourExtraction(empty_mask, None, None, area, False)

    largest = contours[best_index]
    contour_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(contour_mask, [largest], -1, 255, thickness=cv2.FILLED)
    bbox = tuple(int(v) for v in cv2.boundingRect(largest))
    return ContourExtraction(contour_mask, largest, bbox, area, True)


def remove_forearm(
    mask: np.ndarray,
    margin: int = config.CLIP_MARGIN_PX,
    wrist_factor: float = config.WRIST_CUT_FACTOR,
) -> tuple[np.ndarray, int, int, float, bool]:
    """Coupe l'avant-bras au poignet, quelle que soit l'orientation du bras.

    Principe :
      1. le périmètre de la ROI est parcouru en boucle ; on compte les zones de
         contact continues avec le masque ;
      2. une seule zone de contact = le bras qui entre : on peut couper ;
         deux zones ou plus = main réellement coupée : aucune coupe ;
      3. le centre de la paume est le maximum de la transformée de distance,
         son rayon donne l'échelle (indépendante de la distance à la caméra) ;
      4. le masque est coupé par une droite perpendiculaire à la direction du
         bras, à ``wrist_factor`` x rayon derrière le centre de la paume.

    Retourne ``(masque, nb_zones_contact, longueur_contact_px, rayon_paume,
    coupe_appliquee)``.
    """
    binary = mask > 0
    m = max(0, int(margin))

    # Périmètre parcouru en boucle : haut, droite, bas (inversé), gauche (inversé)
    top = binary[: m + 1, :].any(axis=0)
    right = binary[:, -(m + 1) :].any(axis=1)
    bottom = binary[-(m + 1) :, :].any(axis=0)[::-1]
    left = binary[:, : m + 1].any(axis=1)[::-1]
    ring = np.concatenate([top, right, bottom, left])

    contact = int(ring.sum())
    if contact == 0:
        return mask, 0, 0, 0.0, False
    runs = 1 if ring.all() else int(np.count_nonzero(ring & ~np.roll(ring, 1)))

    # Centre de la paume : plus grand cercle inscrit (bordure ROI traitée comme fond)
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    _, radius, _, (px, py) = cv2.minMaxLoc(dist)
    cx, cy = px - 1, py - 1
    if runs != 1 or radius <= 0:
        return mask, runs, contact, float(radius), False

    # Direction du bras : du centre de la paume vers le point d'entrée
    band = np.zeros_like(binary)
    band[: m + 1, :] = True
    band[-(m + 1) :, :] = True
    band[:, : m + 1] = True
    band[:, -(m + 1) :] = True
    ys, xs = np.nonzero(binary & band)
    direction = np.array([xs.mean() - cx, ys.mean() - cy], dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return mask, runs, contact, float(radius), False
    direction /= norm

    yy, xx = np.indices(mask.shape)
    projection = (xx - cx) * direction[0] + (yy - cy) * direction[1]
    cut = mask.copy()
    cut[projection > wrist_factor * radius] = 0
    return cut, runs, contact, float(radius), True


def normalize_silhouette(silhouette: np.ndarray, output_size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Centre la silhouette sur un fond noir ``output_size`` x ``output_size``.

    Le rapport largeur/hauteur est conservé (``INTER_NEAREST`` pour rester
    binaire). Exemple : 120 x 200 -> 38 x 64, complété par 13 pixels noirs de
    chaque côté pour une sortie 64 x 64.
    """
    mask = _validate_binary_mask(silhouette, "La silhouette")
    if mask.size == 0:
        raise PreprocessingError("La silhouette est vide.")
    if isinstance(output_size, bool) or not isinstance(output_size, (int, np.integer)) or output_size < 1:
        raise PreprocessingError(f"Taille de sortie invalide : {output_size!r}.")
    target = int(output_size)

    nonzero = cv2.findNonZero(mask)
    if nonzero is None:
        raise PreprocessingError("Impossible de normaliser une silhouette sans pixel blanc.")
    x, y, w, h = cv2.boundingRect(nonzero)
    cropped = mask[y : y + h, x : x + w]

    scale = target / float(max(w, h))
    new_w = max(1, min(target, int(round(w * scale))))
    new_h = max(1, min(target, int(round(h * scale))))
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    pad_w = target - new_w
    pad_h = target - new_h
    left = pad_w // 2
    right = pad_w - left
    top = pad_h // 2
    bottom = pad_h - top
    centered = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)
    return centered


# ---------------------------------------------------------------------------
# Pipeline complet pour une ROI / une frame
# ---------------------------------------------------------------------------
@opik_tracker.traced(
    "preprocessing.process_roi",
    metadata_fn=_process_roi_trace_metadata,
    output_fn=_segmentation_trace_output,
)
def process_roi(
    roi_bgr: np.ndarray,
    background: np.ndarray,
    *,
    threshold: int | float = config.THRESHOLD,
    blur_kernel: int = config.GAUSSIAN_KERNEL,
    morph_kernel: int = config.MORPH_KERNEL,
    min_area: float = config.MIN_CONTOUR_AREA,
    output_size: int = config.IMAGE_SIZE,
    roi_origin: tuple[int, int] = (0, 0),
) -> SegmentationResult:
    """Applique toute la chaîne de segmentation et de normalisation à une ROI.

    ``background`` est l'arrière-plan prétraité retourné par
    :func:`calibrate_background`. Une ``PreprocessingError`` est levée si
    l'arrière-plan n'est pas calibré ou si ses dimensions diffèrent.
    """
    if background is None:
        raise PreprocessingError("Arrière-plan non calibré : appuyez sur 'b' après avoir retiré la main de la ROI.")
    current_gray = preprocess_gray_roi(roi_bgr, blur_kernel)
    if not isinstance(background, np.ndarray) or background.ndim != 2:
        raise PreprocessingError("Arrière-plan invalide : image 2D attendue.")
    if background.shape != current_gray.shape:
        raise PreprocessingError(
            f"Dimensions de l'arrière-plan {background.shape} incompatibles avec la ROI {current_gray.shape}."
        )

    difference = compute_difference(current_gray, background)
    mask_before = threshold_difference(difference, threshold)
    mask_after = clean_mask(mask_before, morph_kernel)
    extraction = extract_hand_contour(mask_after, min_area)

    # Coupe de l'avant-bras au poignet (orientation libre du bras)
    border_runs, border_contact, palm_radius, forearm_removed = 0, 0, 0.0, False
    if extraction.hand_detected:
        cut_mask, border_runs, border_contact, palm_radius, forearm_removed = remove_forearm(extraction.contour_mask)
        if forearm_removed:
            extraction = extract_hand_contour(cut_mask, min_area)

    silhouette: np.ndarray | None = None
    if extraction.hand_detected:
        silhouette = normalize_silhouette(extraction.contour_mask, output_size)

    return SegmentationResult(
        roi_bgr=roi_bgr,
        preprocessed_gray=current_gray,
        difference=difference,
        mask_before_morphology=mask_before,
        mask_after_morphology=mask_after,
        retained_contour_mask=extraction.contour_mask,
        largest_contour=extraction.largest_contour,
        bbox=extraction.bbox,
        contour_area=extraction.area,
        hand_detected=extraction.hand_detected,
        silhouette=silhouette,
        roi_origin=(int(roi_origin[0]), int(roi_origin[1])),
        border_runs=border_runs,
        border_contact=border_contact,
        palm_radius=palm_radius,
        forearm_removed=forearm_removed,
    )


@opik_tracker.traced(
    "preprocessing.process_frame",
    metadata_fn=_process_frame_trace_metadata,
    output_fn=_segmentation_trace_output,
)
def process_frame(
    frame: np.ndarray,
    background: np.ndarray,
    roi: tuple[int, int, int, int] = config.ROI,
    **kwargs: object,
) -> SegmentationResult:
    """Extrait la ROI d'une frame 640 x 480 puis applique :func:`process_roi`."""
    roi_bgr = extract_roi(frame, roi)
    x, y, _, _ = _validate_roi(roi)
    return process_roi(roi_bgr, background, roi_origin=(x, y), **kwargs)  # type: ignore[arg-type]


def draw_result_on_frame(
    frame: np.ndarray,
    result: SegmentationResult,
    roi: tuple[int, int, int, int] = config.ROI,
    roi_color: tuple[int, int, int] = (0, 220, 0),
    contour_color: tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    """Retourne une copie de la frame avec ROI, contour retenu et rectangle englobant."""
    annotated = draw_roi(frame, roi=roi, color=roi_color)
    origin_x, origin_y = result.roi_origin
    if result.largest_contour is not None:
        shifted = result.largest_contour + np.array([[[origin_x, origin_y]]], dtype=result.largest_contour.dtype)
        cv2.drawContours(annotated, [shifted], -1, contour_color, 2)
    if result.bbox is not None:
        bx, by, bw, bh = result.bbox
        cv2.rectangle(
            annotated,
            (origin_x + bx, origin_y + by),
            (origin_x + bx + bw - 1, origin_y + by + bh - 1),
            (255, 160, 0),
            1,
        )
    return annotated


# ---------------------------------------------------------------------------
# Contrôle qualité pour la collecte
# ---------------------------------------------------------------------------
def validate_segmentation_quality(result: SegmentationResult) -> list[str]:
    """Retourne la liste des motifs de refus d'une segmentation (vide si valide).

    Critères : main détectée, silhouette 64 x 64 binaire, taux de remplissage
    plausible, contour (après coupe du poignet) ne touchant pas le bord de la
    ROI, et largeur d'entrée du bras cohérente avec celle d'un poignet.
    """
    if not isinstance(result, SegmentationResult):
        return ["resultat de segmentation invalide"]
    if not result.hand_detected or result.largest_contour is None:
        return ["aucune main detectee"]
    if result.silhouette is None:
        return ["silhouette normalisee absente"]
    silhouette = result.silhouette
    if silhouette.shape != (config.IMAGE_SIZE, config.IMAGE_SIZE) or silhouette.dtype != np.uint8:
        return ["silhouette normalisee invalide (64 x 64 uint8 attendue)"]
    if not np.all((silhouette == 0) | (silhouette == 255)):
        return ["silhouette non binaire"]
    if result.contour_area < config.MIN_CONTOUR_AREA:
        return ["contour trop petit"]

    reasons: list[str] = []
    fill = float(np.count_nonzero(silhouette)) / float(silhouette.size)
    if fill < config.MIN_SILHOUETTE_FILL:
        reasons.append("silhouette trop petite")
    elif fill > config.MAX_SILHOUETTE_FILL:
        reasons.append("silhouette trop grande ou bruit excessif")

    if result.bbox is not None:
        bx, by, bw, bh = result.bbox
        roi_h, roi_w = result.retained_contour_mask.shape[:2]
        margin = config.CLIP_MARGIN_PX
        if bx <= margin or by <= margin or bx + bw >= roi_w - margin or by + bh >= roi_h - margin:
            reasons.append("main coupee par le bord de la ROI")

    if result.forearm_removed and result.palm_radius > 0:
        ratio = result.border_contact / (2.0 * result.palm_radius)
        if ratio < config.WRIST_CONTACT_MIN:
            reasons.append("point d'entree du bras trop etroit (main coupee)")
        elif ratio > config.WRIST_CONTACT_MAX:
            reasons.append("bras trop large au bord (main coupee)")
    return reasons


# ---------------------------------------------------------------------------
# Visualisation des étapes (panneau 3 x 2)
# ---------------------------------------------------------------------------
def _fit_square_tile(image: np.ndarray, side: int, interpolation: int = cv2.INTER_NEAREST) -> np.ndarray:
    """Place une image carrée centrée horizontalement dans un corps de tuile."""
    resized = cv2.resize(image, (side, side), interpolation=interpolation)
    canvas = np.full((side, side + 24, 3), 18, dtype=np.uint8)
    x_offset = (canvas.shape[1] - side) // 2
    canvas[:, x_offset : x_offset + side] = resized
    return canvas


def _make_tile(
    label: str,
    image: np.ndarray | None,
    tile_size: int,
    placeholder: str | None = None,
) -> np.ndarray:
    header_h = max(22, int(round(tile_size * 0.11)))
    body_h = tile_size - header_h
    tile = np.full((tile_size, tile_size, 3), 18, dtype=np.uint8)
    tile[:header_h] = (48, 44, 36)
    font_scale = max(0.36, tile_size / 560.0)
    text_y = int(header_h * 0.72)
    cv2.putText(tile, label, (8, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (235, 235, 235), 1, cv2.LINE_AA)

    if image is not None:
        body = _fit_square_tile(image, body_h)
        offset_x = (tile_size - body.shape[1]) // 2
        tile[header_h:, offset_x : offset_x + body.shape[1]] = body
    elif placeholder:
        font_scale_msg = max(0.38, tile_size / 480.0)
        (text_w, _), _ = cv2.getTextSize(placeholder, cv2.FONT_HERSHEY_SIMPLEX, font_scale_msg, 1)
        org = ((tile_size - text_w) // 2, header_h + body_h // 2)
        cv2.putText(tile, placeholder, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale_msg, (190, 190, 190), 1, cv2.LINE_AA)

    cv2.rectangle(tile, (0, 0), (tile_size - 1, tile_size - 1), (75, 75, 75), 1)
    return tile


def render_stage_panel(
    result: SegmentationResult | None,
    tile_size: int = 220,
    columns: int = 3,
) -> np.ndarray:
    """Construit le panneau des étapes : ROI, différence, masques, contour, silhouette.

    ``result=None`` produit un panneau « calibration requise » de mêmes
    dimensions. Sans main, la dernière tuile affiche « Aucune main ».
    """
    if tile_size < 100:
        raise PreprocessingError("La taille des tuiles doit être au moins 100 pixels.")
    if columns < 1:
        raise PreprocessingError("Le nombre de colonnes doit être positif.")

    labels = [
        "ROI originale",
        "Difference",
        "Masque avant morpho",
        "Masque apres morpho",
        "Contour retenu",
        "Silhouette 64x64",
    ]
    tile_images: list[np.ndarray | None] = [None] * 6
    placeholders: list[str | None] = [None] * 6

    if result is None:
        placeholders[0] = "En attente de calibration"
        placeholders[1] = "Appuyez sur b (main retiree)"
        placeholders[2] = "Non calibre"
        placeholders[3] = "Non calibre"
        placeholders[4] = "Non calibre"
        placeholders[5] = "Non calibre"
    else:
        tile_images[0] = result.roi_bgr
        tile_images[1] = _gray_to_bgr(result.difference)
        tile_images[2] = _gray_to_bgr(result.mask_before_morphology)
        tile_images[3] = _gray_to_bgr(result.mask_after_morphology)

        contour_stage = np.full((*result.retained_contour_mask.shape, 3), 18, dtype=np.uint8)
        if result.hand_detected and result.largest_contour is not None:
            contour_stage[result.retained_contour_mask == 255] = (65, 65, 65)
            cv2.drawContours(contour_stage, [result.largest_contour], -1, (0, 220, 0), 2)
            if result.bbox is not None:
                bx, by, bw, bh = result.bbox
                cv2.rectangle(contour_stage, (bx, by), (bx + bw - 1, by + bh - 1), (255, 160, 0), 1)
        tile_images[4] = contour_stage

        if result.silhouette is not None:
            tile_images[5] = _gray_to_bgr(result.silhouette)
        else:
            placeholders[5] = "Aucune main"

    tiles = [_make_tile(labels[index], tile_images[index], tile_size, placeholders[index]) for index in range(6)]
    rows = (len(tiles) + columns - 1) // columns
    panel = np.full((rows * tile_size, columns * tile_size, 3), 12, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, col = divmod(index, columns)
        panel[row * tile_size : (row + 1) * tile_size, col * tile_size : (col + 1) * tile_size] = tile
    return panel
