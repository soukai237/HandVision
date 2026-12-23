import csv
import hashlib
from collections import defaultdict
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = Path("dataset")

PARTICIPANTS = [
    "participant_01",
    "participant_02",
    "participant_03",
]

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up",
]

# True : effectuer réellement le renommage
# False : simulation uniquement
APPLY_RENAME = False


def calculate_hash(file_path):
    """Calcule le hash SHA256 d'une image."""
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def process_dataset():
    duplicate_groups = defaultdict(list)
    renamed_count = 0
    duplicate_count = 0

    for participant in PARTICIPANTS:
        for gesture in GESTURES:
            folder = DATASET_DIR / participant / gesture

            if not folder.exists():
                print(f"[ATTENTION] Dossier absent : {folder}")
                continue

            images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")

            # Identifier les doublons exacts
            for image in images:
                image_hash = calculate_hash(image)
                duplicate_groups[(gesture, image_hash)].append(image)

            # Renommage avec identifiants uniques
            # Les noms indiquent participant, geste et numéro.
            for index, image in enumerate(images, start=1):
                new_name = f"{participant}_{gesture}_{index:04d}.png"

                new_path = folder / new_name

                if image.name == new_name:
                    continue

                if new_path.exists():
                    raise FileExistsError(f"Destination déjà existante : {new_path}")

                print(f"{image.name} -> {new_name}")

                if APPLY_RENAME:
                    image.rename(new_path)

                renamed_count += 1

    # Rapport des doublons
    report_path = DATASET_DIR / "duplicates_report.csv"

    with report_path.open("w", newline="", encoding="utf-8-sig") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["geste", "hash_sha256", "nombre_images", "fichiers"])

        for (gesture, image_hash), files in duplicate_groups.items():
            if len(files) > 1:
                duplicate_count += len(files) - 1

                writer.writerow([gesture, image_hash, len(files), " | ".join(str(p) for p in files)])

    print("\n========== BILAN ==========")
    print(f"Images à renommer : {renamed_count}")
    print(f"Doublons exacts supplémentaires : {duplicate_count}")
    print(f"Rapport : {report_path}")

    if not APPLY_RENAME:
        print("\nMODE SIMULATION : aucun fichier modifié.")
        print("Passe APPLY_RENAME à True pour appliquer.")


if __name__ == "__main__":
    process_dataset()
