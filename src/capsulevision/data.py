"""Index the extracted CV2024 Figshare v3/v4 release."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

FIELDS = ("filepath", "label_id", "label_name", "split", "source", "video_id",
          "patient_id", "sha256", "phash")
TEST_DIR = "Test set with seperated folders of each class label"
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
OFFICIAL = ("train", "validation", "test")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def relative_parts(value):
    path = PurePosixPath(str(value).replace(chr(92), "/"))
    if path.is_absolute() or not path.parts or any(
        part == ".." or ":" in part for part in path.parts
    ):
        raise ValueError(f"Invalid relative image path: {value!r}")
    return path.parts


def annotations(root, split, aliases):
    from openpyxl import load_workbook

    if split == "test":
        folder = root / TEST_DIR
        path = folder / "test_data_ground truths.xlsx"
    else:
        name = "training" if split == "train" else "validation"
        folder = root / "Dataset" / name
        path = folder / f"{name}_data.xlsx"

    workbook = load_workbook(path, read_only=True, data_only=True)
    expected = {}
    try:
        if "Sheet1" not in workbook.sheetnames:
            raise ValueError(f"{path.name}: missing per-image annotation sheet")
        rows = workbook["Sheet1"].values
        header = next(rows)
        required = ("image_path", "class_label") if split == "test" else (
            "image_path", "Dataset", *aliases
        )
        if len(header) != len(required) or set(header) != set(required):
            raise ValueError(f"{path.name}: unexpected annotation headers {header!r}")
        for line, values in enumerate(rows, start=2):
            row = dict(zip(header, values))
            parts = relative_parts(row["image_path"])
            if split == "test":
                label = row["class_label"]
                # The organizers identify the entire official test set as AIIMS.
                source = "AIIMS"
                expected_tail = (label,)
            else:
                indicators = [row[label] for label in aliases]
                positive = [label for label in aliases if row[label] == 1]
                if any(value not in (0, 1) for value in indicators) or len(positive) != 1:
                    raise ValueError(f"{path.name}:{line}: expected exactly one positive class")
                label = positive[0]
                source = row["Dataset"]
                if not isinstance(source, str) or not source.strip():
                    raise ValueError(f"{path.name}:{line}: missing dataset source")
                expected_tail = (label, source)
            folder_parts = parts[-len(expected_tail)-1:-1]
            if label not in aliases or folder_parts != expected_tail:
                raise ValueError(f"{path.name}:{line}: annotation and path disagree")
            local = folder.joinpath(*folder_parts, parts[-1]).relative_to(root).as_posix()
            if local in expected:
                raise ValueError(f"{path.name}:{line}: repeated annotation for {local}")
            expected[local] = (aliases[label], source)
    finally:
        workbook.close()

    observed = {
        file.relative_to(root).as_posix()
        for file in folder.rglob("*") if file.suffix.lower() in IMAGE_TYPES and file.is_file()
    }
    missing, unlisted = expected.keys() - observed, observed - expected.keys()
    if missing or unlisted:
        raise ValueError(
            f"{split}: {len(missing)} annotated files missing and {len(unlisted)} "
            f"unlisted images; examples: {sorted(missing)[:3]} / {sorted(unlisted)[:3]}"
        )
    return expected


def inspection(root, aliases):
    result = {}
    for split in OFFICIAL:
        entries = annotations(root, split, aliases)
        result[split] = {
            "images": len(entries),
            "class_counts": dict(Counter(label for label, _ in entries.values())),
            "source_counts": dict(Counter(source or "unavailable" for _, source in entries.values())),
        }
    return result


def perceptual_hasher():
    import numpy as np
    from PIL import Image

    axis = np.arange(32, dtype=np.float64) + 0.5
    basis = np.cos(np.pi / 32 * np.arange(8)[:, None] * axis)

    def phash(file):
        with Image.open(file) as image:
            pixels = np.asarray(image.convert("RGB").convert("L").resize(
                (32, 32), Image.Resampling.LANCZOS
            ), dtype=np.float64)
        frequencies = (basis @ pixels @ basis.T).ravel()
        bits = np.packbits(frequencies > np.median(frequencies[1:]))
        return bits.tobytes().hex()

    return phash


def build_manifests(root, manifests, aliases, classes):
    class_ids = {name: key for key, name in classes.items()}
    entries = {split: annotations(root, split, aliases) for split in OFFICIAL}
    phash = perceptual_hasher()
    exclusions = []
    results = {}
    for split, images in entries.items():
        results[split] = []
        for filepath, (label, source) in sorted(images.items()):
            file = root / filepath
            if not file.resolve().is_relative_to(root):
                raise ValueError(f"Image escapes the dataset root: {filepath}")
            try:
                byte_hash, visual_hash = digest(file), phash(file)
            except (OSError, ValueError) as error:
                exclusions.append({"split": split, "filepath": filepath, "reason": str(error)})
                continue
            results[split].append(dict(
                filepath=filepath, label_id=class_ids[label], label_name=label, split=split,
                source=source, patient_id="", video_id="", sha256=byte_hash, phash=visual_hash,
            ))
        print(f"Indexed {len(results[split])} {split} images", flush=True)
    write_csv(manifests.parent / "audit" / "exclusions.csv",
              ("split", "filepath", "reason"), exclusions)
    if exclusions:
        raise ValueError(f"{len(exclusions)} files require review. See data/audit/exclusions.csv.")
    for split, rows in results.items():
        write_csv(manifests / f"{split}.csv", FIELDS, rows)
    write_json(manifests / "official_snapshot.json", {
        split: {"rows": len(rows), "sha256": digest(manifests / f"{split}.csv")}
        for split, rows in results.items()
    })


def partition_validation(rows, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("Calibration fraction must be between 0 and 1")
    by_label = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["filepath"]):
        if row["video_id"] or row["patient_id"]:
            raise ValueError("Group-aware partitioning is required when verified identifiers exist")
        by_label[row["label_id"]].append(row)
    if not by_label:
        raise ValueError("Validation manifest has no images")
    rng = random.Random(seed)
    partitions = {"val_select": [], "val_calibrate": []}
    for label, group in sorted(by_label.items()):
        if len(group) < 2:
            raise ValueError(f"Class {label} has too few examples for calibration")
        rng.shuffle(group)
        calibration_count = min(len(group) - 1, max(1, round(len(group) * fraction)))
        partitions["val_calibrate"].extend(group[:calibration_count])
        partitions["val_select"].extend(group[calibration_count:])
    return {split: [
        dict(row, split=split) for row in sorted(items, key=lambda row: row["filepath"])
    ] for split, items in partitions.items()}


def split_validation(manifests, fraction, seed):
    official = manifests / "validation.csv"
    partitions = partition_validation(read_rows(official), fraction, seed)
    snapshot = {"seed": seed, "calibration_fraction": fraction,
                "official_validation_sha256": digest(official), "partitions": {}}
    for split, rows in partitions.items():
        path = manifests / f"{split}.csv"
        write_csv(path, FIELDS, rows)
        snapshot["partitions"][split] = {
            "rows": len(rows), "sha256": digest(path),
            "class_counts": dict(Counter(row["label_name"] for row in rows)),
        }
    write_json(manifests / "validation_snapshot.json", snapshot)
    return snapshot
