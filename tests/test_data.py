import random

import pytest

from capsulevision.audit import audit_data, near_hash_pairs
from capsulevision.data import FIELDS, annotations, partition_validation, relative_parts, write_csv


@pytest.mark.parametrize("path", ["../image.jpg", "C:/image.jpg", "/image.jpg", "a\\..\\b"])
def test_manifest_paths_cannot_escape(path):
    with pytest.raises(ValueError, match="Invalid relative"):
        relative_parts(path)


def test_annotations_reject_multilabel(tmp_path):
    from openpyxl import Workbook

    folder = tmp_path / "Dataset" / "training"
    folder.mkdir(parents=True)
    workbook = Workbook()
    workbook.active.title = "Sheet1"
    workbook.active.append(["image_path", "Dataset", "Normal", "Polyp"])
    workbook.active.append(["training/Normal/KID/a.jpg", "KID", 1, 1])
    workbook.save(folder / "training_data.xlsx")
    with pytest.raises(ValueError, match="exactly one positive"):
        annotations(tmp_path, "train", {"Normal": "normal", "Polyp": "polyp"})


def row(name, split="validation", label="0", sha="", phash=""):
    return dict(filepath=name, split=split, label_id=label, label_name=label,
                source="KID", video_id="", patient_id="", sha256=sha, phash=phash)


def test_stratified_validation_partition():
    rows = [row(f"{label}/{index}", label=label)
            for label in ("0", "1") for index in range(10)]
    result = partition_validation(rows, 0.2, 2026)
    assert result == partition_validation(reversed(rows), 0.2, 2026)
    select, calibrate = ({r["filepath"] for r in group} for group in result.values())
    assert len(select) == 16 and len(calibrate) == 4
    assert not select & calibrate
    assert select | calibrate == {r["filepath"] for r in rows}
    assert [r["label_id"] for r in result["val_calibrate"]].count("1") == 2


def test_perceptual_search_matches_brute_force():
    rng = random.Random(2026)
    left = {rng.getrandbits(64) for _ in range(24)}
    right = {value ^ sum(1 << b for b in rng.sample(range(64), 6)) for value in left}
    right |= {rng.getrandbits(64) for _ in range(24)}
    right.add(0x0003000100030001)
    left.add(0)
    assert set(near_hash_pairs(left, right, 6)) == {
        (a, b, (a ^ b).bit_count()) for a in left for b in right if (a ^ b).bit_count() <= 6
    }


def test_cross_split_audit_reports_duplicates_without_mutating_manifests(tmp_path):
    manifests = tmp_path / "manifests"
    for split, rows in {
        "train": [row("a.jpg", "train", sha="one", phash="0")],
        "validation": [row("b.jpg", label="1", sha="one", phash="0")],
        "test": [row("c.jpg", "test", sha="two", phash="1")],
    }.items():
        write_csv(manifests / f"{split}.csv", FIELDS, rows)
    before = {p.name: p.read_bytes() for p in manifests.iterdir()}
    findings = audit_data(manifests, tmp_path / "audit", 6)
    assert findings["exact_pairs"]["train/validation"] == 1
    assert findings["exact_pairs_with_conflicting_labels"]["train/validation"] == 1
    assert findings["near_candidate_pairs"]["train/test"] == 1
    assert findings["near_candidate_pairs"]["train/validation"] == 0
    assert any(group["value"] == "KID" for group in findings["overlapping_group_values"])
    assert {p.name: p.read_bytes() for p in manifests.iterdir()} == before
