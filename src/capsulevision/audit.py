"""Audit byte duplicates, perceptual candidates and documented split sources."""
from collections import Counter, defaultdict
from itertools import combinations, product

from capsulevision.data import OFFICIAL, digest, read_rows, write_csv, write_json

PAIR_FIELDS = ("split_a", "filepath_a", "label_a", "split_b", "filepath_b", "label_b")


def _pair(left, right):
    return dict(zip(PAIR_FIELDS, (
        left["split"], left["filepath"], left["label_name"],
        right["split"], right["filepath"], right["label_name"],
    )))


def near_hash_pairs(left_hashes, right_hashes, threshold):
    """Find all matches up to distance 6 via four indexed 16-bit blocks."""
    if not 0 <= threshold <= 6:
        raise ValueError("The indexed audit supports Hamming thresholds from 0 to 6")
    index = defaultdict(list)
    for value in sorted(right_hashes):
        for shift in (0, 16, 32, 48):
            index[shift, (value >> shift) & 0xffff].append(value)
    masks = (0,) + tuple(1 << bit for bit in range(16)) if threshold >= 4 else (0,)
    # Up to three bit differences guarantee one identical block. Up to six
    # guarantee one block with at most one different bit.
    for left in sorted(left_hashes):
        candidates = set()
        for shift in (0, 16, 32, 48):
            block = (left >> shift) & 0xffff
            for mask in masks:
                candidates.update(index.get((shift, block ^ mask), ()))
        for right in sorted(candidates):
            distance = (left ^ right).bit_count()
            if distance <= threshold:
                yield left, right, distance


def _index(rows, field, transform=str):
    grouped = defaultdict(list)
    for row in rows:
        if row[field]:
            grouped[transform(row[field])].append(row)
    return grouped


def audit_data(manifests, output, threshold):
    paths = {split: manifests / f"{split}.csv" for split in OFFICIAL}
    rows = {split: read_rows(path) for split, path in paths.items()}
    exact = {split: _index(items, "sha256") for split, items in rows.items()}
    perceptual = {split: _index(items, "phash", lambda value: int(value, 16))
                  for split, items in rows.items()}
    split_pairs = list(combinations(OFFICIAL, 2))
    exact_counts, near_counts, conflicts = Counter(), Counter(), Counter()

    def exact_rows():
        for first, second in split_pairs:
            key = f"{first}/{second}"
            for hash_value in sorted(exact[first].keys() & exact[second].keys()):
                for left, right in product(exact[first][hash_value], exact[second][hash_value]):
                    exact_counts[key] += 1
                    conflicts[key] += left["label_id"] != right["label_id"]
                    yield dict(_pair(left, right), sha256=hash_value)

    def near_rows():
        for first, second in split_pairs:
            for a, b, distance in near_hash_pairs(perceptual[first], perceptual[second], threshold):
                for left, right in product(perceptual[first][a], perceptual[second][b]):
                    if left["sha256"] != right["sha256"]:
                        near_counts[f"{first}/{second}"] += 1
                        yield dict(_pair(left, right), hamming_distance=distance)
            print(f"Compared {first}/{second} perceptual hashes", flush=True)

    write_csv(output / "exact_duplicates.csv", (*PAIR_FIELDS, "sha256"), exact_rows())
    write_csv(output / "near_duplicate_candidates.csv",
              (*PAIR_FIELDS, "hamming_distance"), near_rows())

    group_rows = []
    for field in ("source", "video_id", "patient_id"):
        grouped = {split: _index(items, field) for split, items in rows.items()}
        for first, second in split_pairs:
            for value in sorted(grouped[first].keys() & grouped[second].keys()):
                group_rows.append(dict(field=field, value=value, split_a=first, split_b=second,
                                       count_a=len(grouped[first][value]),
                                       count_b=len(grouped[second][value])))
    write_csv(output / "group_overlap.csv",
              ("field", "value", "split_a", "split_b", "count_a", "count_b"), group_rows)
    source_rows = [
        dict(split=split, source=source, images=count)
        for split, items in rows.items()
        for source, count in sorted(Counter(row["source"] for row in items).items())
    ]
    write_csv(output / "source_counts.csv", ("split", "source", "images"), source_rows)

    keys = [f"{a}/{b}" for a, b in split_pairs]
    all_counts = {
        name: {key: counts[key] for key in keys}
        for name, counts in (("exact_pairs", exact_counts), ("near_candidate_pairs", near_counts),
                             ("exact_pairs_with_conflicting_labels", conflicts))
    }
    findings = {
        **all_counts,
        "manifest_sha256": {split: digest(path) for split, path in paths.items()},
        "near_threshold": threshold,
        "near_hash": "64-bit low-frequency DCT after RGB-to-grayscale and 32x32 Lanczos resize",
        "near_candidates_exclude_exact_bytes": True,
        "source_provenance": {
            "train_validation": "Released spreadsheet Dataset column",
            "test": "Challenge paper, Table I (https://arxiv.org/html/2408.04940v2)",
        },
        "identifier_coverage": {
            field: {split: sum(bool(row[field]) for row in items) for split, items in rows.items()}
            for field in ("source", "video_id", "patient_id")
        },
        "overlapping_group_values": group_rows,
        "limitations": ["Perceptual matches are candidates for review.",
                        "Patient/video independence could not be verified."],
    }
    write_json(output / "findings.json", findings)
    return findings
