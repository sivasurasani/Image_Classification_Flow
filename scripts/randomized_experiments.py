"""Run the four model/loss combinations on each of three randomized splits."""
import argparse
import json
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from capsulevision.data import FIELDS, digest, read_rows, write_csv, write_json

SEEDS = (2027, 2028, 2029)
FRACTIONS = {"train": .70, "val_select": .16, "val_calibrate": .04, "test": .10}
CONFIGS = ("resnet_ce", "mamba_ce", "resnet_weighted", "mamba_weighted")
WORK = Path("artifacts/randomized-experiments")


def split_rows(rows, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[row["sha256"]].append(row)
    def stratum(row):
        return row["label_id"], row["source"]
    totals = Counter(map(stratum, rows))
    ordered = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    ordered.sort(key=lambda key: len(groups[key]), reverse=True)
    assigned = {split: Counter() for split in FRACTIONS}
    result = {split: [] for split in FRACTIONS}
    for key in ordered:
        group = groups[key]
        strata = Counter(map(stratum, group))
        def score(split):
            fraction = FRACTIONS[split]
            return sum(
                count * (totals[s] * fraction - assigned[split][s] - count / 2)
                / (totals[s] * fraction)
                for s, count in strata.items()
            )
        split = max(FRACTIONS, key=score)
        assigned[split].update(strata)
        result[split].extend(dict(row, split=split) for row in group)
    return {split: sorted(items, key=lambda row: row["filepath"])
            for split, items in result.items()}


def prepare():
    source = Path("data/manifests")
    official = json.loads((source / "official_snapshot.json").read_text())
    rows = []
    for split in ("train", "validation", "test"):
        path = source / f"{split}.csv"
        if digest(path) != official[split]["sha256"]:
            raise ValueError(f"Original manifest changed: {path}")
        rows.extend(read_rows(path))
    if len({row["filepath"] for row in rows}) != len(rows) or any(not r["sha256"] for r in rows):
        raise ValueError("Pooled dataset contains repeated paths or missing hashes")
    base = yaml.safe_load(Path("configs/project.yaml").read_text())
    for seed in SEEDS:
        location = WORK / str(seed)
        manifests = location / "manifests"
        splits = split_rows(rows, seed)
        splits["validation"] = sorted(
            [dict(row, split="validation") for kind in ("val_select", "val_calibrate")
             for row in splits[kind]], key=lambda row: row["filepath"]
        )
        snapshot = {}
        for split, items in splits.items():
            if {r["label_id"] for r in items} != {str(i) for i in range(10)}:
                raise ValueError(f"Seed {seed} split {split} lacks a class")
            path = manifests / f"{split}.csv"
            write_csv(path, FIELDS, items)
            snapshot[split] = {"rows": len(items), "sha256": digest(path)}
        write_json(manifests / "official_snapshot.json", {
            split: snapshot[split] for split in ("train", "validation", "test")
        })
        write_json(manifests / "validation_snapshot.json", {
            "seed": seed, "official_validation_sha256": snapshot["validation"]["sha256"],
            "partitions": {key: snapshot[key] for key in ("val_select", "val_calibrate")},
        })
        write_json(location / "split_summary.json", {
            "seed": seed, "grouping": "SHA-256", "target_fractions": FRACTIONS,
            "original_manifest_sha256": {key: value["sha256"] for key, value in official.items()},
            "splits": {
                key: {**snapshot[key], "class_counts": Counter(r["label_name"] for r in items),
                      "source_counts": Counter(r["source"] for r in items)}
                for key, items in splits.items()
            },
        })
        config = dict(base, seed=seed, data=dict(base["data"], manifests_dir=manifests.as_posix(),
                                                preserve_official_splits=False))
        project = location / "project.yaml"
        project.write_text(yaml.safe_dump(config), encoding="utf-8")
        for name in CONFIGS:
            run = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
            run.update(base=project.as_posix(), run_id=f"random_{name}_s{seed}")
            (location / f"{name}.yaml").write_text(yaml.safe_dump(run), encoding="utf-8")
        print(seed, {key: val["rows"] for key, val in snapshot.items()}, flush=True)


def execute(root, resnet_weights, mamba_weights):
    import numpy as np
    from capsulevision.evaluation import predict
    from capsulevision.training import class_metrics

    results = []
    for seed in SEEDS:
        location = WORK / str(seed)
        for name in CONFIGS:
            config = location / f"{name}.yaml"
            run = yaml.safe_load(config.read_text())
            output = Path("artifacts/runs") / run["run_id"]
            complete = output / "completed.json"
            if not complete.is_file():
                weights = resnet_weights if run["model"] == "resnet50" else mamba_weights
                command = [sys.executable, "-m", "capsulevision.cli", "train",
                           "--config", str(config), "--weights", str(weights),
                           "--data-root", str(root)]
                if (output / "last.pt").is_file():
                    command.append("--resume")
                subprocess.run(command, check=True)
            metric_file = location / f"{name}_test.json"
            if not metric_file.exists():
                checkpoint = output / "best.pt"
                metadata = json.loads((output / "metadata.json").read_text())
                best = json.loads(complete.read_text())
                test = location / "manifests/test.csv"
                expected = json.loads((location / "split_summary.json").read_text())["splits"]["test"]
                if digest(test) != expected["sha256"]:
                    raise ValueError(f"Test manifest changed: {test}")
                rows = read_rows(test)
                record = dict(run, checkpoint=checkpoint.as_posix(),
                              checkpoint_sha256=digest(checkpoint),
                              best_epoch=best["best_epoch"], preprocessing=metadata["preprocessing"])
                logits, _ = predict(record, rows, root)
                truth = np.array([int(row["label_id"]) for row in rows])
                confusion = np.bincount(10 * truth + logits.argmax(axis=1), minlength=100).reshape(10, 10)
                write_json(metric_file, dict(class_metrics(confusion), seed=seed, condition=name,
                                            validation_macro_f1=best["best_macro_f1"],
                                            test_manifest_sha256=expected["sha256"],
                                            checkpoint_sha256=record["checkpoint_sha256"]))
            results.append(json.loads(metric_file.read_text()))
            fields = ("seed", "condition", "validation_macro_f1", "accuracy", "balanced_accuracy", "macro_f1")
            write_csv(WORK / "results.csv", fields, ({key: row[key] for key in fields} for row in results))
    write_json(WORK / "summary.json", {
        name: {
            metric: {"mean": statistics.mean(values), "sample_std": statistics.stdev(values)}
            for metric in ("accuracy", "balanced_accuracy", "macro_f1")
            for values in ([row[metric] for row in results if row["condition"] == name],)
        } for name in CONFIGS
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--resnet", type=Path)
    parser.add_argument("--mamba", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        if not all((args.root, args.resnet, args.mamba)):
            parser.error("Execution requires --root, --resnet and --mamba")
        execute(args.root, args.resnet, args.mamba)
