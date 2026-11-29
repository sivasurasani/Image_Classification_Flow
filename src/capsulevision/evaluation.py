"""Select, calibrate, freeze and evaluate the CV2024 models."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from capsulevision.data import digest, read_rows, write_csv, write_json
from capsulevision.models import build_model
from capsulevision.training import ManifestDataset, class_metrics, git_commit, make_transform

RUNS = ("E1_resnet_ce_s2026", "E2_mamba_ce_s2026", "E3_resnet_weighted_s2026",
        "E4_mamba_weighted_s2026")
MANIFESTS = Path("data/manifests")
SELECTION = Path("reports/best_models.json")
CALIBRATION = Path("artifacts/calibration")
FREEZE = Path("artifacts/final_config.json")
CLASS_MAP = Path("configs/classes.json")
POLICY = Path("configs/orchestrator.yaml")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select_models():
    classes = read_json(CLASS_MAP)
    validation = read_json(MANIFESTS / "validation_snapshot.json")
    records = []
    for run_id in RUNS:
        run = Path("artifacts/runs") / run_id
        complete = read_json(run / "completed.json")
        metrics = read_json(run / "metrics_val_select.json")
        metadata = read_json(run / "metadata.json")
        if (metrics["epoch"], metrics["macro_f1"]) != (
            complete["best_epoch"], complete["best_macro_f1"]
        ) or metrics["classes"] != classes or metadata["classes"] != classes:
            raise ValueError(f"Run artifacts disagree for {run_id}")
        if metadata["manifest_sha256"]["val_select"] != validation["partitions"]["val_select"]["sha256"]:
            raise ValueError(f"Validation snapshot changed for {run_id}")
        checkpoint = run / "best.pt"
        history = read_rows(run / "history.csv")
        records.append({
            "run_id": run_id, "model": metadata["run"]["model"], "loss": metadata["run"]["loss"],
            "seed": metadata["project"]["seed"], "best_epoch": metrics["epoch"],
            "macro_f1": metrics["macro_f1"], "val_loss": metrics["loss"],
            "accuracy": metrics["accuracy"], "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_auroc": metrics["macro_auroc"], "epochs": complete["epochs"],
            "training_seconds": sum(float(row["seconds"]) for row in history),
            "peak_allocated_bytes": max(int(row["peak_allocated_bytes"]) for row in history),
            "parameters": metadata["parameters"], "checkpoint": checkpoint.as_posix(),
            "checkpoint_sha256": digest(checkpoint), "preprocessing": metadata["preprocessing"],
        })
    selected = {model: max((r for r in records if r["model"] == model),
                           key=lambda r: (r["macro_f1"], -r["val_loss"], -r["best_epoch"]))
                for model in ("resnet50", "mambavision_t")}
    fields = tuple(key for key in records[0] if key != "preprocessing")
    write_csv(Path("reports/model_comparison.csv"), fields,
              ({key: row[key] for key in fields} for row in records))
    result = {"classes": classes, "models": selected, "runs": records}
    write_json(SELECTION, result)
    return result


def load_checkpoint(record, device="cuda"):
    path = Path(record["checkpoint"])
    if digest(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {record['run_id']}")
    # The verified checkpoint was produced locally. It includes NumPy RNG state.
    state = torch.load(path, map_location="cpu", weights_only=False)
    identity = state["identity"]
    if (identity["run"]["run_id"] != record["run_id"]
        or identity["preprocessing"] != record["preprocessing"]
        or len(state["history"]) != record["best_epoch"]):
        raise ValueError(f"Checkpoint metadata mismatch for {record['run_id']}")
    model = build_model(record["model"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def verified_split(split, classes):
    path = MANIFESTS / f"{split}.csv"
    if split == "val_calibrate":
        expected = read_json(MANIFESTS / "validation_snapshot.json")["partitions"][split]
    else:
        expected = read_json(MANIFESTS / "official_snapshot.json")[split]
    if digest(path) != expected["sha256"]:
        raise ValueError(f"Manifest checksum mismatch for {split}")
    rows = read_rows(path)
    if len(rows) != expected["rows"] or any(
        row["split"] != split or classes.get(row["label_id"]) != row["label_name"] for row in rows
    ):
        raise ValueError(f"Manifest membership or class order mismatch for {split}")
    return rows, expected["sha256"]


@torch.inference_mode()
def predict(record, rows, root):
    print(f"Scoring {record['run_id']} on {len(rows)} images", flush=True)
    model = load_checkpoint(record)
    dataset = ManifestDataset(rows, root, make_transform(record["preprocessing"], False))
    loader = DataLoader(dataset, batch_size=16, num_workers=2, pin_memory=True)
    torch.cuda.reset_peak_memory_stats()
    values, timings = [], []
    for images, _ in loader:
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = model(images.cuda(non_blocking=True)).float().cpu().numpy()
        timings.append(1000 * (time.perf_counter() - start) / len(images))
        values.append(outputs)
    logits = np.concatenate(values)
    if logits.shape != (len(rows), 10) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid logits from {record['run_id']}")
    return logits, {
        "mean_ms": float(np.mean(timings)), "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "batch_size": 16, "precision": "fp32",
    }


def nll(logits, labels):
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels):
    result = minimize_scalar(lambda t: nll(logits / np.exp(t), labels),
                             bounds=(-4, 4), method="bounded")
    if not result.success:
        raise ValueError("Temperature fitting did not converge")
    return float(np.exp(result.x)) if result.fun < nll(logits, labels) else 1.0


def diagnostics(probabilities, labels):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    bins = []
    for index in range(15):
        bucket = np.minimum((confidence * 15).astype(int), 14) == index
        count = int(bucket.sum())
        if count:
            bins.append({"count": count, "mean_confidence": float(confidence[bucket].mean()),
                         "accuracy": float(correct[bucket].mean())})
    return {
        "ece": sum(b["count"] * abs(b["mean_confidence"] - b["accuracy"]) for b in bins)
        / len(labels), "ece_bins": 15, "reliability": bins,
        "brier": float(np.mean(np.sum((probabilities - np.eye(10)[labels]) ** 2, axis=1))),
    }


def labels_of(rows):
    return np.array([int(row["label_id"]) for row in rows])


def calibrate(root):
    selection = read_json(SELECTION)
    rows, manifest = verified_split("val_calibrate", selection["classes"])
    labels = labels_of(rows)
    probabilities = []
    for name, record in selection["models"].items():
        logits, _ = predict(record, rows, root)
        temperature = fit_temperature(logits.astype(np.float64), labels)
        scaled = softmax(logits / temperature, axis=1)
        probabilities.append(scaled)
        write_json(CALIBRATION / f"{name}.json", {
            "model": name, "checkpoint_sha256": record["checkpoint_sha256"],
            "manifest_sha256": manifest, "split": "val_calibrate", "samples": len(labels),
            "classes": selection["classes"], "temperature": temperature,
            "method": "scalar temperature from bounded log-temperature NLL minimization",
            "before": dict(diagnostics(softmax(logits, axis=1), labels), nll=nll(logits, labels)),
            "after": dict(diagnostics(scaled, labels), nll=nll(logits / temperature, labels)),
        })
    write_json(Path("reports/controller_dev.json"),
               {"split": "val_calibrate", "independent_evaluation": False,
                **selective_metrics(np.mean(probabilities, axis=0), labels, 0.70)})


def freeze():
    selection = read_json(SELECTION)
    policy = yaml.safe_load(POLICY.read_text(encoding="utf-8"))
    if policy != {"threshold": 0.70, "weights": [0.5, 0.5], "require_calibrators": True,
                  "abstention_label": "Not Sure"}:
        raise ValueError("Policy disagrees with the project decision contract")
    if selection["classes"] != read_json(CLASS_MAP):
        raise ValueError("Class order changed after selection")
    _, calibration_hash = verified_split("val_calibrate", selection["classes"])
    files = [CLASS_MAP, POLICY, SELECTION, MANIFESTS / "test.csv"]
    files.extend(Path(record["checkpoint"]) for record in selection["runs"])
    files.extend(sorted(Path("src/capsulevision").glob("*.py")))
    files.append(Path("app/streamlit_app.py"))
    for name, record in selection["models"].items():
        path = CALIBRATION / f"{name}.json"
        fitted = read_json(path)
        if (fitted["checkpoint_sha256"] != record["checkpoint_sha256"]
            or fitted["manifest_sha256"] != calibration_hash
            or fitted["classes"] != selection["classes"]
            or not np.isfinite(fitted["temperature"]) or fitted["temperature"] <= 0):
            raise ValueError(f"Invalid calibration artifact for {name}")
        files.append(path)
    frozen = {"policy": policy, "git_commit": git_commit(),
              "sha256": {path.as_posix(): digest(path) for path in files}}
    if FREEZE.exists() and read_json(FREEZE) != frozen:
        raise ValueError("An incompatible final configuration is already frozen")
    write_json(FREEZE, frozen)


def frozen_pipeline():
    frozen = read_json(FREEZE)
    for name, expected in frozen["sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Frozen file changed: {name}")
    selection = read_json(SELECTION)
    fitted = {name: read_json(CALIBRATION / f"{name}.json")
              for name in selection["models"]}
    return selection, fitted, frozen["policy"]


def decide(probabilities, threshold):
    probabilities = np.asarray(probabilities)
    if (probabilities.shape[-1:] != (10,) or not np.isfinite(probabilities).all()
        or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=-1), 1)):
        raise ValueError("Invalid ten-class probabilities")
    confidence = probabilities.max(axis=-1)
    return np.where(confidence >= threshold, probabilities.argmax(axis=-1), -1), confidence


def classification_metrics(probabilities, labels):
    predicted = probabilities.argmax(axis=1)
    matrix = np.bincount(labels * 10 + predicted, minlength=100).reshape(10, 10)
    result = class_metrics(matrix)
    result["macro_auroc"] = (
        float(roc_auc_score(labels, probabilities, multi_class="ovr", labels=list(range(10))))
        if np.all(np.bincount(labels, minlength=10)) else None
    )
    return result


def selective_metrics(probabilities, labels, threshold):
    predicted, confidence = decide(probabilities, threshold)
    accepted = predicted >= 0
    matrix = np.bincount(labels[accepted] * 10 + predicted[accepted],
                         minlength=100).reshape(10, 10)
    normal = labels == 6
    abnormal = ~normal
    rate = lambda mask, population: float(np.sum(mask & population) / np.sum(population)) if population.any() else None
    result = {
        "threshold": threshold, "samples": len(labels), "accepted": int(accepted.sum()),
        "coverage": float(accepted.mean()), "abstention_rate": float((~accepted).mean()),
        "accepted_set": class_metrics(matrix) if accepted.any() else None,
        "full_set_recall": (matrix.diagonal() / np.maximum(np.bincount(labels, minlength=10), 1)).tolist(),
        "normal_to_abnormal_rate": rate(accepted & (predicted != 6), normal),
        "abnormal_to_normal_rate": rate(predicted == 6, abnormal),
        "abnormal_abstention_rate": rate(~accepted, abnormal),
        "risk_coverage": [],
    }
    for cut in sorted(set(np.linspace(0, 1, 101)) | {threshold}):
        kept = confidence >= cut
        result["risk_coverage"].append({
            "threshold": float(cut), "coverage": float(kept.mean()),
            "risk": float((probabilities[kept].argmax(axis=1) != labels[kept]).mean())
            if kept.any() else None,
        })
    return result


def evaluate_final(root):
    output = Path("reports/test_metrics.json")
    if output.exists():
        raise ValueError("Final test was already scored")
    selection, fitted, policy = frozen_pipeline()
    rows, manifest = verified_split("test", selection["classes"])
    labels = labels_of(rows)
    by_run, selected_probs = {}, {}
    for record in selection["runs"]:
        logits, timings = predict(record, rows, root)
        raw = softmax(logits, axis=1)
        metrics = classification_metrics(raw, labels)
        name = record["model"]
        validation_metrics = read_json(Path(record["checkpoint"]).parent / "metrics_val_select.json")
        by_run[record["run_id"]] = {
            "test": metrics, "timings": timings,
            "test_minus_val_macro_f1": metrics["macro_f1"] - record["macro_f1"],
            "test_minus_val_balanced_accuracy": metrics["balanced_accuracy"] - record["balanced_accuracy"],
            "test_minus_val_class_f1": (np.array(metrics["f1"]) - validation_metrics["f1"]).tolist(),
            "test_minus_val_class_recall": (np.array(metrics["recall"]) - validation_metrics["recall"]).tolist(),
        }
        if selection["models"][name]["run_id"] == record["run_id"]:
            probabilities = softmax(logits / fitted[name]["temperature"], axis=1)
            selected_probs[name] = probabilities
            by_run[record["run_id"]]["test_calibration"] = {
                "before": dict(diagnostics(raw, labels), nll=nll(logits, labels)),
                "after": dict(diagnostics(probabilities, labels),
                              nll=nll(logits / fitted[name]["temperature"], labels)),
            }
    ensemble = np.mean(list(selected_probs.values()), axis=0)
    controller = selective_metrics(ensemble, labels, policy["threshold"])
    accepted, confidence = decide(ensemble, policy["threshold"])
    top = ensemble.argmax(axis=1)
    agree = selected_probs["resnet50"].argmax(axis=1) == selected_probs["mambavision_t"].argmax(axis=1)
    controller["agreement"] = {
        name: {"samples": int(mask.sum()), "coverage": float((accepted[mask] >= 0).mean()),
               "ensemble_accuracy": float((top[mask] == labels[mask]).mean())} if mask.any() else None
        for name, mask in (("agree", agree), ("disagree", ~agree))
    }
    controller["confidence_histograms"] = {
        name: np.histogram(confidence[mask], bins=np.linspace(0, 1, 21))[0].tolist()
        for name, mask in (("accepted", accepted >= 0), ("abstained", accepted < 0))
    }
    write_json(Path("reports/controller_metrics.json"), controller)
    write_json(output, {
        "samples": len(rows), "classes": selection["classes"], "manifest_sha256": manifest,
        "frozen_config_sha256": digest(FREEZE), "runs": by_run,
        "ensemble_no_abstention": classification_metrics(ensemble, labels),
        "controller": controller,
    })


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "calibrate", "freeze", "test"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if args.stage == "select":
        select_models()
    elif args.stage == "calibrate":
        calibrate(args.data_root)
    elif args.stage == "freeze":
        freeze()
    else:
        evaluate_final(args.data_root)


if __name__ == "__main__":
    main()
