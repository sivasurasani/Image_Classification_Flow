"""Generate figures from recorded results without loading models or images."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from capsulevision.data import read_rows
from capsulevision.evaluation import CALIBRATION, SELECTION, read_json

OUTPUT = Path("reports/figures")


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def training_curves(runs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for run, ax in zip(runs, axes.flat):
        rows = read_rows(Path(run["checkpoint"]).parent / "history.csv")
        epochs = [int(row["epoch"]) for row in rows]
        for field, label in (("train_loss", "Training loss"), ("val_loss", "Validation CE"),
                             ("val_macro_f1", "Validation macro-F1")):
            ax.plot(epochs, [float(row[field]) for row in rows], label=label)
        ax.axvline(run["best_epoch"], color="grey", linestyle=":", label="Best epoch")
        ax.set(title=run["run_id"].removesuffix("_s2026"), xlabel="Epoch")
        ax.legend(fontsize=8)
    fig.suptitle("Training on 37,607 images and validation on 12,906 images")
    save(fig, "training_curves")


def calibration_curves(models):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for name, ax in zip(models, axes):
        artifact = read_json(CALIBRATION / f"{name}.json")
        ax.plot([0, 1], [0, 1], "--", color="grey")
        for phase in ("before", "after"):
            bins = artifact[phase]["reliability"]
            ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins],
                    marker="o", label=f"{phase.title()} · ECE {artifact[phase]['ece']:.3f}")
        ax.set(title=name, xlabel="Mean confidence", ylabel="Observed accuracy", xlim=(0, 1),
               ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.suptitle("Temperature calibration on 3,226 calibration-fit images")
    save(fig, "calibration")


def controller_curves(result):
    controller = result["controller"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    curve = [point for point in controller["risk_coverage"] if point["risk"] is not None]
    axes[0].plot([point["coverage"] for point in curve], [point["risk"] for point in curve])
    if controller["accepted_set"]:
        axes[0].scatter(controller["coverage"], 1 - controller["accepted_set"]["accuracy"],
                        color="darkorange", label="Fixed 70% threshold")
        axes[0].legend()
    axes[0].set(xlabel="Coverage (fraction of test images)", ylabel="Error rate among accepted")
    for name, counts in controller["confidence_histograms"].items():
        axes[1].stairs(counts, np.linspace(0, 1, 21), label=name.title())
    axes[1].set(xlabel="Ensemble confidence", ylabel="Test image count")
    axes[1].legend()
    fig.suptitle(f"Test ensemble performance on {result['samples']:,} images")
    save(fig, "test_controller")


def confusion_matrices(models, result, classes):
    labels = [classes[str(i)] for i in range(10)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), layout="constrained")
    for (name, record), pair in zip(models.items(), axes):
        run = record["run_id"]
        validation = read_json(Path(record["checkpoint"]).parent / "metrics_val_select.json")
        for (split, report), ax in zip(
            (("Validation selection (12,906)", validation),
             ("Test (4,385)", result["runs"][run]["test"])), pair
        ):
            counts = np.array(report["confusion_matrix"])
            shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
            ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
            for y, x in np.ndindex(counts.shape):
                ax.text(x, y, str(counts[y, x]), va="center", ha="center", fontsize=7,
                        color="white" if shares[y, x] > 0.5 else "black")
            ax.set(xticks=range(10), yticks=range(10), xticklabels=labels, yticklabels=labels,
                   xlabel="Predicted", ylabel="Released label", title=f"{name} · {split}")
            ax.tick_params(axis="x", labelrotation=55)
    save(fig, "confusion_matrices")


def class_comparison(selection, result):
    labels = [selection["classes"][str(i)] for i in range(10)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for ax, field in zip(axes, ("f1", "recall")):
        for record in selection["runs"]:
            run = record["run_id"]
            ax.plot(labels, result["runs"][run]["test"][field], marker="o",
                    label=run.removesuffix("_s2026"))
        ax.set(ylabel=field.upper(), ylim=(0, 1.05))
        ax.tick_params(axis="x", labelrotation=35)
    axes[0].legend(fontsize=8)
    fig.suptitle("Per-class performance on the 4,385-image test split")
    save(fig, "test_per_class")


def training_distribution(selection):
    selected = next(record for record in selection["runs"] if record["loss"] == "inverse_frequency_ce")
    metadata = read_json(Path(selected["checkpoint"]).parent / "metadata.json")
    labels = [selection["classes"][str(i)] for i in range(10)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    axes[0].bar(labels, metadata["training_class_counts"])
    axes[0].set(yscale="log", ylabel="Image count (log scale)")
    axes[1].bar(labels, metadata["training_class_weights"])
    axes[1].set(ylabel="Inverse-frequency weight")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=35)
    fig.suptitle("Class distribution and weights from 37,607 training images")
    save(fig, "training_distribution")


def randomized_comparison(summary):
    conditions = [
        ("resnet_ce", "ResNet-50 standard"),
        ("resnet_weighted", "ResNet-50 weighted"),
        ("mamba_ce", "MambaVision-T standard"),
        ("mamba_weighted", "MambaVision-T weighted"),
    ]
    metrics = [("accuracy", "Overall accuracy"), ("balanced_accuracy", "Balanced accuracy"),
               ("macro_f1", "Macro-F1")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True, layout="constrained")
    for ax, (metric, title) in zip(axes, metrics):
        for index, (key, _) in enumerate(conditions):
            result = summary[key][metric]
            mean, spread = result["mean"] * 100, result["sample_std"] * 100
            ax.errorbar(mean, index, xerr=spread, fmt="o", capsize=4,
                        color="#205781" if index < 2 else "#8b4d15")
            ax.annotate(f"{mean:.2f}", (mean, index), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9)
        ax.set(title=title, xlabel="Score (%)", xlim=(79, 97))
        ax.grid(axis="x", alpha=0.25)
    axes[0].set(yticks=range(len(conditions)), yticklabels=[label for _, label in conditions],
                ylim=(3.55, -0.55))
    fig.suptitle("Randomized mixed-source tests — mean ± sample SD across 3 splits")
    save(fig, "randomized_test_comparison")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection = read_json(SELECTION)
    test = read_json(Path("reports/test_metrics.json"))
    training_curves(selection["runs"])
    calibration_curves(selection["models"])
    controller_curves(test)
    confusion_matrices(selection["models"], test, selection["classes"])
    class_comparison(selection, test)
    training_distribution(selection)
    randomized_summary = Path("artifacts/randomized-experiments/summary.json")
    if randomized_summary.is_file():
        randomized_comparison(read_json(randomized_summary))
