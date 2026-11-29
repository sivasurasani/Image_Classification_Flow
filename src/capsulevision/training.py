"""Single-GPU CV2024 training and validation."""
import json
import math
import random
import subprocess
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from capsulevision.data import digest, read_rows, relative_parts, write_csv, write_json
from capsulevision.models import build_model

LABELS = 10
HISTORY_FIELDS = (
    "epoch", "train_loss", "val_loss", "val_macro_f1", "val_balanced_accuracy",
    "val_accuracy", "learning_rate", "seconds", "peak_allocated_bytes", "peak_reserved_bytes",
)


def preprocessing(model):
    if model == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        preset = weights.transforms()
        return dict(resize=preset.resize_size[0], size=preset.crop_size[0],
                    interpolation=preset.interpolation.value, mean=preset.mean, std=preset.std)
    from mambavision.models.mamba_vision import default_cfgs

    config = default_cfgs["mamba_vision_T"]
    size = config["input_size"][-1]
    return dict(resize=int(size / config["crop_pct"]), size=size,
                interpolation=config["interpolation"], mean=config["mean"], std=config["std"])


def make_transform(spec, training):
    interpolation = transforms.InterpolationMode(spec["interpolation"])
    pipeline = [
        transforms.Resize(spec["resize"], interpolation=interpolation),
        transforms.CenterCrop(spec["size"]),
    ]
    if training:
        pipeline.extend([
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(10, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
        ])
    pipeline.extend([transforms.ToTensor(), transforms.Normalize(spec["mean"], spec["std"])])
    return transforms.Compose(pipeline)


class ManifestDataset(Dataset):
    def __init__(self, rows, root, transform):
        self.entries = [(relative_parts(row["filepath"]), int(row["label_id"])) for row in rows]
        self.root = root
        self.transform = transform

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        parts, label = self.entries[index]
        with Image.open(self.root.joinpath(*parts)) as image:
            return self.transform(image.convert("RGB")), label


def verified_rows(directory, classes):
    official = json.loads((directory / "official_snapshot.json").read_text(encoding="utf-8"))
    validation = json.loads((directory / "validation_snapshot.json").read_text(encoding="utf-8"))
    if validation["official_validation_sha256"] != official["validation"]["sha256"]:
        raise ValueError("Validation partition snapshot is stale")
    results, hashes = {}, {}
    for split, expected in (
        ("train", official["train"]), ("val_select", validation["partitions"]["val_select"])
    ):
        path = directory / f"{split}.csv"
        hashes[split] = digest(path)
        if hashes[split] != expected["sha256"]:
            raise ValueError(f"Manifest checksum mismatch for {split}")
        rows = read_rows(path)
        if len(rows) != expected["rows"] or any(
            row["split"] != split or classes.get(row["label_id"]) != row["label_name"]
            for row in rows
        ):
            raise ValueError(f"Manifest rows do not match the {split} snapshot and class order")
        results[split] = rows
    return results, hashes


def class_metrics(confusion):
    confusion = np.asarray(confusion)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    true_positive = confusion.diagonal()
    precision = true_positive / np.maximum(predicted, 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = 2 * true_positive / np.maximum(support + predicted, 1)
    return {
        "accuracy": float(true_positive.sum() / max(support.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "precision": precision.tolist(), "recall": recall.tolist(),
        "f1": f1.tolist(), "support": support.tolist(), "confusion_matrix": confusion.tolist(),
    }


def smoke_validation_rows(rows, per_class=2):
    selected = []
    counts = [0] * LABELS
    for row in rows:
        label = int(row["label_id"])
        if counts[label] < per_class:
            selected.append(row)
            counts[label] += 1
    return selected


def inverse_frequency_weights(rows):
    counts = np.bincount([int(row["label_id"]) for row in rows], minlength=LABELS)
    if counts.size != LABELS or np.any(counts == 0):
        raise ValueError("Weighted training requires examples for all ten training classes")
    weights = (counts.sum() / (LABELS * counts)).astype(np.float32)
    return counts.tolist(), weights.tolist()


def loss_denominator(batches, class_weights):
    if class_weights is None:
        return sum(len(targets) for _, targets in batches)
    return sum(class_weights[targets].sum().item() for _, targets in batches)


def train_epoch(model, loader, optimizer, scaler, criterion, accumulate, clip, max_steps=None):
    model.train()
    iterator = iter(loader)
    total_loss, samples = 0.0, 0
    total_denominator = 0.0
    class_weights = criterion.weight.cpu() if criterion.weight is not None else None
    steps = 0
    initial_scale = scaler.get_scale()
    while max_steps is None or steps < max_steps:
        batches = list(islice(iterator, accumulate))
        if not batches:
            break
        count = sum(len(targets) for _, targets in batches)
        denominator = loss_denominator(batches, class_weights) if class_weights is not None else count
        optimizer.zero_grad(set_to_none=True)
        for images, targets in batches:
            images = images.cuda(non_blocking=True)
            targets = targets.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                logits = model(images)
                loss = criterion(logits, targets)
            value = loss.detach().item()
            if not math.isfinite(value):
                raise RuntimeError("Non-finite training loss. Check input or try FP32.")
            scaler.scale(loss / denominator).backward()
            total_loss += value
        scaler.unscale_(optimizer)
        gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), clip)
        if not scaler.is_enabled() and not torch.isfinite(gradient_norm).item():
            raise RuntimeError("Non-finite FP32 gradients")
        scaler.step(optimizer)
        previous_scale = scaler.get_scale()
        scaler.update()
        if scaler.get_scale() < previous_scale:
            print(f"Skipped optimizer step {steps + 1} after FP16 gradient overflow", flush=True)
        samples += count
        total_denominator += denominator
        steps += 1
        if max_steps is None and steps % 100 == 0:
            print(f"  {steps} optimizer windows, {samples} examples", flush=True)
    if not samples:
        raise ValueError("Training loader returned no samples")
    if max_steps is not None and scaler.get_scale() < initial_scale:
        print("FP16 smoke test needed scale backoff", flush=True)
    return total_loss / total_denominator, samples


@torch.inference_mode()
def validate(model, loader, criterion, amp, max_batches=None):
    from sklearn.metrics import roc_auc_score

    model.eval()
    confusion = torch.zeros((LABELS, LABELS), dtype=torch.int64, device="cuda")
    total_loss, samples = 0.0, 0
    predictions, labels = [], []
    for images, targets in islice(loader, max_batches):
        images, targets = images.cuda(non_blocking=True), targets.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(images)
            value = criterion(logits, targets).item()
        if not math.isfinite(value):
            raise RuntimeError("Non-finite validation loss")
        total_loss += value
        samples += targets.numel()
        confusion += torch.bincount(targets * LABELS + logits.argmax(1),
                                    minlength=LABELS ** 2).reshape(LABELS, LABELS)
        predictions.append(logits.float().softmax(dim=1).cpu().numpy())
        labels.append(targets.cpu().numpy())
    if not samples:
        raise ValueError("Validation loader returned no samples")
    result = class_metrics(confusion.cpu().numpy())
    result.update(loss=total_loss / samples, samples=samples, macro_auroc=None)
    if all(result["support"]):
        result["macro_auroc"] = float(roc_auc_score(
            np.concatenate(labels), np.concatenate(predictions), multi_class="ovr",
            average="macro", labels=list(range(LABELS)),
        ))
    else:
        result["macro_auroc_unavailable_reason"] = "At least one class is absent"
    return result


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def git_commit():
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def make_metadata(args, config, run, hashes, classes, spec):
    return {
        "project": config, "run": run, "manifest_sha256": hashes, "classes": classes,
        "git_commit": git_commit(),
        "source_sha256": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "pretrained_sha256": digest(args.weights), "preprocessing": spec,
        "precision": args.precision, "data_root": str(args.data_root or config["data"]["root"]),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }


def _checkpoint_state(model, optimizer, scaler, identity, history, best_key, stale, metrics):
    return dict(
        model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
        identity=identity, history=history, best_key=best_key, stale=stale, metrics=metrics,
        random_state=random.getstate(), numpy_state=np.random.get_state(),
        torch_state=torch.random.get_rng_state(), cuda_state=torch.cuda.get_rng_state(),
    )


def _resume(path, model, optimizer, scaler, identity):
    # Resume from an artifact created by this process family in its local run directory.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["identity"] != identity:
        raise ValueError("Resume blocked: training configuration, inputs or source code changed")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["random_state"])
    np.random.set_state(state["numpy_state"])
    torch.random.set_rng_state(state["torch_state"])
    torch.cuda.set_rng_state(state["cuda_state"])
    return state["history"], state["best_key"], state["stale"]


def run_training(args):
    import fcntl

    run = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config = yaml.safe_load(Path(run["base"]).read_text(encoding="utf-8"))
    if run["model"] not in {"resnet50", "mambavision_t"} or run["loss"] not in {
        "standard_ce", "inverse_frequency_ce",
    }:
        raise ValueError("Unsupported training model or cross-entropy objective")
    if Path(run["run_id"]).name != run["run_id"] or run["run_id"] in ("", ".", ".."):
        raise ValueError("Invalid run identifier")
    settings = config["training"]
    if args.micro_batch_size is not None:
        run["micro_batch_size"] = args.micro_batch_size
    micro_batch = run["micro_batch_size"]
    effective = settings["effective_batch_size"]
    if micro_batch <= 0 or effective % micro_batch:
        raise ValueError("Micro-batch size must be a positive divisor of effective batch size")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires the CUDA runtime validated in M0")
    if getattr(args, "steps", 1) < 1:
        raise ValueError("Smoke steps must be positive")
    classes = json.loads(Path(config["classes_file"]).read_text(encoding="utf-8"))
    if set(classes) != {str(index) for index in range(LABELS)}:
        raise ValueError("Invalid canonical class indices")
    rows, hashes = verified_rows(Path(config["data"]["manifests_dir"]), classes)
    spec = preprocessing(run["model"])
    if spec["size"] != settings["image_size"]:
        raise ValueError("Image size disagrees with pretrained preprocessing")
    metadata = json.loads(json.dumps(make_metadata(args, config, run, hashes, classes, spec)))
    root = Path(metadata["data_root"])
    if not root.is_dir():
        raise FileNotFoundError(root)
    purpose = "training-smoke" if args.command == "smoke-training" else "runs"
    output = Path("artifacts") / purpose / run["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Run is already active: {run['run_id']}") from None
        _run_locked(args, output, metadata, rows, root)


def _run_locked(args, output, metadata, rows, root):
    settings = metadata["project"]["training"]
    run, spec = metadata["run"], metadata["preprocessing"]
    seed = metadata["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = build_model(run["model"], args.weights).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16", init_scale=1024)
    validation_criterion = nn.CrossEntropyLoss(reduction="sum")
    criterion = validation_criterion
    if run["loss"] == "inverse_frequency_ce":
        counts, weights = inverse_frequency_weights(rows["train"])
        metadata["training_class_counts"] = counts
        metadata["training_class_weights"] = weights
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device="cuda"), reduction="sum")
    metadata["determinism"] = "PyTorch deterministic algorithms in warning mode"
    metadata["parameters"] = sum(p.numel() for p in model.parameters())
    last = output / "last.pt"
    smoke = args.command == "smoke-training"
    history, best_key, stale = [], None, 0
    if not smoke and args.resume:
        history, best_key, stale = _resume(last, model, optimizer, scaler, metadata)
    elif last.exists():
        raise ValueError(f"{last} already exists. Use --resume.")
    write_json(output / "metadata.json", metadata)
    (output / "config_resolved.yaml").write_text(
        yaml.safe_dump(metadata), encoding="utf-8"
    )
    if history:
        write_csv(output / "history.csv", HISTORY_FIELDS, history)
    train_data = ManifestDataset(rows["train"], root, make_transform(spec, True))
    val_rows = smoke_validation_rows(rows["val_select"]) if smoke else rows["val_select"]
    val_data = ManifestDataset(val_rows, root, make_transform(spec, False))
    loader_options = dict(batch_size=run["micro_batch_size"], num_workers=settings["num_workers"],
                          pin_memory=True)
    max_epochs = 1 if smoke else settings["max_epochs"]
    for epoch in range(len(history) + 1, max_epochs + 1):
        if stale >= settings["early_stopping_patience"]:
            break
        print(f"{run['run_id']} epoch {epoch}/{max_epochs}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        train = DataLoader(train_data, shuffle=True,
                           generator=torch.Generator().manual_seed(seed + epoch), **loader_options)
        val = DataLoader(val_data, generator=torch.Generator().manual_seed(seed), **loader_options)
        head_bias = model.fc.bias if run["model"] == "resnet50" else model.head.bias
        old_head = head_bias.detach().clone() if smoke else None
        train_loss, train_samples = train_epoch(
            model, train, optimizer, scaler, criterion,
            settings["effective_batch_size"] // run["micro_batch_size"],
            settings["gradient_clip_norm"], max_steps=args.steps if smoke else None,
        )
        metrics = validate(model, val, validation_criterion, scaler.is_enabled())
        row = dict(
            epoch=epoch, train_loss=train_loss, val_loss=metrics["loss"],
            val_macro_f1=metrics["macro_f1"], val_balanced_accuracy=metrics["balanced_accuracy"],
            val_accuracy=metrics["accuracy"], learning_rate=optimizer.param_groups[0]["lr"],
            seconds=time.perf_counter() - start, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        print(json.dumps(row), flush=True)
        if smoke:
            if torch.equal(old_head, head_bias.detach()):
                raise RuntimeError("Smoke test did not update the classifier")
            write_json(output / "smoke.json", dict(row, train_samples=train_samples,
                       validation_samples=metrics["samples"], classifier_updated=True))
            return
        history.append(row)
        key = (metrics["macro_f1"], -metrics["loss"], -epoch)
        stale = 0 if best_key is None or key[0] > best_key[0] else stale + 1
        is_best = best_key is None or key > best_key
        if is_best:
            best_key = key
        state = _checkpoint_state(model, optimizer, scaler, metadata, history, best_key, stale, metrics)
        if is_best:
            atomic_checkpoint(output / "best.pt", state)
            write_json(output / "metrics_val_select.json", dict(metrics, epoch=epoch, classes=metadata["classes"]))
        atomic_checkpoint(last, state)
        write_csv(output / "history.csv", HISTORY_FIELDS, history)
    write_json(output / "completed.json", dict(epochs=len(history), best_epoch=-best_key[2],
               best_macro_f1=best_key[0], stopped_early=len(history) < settings["max_epochs"]))
