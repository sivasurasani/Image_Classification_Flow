"""Local runtime checks and synthetic CUDA forward/backward tests."""
import json
import hashlib
import pickle
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from capsulevision.models import build_model


def _command(*args):
    if shutil.which(args[0]) is None:
        return None
    result = subprocess.run(args, capture_output=True, text=True, timeout=10)
    return result.stdout.strip() if result.returncode == 0 else None


def _emit(report, output):
    payload = json.dumps(report, indent=2)
    print(payload)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")


def environment_report(data_root: Path, output: Path | None):
    packages = {}
    for name in ("torch", "torchvision", "mambavision", "mamba-ssm", "timm", "PyYAML", "pytest"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    cuda = {"available": False}
    try:
        import torch

        cuda.update(available=torch.cuda.is_available(), torch_runtime=torch.version.cuda)
        if cuda["available"]:
            free, total = torch.cuda.mem_get_info()
            cuda.update(device=torch.cuda.get_device_name(), free_bytes=free, total_bytes=total)
    except ImportError as error:
        cuda["import_error"] = str(error)

    _emit({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_commit": _command("git", "rev-parse", "--verify", "HEAD"),
        "packages": packages,
        "cuda": cuda,
        "nvidia_smi": _command(
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv"
        ),
        "working_directory_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "dataset_root": str(data_root),
        "dataset_root_exists": data_root.is_dir(),
        "dataset_top_level_dirs": sorted(p.name for p in data_root.iterdir() if p.is_dir())
        if data_root.is_dir() else [],
    }, output)
    return 0


def smoke_one(name, weights=None):
    import torch
    from torch.nn.functional import cross_entropy

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch runtime is required.")
    torch.manual_seed(2026)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = build_model(name, weights).cuda().train()
    inputs = torch.randn(2, 3, 224, 224, device="cuda")
    targets = torch.tensor([0, 6], device="cuda")
    logits = model(inputs)
    if logits.shape != (2, 10) or not torch.isfinite(logits).all().item():
        raise RuntimeError(f"{name} did not return finite [2, 10] logits.")
    loss = cross_entropy(logits, targets)
    loss.backward()
    gradients = [param.grad for param in model.parameters() if param.grad is not None]
    if not gradients or not all(torch.isfinite(grad).all().item() for grad in gradients):
        raise RuntimeError(f"{name} did not produce finite gradients.")
    torch.cuda.synchronize()
    return {
        "model": name,
        "initialization": "local_checkpoint" if weights is not None else "random",
        "checkpoint_sha256": _sha256(weights) if weights is not None else None,
        "shape": list(logits.shape),
        "precision": "fp32",
        "loss": loss.item(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "elapsed_seconds": time.perf_counter() - start,
    }


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def smoke_models(model, resnet_weights, mamba_weights, output):
    weights = {"resnet50": resnet_weights, "mambavision_t": mamba_weights}
    results = []
    for name in (model,) if model else weights:
        try:
            results.append({"status": "passed", **smoke_one(name, weights[name])})
        except (ImportError, OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
            results.append({"model": name, "status": "failed", "error": str(error)})
    _emit(results, output)
    return int(any(result["status"] == "failed" for result in results))
