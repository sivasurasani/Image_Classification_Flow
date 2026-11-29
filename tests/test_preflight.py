import json
from pathlib import Path

import pytest

from capsulevision.cli import main
from capsulevision.models import build_model
from capsulevision.preflight import smoke_one


def test_canonical_class_order():
    path = Path(__file__).resolve().parents[1] / "configs" / "classes.json"
    classes = json.loads(path.read_text(encoding="utf-8"))
    assert [classes[str(index)] for index in range(len(classes))] == [
        "angioectasia", "bleeding", "erosion", "erythema", "foreign body",
        "lymphangiectasia", "normal", "polyp", "ulcer", "worms",
    ]


def test_environment_report_without_data(monkeypatch, tmp_path):
    output = tmp_path / "environment.json"
    monkeypatch.setattr("sys.argv", [
        "capsulevision", "check-environment", "--data-root", str(tmp_path / "missing"),
        "--output", str(output),
    ])
    assert main() == 0
    assert json.loads(output.read_text())["dataset_root_exists"] is False


def test_missing_checkpoint_fails_before_loading(tmp_path):
    with pytest.raises(FileNotFoundError, match="Local checkpoint"):
        build_model("mambavision_t", tmp_path / "missing.pt")


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["resnet50", "mambavision_t"])
def test_cuda_forward_backward(name):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    assert smoke_one(name)["shape"] == [2, 10]
