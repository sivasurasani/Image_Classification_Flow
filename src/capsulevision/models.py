"""Build the two project backbones with a fresh ten-class head."""
from argparse import Namespace
from pathlib import Path


def build_model(name: str, weights: Path | None = None):
    if weights is not None and not weights.is_file():
        raise FileNotFoundError(f"Local checkpoint does not exist: {weights}")

    import torch
    from torch import nn

    if name == "resnet50":
        from torchvision.models import resnet50

        model = resnet50(weights=None)
        if weights is not None:
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.fc = nn.Linear(model.fc.in_features, 10)
    elif name == "mambavision_t":
        from mambavision import create_model

        model = create_model("mamba_vision_T", pretrained=False)
        if weights is not None:
            with torch.serialization.safe_globals([Namespace]):
                checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            state = checkpoint.get("state_dict", checkpoint)
            model.load_state_dict(
                {key.removeprefix("module."): value for key, value in state.items()}
            )
        model.head = nn.Linear(model.head.in_features, 10)
    else:
        raise ValueError(f"Unknown backbone: {name}")
    return model
