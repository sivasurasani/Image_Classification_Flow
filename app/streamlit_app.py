"""Local CapsuleVision research demo."""
import io
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from scipy.special import softmax

from capsulevision.evaluation import decide, frozen_pipeline, load_checkpoint
from capsulevision.training import make_transform

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000


def decode_image(contents):
    if len(contents) > MAX_BYTES:
        raise ValueError("Image exceeds the 10 MB limit.")
    with Image.open(io.BytesIO(contents)) as source:
        if source.format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("Use a PNG, JPEG or WebP image.")
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Image exceeds the 25-megapixel limit.")
        image = source.convert("RGB")
        image.info.clear()
        return image


@st.cache_resource
def load_pipeline(freeze_version):
    selection, fitted, policy = frozen_pipeline()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {name: load_checkpoint(record, device) for name, record in selection["models"].items()}
    return selection, fitted, policy, device, models


@torch.inference_mode()
def classify(image, pipeline):
    selection, fitted, policy, device, models = pipeline
    scores = {}
    for name, model in models.items():
        record = selection["models"][name]
        tensor = make_transform(record["preprocessing"], False)(image).unsqueeze(0).to(device)
        logits = model(tensor).float().cpu().numpy()[0]
        scores[name] = softmax(logits / fitted[name]["temperature"])
        decide(scores[name], policy["threshold"])
    ensemble = np.mean(list(scores.values()), axis=0)
    label, confidence = decide(ensemble, policy["threshold"])
    return int(label), float(confidence), scores, ensemble


def main():
    st.set_page_config(page_title="CapsuleVision", page_icon="🔬")
    st.title("CapsuleVision")
    st.warning("Research demo only. This tool is not clinically validated and must not be used for diagnosis.")
    st.caption("Upload one capsule endoscopy image. The ensemble abstains below 70% confidence.")
    upload = st.file_uploader("Capsule endoscopy image", type=["png", "jpeg", "jpg", "webp"])
    if upload is None:
        return
    try:
        image = decode_image(upload.getvalue())
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Unable to analyze image. Use a readable PNG, JPEG, or WebP within 10 MB and 25 megapixels.")
        return
    st.image(image, width=280)
    st.caption(f"{image.width} × {image.height} pixels")
    if not st.button("Analyze image", type="primary"):
        return
    try:
        with st.spinner("Analyzing image…"):
            freeze_version = Path("artifacts/final_config.json").stat().st_mtime_ns
            pipeline = load_pipeline(freeze_version)
            start = time.perf_counter()
            label, confidence, scores, ensemble = classify(image, pipeline)
            elapsed = (time.perf_counter() - start) * 1000
    except (OSError, ValueError, RuntimeError, ImportError):
        st.error("Unable to analyze image. Check the frozen model artifacts and local model runtime.")
        return
    selection, _, policy, _, _ = pipeline
    labels = [selection["classes"][str(i)] for i in range(10)]
    st.subheader(labels[label].title() if label >= 0 else policy["abstention_label"])
    st.caption(f"Ensemble confidence {confidence:.1%} · threshold 70% · {elapsed:.0f} ms")
    if label < 0:
        st.info("The ensemble did not reach the 70% acceptance threshold. No automated classification is provided.")
    names = {"resnet50": "ResNet-50", "mambavision_t": "MambaVision-T"}
    columns = st.columns(2)
    for column, (name, probabilities) in zip(columns, scores.items()):
        top = int(probabilities.argmax())
        column.metric(names[name], labels[top].title())
        loss = selection["models"][name]["loss"]
        column.caption(f"{probabilities[top]:.1%} · {'Weighted CE' if loss == 'inverse_frequency_ce' else 'Standard CE'}")
    st.caption("The models agree on the top class." if len({p.argmax() for p in scores.values()}) == 1
               else "The models disagree on the top class.")
    st.table([
        {"Class": labels[i].title(), **{names[name]: f"{p[i]:.1%}" for name, p in scores.items()},
         "Ensemble": f"{ensemble[i]:.1%}"}
        for i in np.argsort(-ensemble)
    ])


if __name__ == "__main__":
    main()
