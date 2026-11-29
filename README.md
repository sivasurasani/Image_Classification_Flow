# CapsuleVision dual-model classifier

Course research project for ten-class capsule endoscopy classification. The
repository contains environment checks, model constructors, experiment
configuration, a CV2024 dataset audit, and standard and weighted cross-entropy
training, temperature calibration, frozen test evaluation, and a local
Streamlit research demo.

## Run M0

Run from the repository root in Linux or WSL2. The preflight was developed
against Python 3.10 and the CUDA 12.4 PyTorch builds in the existing WSL
environment. To reproduce the package versions in a fresh Python 3.10
environment on Linux x86-64, use the recorded CUDA 12.4 package snapshot:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e '.[data,dev]'
python -m pip check
```

```bash
export PYTHONPATH="$PWD/src"
python -m capsulevision.cli check-environment --output artifacts/preflight/environment.json
python -m capsulevision.cli smoke-models --output artifacts/preflight/smoke.json
python -m pytest -q
```

The smoke command runs a synthetic FP32 forward/backward pass for each model.
It defaults to random initialization. Supply existing files using
`--resnet-weights` and `--mamba-weights` to verify pretrained initialization.
The command does not fetch checkpoints. Reports and datasets are gitignored.

Use the official [TorchVision ResNet-50 IMAGENET1K_V2 checkpoint](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html)
and [NVIDIA MambaVision-T-1K checkpoint](https://huggingface.co/nvidia/MambaVision-T-1K).
TorchVision notes that pretrained weights can carry training dataset terms.
NVIDIA lists NVCLv1 on the Tiny model card.

## Run the CV2024 audit

Extract the official CV2024 archives into `data/raw` with the original folder
names. The importer reads the per-image annotation sheets and uses the labeled
test archive as the single test inventory.

```bash
python -m capsulevision.cli inspect-data --config configs/project.yaml
python -m capsulevision.cli build-manifests --config configs/project.yaml
python -m capsulevision.cli audit-data --config configs/project.yaml
python -m capsulevision.cli split-validation --config configs/project.yaml
```

The commands write local manifests and audit CSVs under `data/`. Use
`--data-root` with the first two commands to point to an extracted release
elsewhere. The audit preserves official membership and reports SHA-256
duplicates separately from perceptual-hash candidates.
See the [train/validation release](https://doi.org/10.6084/m9.figshare.26403469)
and [test release](https://doi.org/10.6084/m9.figshare.27200664).

## Train the standard cross-entropy models

From the repository root in WSL or Linux, activate the tested GPU environment.
Set `DATA_ROOT` to the extracted dataset root and set the weight variables to
the local ImageNet checkpoint files for each architecture.

```bash
export PYTHONPATH=src
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m capsulevision.cli smoke-training --config configs/resnet_ce.yaml --data-root "$DATA_ROOT" --weights "$RESNET_WEIGHTS"
python -m capsulevision.cli smoke-training --config configs/mamba_ce.yaml --data-root "$DATA_ROOT" --weights "$MAMBA_WEIGHTS"
bash scripts/run_standard_ce.sh "$(command -v python)" "$DATA_ROOT" "$RESNET_WEIGHTS" "$MAMBA_WEIGHTS"
```

The runner logs to `artifacts/logs/standard-ce.log`. It completes ResNet-50
before starting MambaVision-T and resumes incomplete runs from their last
completed epoch when invoked again with the same inputs and source code.
Keep the staged dataset and pretrained files available for resume. Each run
writes its history, best and last checkpoints, and best validation metrics
under `artifacts/runs/`. Selection uses the fixed 10-class macro-F1 on
`val_select` only. Read the [split audit](reports/audit_summary.md) alongside
validation metrics.

## Run all four training experiments

```bash
bash scripts/run_all_training.sh "$(command -v python)" "$DATA_ROOT" "$RESNET_WEIGHTS" "$MAMBA_WEIGHTS"
```

The queue waits for any active standard-CE runner, then continues in order:
ResNet-50 standard, MambaVision-T standard, ResNet-50 weighted, and
MambaVision-T weighted. It skips completed runs, resumes compatible
checkpoints, and writes to `artifacts/logs/all-training.log`. Before each
weighted run it checks that real-data optimizer steps succeed. Weighted
runs start independently from the ImageNet checkpoints and use inverse
frequencies from the training manifest. Validation loss is ordinary
cross-entropy for all four runs.

## Calibrate, evaluate, and open the demo

Use the tested WSL GPU environment. Install the reporting and demo dependencies
with `python -m pip install -e '.[demo]'`. Run the following stages in order
when starting a fresh evaluation:

```bash
export PYTHONPATH=src
python -m capsulevision.evaluation select
python -m capsulevision.evaluation calibrate --data-root "$DATA_ROOT"
python -m capsulevision.evaluation freeze
python -m capsulevision.evaluation test --data-root "$DATA_ROOT"
python scripts/report_evaluation.py
```

The test stage requires the labeled release and a matching freeze. It refuses
to replace an existing final test report. For this completed evaluation, go
directly to the [final report](reports/final_methodology.md) or start the demo:

```bash
python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.maxUploadSize 10
```

The demo reads the frozen calibrated models and processes each image locally
in memory. A score below 70% returns `Not Sure`. It is for research use.
