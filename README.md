# CapsuleVision dual-model classifier

Course research project for ten-class capsule endoscopy classification. The
repository contains environment checks, model constructors, experiment
configuration, a CV2024 dataset audit, and standard and weighted cross-entropy
training, temperature calibration, frozen test evaluation, and a local
Streamlit research demo.

## Results at a glance

| Evaluation | Best result to compare | What the split measures |
|---|---|---|
| Official CV2024 test | Standard ResNet-50 achieved 35.09% balanced accuracy and 13.14% overall accuracy | Transfer to the 4,385-image AIIMS-only test set |
| Randomized mixed-source tests | Standard MambaVision-T averaged 94.87% overall accuracy and 0.8638 macro-F1 | Performance across three grouped splits of the pooled releases |

The randomized protocol changes both training coverage and the test
population. Its results answer a separate question from the official
benchmark. See the [official evaluation](reports/final_methodology.md)
and [split integrity audit](reports/audit_summary.md).

### Result figures

![Randomized mixed-source comparison across three splits](reports/figures/randomized_test_comparison.png)

- [Official validation and test confusion matrices](reports/figures/confusion_matrices.png)
- [Per-class F1 and recall](reports/figures/test_per_class.png)
- [Official test coverage and confidence](reports/figures/test_controller.png)

## Set up the environment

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
The command does not fetch checkpoints. Raw data, manifests, training logs,
and model weights are gitignored. Aggregate reports are tracked under
`reports/`.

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
export DATA_ROOT="$PWD/data/raw"
export RESNET_WEIGHTS="/absolute/path/to/resnet50-11ad3fa6.pth"
export MAMBA_WEIGHTS="/absolute/path/to/mambavision_tiny_1k.pth.tar"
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

## Run the randomized mixed-source follow-up

Build the official manifests first and use the same three environment
variables from the training setup above. Then run:

```bash
python scripts/randomized_experiments.py --prepare
python scripts/randomized_experiments.py --root "$DATA_ROOT" \
  --resnet "$RESNET_WEIGHTS" --mamba "$MAMBA_WEIGHTS"
```

The preparation step pools the official train, validation, and test
manifests, groups byte-identical images by SHA-256, and targets class and
source proportions when assigning groups. Each of the three seeds
(2027–2029) uses a 70/16/4/10 split for training, checkpoint selection,
reserved calibration, and mixed-source testing. The four conditions
within each seed share one test split. This follow-up scores standalone
models using argmax and leaves its calibration partition unused.

Find the per-seed manifests, 12 test reports, `results.csv`, and
`summary.json` under `artifacts/randomized-experiments/`.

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
to replace an existing final test report. To reproduce that stage from a
clean checkout, back up the tracked `reports/test_metrics.json` outside the
repository and move it out of the report directory before running the test
command. To view the published results, open the
[final report](reports/final_methodology.md).

### Start the local research demo

Install the demo dependencies as above. A GitHub clone includes the
application source and aggregate results. To run inference, obtain the
frozen artifact bundle or recreate it with the official pipeline. Preserve
the original relative paths and bytes for `artifacts/final_config.json`,
all four `artifacts/runs/*/best.pt` files, both calibrator JSON files in
`artifacts/calibration/`, and `data/manifests/test.csv`. The app checks
these files at startup and loads only the two selected checkpoints for
inference. Raw dataset images are unnecessary for an uploaded prediction.

```bash
STREAMLIT_GLOBAL_DEVELOPMENT_MODE=false python -m streamlit run \
  app/streamlit_app.py --server.address 127.0.0.1 --server.maxUploadSize 10
```

Open http://localhost:8501. The demo uses the frozen calibrated models and processes each image locally
in memory. A score below 70% returns `Not Sure`. It is for research use.
