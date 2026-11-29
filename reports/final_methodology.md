# CapsuleVision 2024 final evaluation

The 70% controller accepted 2,605 of 4,385 test images (59.41%). It was
correct on 247 accepted images (9.48%) and abstained on 1,780 (40.59%).
The frozen controller performed poorly on this test release. The
Streamlit demo is intended for research and education.

## Protocol

Four independent ImageNet-initialized runs used seed 2026 and the official
37,607-image training set. Weighted CE used inverse class frequencies from
that set. Epoch and model selection used the 12,906-image validation-selection
partition and fixed ten-class macro-F1. The selected checkpoints were
ResNet-50 weighted CE at epoch 16 and MambaVision-T standard CE at epoch 15.

Both temperatures were fitted by minimizing NLL on 3,226 reserved calibration
images. The ensemble averaged the two calibrated ten-class probability vectors
50/50. Its threshold, inputs, checkpoint hashes, calibrators, and source
hashes were frozen before the 4,385-image test evaluation. The repository had
no commit at freeze time, so the freeze records file hashes.

## Model results

| Run | Validation macro-F1 | Test macro-F1 | Test balanced accuracy | Test accuracy | Test macro AUROC | Training time |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 standard CE | 0.8364 | 0.1740 | 35.09% | 13.14% | 0.8111 | 46.2 min |
| ResNet-50 weighted CE | 0.8380 | 0.1340 | 25.79% | 9.56% | 0.7998 | 52.2 min |
| MambaVision-T standard CE | 0.8508 | 0.1558 | 28.10% | 12.91% | 0.7425 | 166.9 min |
| MambaVision-T weighted CE | 0.8420 | 0.1976 | 31.26% | 12.79% | 0.7540 | 144.1 min |

The ensemble without abstention reached 10.65% accuracy, 29.06% balanced
accuracy, and 0.1653 macro-F1. A constant Normal prediction would be 80.41%
accurate because 3,526 test images are Normal. For those 3,526 images,
the unfiltered ensemble predicted Worms 1,771 times, Ulcer 1,650 times,
and Normal 89 times. At the fixed threshold, 63.70% of released Normal
images were accepted as abnormal. Among the 859 released abnormal images,
1.40% were accepted as Normal and 59.37% were abstained. Full-set Normal
recall, counting abstentions as misses, was 0.28%. Accepted-set macro-F1 was
0.0991, averaged over all ten classes with zero scores for undefined classes.

| Selected model | Temperature | Calibration NLL before → after | Calibration ECE before → after | Test ECE after |
|---|---:|---:|---:|---:|
| ResNet-50 weighted CE | 1.9105 | 0.3466 → 0.2526 | 0.0438 → 0.0137 | 0.7566 |
| MambaVision-T standard CE | 1.7552 | 0.2491 → 0.1841 | 0.0430 → 0.0238 | 0.6993 |

Calibration-fit controller accuracy was 97.65% at 92.19% coverage. These
diagnostics use the same examples as the temperature fit. The test results
show that the confidence measured on that partition did not carry over.

## Scope and limitations

The official test split consists of AIIMS data. Training and validation
are mixed-source with a small share of AIIMS images. The observed performance
gap warrants source-specific investigation. These results do not isolate
which dataset differences caused it. The official splits contain duplicates
and label conflicts, and patient/video independence could not be verified.
The single-seed experiment does not measure variability across training seeds.

Machine-readable results include per-class precision, recall, F1 and support,
validation-to-test gaps, confusion matrices, calibration bins, acceptance
and disagreement statistics, and FP32 batched GPU timing. The figures include
training progress, calibration, per-class results, and risk versus coverage.
The risk–coverage curve is descriptive and the threshold remains 70%.

- [Split integrity audit](audit_summary.md)
- [Model comparison](model_comparison.csv)
- [Final test metrics](test_metrics.json)
- [Controller metrics](controller_metrics.json)
- [Figures](figures/)
