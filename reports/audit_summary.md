# CV2024 split integrity audit

| Official split pair | Byte-identical pairs | Exact pairs with conflicting labels | Perceptual candidates |
|---|---:|---:|---:|
| Train / validation | 229 | 189 | 189,372 |
| Train / test | 0 | 0 | 269 |
| Validation / test | 1 | 1 | 86 |

The 229 train/validation pairs represent 216 distinct SHA-256 hashes. The
validation/test duplicate carries the label ulcer in validation and normal
in test. Official membership and released labels were preserved.

The class-stratified validation partitions share 16 byte-identical pairs.
Training shares 187 exact pairs with validation selection and 42 with
calibration. These overlaps limit the interpretation of validation and
calibration diagnostics. Any deduplicated sensitivity analysis should be
reported separately from the official benchmark.

The perceptual search compares 64-bit low-frequency DCT hashes at Hamming
distance six or less. Its candidate counts exclude byte-identical pairs.
Candidate pairs require review before drawing conclusions about leakage.

AIIMS contributes to all three official splits. KID, KVASIR and SEE-AI occur
in both training and validation. Patient/video independence could not be
verified. The supplied per-image annotations lack verified patient and video
identifiers.

The complete pair lists, source counts, and hash provenance are in
`data/audit/`. Dataset images, derived manifests and detailed audit records
are ignored by Git.
