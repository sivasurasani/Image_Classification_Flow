# CV2024 dataset manifest

The data importer verified that every indexed image has exactly one class in
the released per-image annotations and that the label agrees with the
image folder. It preserved official split membership and indexed one copy of
the test images from the labeled archive. The two released test image copies
matched by filename and SHA-256.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Angioectasia | 1,154 | 497 | 37 |
| Bleeding | 834 | 359 | 334 |
| Erosion | 2,694 | 1,155 | 49 |
| Erythema | 691 | 297 | 17 |
| Foreign body | 792 | 340 | 48 |
| Lymphangiectasia | 796 | 343 | 155 |
| Normal | 28,663 | 12,287 | 3,526 |
| Polyp | 1,162 | 500 | 11 |
| Ulcer | 663 | 286 | 181 |
| Worms | 158 | 68 | 27 |
| **Total** | **37,607** | **16,132** | **4,385** |

| Source | Train | Validation | Test |
|---|---:|---:|---:|
| AIIMS | 224 | 97 | 4,385 |
| KID | 376 | 165 | 0 |
| KVASIR | 27,011 | 11,581 | 0 |
| SEE-AI | 9,996 | 4,289 | 0 |

Training and validation sources come from the workbooks. The organizers
identify the test source in [Challenge paper Table I](https://arxiv.org/html/2408.04940v2).
Files came from the [v3 train/validation release](https://doi.org/10.6084/m9.figshare.26403469.v3)
and [v4 test release](https://doi.org/10.6084/m9.figshare.27200664.v4).

Extraction decoded all images successfully, and indexing produced an empty
exclusion report. The two validation manifests share no paths and cover the
official validation split. With seed 2026, the class-stratified split contains
12,906 selection images and 3,226 calibration images. Membership and CSV
hashes are saved in `data/manifests/validation_snapshot.json`. See
[the audit summary](audit_summary.md) for byte-identical overlap.
