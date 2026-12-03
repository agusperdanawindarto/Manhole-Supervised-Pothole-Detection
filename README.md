# Manhole-Supervised Pothole Detection

**Companion research repository:** *False-Positive Suppression through Explicit Manhole Supervision in Pothole Detection: A Multi-Resolution and Multi-Seed Empirical Study.*

This controlled exploratory study compares two annotation policies using YOLOX-Tiny. Manuscript target: SN Computer Science. Publication or acceptance is not claimed. This is not a validated deployment or road-safety system.

## Main contribution and research questions

Baseline B supervises pothole and crack. Proposed policy M retains pothole, crack and manhole annotations on the same images. Both use the same YOLOX-Tiny family, matched training settings, CSPDarknet/YOLOPAFPN and the original YOLOX loss (5 × IoU loss + objectness loss + classification loss). The class space and associated supervision targets differ. Explicit manhole supervision is a previously studied idea; the contribution is the controlled empirical comparison and characterization of the observed error trade-off, not a new architecture.

- **RQ1:** How does explicit manhole supervision affect false positives and precision in pothole detection compared with the baseline model?
- **RQ2:** How does image resolution influence the precision–recall trade-off and the consistency of detection performance across folds and random seeds?

The revised RQs are post hoc. The prespecified validation recall target of 80% was not achieved by any of the 72 configurations; all operating-point results use the fallback score floor 0.0001. Lower FP at this floor does not establish superiority at comparable sensitivity.

## Research framework

![Research framework](figures/Fig2_Research_Framework.svg)

## Baseline and proposed method

![Baseline and proposed policy](figures/Fig3_Proposed_Method.svg)

## Dataset and experiment

[Road Damage Dataset: Potholes, Cracks and Manholes](https://doi.org/10.5281/zenodo.17834373), Giordani et al.; [author dataset](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes). 2,009 initial images, 1,505 retained, 640 × 360 pixels, 917 pothole, 1,898 crack and 744 manhole boxes. The source article reports CC BY 4.0; author Kaggle metadata lists MIT. Attribution is retained. No original image archive is redistributed. The frozen derived manifest includes group membership, labels and source hashes.

| Fold | Training | Validation | Test |
|---|---:|---:|---:|
| 0 | 291 | 722 | 492 |
| 1 | 578 | 205 | 722 |
| 2 | 1,214 | 86 | 205 |
| 3 | 927 | 492 | 86 |

Filename-date groups are proxies, not verified independent acquisition routes. No within-fold image-key overlap. YOLO boxes, BGR float32 0–255, bottom pad 114 to 640 × 384, deterministic horizontal flipping (training only), no mosaic or mixup. Evaluation uses native / half / quarter resolution, AREA downsampling and LINEAR reconstruction before padding.

V15: 4 folds × 3 seeds (42, 123, 2025) × 2 policies = **24 training runs**, 3 scales = **72 evaluation records**. YOLOX-Tiny depth 0.33, width 0.375, matched shared random initialization, 40 epochs, batch 16, SGD lr 0.0025, momentum 0.9, weight decay 0.0005, 3 warmup epochs then cosine decay. Class-aware NMS 0.45, top 300 detections/image; greedy pothole matching at IoU ≥ 0.5; COCO AP maxDets 100.

## Actual dataset images and annotations

Four fixed held-out examples (one per fold) from the original road dataset. These are **real photographs**, not AI-generated or synthetic roads.

![Actual original road images from the four folds](figures/visual_evaluation/dataset_originals.jpg)

![Ground-truth annotations: pothole, crack and manhole](figures/visual_evaluation/dataset_annotations.jpg)

**Ground-truth colors:** green = pothole, cyan = crack, orange = manhole. Class counts refer to annotated bounding boxes, not unique images.

### Spatial resolution simulation

![Actual resolution simulation and bottom padding](figures/visual_evaluation/resolution_simulation.jpg)

The same image is evaluated at native, half (320 × 180) and quarter (160 × 90) resolution, then reconstructed to 640 × 360 and padded to 640 × 384. This is an image-degradation simulation, not a driving simulator.

## Actual results — V15

| Scale | FP B | FP M | FP reduction | Precision B | Precision M | Recall B | Recall M | F1 B | F1 M | AP50 B | AP50 M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100% | 93,768 | 44,065 | 53.01% | 0.90% | 1.18% | 21.98% | 19.01% | 1.69% | 2.17% | 1.76% | 2.00% |
| 50% | 94,213 | 39,376 | 58.21% | 0.77% | 1.13% | 17.54% | 16.82% | 1.45% | 2.05% | 1.99% | 2.73% |
| 25% | 100,610 | 31,919 | 68.27% | 0.68% | 0.86% | 12.29% | 8.68% | 1.27% | 1.50% | 1.34% | 1.04% |

![False positives](figures/Fig5_False_Positives.svg)

![Precision and recall](figures/Fig6_Precision_Recall.svg)

FP counts sum repeated seed evaluations, not unique road events. Other metrics are equal-weight fold–seed macro averages. FP decreased in 32/36 matched comparisons; mean precision and F1 increased at all three scales. Mean recall decreased at every scale. MCR changed in mixed directions. Fold-level exploratory intervals include zero. Statistical significance, superiority at equal recall and external SOTA superiority are not established.

## Qualitative evaluation and comparative error analysis

The following panels use **actual saved test predictions** at seed 42. Each row compares the ground truth, baseline B and manhole-supervised policy M on the same held-out image. Samples were selected lexicographically within each fold using the same fixed rule as the paper, without selecting on model performance.

**Prediction legend:** green solid = true positive (TP); red dashed = false positive (FP); yellow dotted = false negative (FN, missed ground-truth pothole). All matched TP and missed pothole boxes are shown; only the six highest-confidence FP boxes are displayed for readability. Panel counts include **all** retained pothole predictions, not just the displayed boxes. Greedy one-to-one IoU ≥ 0.5 matching and score floor 0.0001.

### Native resolution: folds 0 and 1

![Baseline versus proposed prediction errors in folds 0 and 1](figures/visual_evaluation/errors_folds_0_1.jpg)

### Native resolution: folds 2 and 3

![Baseline versus proposed prediction errors in folds 2 and 3](figures/visual_evaluation/errors_folds_2_3.jpg)

| Fold | B: TP / FP / FN | M: TP / FP / FN | Interpretation |
|---|---:|---:|---|
| 0 | 0 / 25 / 1 | 0 / 33 / 1 | More FP under M; both miss the pothole |
| 1 | 0 / 0 / 3 | 0 / 0 / 3 | Both miss all three potholes |
| 2 | 1 / 11 / 0 | 1 / 11 / 0 | Equal counts |
| 3 | 0 / 10 / 1 | 0 / 12 / 1 | More FP under M; both miss the pothole |

### Same-image comparison under three resolution conditions

![Actual comparative TP, FP and FN at 100, 50 and 25 percent resolution](figures/visual_evaluation/errors_multiresolution.jpg)

| Fold 0 scale | Baseline TP / FP / FN | Proposed TP / FP / FN | Interpretation |
|---|---:|---:|---|
| 100% | 0 / 25 / 1 | 0 / 33 / 1 | Both miss the pothole; M has more FP |
| 50% | 0 / 27 / 1 | 1 / 24 / 0 | M detects the pothole missed by B and has fewer FP |
| 25% | 0 / 28 / 1 | 0 / 9 / 1 | M has fewer FP, but both miss the pothole |

The examples show favorable and unfavorable outcomes. They do not demonstrate a universal per-image improvement or estimate error prevalence. Aggregate results above remain the main empirical evidence.

[Per-image error counts (24 conditions)](figures/visual_evaluation/sample_errors.csv) · [Actual prediction arrays and ground truth](analysis/sample_prediction_records.json) · [Visual provenance and hashes](figures/visual_evaluation/visual_receipt.json) · [Python/Matplotlib error gallery script](analysis/build_error_gallery.py).

**Image attribution:** Giordani et al., Road Damage Dataset: Potholes, Cracks and Manholes, [dataset DOI](https://doi.org/10.5281/zenodo.17834373), [official dataset repository](https://github.com/large-road-damage-datalake/road-damage-dataset-object-detection), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified through resizing, compression, panel layout, simulated degradation, and ground-truth/prediction overlays. Only four source examples are illustrated; the full source image archive is not redistributed. The public gallery does not contain the publisher's article figures.

## V16 baseline competency diagnostic

Two validation-only baseline pilots (folds 0 and 2, seed 42, 80 epochs, COCO pretrained, lr 0.001) both failed the competency criteria. Selected recall was 43.46% and 50.00%, precision 5.83% and 2.11%, AP50 13.91% and 16.28%. Target recall was 80%. Multiple training factors changed; this is not a paired policy comparison. No new test inference was performed.

## Repository contents

- [Exact executed V15 Kaggle scripts](experiments/IJIT_V15/kernels/) and [source template](experiments/IJIT_V15/source/train_eval_template.py)
- [Frozen manifest and source provenance](experiments/IJIT_V15/input/)
- [72 actual evaluation records](experiments/IJIT_V15/results/RQ_summary/actual_metrics.json), [original paired effects](experiments/IJIT_V15/results/RQ_summary/paired_effects.csv), [two-RQ secondary analysis](experiments/IJIT_V15/results/Contribution_Realignment/rq_realignment.json)
- Per-fold/version run configurations, histories, metrics and curves under experiments/IJIT_V15/results/
- [V16 pilot scripts](experiments/IJIT_V16/pilot/) and [pilot results](experiments/IJIT_V16/results/PI_PILOT_GATE_V16.json)
- [Diagnostic audit](experiments/IJIT_V15/Scientific_Diagnostic_Gate/), [figure source](analysis/build_final_framework_proposed.py), [qualitative sample receipt](analysis/Visual_Evidence_Receipt.json)
- [Full per-image records for the four fixed manuscript examples](analysis/sample_prediction_records.json): 24 saved fold/scale/policy prediction arrays, with ground truth, per-panel counts and source archive hashes.
- [SHA-256 artifact inventory](provenance/artifact_inventory.json) and [prediction availability](provenance/PREDICTIONS.md)

## Reproduce the numerical analysis (CPU only)

From the repository root, install SciPy and run:

    python -m pip install scipy
    python experiments/IJIT_V15/reanalyse_two_rq.py

This regenerates the paired summary from saved metrics without training or inference. For GPU reproduction see [instructions](docs/REPRODUCIBILITY.md).

## Limitations and rights

Absolute precision and recall remain low. Route independence and full semantic annotation correctness are unverified; no independent external dataset, efficiency benchmark or confirmatory SOTA claim. YOLOX is pinned to commit 6ddff4824372906469a7fae2dc3206c7aa4bbaee, Apache-2.0; see [attribution](experiments/IJIT_V15/input/ATTRIBUTION.txt) and [upstream license](experiments/IJIT_V15/input/YOLOX_LICENSE.txt). The pretrained and trained weights are not redistributed. No separate license for study-authored code is asserted pending author confirmation. No unpublished manuscript or full source image archive is redistributed. The four attributed CC BY 4.0 dataset examples are included in the visual gallery.

## References used in the framework

[4] Ge et al. YOLOX: Exceeding YOLO Series in 2021. https://doi.org/10.48550/arXiv.2107.08430

[5] Ren et al. YOLOv5s-M: A deep learning network model for road pavement damage detection from urban street-view imagery. https://doi.org/10.1016/j.jag.2023.103335

[6] Giordani et al. Real-world road damage dataset with potholes, cracks, and maintenance holes. https://doi.org/10.1038/s41598-026-46679-4

[7] Zhang et al. Robust variable resolution pixel-level detection of multiple distresses on rural roads. https://doi.org/10.1016/j.aei.2025.103976
