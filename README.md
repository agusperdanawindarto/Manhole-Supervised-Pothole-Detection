# Manhole-Supervised Pothole Detection

**Companion research repository:** *False-Positive Suppression through Explicit Manhole Supervision in Pothole Detection: A Multi-Resolution and Multi-Seed Empirical Study.*

Aligned with the revised 39-page manuscript (30 numbered equations, 17 tables, 19 figures). This controlled exploratory study compares two annotation policies using YOLOX-Tiny. Manuscript target: SN Computer Science. Publication or acceptance is not claimed. This is not a validated deployment or road-safety system.

## Main contribution and research questions

Baseline B supervises pothole and crack. Proposed policy M retains pothole, crack and manhole annotations on the same images. Both use the same YOLOX-Tiny family, matched training settings, CSPDarknet/YOLOPAFPN and the original YOLOX loss (5 × IoU loss + objectness loss + classification loss). The class space and associated supervision targets differ. Explicit manhole supervision is a previously studied idea; the contribution is the controlled empirical comparison and characterization of the observed error trade-off, not a new architecture.

- **RQ1:** How does explicit manhole supervision affect false positives and precision in pothole detection compared with the baseline model?
- **RQ2:** How does image resolution influence the precision–recall trade-off and the consistency of detection performance across folds and random seeds?

The revised RQs are post hoc. The prespecified validation recall target of 80% was not achieved by any of the 72 configurations; all operating-point results use the fallback score floor 0.0001. Lower FP at this floor does not establish superiority at comparable sensitivity.

## Research framework

![Research framework](figures/Fig2_Research_Framework.svg)

## Baseline and proposed method

![Baseline and proposed policy](figures/Fig3_Proposed_Method.svg)

### Formula and architecture consistency

Both policies inherit the original YOLOX objective; the weighted IoU component in training logs already includes the factor 5. The class selection is the maximum sigmoid class probability, followed by multiplication with sigmoid objectness. Class-aware NMS and the shared top-300 budget follow. These operations are not newly proposed modules.

$
L_{\mathrm{train}}=5L_{\mathrm{IoU}}+L_{\mathrm{obj}}+L_{\mathrm{cls}}
$

$
c_j^*=\underset{c\in C}{\arg\max}\,\sigma(u_{j,c}),\qquad s_j=\sigma(z_j)\sigma(u_{j,c_j^*})
$

[All 30 numbered manuscript equations](docs/EQUATIONS.md) · [Structured equation source](docs/equations.json) · [Formula consistency audit](analysis/validation/Formula_Consistency_Audit.json).

## Dataset and experiment

[Road Damage Dataset: Potholes, Cracks and Manholes](https://doi.org/10.5281/zenodo.17834373), Giordani et al.; [author dataset](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes). 2,009 initial images, 1,505 retained, 640 × 360 pixels, 917 pothole, 1,898 crack and 744 manhole boxes. The source article reports CC BY 4.0; author Kaggle metadata lists MIT. Attribution is retained. No original image archive is redistributed. The frozen derived manifest includes group membership, labels and source hashes.

| Fold | Training | Validation | Test |
|---|---:|---:|---:|
| 0 | 291 | 722 | 492 |
| 1 | 578 | 205 | 722 |
| 2 | 1,214 | 86 | 205 |
| 3 | 927 | 492 | 86 |

Filename-date groups are proxies, not verified independent acquisition routes. No within-fold image-key overlap. YOLO boxes, BGR float32 0–255, bottom pad 114 to 640 × 384, deterministic horizontal flipping (training only), no mosaic or mixup. Evaluation uses native / half / quarter resolution, AREA downsampling and LINEAR reconstruction before padding.

V15: 4 folds × 3 seeds (42, 123, 2025) × 2 policies = **24 training runs**, 3 scales = **72 evaluation records**. YOLOX-Tiny depth 0.33, width 0.375, matched shared random initialization, 40 epochs, batch 16, SGD lr 0.0025, momentum 0.9, weight decay 0.0005, 3 warmup epochs then cosine decay; gradient-norm clipping at 10. Class-aware NMS 0.45, top 300 detections/image; greedy pothole matching at IoU ≥ 0.5; COCO AP maxDets 100.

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

FP counts sum repeated seed evaluations, not unique road events. Other metrics are equal-weight fold–seed macro averages. FP decreased in 32/36 matched comparisons; mean precision and F1 increased at all three scales. Mean recall decreased at every scale. MCR changed in mixed directions. Fold-level exploratory intervals include zero. Statistical significance and overall superiority are not established. The exact matched-recall diagnostic below supports a conditional advantage at native scale and low recall.

## Extended comparative analysis and validation

### Pooled outcomes and fold sensitivity

| Scale | B: TP / FP / FN | M: TP / FP / FN | Pooled recall B | Pooled recall M | FP reduction excluding Fold 0 | Fewer FP without TP loss |
|---|---:|---:|---:|---:|---:|---:|
| 100% | 408 / 93,768 / 2,343 | 438 / 44,065 / 2,313 | 14.83% | 15.92% | 28.11% | 3/12 |
| 50% | 320 / 94,213 / 2,431 | 350 / 39,376 / 2,401 | 11.63% | 12.72% | 33.73% | 5/12 |
| 25% | 214 / 100,610 / 2,537 | 167 / 31,919 / 2,584 | 7.78% | 6.07% | 42.00% | 5/12 |

Pooled counts include repeated seed evaluations, not unique road events. Pooled TP increases at native and half scales, but macro recall decreases at all scales. Joint improvement occurs in 13/36 pairs (11/36 with strictly more TP). Fold 0 accounts for 81.67–85.63% of the aggregate FP reduction. The reduction persists after omitting it. MCR remains mixed; this is not proof of manhole-specific suppression.

### Exact matched-recall diagnostic

| Scale | Minimum recall 5% | Minimum recall 10% | Minimum recall 20% | Pair-mean FP wins | Mean favorable fraction |
|---|---:|---:|---:|---:|---:|
| 100% | 10/12 | 3/6 | 2/3 | 8/12 | 72.78% |
| 50% | 6/8 | 2/3 | 1/3 | 7/11 | 60.60% |
| 25% | 2/4 | 1/3 | 0/2 | 4/12 | 42.48% |

Entries are FP wins / eligible pairs; every retained score and complete score tie is considered. At native scale and minimum recall 5%, aggregate FP decreases from 12,245 to 5,719 (53.30%) at identical TP within each pair. This is a post hoc test-curve diagnostic, not a deployable threshold; achieved recall differs across pairs. Higher-recall evidence is inconsistent. All 144 validation/test TP, FP and FN counts were reproduced from 72 archived predictions.

### Paired effect size and statistical sensitivity

| Scale | FP/image reduction | FP/image d_z | Precision d_z | F1 d_z | FP/image bootstrap sensitivity interval (95%) | Sign-flip p |
|---|---:|---:|---:|---:|---:|---:|
| 100% | 9.00 | 0.730 | 0.655 | 0.655 | [2.44, 21.37] | 0.125 |
| 50% | 9.53 | 0.670 | 0.907 | 0.961 | [1.91, 23.71] | 0.125 |
| 25% | 11.77 | 0.628 | 0.764 | 0.656 | [1.65, 30.52] | 0.125 |

The four fold effects (seeds averaged within each fold) are the analysis units. All 256 ordered resamples of four observed fold effects were enumerated; the percentile intervals are descriptive sensitivity summaries, not population confidence intervals. All six FP/image and precision contrasts have two-sided sign-flip sensitivity p = 0.125, Holm-adjusted p = 0.750. The exploratory t intervals include zero. At native scale and minimum recall 5%, matched-recall FP/image effect size is d_z = 1.452 (four positive fold means). Fold independence and exchangeability are unverified; confirmatory statistical significance is not established.

### Cost-sensitive diagnostic

For the illustrative loss L = FP + lambda × FN, the pooled FP savings are 49,703 / 54,837 / 68,691 and FN savings are 30 / 30 / −47 at native / half / quarter scale. Pooled loss favors M at native and half scale for every nonnegative lambda; at quarter scale it reverses above approximately 1,462. With equal fold–seed weighting of per-image loss, break-even ratios are approximately 1,512 (native) and 773 (quarter); half scale favors M for every nonnegative lambda on average. These are mathematical scenarios, not measured safety or economic costs.

### Independent AP validation

| Scale | AP50 B | AP50 M | AP50:95 B | AP50:95 M | AP50 sign-flip p |
|---|---:|---:|---:|---:|---:|
| 100% | 1.76% | 2.00% | 0.44% | 0.48% | 0.875 |
| 50% | 1.99% | 2.73% | 0.60% | 0.62% | 0.375 |
| 25% | 1.34% | 1.04% | 0.45% | 0.29% | 0.625 |

A separate CPU implementation of the COCO all-area bounding-box AP protocol (101 recall samples, per-class maxDets 100) reproduced 216 AP values across all 72 test evaluations. Maximum absolute discrepancy on the 0–1 scale: 3.47 × 10⁻¹⁸. This validates numerical reproducibility, not model superiority. AP improves descriptively at native and half scale but declines at quarter scale.

**Conclusion:** conditional task-specific FP suppression and precision benefits are supported descriptively. Overall superiority, confirmatory statistical significance and operational reliability are not established. Both revised RQs remain exploratory. No new training or inference was performed.

[Exact recall audit](analysis/validation/Exact_Recall_Superiority_Audit.json) · [Statistical gate JSON](analysis/validation/Statistical_Effect_Size_Gate.json) · [Effect size CSV](analysis/validation/Statistical_Effect_Size_Gate.csv) · [Independent AP validation](analysis/validation/Independent_AP_Validation_Gate.json) · [Reproduction notes](analysis/validation/README.md).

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

**Image attribution:** Giordani et al., Road Damage Dataset: Potholes, Cracks and Manholes, [dataset DOI](https://doi.org/10.5281/zenodo.17834373), [official dataset repository](https://github.com/large-road-damage-datalake/road-damage-dataset-object-detection), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified through resizing, compression, panel layout, simulated degradation, and ground-truth/prediction overlays. The main gallery illustrates four source examples; Appendix A adds four distinct held-out images. The full source image archive is not redistributed. The public gallery does not contain the publisher's article figures.

## Appendix A — complete manuscript visual evidence

The following repository assets complement the 17 manuscript tables and reproduce the appendix figure set. All experimental plots and error examples are based on stored evidence, not new training or inference.

| Manuscript figure | Repository artifact |
|---|---|
| Fig. A1 | [Fold 0 training histories and PR trajectories](figures/Appendix_A1_Fold0_Training_PR.svg) |
| Fig. A2 | [Fold 1 training histories and PR trajectories](figures/Appendix_A2_Fold1_Training_PR.svg) |
| Fig. A3 | [Fold 2 training histories and PR trajectories](figures/Appendix_A3_Fold2_Training_PR.svg) |
| Fig. A4 | [Fold 3 training histories and PR trajectories](figures/Appendix_A4_Fold3_Training_PR.svg) |
| Fig. A5 | [Four additional held-out dataset photographs with ground truth](figures/paper/Appendix_A5_Additional_Dataset_Examples.jpg) |
| Fig. A6 | [Additional Fold 0 comparative errors](figures/paper/Appendix_A6_Fold0_Additional_Errors.jpg) |
| Fig. A7 | [Additional Fold 1 comparative errors](figures/paper/Appendix_A7_Fold1_Additional_Errors.jpg) |
| Fig. A8 | [Additional Fold 2 comparative errors](figures/paper/Appendix_A8_Fold2_Additional_Errors.jpg) |
| Fig. A9 | [Additional Fold 3 comparative errors](figures/paper/Appendix_A9_Fold3_Additional_Errors.jpg) |
| Fig. A10 | [V16 baseline-only recovery histories and validation trajectories](figures/Appendix_A10_V16_Recovery.svg) |

Figures A1–A4 each show six training histories and 18 stored test precision–recall curves; these score-grid diagnostics are not interpolated COCO AP. Figures A5–A9 use four additional held-out photographs, one per fold, selected by filename order before prediction inspection: the first image containing both pothole and manhole annotations, if available, otherwise the first pothole image, excluding the four original examples. Figures A6–A9 compare B and M at seed 42 over the three resolution scales. Counts include all retained pothole predictions; at most six highest-score false positives are drawn. See [Table A8](docs/PAPER_TABLES.md) for the complete additional-example counts. Figure A10 is validation-only: both V16 baseline recovery pilots failed the competency gate, and no V16 proposed fit or held-out test result exists.

**Scientific interpretation:** neither the training losses nor individual qualitative examples establish population-level superiority. The overall and statistical conclusions remain unchanged.

## V16 baseline competency diagnostic

Two validation-only baseline pilots (folds 0 and 2, seed 42, 80 epochs, COCO pretrained, lr 0.001) both failed the competency criteria. Selected recall was 43.46% and 50.00%, precision 5.83% and 2.11%, AP50 13.91% and 16.28%. Target recall was 80%. Multiple training factors changed; this is not a paired policy comparison. No new test inference was performed.

## Complete manuscript tables

The source manuscript contains 17 tables (seven main tables and ten Appendix A tables). [View the full tables directly transcribed from the current Word draft](docs/PAPER_TABLES.md), including all 72 test and 72 validation records, 24 training runs, 16 V16 validation checkpoints, additional per-image errors and fold-level effect sizes. No additional training or inference.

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

Absolute precision and recall remain low. Route independence and full semantic annotation correctness are unverified; no independent external dataset, efficiency benchmark or confirmatory SOTA claim. YOLOX is pinned to commit 6ddff4824372906469a7fae2dc3206c7aa4bbaee, Apache-2.0; see [attribution](experiments/IJIT_V15/input/ATTRIBUTION.txt) and [upstream license](experiments/IJIT_V15/input/YOLOX_LICENSE.txt). The pretrained and trained weights are not redistributed. No separate license for study-authored code is asserted pending author confirmation. No unpublished manuscript or full source image archive is redistributed. The attributed CC BY 4.0 dataset examples are included in the visual gallery and Appendix A.

## References used in the framework

[4] Ge et al. YOLOX: Exceeding YOLO Series in 2021. https://doi.org/10.48550/arXiv.2107.08430

[5] Ren et al. YOLOv5s-M: A deep learning network model for road pavement damage detection from urban street-view imagery. https://doi.org/10.1016/j.jag.2023.103335

[6] Giordani et al. Real-world road damage dataset with potholes, cracks, and maintenance holes. https://doi.org/10.1038/s41598-026-46679-4

[7] Zhang et al. Robust variable resolution pixel-level detection of multiple distresses on rural roads. https://doi.org/10.1016/j.aei.2025.103976

[9] Lee and Han. Vehicle-Mounted Vision Sensing for Large-Scale Road Surface Monitoring: A Multi-Year Field Study of Acquisition Geometry and a Heterogeneous Detection–Classification Pipeline for Pothole Mapping. https://doi.org/10.3390/s26175573


## Supplementary Pre-NMS diagnostic (December 2026)

A separate retrospective extension of the existing V15 study was completed on Kaggle Tesla T4: **144/144 configurations, 54,180/54,180 image evaluations reconciled**. This does not change the SN Computer Science manuscript or establish a novel loss. The supplementary [report](analysis/prenms_v43/Final_PreNMS_Mathematical_Loss_Eligibility_Gate.md), [per-configuration results](analysis/prenms_v43/Full_PreNMS_Job_Validation.csv), [candidate class competition](analysis/prenms_v43/PreNMS_Class_Competition_Audit.csv), and [aggregate verification script](analysis/prenms_v43/verify_aggregate.py) document results, negative findings and limitations. Raw pre-NMS oracle recall remains below 80% at every individual resolution; loss design eligibility remains HOLD, and no new training was performed. Per-image records, underlying predictions and checkpoints remain in the local research archive pending redistribution-rights verification. The original paper and claims above are unchanged.

## Baseline competency recovery (V4.3)

The separate [development-only recovery audit](analysis/baseline_recovery_v43/README.md) completed one 80-epoch baseline fit and 20 evaluation checks; none met the frozen competency gate. No GCPM fit or new test inference was performed. The original manuscript is unchanged; broader superiority is not established.


## Multi-seed cross-detector development validation (V4.4)

The final bounded comparison is complete: 24 detector fits and 72 independently reconciled selected configurations, using three seeds on the same development fold. At matched positive TP under the FP budget, EMS reduces FP in 21 of 35 assessable pairs; 14 favor baseline and one pair has no positive common TP. RetinaNet and YOLOv8n improve in 8/9 comparisons each. No selected configuration meets competency. Statistical significance and overall superiority remain NOT ESTABLISHED. See [aggregate tables, paired effects and vector figures](analysis/multiseed_v44/README.md). These are supplemental development-only results; no new held-out test inference, no new architecture claim, and no unpublished manuscript is distributed. Earlier paper tables refer to the historical draft.
