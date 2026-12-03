# Scientific Diagnostic Gate — AUTODL-2026-001 / V15
Date: 2026-12-03. Decision: HOLD submission; baseline competency recovery proposal required before further training.

## Scope and provenance
Read-only audit of frozen V15 data, pinned code, histories and saved predictions. No inference, training, threshold tuning, manuscript change or amendment. Script audit_v15.py and diagnostic_results.json are companion evidence; visual_sample.png is a deterministic four-image contact sheet (seed 42, native resolution, top 10 pothole predictions).

## Findings
- Manifest SHA256 4fbca8ec2da0448901c82c53706bdc8ca9a1a46276d0eb2aba6722e205f05522; archive SHA256 67aa8129101ae926ab89fa8b981e292d95c433c4da65d8d6531f451daa31ff82. All 1505 retained image/label hashes, dimensions, label conversion and box bounds checked; no discrepancies, duplicate image hashes or within-fold split overlap. Source-route independence and full semantic label correctness remain unverified.
- 917 pothole, 1898 crack, 744 manhole boxes; 556/917 potholes have area <1024 px2; median pothole width/height 43/19 px. Group sizes 492/722/205/86, train sizes 291/578/1214/927.
- All 24 histories contain 40 epochs and finite total loss. Decreasing loss is not proof of detection competency.
- All 72 saved prediction files audited across validation and test (144 split records); all prediction-key sets and recomputed TP, FP, FN, eligible manholes and confused manholes match saved metrics. Zero invalid saved prediction geometry/class/score values. AP not independently recomputed in this gate.
- Validation recall target 0.80 achieved 0/72; all thresholds fallback 0.0001. Highest validation recall 0.322222. Top-300 prediction cap hit on <1% of held-out images averaged across seed/fold per policy and scale; unlikely to be the dominant limitation among saved predictions. Pre-NMS or below-floor candidates unavailable.

## Diagnostic localization coverage (IoU >=0.5, macro means across fold/seed)
Scale | baseline any-class / pothole-class | explicit manhole any-class / pothole-class
1.0 | 32.74% / 21.98% | 34.36% / 19.01%
0.5 | 26.49% / 17.54% | 31.31% / 16.82%
0.25 | 19.55% / 12.29% | 23.09% / 8.68%
Any-class coverage is a diagnostic upper bound using retained boxes and not deployable recall. Higher any-class coverage but lower correct-class coverage for proposed indicates localization AND classification limitations; does not establish specific causal class confusion. Visual sample shows missed potholes, misplaced detections and false detections outside road surface; only four selected images, not prevalence evidence.

## Decision
Data integrity PASS; stored operating-point metric reproduction PASS; training execution PASS; baseline competency FAIL; comparable recall FAIL; empirical superiority NOT PROVEN; source-route independence HOLD; full semantic label audit HOLD. No claim of new architecture: implementation compares two-class and three-class supervision on the same YOLOX-Tiny architecture.

## PI proposal, not approved or executed
Review representative annotations, class-level confusion and size-stratified errors; obtain documented compatible pretrained checkpoint and verify licensing; use shared validation-only training/checkpoint policy and matched compute; retain fixed 0.80 validation recall target, frozen V15 results, and no retrospective threshold selection on test. Any new tuning is exploratory if existing test groups are reused. For confirmation, obtain genuinely independent route/source-group holdout, or transparently retain exploratory scope. Run a preregistered small pilot only after PI authorization; stop if baseline remains incompetent. If recovery succeeds, compare matched policies under identical protocol. Otherwise pivot or report negative exploratory findings without overstating contribution.
