# Final Pre-NMS evidence and mathematical loss eligibility (V4.3)

2026-12-15 | Retrospective diagnostic of existing V15 checkpoints. No new training.

**Record reconciliation: PASS. Loss design eligibility: HOLD. Mathematical novelty, overall superiority and statistical significance: NOT ESTABLISHED.**

All 144 configurations and 54,180 image-policy-seed-scale-split cases were reconciled against the original manifest and Kaggle completion records. All reported post-cap maximum-matching and TP/FP counts agree with archived predictions. Count-level reconciliation is not bitwise equality or independent raw inference.

## Pooled held-out test counts

| Policy | Scale | GT | Raw oracle | Localization loss | Confidence-floor loss | NMS loss | Cap loss | Class loss | Greedy loss | TP | FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B | 1 | 2751 | 1551 | 1200 | 671 | 210 | 0 | 262 | 0 | 408 | 93768 |
| B | 0.5 | 2751 | 1541 | 1210 | 758 | 215 | 0 | 248 | 0 | 320 | 94213 |
| B | 0.25 | 2751 | 1477 | 1274 | 851 | 180 | 0 | 232 | 0 | 214 | 100610 |
| M | 1 | 2751 | 1640 | 1111 | 576 | 197 | 0 | 429 | 0 | 438 | 44065 |
| M | 0.5 | 2751 | 1665 | 1086 | 674 | 225 | 0 | 416 | 0 | 350 | 39376 |
| M | 0.25 | 2751 | 1597 | 1154 | 874 | 168 | 0 | 388 | 0 | 167 | 31919 |

Each loss is a sequential difference in one-to-one matching capacity. Raw oracle is all-class fixed-box maximum matching at IoU 0.5 before confidence filtering and NMS, not deployable recall.

## Candidate-level class competition

| Split | Scale | Eligible candidates (M) | Pothole argmax | Crack argmax | Manhole argmax | Manhole share |
|---|---:|---:|---:|---:|---:|---:|
| test | 0.25 | 8171 | 2549 | 2157 | 3465 | 42.41% |
| test | 0.5 | 10759 | 3909 | 2379 | 4471 | 41.56% |
| test | 1.0 | 11611 | 4333 | 2498 | 4780 | 41.17% |
| validation | 0.25 | 7403 | 3053 | 2156 | 2194 | 29.64% |
| validation | 0.5 | 8732 | 3945 | 2253 | 2534 | 29.02% |
| validation | 1.0 | 9059 | 4283 | 2248 | 2528 | 27.91% |

Eligible raw candidates overlap at least one pothole GT at IoU >= 0.5; these are not independent objects. The larger class-capacity loss for M is consistent with competition but does not isolate a causal effect of loss, assignment or label ambiguity. Raw oracle recall is below 80% at each individual resolution; score-only repair cannot reach that target with those fixed boxes.

## Literature and eligibility

Quality-aware confidence (GFL, VarifocalNet), task alignment (TOOD), and road-domain quality-aware assignment already exist. Manhole covers as confounders have been reported. See Final_Loss_Closest_Prior_Art.csv; full-text novelty audit and exact journal policy remain incomplete. Generic weighted BCE, IoU-loss substitution or pairwise weighting are not established novelty.

A potential development-only hypothesis is to test whether a class-specific competition penalty recovers pothole matches while preserving FP reduction, under localization and quality-aware controls. No formula selected or training launched. Freeze meaningful effects and budget before pilot; preserve historical test as exploratory and obtain independent confirmatory evidence for any new claim. Existing four-fold significance and baseline competency limitations remain.

## Publication decision

F01-F04 and F06-F07 remain HOLD; F05 record reconciliation passes but the scientific gate remains HOLD for broader superiority or new loss claims. No manuscript change, submission, new architecture or training. JVCIR remains provisional.
