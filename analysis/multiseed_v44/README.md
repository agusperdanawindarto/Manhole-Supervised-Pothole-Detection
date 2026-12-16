# Multi-seed cross-detector development evidence (V4.4)

This supplemental study adds a 24-fit development-only comparison across Faster R-CNN, RetinaNet, YOLOv8n and YOLO11s (three seeds and two annotation policies; includes the initial four-fit pilot). Each fit uses 20 epochs; all 72 selected configuration-level evaluations and 24 checkpoint hashes were independently reconciled. Historical YOLOX and recovery results are not overwritten.

One previously inspected development fold (1,214 training and 86 validation images, 52 validation potholes) is shared; no new held-out test inference. The intervention is explicit manhole supervision (EMS), not a new architecture. At the highest exact common positive TP count under FP <= 86, EMS lowers FP in 21/35 assessable pairs; 14 favor baseline; one pair has no positive shared TP. RetinaNet and YOLOv8n each improve in 8/9, Faster R-CNN in 1/9, and YOLO11s in 4/8 assessable pairs. All 72 selected configurations fail the frozen competency criterion.

Native paired seed changes are descriptive, with exploratory exact sign-flip sensitivity across three seeds and Holm correction across eight recall/AP50 endpoints. No independent road-group inference, statistical significance, deployment readiness or universal superiority is established. Different detector recipes and internal processing preclude causal cross-architecture ranking.

- [72 configuration-level metrics](Selected_72_Configurations.csv)
- [252 paired metric differences](Paired_Effects_252.csv)
- [Effect summaries](MultiSeed_Effect_Summary.csv)
- [Eight native endpoint tests](Native_Primary_8_Tests.csv)
- [36 highest common TP comparisons](Highest_Common_TP_36.csv)
- [Summary](summary.json)
- [Native paired effect figure](Native_Paired_Seed_Effects.svg)
- [Matched TP figure](Matched_TP_FP_Changes.svg)

Only aggregate derived metrics and vector plots are published here. Raw predictions, checkpoints, dataset images, unpublished manuscripts, and the Ultralytics-dependent training code remain in the controlled research archive pending rights verification. Earlier repository tables refer to the historical manuscript, not the revised unpublished JRE draft.
