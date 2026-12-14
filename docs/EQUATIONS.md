# Manuscript equations (1?30)

The expressions below follow the numbered equations in the current Word draft. The structured source is [equations.json](equations.json). The inherited YOLOX training loss is not a new contribution. The cost-sensitive expression is evaluation only, not training.

## Bounding box coordinates

**Equation (1)**

$$
{x}_{min} = W({x}_{c}−\frac{w}{2}),   {x}_{max} = W({x}_{c}+\frac{w}{2})
$$

**Equation (2)**

$$
{y}_{min} = H({y}_{c}−\frac{h}{2}),   {y}_{max} = H({y}_{c}+\frac{h}{2})
$$

## Supervision policies and candidate count

**Equation (3)**

$$
{C}_{B} = \{0, 1\},    {C}_{M} = \{0, 1, 2\}
$$

**Equation (4)**

$$
{{Y}_{i}}^{B} = \{(b,c) ∈ {Y}_{i} : c ∈ {C}_{B}\},   {{Y}_{i}}^{M} = {Y}_{i}
$$

**Equation (5)**

$$
K = 48×80 + 24×40 + 12×20 = 5,040
$$

## IoU and assignment

**Equation (6)**

$$
IoU(a,b) = \frac{A(a ∩ b)}{A(a ∪ b)}
$$

**Equation (7)**

$$
{t}_{j,c} = {q}_{j} I(c = {c}_{j}),   {q}_{j} = IoU({b}_{j},{{b}_{j}}^{*})
$$

**Equation (8)**

$$
N = max(|F|,1),    {o}_{j} = I(j ∈ F)
$$

## YOLOX training objective

**Equation (9)**

$$
BCE(z,t) = max(z,0) − zt + ln(1 + exp(−|z|))
$$

**Equation (10)**

$$
{L}_{IoU} = \frac{1}{N}\sum_{j ∈ F} (1 − {{q}_{j,loss}}^{2})
$$

**Equation (11)**

$$
{L}_{obj} = \frac{1}{N}\sum_{j ∈ Ω} BCE({z}_{j},{o}_{j})
$$

**Equation (12)**

$$
{L}_{cls} = \frac{1}{N}\sum_{j ∈ F} \sum_{c ∈ C} BCE({u}_{j,c},{t}_{j,c})
$$

**Equation (13)**

$$
{L}_{train} = 5{L}_{IoU} + {L}_{obj} + {L}_{cls}
$$

## Class selection and confidence

**Equation (14)**

$$
{{c}_{j}}^{*} = \underset{c ∈ C}{\arg\max} σ({u}_{j,c}),   {s}_{j} = σ({z}_{j})σ({u}_{j,{{c}_{j}}^{*}})
$$

## Preprocessing and validation threshold

**Equation (15)**

$$
{I}_{r} = {U}_{linear}({D}_{area}(I;r);W,H),   r ∈ \{0.5,0.25\}
$$

**Equation (16)**

$$
{X}_{r} = {CHW}_{float32}({Pad}_{bottom}({I}_{r};24,114))
$$

**Equation (17)**

$$
k = ceil(0.80G),   {τ}_{val} = {s}_{(k)}  (k > 0, T ≥ k)
$$

## Metrics and aggregation

**Equation (18)**

$$
P = \frac{TP}{TP + FP},    R = \frac{TP}{TP + FN},    {F}_{1} = \frac{2TP}{2TP + FP + FN}
$$

**Equation (19)**

$$
{FP}_{img} = \frac{FP}{n},    {D}_{FP} = 100 \frac{{FP}_{B} − {FP}_{M}}{{FP}_{B}}
$$

**Equation (20)**

$$
MCR = \frac{|H|}{|E|}
$$

**Equation (21)**

$$
AP(t) = \frac{1}{101}\sum_{l=0}^{100} {p}_{interp}(\frac{l}{100};t)
$$

**Equation (22)**

$$
{AP}_{50} = AP(0.50),   {AP}_{50:95} = \frac{1}{10}\sum_{h=0}^{9} AP(0.50 + 0.05h)
$$

**Equation (23)**

$$
{m}_{macro} = \frac{1}{12}\sum_{f=0}^{3} \sum_{k ∈ S} {m}_{f,k}
$$

**Equation (24)**

$$
{P}_{pool} = \frac{\sum_{f,k} {TP}_{f,k}}{\sum_{f,k} ({TP}_{f,k} + {FP}_{f,k})},   {R}_{pool} = \frac{\sum_{f,k} {TP}_{f,k}}{\sum_{f,k} ({TP}_{f,k} + {FN}_{f,k})}
$$

## Matched recall and statistical sensitivity

**Equation (25)**

$$
{t}^{*} = min\{t ∈ {T}_{B} ∩ {T}_{M} : t ≥ ceil(ρG), t > 0\}
$$

**Equation (26)**

$$
{Δ}_{f} = \frac{1}{3}\sum_{k ∈ S} {Δ}_{f,k},    \overline{Δ} = \frac{1}{4}\sum_{f=0}^{3} {Δ}_{f}
$$

**Equation (27)**

$$
{d}_{z} = \frac{\overline{Δ}}{{s}_{Δ}},    {s}_{Δ} = \sqrt{\frac{\sum_{f=0}^{3} {({Δ}_{f} − \overline{Δ})}^{2}}{3}}
$$

**Equation (28)**

$$
{p}_{sf} = \frac{1}{16}\sum_{v ∈ {\{-1,+1\}}^{4}} I(|\frac{1}{4}\sum_{f=0}^{3} {v}_{f}{Δ}_{f}| ≥ |\overline{Δ}|)
$$

## Cost-sensitive diagnostic

**Equation (29)**

$$
{J}_{λ} = FP + λ FN,    {D}_{J} = {{J}_{λ}}^{B} − {{J}_{λ}}^{M}
$$

**Equation (30)**

$$
{λ}^{*} = \frac{{FP}_{B} − {FP}_{M}}{{FN}_{M} − {FN}_{B}}
$$

In Eq. (10), the unweighted IoU loss uses the recomputed matching-box IoU; the logged iou_loss field already includes its factor of five. In Eq. (17), if the condition fails, use 0.0001. The sign-flip and bootstrap calculations are exploratory sensitivity analyses, not confirmatory inference.
