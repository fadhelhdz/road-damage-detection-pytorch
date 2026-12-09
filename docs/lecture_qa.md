# Road-Damage Detection — Lecture Q&A Log

Advanced design questions asked at each milestone of the road-damage detection
project, with Fadhel's (ENG029) answers and the mentor review. This is
interview-prep material: reasoning about evaluation, leakage, and metrics —
not syntax.

- **Project:** road-damage detection on the RDD2022 Czech subset (CC BY-SA 4.0)
- **Primary metric:** mAP@[.50:.95]; AP50 as the business headline
- **Status:** 8 milestone stages · 24 questions · 23 reviewed correct, 1 partly correct (M5A Q1: mechanism half stated)
- **Source:** mirrored from the Q&A artifact (`claude.ai/artifact/S1DSFi99HtkC5rKrPwsPdZ`)

> Keep this file as the single source of truth in the repo. Append each new
> milestone's questions here as the lecture continues.

---

## M1 — Problem formulation
*detection, IoU, NMS, loss vs metric*

### M1 · Q1 — why not train on mAP
**Q: Why can't we train the detector by directly maximizing mAP with gradient descent?**

**mAP is not differentiable** with respect to the model's predictions. It
depends on discrete decisions — whether a prediction is a TP/FP, whether its IoU
exceeds a threshold — so it provides no useful gradient for backpropagation.

Detectors instead optimize differentiable surrogates: a **classification loss**
(what the object is) and a **bounding-box regression / localization loss**
(where it is).

- **Key insight:** mAP lacks the differentiability the loss must have.
- **Reviewer:** Correct. The loss is a smooth proxy; mAP is the rank/threshold-based measure of quality.

### M1 · Q2 — AP50 vs mAP@[.5:.95]
**Q: Two models share the same AP50 but model X has higher mAP@[.50:.95]. What is X doing better?**

**Better localization.** mAP@[.50:.95] averages AP over strict IoU thresholds
0.50→0.95, so X produces boxes that overlap ground truth more tightly
(0.75, 0.80, 0.90…). Both may detect a pothole at IoU≥0.50 (equal AP50), but X
is likelier to hit high IoU.

Road-maintenance use case: tight localization matters when the downstream system
estimates the **size, position, or severity** of damage — measuring pothole
dimensions, or prioritizing repairs by extent.

- **Key insight:** Equal AP50, higher strict-IoU = tighter boxes.
- **Reviewer:** Correct, and tied to a concrete downstream need.

### M1 · Q3 — safety-triage threshold
**Q: Under a safety-triage business scenario, which way do you move the confidence threshold, and what does the trade buy?**

**Lower** the confidence threshold so the detector emits more candidate
detections. Recall rises (fewer real defects missed); precision falls (more
false positives accepted).

The operational trade: accept more false alarms / inspection workload in
exchange for reducing the risk of missing a real, safety-critical road defect.

- **Key insight:** Trade precision for recall to lower miss-risk.
- **Reviewer:** Correct — the threshold encodes the business cost of a miss vs a false alarm.

---

## M2 — Repository architecture
*separation, seeding, config*

### M2 · Q1 — eval ⊥ training
**Q: Why must `evaluation/` never import from `training/`? Give a concrete failure it prevents.**

If `evaluation/` imports a training data loader that accidentally includes the
validation/test set, evaluation ends up running on training data and reports
**artificially high performance**. Separation makes that coupling impossible.

- **Key insight:** Import coupling can silently leak train data into eval.
- **Reviewer:** Correct — the separation is a structural guardrail, not just tidiness.

### M2 · Q2 — cudnn determinism cost
**Q: `torch.backends.cudnn.deterministic = True` has a cost. What is it, and when would you turn it off?**

Deterministic mode can be **slower** — PyTorch may fall back to deterministic
algorithms instead of faster autotuned ones.

Keep it on during the early/debugging milestones for reproducibility; consider
turning it off in the final performance/training milestone, **once the pipeline
is stable**, to maximize training speed.

- **Key insight:** Reproducibility while building; speed once stable.
- **Reviewer:** Correct — the right sequencing of the trade.

### M2 · Q3 — fail loud on typos
**Q: A typo'd YAML key (`learnign_rate`) makes a naive loader silently use the default LR. What design choice turns that into a loud crash?**

Validate every YAML key against the expected dataclass fields and **raise on
anything unknown**, instead of silently ignoring it — turning a silent typo into
an immediate, explicit error.

- **Key insight:** Reject unknown keys; fail loud on typos.
- **Reviewer:** Correct — and you implemented exactly this in `config.py` (unknown-key rejection + type coercion).

---

## M3A — Dataset verification
*license, splits, MVP scope*

### M3A · Q1 — unlabeled official test
**Q: The official test set has no labels. What happens if someone evaluates on it anyway — and why is "build your own test split from train" the correct fix, not a hack?**

The code treats "no labels" as "no damage exists here," marks every prediction
wrong and scores 0 (or NaN) — or it quietly skips the images and returns a blank
result. The danger isn't a crash; it's **a number that looks real but means
nothing.**

Building your own split from the train set is correct because the official test
labels are hidden *on purpose* — it's a leaderboard where a server grades your
submission. That leaves train as the only labeled data. Holding out a chunk the
model never trains on is textbook held-out testing when no ready-made test set
exists — not a shortcut. The real hacks would be scoring on training data
(cheating) or on the unlabeled test (impossible).

Honest caveat: the split shares train's distribution, so it measures
**Czech-like roads**, not the official leaderboard number.

- **Key insight:** A meaningless-but-real-looking number is the trap.
- **Reviewer:** Correct, including the distribution caveat most people omit.

### M3A · Q2 — ShareAlike & weights
**Q: Does CC BY-SA's ShareAlike clause force you to open-source your trained model weights?**

**No**, for two reasons. First, the license only triggers on *distribution* —
keep the model internal or serve it behind an API and you've distributed
nothing. Second, ShareAlike applies to a *derivative of the images*, and trained
weights probably aren't one: copyright protects the pictures; weights are
numbers that captured patterns across thousands of images — closer to learned
facts than a re-mix.

What it clearly covers is the **data**: republishing the images, or a
modified/re-annotated dataset, must stay CC BY-SA 4.0 with attribution. So
copyleft sticks to your data, not your model — license the weights how you like,
and credit the dataset in the model card.

- **Key insight:** Copyleft sticks to the data, not the model.
- **Reviewer:** Correct. The "weights aren't a derivative" position is the common/pragmatic view rather than settled law — the hedge is warranted.

### M3A · Q3 — Czech-only MVP
**Q: Why is Czech-only a defensible MVP despite its geographic bias, and which milestone is built to expose that bias?**

An MVP proves the whole pipeline works cheaply, then improves it. Czech is
245 MB vs 12.5 GB, so the full loop — load, split, train, evaluate — runs many
times fast; it's one resolution and camera type, so there's less to build; and
it isolates one question ("can we detect Czech road damage?") from a harder one
("other countries?").

It's defensible, not lazy, because you **name the geographic bias up front** and
scope the claim to Czech roads — the Czech test score stays honest. The bias
only surfaces at the milestone that adds a second country and tests across
domains (train Czech, test held-out Japan/India, measure the drop). That's the
step built to expose it.

- **Key insight:** Isolate one variable, name the bias, expose it later (M11).
- **Reviewer:** Correct — MVP discipline plus an explicit plan to measure the limitation.

---

## M3B — Parser & analysis
*counts, dedup, empty targets*

### M3B · Q1 — measured vs card
**Q: Does your measured per-class count match the dataset card's cited 1,745?**

Measured: D00 988, D10 399, D20 161, D40 197 = **1,745** — matches the card. And
`raw-pass == parser: True`.

That match (zero drops) is itself the evidence the card's taxonomy warning — the
extra `other corruption` label — **doesn't bite for the Czech subset**; those
labels live in other countries' files. The filter stays as a correct no-op that
protects us the moment Japan/India are added.

- **Key insight:** The zero-drop match proves the taxonomy filter is a no-op here.
- **Reviewer:** Correct — self-verified against the cited figure.

### M3B · Q2 — choosing the grouping
**Q: Do near-duplicates exist, and which split-grouping option is justified — A (index blocks), B (perceptual-hash clusters), or C (plain stratified)?**

**Option B** — perceptual-hash clusters as the grouping. *C* is ruled out: dups
aren't rare enough (161 images in clusters), so a naive split lands
near-identical frames on both sides of the train/val boundary. *A* gives false
safety: it assumes consecutive indices imply the same capture run, but there's
no metadata to validate that — and the probe (which A can't use) shows clusters
aren't index-contiguous.

B keys on **pixels, not filenames**, so it works whether or not indices carry
sequence meaning — and it's already computed: the clusters *are* the grouping.

- **Key insight:** Group on pixels (B), not on unvalidated index assumptions (A).
- **Reviewer:** Correct conclusion. (Label the choice B out loud — the reasoning lands on B even where the phrasing wandered.)

### M3B · Q3 — (0,4) for negatives
**Q: Why must the parser return (0,4) boxes for negative images instead of skipping them?**

`(0,4)` is load-bearing in both directions: it's the signal that teaches
**suppression during training**, and the condition that makes **mAP honest about
false positives during eval**. Skipping the image breaks both — and with 62%
negatives, it breaks them badly.

Keeping negatives in, with `(0,4)` ground truth, lets the evaluator correctly
count spurious boxes against precision. The empty-boxes contract has to hold end
to end: parser → Dataset → collate → evaluator, or the metric quietly lies.

- **Key insight:** The empty-boxes contract must hold end-to-end, or the metric lies.
- **Reviewer:** Correct — senior-level. This is the sentence to say out loud in a review.

---

## M3C — Group-aware split
*stratification, frozen test*

### M3C · Q1 — rare-class trust
**Q: Rare classes are present in every fold — but does "present" mean "trustworthy"?**

D20 and D40 appear in all 5 folds and test (D20 25–30 per fold, 28 in test;
D40 ≥29 in folds), so per-class AP is *computable* everywhere. But **present ≠
trustworthy**: ~25 D20 instances per fold is a thin set — high-variance AP (a few
boxes flipping swings it several points), and a jagged precision-recall curve.

Right usage: report D20 AP as **mean ± std across the 5 folds** and treat the
spread as a real confidence interval; a single fold's number is a noisy point
estimate. The deeper point: stratification buys presence and rough balance — it
**cannot manufacture statistical power** that 161 total D20 instances don't have.

- **Key insight:** Stratification buys presence, not statistical power.
- **Reviewer:** Correct — exactly why M10's cross-validation + bootstrap CIs exist.

### M3C · Q2 — carve test first
**Q: Why carve the frozen test set first, rather than make 6 folds and call one of them "test"?**

Because of what you're allowed to look at, and when. The test set's whole value
is being **touched exactly once, at the end**. The CV folds are the opposite —
looked at repeatedly during tuning and model selection, leaking information into
the model.

Carving test first removes those images *before* the CV is even constructed, so
no test image can land in a train/val fold — a barrier built before development,
**quarantined by construction**. Making 6 symmetric folds and anointing one
"test" invites peeking and biased selection, and conflates two different jobs: a
single generalization estimate vs a variance / model-selection tool. Separate
calls keep the "look once" discipline a property of the pipeline, not of your
willpower.

- **Key insight:** Frozen by construction, not by willpower.
- **Reviewer:** Correct — the strongest articulation of test-set hygiene in the set.

### M3C · Q3 — rarest-present bias
**Q: Your stratification label is "rarest present class." What bias does that introduce, and why is it acceptable here?**

The bias: an image with both a common and a rare class (say D00 + D20) is labeled
**D20**, so the stratifier balances it as a D20 image and ignores its D00
content. Common classes get balanced only across the leftover images — precise
for the rare classes, approximate for the common ones.

Acceptable — even desirable — because you stratify to protect the **fragile
quantity**. D00 (988) is well-represented no matter what; D20 (161) can vanish
from a fold, so spend the stratification budget there. A box can only anchor one
stratum, and exact multi-label stratification under a group constraint is much
harder; "rarest present" is a clean, deterministic projection that prioritizes
correctly. The realized numbers confirm it: D20/D40 came out tight across folds,
and D00 still landed 155–191 everywhere — approximate but harmless.

- **Key insight:** Spend the stratification budget on the class that can vanish.
- **Reviewer:** Correct — a deliberate, well-justified ordering of priorities.

---

## M4A — Dataset & model factory
*torchvision contract · transfer learning*

### M4A · Q1 — 1-indexed labels
**Q: Why must labels be 1-indexed with 0 = background? What breaks if you use 0-indexed labels (D00 → 0)?**

The classification head is built with `num_classes` outputs where index 0 is
background and the rest are real categories. torchvision builds the one-hot /
logit target by **indexing at the label value** — matched labels are {1,2,3,4},
so setting column 4 (a D40 match) requires column index 4 to exist → the logits
tensor needs ≥ 5 columns → `num_classes ≥ 5`. With `num_classes=4`, indexing
column 4 is an out-of-bounds error.

If you 0-index (D00 → 0), a real class becomes **indistinguishable from
background**: every D00 object now tells the loss "this region is background,"
the model learns to suppress D00 as non-object, and D00 recall collapses.
Nothing crashes — it trains "successfully" and just quietly never detects your
first class.

- **Key insight:** num_classes must exceed the max label; index 0 is background, never a real class.
- **Reviewer:** Correct — "it trains successfully and silently never detects class 1" is exactly what makes this bug dangerous.

### M4A · Q2 — swap only the cls head
**Q: Why replace only the classification head and keep the pretrained backbone + FPN + box-regression head, given ~1,900 training images?**

Most of the network isn't class-specific. The **backbone (ResNet-50) + FPN**
learn task-agnostic features — edges, textures, multi-scale objectness — and a
crack or pothole is still built from edges and textures the COCO/ImageNet
backbone already represents. The **box-regression head** learns anchor→box
offset refinement, which is class-agnostic geometry ("a box is a box"). Only the
**classification head** is genuinely COCO-specific (90 categories with no
correspondence to your 4), so it must be re-learned; everything else is
warm-started. `trainable_backbone_layers=3` fine-tunes only the later stages,
freezing the most general early filters.

Training from scratch on ~1,900 images would be severe: 23M+ random params
overfit/memorize, you'd need orders of magnitude more labeled images (COCO is
118k) for comparable features, and detection-from-scratch is notoriously
unstable — long schedules and normalization tricks ("Rethinking ImageNet
Pre-training" matched pretrained only with full COCO and much longer training).
Transfer learning here isn't just faster; it's essentially the only path to
usable accuracy.

- **Key insight:** Only the classification head is category-specific; the backbone, FPN and box head all transfer.
- **Reviewer:** Correct, with the right nuance — box regression is class-agnostic geometry — and the apt scratch-training caveat.

### M4A · Q3 — why eval() to infer
**Q: Why must you call `model.eval()` before inference for a detector specifically — name the two distinct things that change.**

**(1) Normalization/dropout switch to inference behavior.** BatchNorm uses its
fixed running mean/var instead of the current batch's statistics (and stops
updating them), and Dropout is disabled — critical with the batch of 1–2 a 6 GB
card forces. (Our backbone uses FrozenBatchNorm and the head GroupNorm, both
mode-invariant, but this is the generic `nn.Module` guarantee you're relying on.)

**(2) The forward path itself changes.** torchvision detectors branch on
`self.training`: train mode runs loss computation, requires targets, and does no
postprocessing; eval mode decodes anchor deltas → boxes, score-thresholds, runs
per-class NMS + top-k, and returns `{boxes, labels, scores}`. Without `eval()`
the model won't emit decoded detections at all — it tries to compute a loss and
errors with no targets.

- **Key insight:** eval() flips both the BN/dropout mode and the whole train-vs-predict forward branch.
- **Reviewer:** Correct — separating the generic nn.Module switch from the detector-specific forward branch is the senior distinction.

---

## M4B — Training loop
*warmup · AMP · val-loss trick — measured: 4 min/epoch, ~76% of 6 GB, stable*

### M4B · Q1 — why LR warmup
**Q: Why does detection training need LR warmup — what happens on step 1 without it, given a fresh classification head on a pretrained backbone?**

The classification head is randomly initialized, so step 1 produces a large,
noisy gradient. At full learning rate that huge update can: **blow the loss to
NaN/Inf** (especially compounded with fp16), **corrupt the pretrained
backbone/FPN features** you're trying to preserve (the whole point of transfer
learning), or knock the optimizer into a bad basin it never recovers from.

Linear warmup ramps the LR from near-zero over the first few hundred iterations,
keeping early updates small until the fresh head settles — then the full LR is
safe.

- **Key insight:** A fresh head at full LR on step 1 can NaN the loss or wreck the pretrained backbone.
- **Reviewer:** Correct — warmup shields the pretrained weights from the fresh head's first large gradient.

### M4B · Q2 — train() for val loss
**Q: To compute validation loss, why must the model be in `.train()` mode? What does `.eval()` give instead?**

`.train()` + `forward(images, targets)` runs anchor matching and the focal +
regression losses and returns the loss dict — the only way to get a number
comparable across epochs on the val set. `.eval()` + `forward(images)` runs
postprocessing and returns predictions; it returns **no loss** and won't accept
targets to score against.

So val loss requires `.train()`, but you don't want gradients or updates — hence
the train-mode/no-grad trick: `model.train()` inside `@torch.no_grad()`, giving
the loss dict while skipping autograd.

- **Key insight:** Only train mode returns a loss; wrap it in no_grad for validation.
- **Reviewer:** Correct — and remember this is a val-loss *signal*, not the model-selection metric (that is val mAP, from M5).

### M4B · Q3 — GradScaler & clip order
**Q: GradScaler: what fp16 failure does it prevent, and what's the correct call order relative to gradient clipping?**

It prevents **gradient underflow**: it multiplies the loss by a large scale
factor before `backward()` so fp16 gradients are pushed into the representable
range instead of flushing to zero. After backprop the gradients are unscaled
before the optimizer uses them, and the scale is adjusted dynamically — skip the
step and lower the scale on Inf/NaN, raise it after a run of good steps.

Order:

`scaler.scale(loss).backward()` → `scaler.unscale_(optimizer)` →
`clip_grad_norm_(...)` → `scaler.step(optimizer)` → `scaler.update()`

The critical rule: **unscale before clipping.** Clipping scaled gradients would
clip to `grad_clip × scale_factor` — an enormous, meaningless threshold — so
clipping would do nothing. On CPU, AMP is off, so this degrades to plain
backward → clip → step.

- **Key insight:** Loss-scaling stops fp16 underflow; you must unscale before clipping or the clip is meaningless.
- **Reviewer:** Correct and complete — the unscale-before-clip reasoning matches `engine.py` exactly.

## M5A — Evaluation results
*fold-0 val, 485 images · epoch 2 (lowest val loss 0.471): mAP 0.0366, AP50 0.1271, AP75 0.0076 · epoch 15 (val loss 1.422): mAP 0.0457, AP50 0.1317, AP75 0.0244*

### M5A · Q1 — val loss vs mAP
**Q: Val loss was lowest at an early epoch. Which checkpoint has higher mAP? Explain a concrete mechanism by which the final epoch can have higher mAP despite worse val loss.**

last.pt has higher mAP despite higher validation loss (0.0457 vs. 0.0366). RetinaNet’s validation loss includes classification and box regression over many anchors. One possible mechanism is that the final model assigns higher scores to background anchors, increasing loss, while its top-ranked detections fit the real damage more tightly. AP50 barely moved (0.127 → 0.132), while AP75 roughly tripled (0.008 → 0.024). That pattern is consistent with better localization, though the aggregate scores alone can’t establish the cause.

- **Reviewer:** Correct on the direction and on the evidence: AP75 roughly tripled while AP50 moved by 0.005, so the gain is tighter boxes on the detections that are already found. The mechanism is half stated. Say why val loss can rise while AP improves: AP depends only on the *ranking* of scores and on the box overlap of the top detections, while the loss also charges for confidence on every anchor, so confident mistakes cost a lot of loss without changing the ranking much. With val loss tripling (0.471 → 1.422), over-confidence is the first hypothesis to test in the error analysis. Right to say the aggregate scores can't prove the cause.

### M5A · Q2 — perfect predictions → mAP = 1.0
**Q: "Perfect predictions → mAP = 1.0": what exactly must be true for that (scores? IoU? per class?), and why is it the right first unit test?**

A clean test for mAP = 1.0 gives every ground-truth object exactly one prediction of the correct class, with an identical box and a score high enough to survive filtering. The scores can be below 1.0. Identical boxes give IoU 1.0 and pass all ten thresholds. Include at least one object from each class you want to test and keep the fixture below the evaluator’s detection cap. Each tested class should then have precision and recall of 1 at every threshold. It’s a good first unit test because the expected result is known and a failure points to the evaluation pipeline, such as box coordinates, class IDs, or matching.

- **Reviewer:** Correct and complete: one exact-box, correct-class prediction per ground truth, every tested class present, and under the per-image detection cap (the 100-detection cap the epoch-2 eval hit). A known-answer test, so a failure isolates the evaluator, not the model.

### M5A · Q3 — AP50 and mAP@[.5:.95] both
**Q: Why report both AP50 and mAP@[.5:.95]? What does each tell a road-maintenance stakeholder that the other hides?**

AP50 measures how well the detector finds and ranks damage when a loose box is acceptable. That can be enough to flag an area for inspection. mAP@[.5:.95] measures how well detections hold up as tighter boxes are required. That matters when inspectors need to pinpoint damage or assess its extent. AP50 can hide loose boxes, while the average can hide how much performance changes between loose and strict matching. Here, AP75 reveals an improvement that AP50 barely shows.

- **Reviewer:** Correct. AP50 answers "did we find it" (triage for inspection); the strict average answers "is the box tight enough to judge extent". The fold-0 numbers are the case in point.
