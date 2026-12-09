# Road-Damage Detection — Lecture Log

The milestone lectures for this project, in the standard 9-part structure
(objective → theory → engineering decisions → implementation plan → your task →
review → validation → advanced questions → portfolio artifact).

- Advanced-question **answers** are logged separately in [`lecture_qa.md`](./lecture_qa.md).
- Working style: one milestone at a time; Fadhel implements, mentor reviews.
- Hardware split: dev on the CPU-only AWS box (no torch); training on WSL2 +
  RTX 3060 6 GB (`uv sync --extra cu132`). `git` is the bridge between them.

---

## Milestone 5A — The evaluation system (mAP)

**Status (2026-10-28):** evaluator **validated** (4/4 known-answer tests pass),
fold-0 baseline **trained** (16 epochs, RTX 3060), both checkpoints **scored**.
Remaining: the three advanced-question answers (→ `lecture_qa.md`).

#### Measured results — fold-0 val (n=485), baseline RetinaNet @512px

| metric | `lowest_val_loss.pt` (epoch 2, val_loss 0.47) | `last.pt` (epoch 15, val_loss 1.42) |
|---|---|---|
| mAP@[.50:.95] | 0.0366 | **0.0457** |
| AP50 | 0.1271 | **0.1317** |
| AP75 | 0.0076 | **0.0244** |
| D00 | 0.0717 | **0.1056** |
| D10 | 0.0362 | **0.0420** |
| D20 | **0.0297** | 0.0197 |
| D40 | 0.0087 | **0.0154** |

**Headline finding:** the final checkpoint has higher mAP on every aggregate
metric *despite 3× worse val loss* — selecting by lowest val loss would have
shipped the worse detector. This is the empirical justification for the
select-by-mAP rule. The lone epoch-2 "win" is D20, the rarest class (~25
instances/fold) — high-variance noise, not a real edge (cf. M3C·Q1).

**Health note:** val loss bottoms at epoch 2 then rises monotonically to 1.42
while train_loss falls to 0.048 — clear overfitting on a small single-fold set
with no augmentation. Absolute numbers are a low baseline floor; augmentation /
regularization are the next levers. Raw metrics in `runs/fold0/metrics_*.json`.

### 1. Learning objective
Build a trustworthy mAP evaluator, understand mAP@[.50:.95] mathematically,
produce the project's first measured accuracy numbers, and empirically test the
"val loss ≠ mAP" claim by scoring both checkpoints.

### 2. Theory — mAP, precisely
- **Precision–Recall per class:** sort predictions by score (desc); each is a TP
  if it matches an unmatched GT of the same class with IoU ≥ threshold, else FP;
  unmatched GT = FN. Sweeping the score threshold traces a PR curve.
- **AP** = area under the (interpolated) PR curve for one class at one IoU
  threshold.
- **AP50 / AP75** = AP at IoU 0.50 / 0.75 (single threshold).
- **mAP@[.50:.95]** = AP averaged over 10 IoU thresholds (0.50, 0.55, …, 0.95),
  then averaged over classes. The primary, field-standard number — it rewards
  both correct ranking and tight localization.
- **AR (average recall):** recall averaged over IoU thresholds, given a max
  number of detections — a recall-focused companion to AP.
- **Aggregation:** compute per-class, then mean. A rare class with noisy AP
  (your D20) drags the mean — which is honest, and why per-class AP matters too.

### 3. Engineering decisions
- Engine: `torchmetrics.detection.MeanAveragePrecision` (pycocotools backend —
  the canonical COCO implementation), `class_metrics=True` for per-class AP.
  `pycocotools` added to deps.
- We do NOT trust it blindly — we validate with synthetic known-answer cases
  (perfect predictions → mAP = 1.0; empty predictions → 0; a deliberately-shifted
  box → AP50 high but AP75 low). The M6 audit philosophy applied from the start.
- Inference in `model.eval()` + `torch.inference_mode()`, batched over the val set.

### 4. Implementation plan
```
src/evaluation/detect_eval.py   run_inference(model, loader, device) -> (preds, targets)
                                 compute_map(preds, targets, class_metrics=True) -> dict
scripts/evaluate.py             load ckpt+config -> val loader -> metrics -> print + save JSON
tests/test_detect_eval.py       synthetic: perfect->1.0, empty->0, shifted-box AP50>AP75
```
preds/targets are lists of dicts in torchmetrics' format (boxes xyxy, scores,
labels). Reuse `ID_TO_CLASS` to label per-class results.

### 5. Your task
1. Add `pycocotools` to `[project].dependencies`; `uv lock`; `uv sync --extra cpu`. *(done)*
2. Build `detect_eval.py` (`run_inference` in eval + inference_mode; `compute_map`)
   and `scripts/evaluate.py`. *(done)*
3. `tests/test_detect_eval.py` — the known-answer cases (CPU, no data): perfect
   predictions → map_50 ≈ 1.0; empty predictions → map ≈ 0; a box shifted so
   IoU ≈ 0.6 → TP at 0.50 but FP at 0.75 (AP50 > AP75). *(done)*
4. **Run a fresh fold-0 baseline on WSL, then `scripts/evaluate.py` on both
   checkpoints** (`lowest_val_loss.pt` = early epoch, `last.pt` = final epoch) on
   the fold-0 val set. Report for each: mAP@[.50:.95], AP50, AP75, per-class AP
   (D00/D10/D20/D40). *(live)*

### 6–7. Review & validation
Mentor reviews the eval logic (eval/inference_mode, correct pred/target format,
per-class decoding) and the known-answer tests. The synthetic cases are the
validation — if perfect → 1.0 and shifted → AP50 > AP75, the evaluator is
trustworthy.

### 8. Advanced questions
1. Val loss was lowest at an early epoch. Predict which checkpoint has higher
   mAP — and explain a concrete mechanism by which the *final* epoch could have
   higher mAP despite worse val loss.
2. "Perfect predictions → mAP = 1.0" — what exactly must be true for that
   (scores? IoU? per class?), and why is it the right first unit test?
3. Why report AP50 and mAP@[.50:.95] both — what does each tell a
   road-maintenance stakeholder that the other hides?

*(Answers go in [`lecture_qa.md`](./lecture_qa.md) under an M5 section once written.)*

### 9. Portfolio artifact
A validated mAP evaluator + the project's first measured accuracy numbers — and,
once both checkpoints are scored, the empirical val-loss-vs-mAP comparison that
is the intellectual centerpiece of the final report.
