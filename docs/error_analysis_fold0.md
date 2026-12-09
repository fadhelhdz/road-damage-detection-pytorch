# Fold 0 validation error analysis

Analyzed the saved `last.pt` predictions at `4a570c4` with a dirty working tree. `scripts/evaluate.py` and `docs/lecture_qa.md` were modified, and `scripts/error_analysis.py` was untracked. The analysis ran on CPU using the existing prediction dump.

```bash
python scripts/error_analysis.py \
  --preds runs/fold0/2026-12-07_eval_fold0-val_last_4a570c4-dirty/preds.pt \
  --out runs/fold0/2026-12-07_eval_fold0-val_last_4a570c4-dirty/error_analysis.json
```

## Results

Of 485 validation images, 302 (62%) had no labelled boxes. There were 289 ground-truth boxes and 1,932 predictions. At IoU ≥ 0.50, 134 ground-truth boxes matched (46%), 155 were missed, and 1,798 predictions were false positives. D00 accounted for 161 of the 289 ground-truth boxes (56%).

| Class | GT | Predictions | TP | FP | FN |
|---|---:|---:|---:|---:|---:|
| D00 | 161 | 457 | 82 | 375 | 79 |
| D10 | 63 | 838 | 31 | 807 | 32 |
| D20 | 27 | 297 | 11 | 286 | 16 |
| D40 | 38 | 340 | 10 | 330 | 28 |

## What cost AP50 most?

**Finding missed boxes has more headroom than cutting false positives.** With every FP removed and the same true positives kept, the estimated AP50 ceiling is the mean class recall, `(82/161 + 31/63 + 11/27 + 10/38) / 4 = 0.4180`. Of the gap from 0.1317 to 1.0, false positives account for about 0.29 (33%) and misses account for about 0.58 (67%). Read the table as a ranking of where to cut false positives within that smaller share of the gap.

Baseline AP50 was **0.1317**. Removing each FP bucket in turn and recomputing AP50 gave:

| Removed bucket | FP count | AP50 after removal | Change |
|---|---:|---:|---:|
| Background | 761 | 0.1739 | +0.0422 |
| Localisation | 391 | 0.1642 | +0.0324 |
| Other | 479 | 0.1411 | +0.0093 |
| Class confusion | 138 | 0.1352 | +0.0034 |
| Duplicate | 29 | 0.1321 | +0.0004 |

Background had the largest measured effect, and duplicates had the smallest. Localisation cost more AP50 than `other` despite having fewer FPs, so raw counts alone would misrank those two buckets.

`Other` is an FP with IoU below 0.10 against every same-class GT and a best IoU of at least 0.10 but below 0.50 against a different-class GT.

## Misses by size and shape

Missed D10 boxes were smaller and more elongated at the median (55.2 px and 5.5) than all D10 boxes (62.7 px and 5.1). D40 had the smallest median GT box size (37.8 px) and the lowest recall (10/38, or 26%). Medians can hide clusters of misses among the smallest or most elongated boxes. Recall by size and aspect-ratio band would show whether misses concentrate there.

## Open questions

- D10 produced 838 predictions for 63 labelled boxes (13.3 per GT). Which buckets account for its highest-ranked FPs?
- Do some high-ranked background FPs show real damage missing from the annotations?
- The individual bucket gains sum to +0.088 versus an estimated +0.286 for removing all FPs, because higher-ranked FPs in different buckets affect the same precision values. How many of the 155 misses already have a box over the damage with the wrong class, so one mistake counts as both a class-confusion FP and an FN?
