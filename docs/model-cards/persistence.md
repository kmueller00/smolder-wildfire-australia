# Model card: persistence

[Model info sheet](../../MODEL_INFO_SHEET.md) | [Back to the overview](../../README.md)

## What it is

The baseline that needs no training. A pixel's score is minus its distance to the nearest fire detected on days D-2 to D.
The only fitted number is the threshold, chosen on 2019: the figures and the README flag pixels within 1.4 px of recent
fire; the tables that compare all models on one sample use that sample's best F2 (2 px).

## Results

| | 2019 | 2020 |
|---|---|---|
| pooled AUC-PR | 0.060 | 0.035 |
| pooled ROC-AUC | 0.935 | 0.936 |
| Brier skill | 0.040 | 0.017 |

At the threshold of the README it catches 27.8 % of the 2020 fire on 0.140 % of the land, about twice the area of the
trained models.

## Limits

It cannot rank fire that starts away from recent fire. Its high ROC-AUC comes from the many pixels far from any fire, which
are easy to rank low.
