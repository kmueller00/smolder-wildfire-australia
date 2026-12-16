# Model card: ensemble of the three models

[Model info sheet](../../MODEL_INFO_SHEET.md) | [Details](../ensemble.md) | [Back to the overview](../../README.md)

## What it is

Not a trained model. For each pixel and day, the score of the ConvLSTM, the XGBoost model and the U-Net is turned into its
rank among the 2019 scores of the same model, and the three ranks are averaged. The rank maps are fitted on 2019 only, no
weights are fitted, and the value is a rank, not a probability. The U-Net inside is the one with additional inputs.

## Results

| | 2019 (validation) | 2020 (later year) |
|---|---|---|
| pooled AUC-PR | 0.224 | 0.132 |
| Brier skill | 0.138 | 0.074 |
| fire caught at the best-F2 threshold | 41.0 % | 30.8 % |
| land flagged | 0.110 % | 0.066 % |

Above the best single model by 0.014 AUC-PR on 2019 and 0.006 on 2020; the 95 % intervals exclude zero in both years.

## Why it helps, and what it costs

The three models agree on the fire close to earlier fire and differ on the rest of the land, so a flag that two or three of
them give is more likely to be fire than a flag from one. It needs all three models. The gain is small for that price, so
the figures, the maps and the demonstrator show the single models.

## Limits

- Scored once on 2020, but [2020 is not an untouched test year](../../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set).
- Fire that none of the three flags (65 % of the 2020 fire at their thresholds) cannot be found by averaging them.
- One training run of each member.
