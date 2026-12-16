# Model card: U-Net

[Model info sheet](../../MODEL_INFO_SHEET.md) | [Details](../unet.md) | [Back to the overview](../../README.md)

## The models

Three runs, all with the loss, patch size (384 px), 50 epoch schedule, seed (123) and checkpoint averaging of the ConvLSTM.
All days enter as stacked channels: one 1 by 1 convolution per step, then a U-Net with four levels, which predicts the issue
day only (no auxiliary loss on earlier days).

| run | inputs | skip connections | parameters | training on one A100 | scored on |
|---|---|---|---|---|---|
| U-Net with additional inputs (`unet_inputs_paperloss_seed123`) | the ConvLSTM's and six more groups | standard | 3.9 M | 21.5 h | 2019 and 2020 |
| U-Net on the ConvLSTM's inputs (`unet_paperinputs_paperloss_seed123`) | the ConvLSTM's | standard | 3.9 M | about 13 h | 2019 only |
| U-Net with full-scale skips (`unet_fullskip_paperinputs_paperloss_seed123`) | the ConvLSTM's | every decoder level reads all encoder levels, the bottom and the deeper decoder outputs | 3.5 M | about 15 h | 2019 only |

The six more groups: lightning climatology, population, road distance, live fuel moisture, a fire danger index built without
look-ahead, and terrain statistics over land. The README, the figures and the demonstrator show the first run.

## Results of the run with additional inputs

[2020 is not an untouched test year](../../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set).

| | 2019 (validation) | 2020 (later year) |
|---|---|---|
| pooled AUC-PR | 0.2100 | 0.1247 |
| pooled ROC-AUC | 0.9415 | 0.9322 |
| AUC-PR of new fire | 0.0119 | 0.0067 |
| Brier skill (95 % interval) | 0.129 (0.109 to 0.148) | 0.071 (0.057 to 0.086) |
| deviance explained | 0.408 | 0.351 |
| fire caught at the best-F2 threshold, national grid | 41.2 % | 30.5 % |
| land flagged per day, national grid | 0.115 % | 0.069 % |
| AUC-PR minus ConvLSTM (95 % interval) | +0.0008 (-0.0054 to +0.0068) | +0.0041 (-0.0005 to +0.0082) |

## Same inputs as the ConvLSTM (2019 only)

| 2019, same sample | ConvLSTM | U-Net, same inputs | U-Net, full-scale skips | U-Net, additional inputs |
|---|---|---|---|---|
| AUC-PR | 0.2091 | 0.2099 | 0.2128 | 0.2100 |
| within 2 km of earlier fire | 0.438 | 0.430 | 0.437 | 0.429 |
| 2 to 5 km | 0.154 | 0.164 | 0.164 | 0.172 |
| 5 to 25 km | 0.0168 | 0.0243 | 0.0251 | 0.0251 |
| beyond 25 km | 0.0030 | 0.0029 | 0.0031 | 0.0029 |
| new fire | 0.0093 | 0.0119 | 0.0117 | 0.0119 |
| AUC-PR minus ConvLSTM (95 % interval) | | +0.0007 (-0.0052 to +0.0070) | +0.0036 (-0.0019 to +0.0098) | +0.0008 (-0.0054 to +0.0068) |

- Without the six more groups the U-Net scores the same (-0.0001), so they are not why it is level with the ConvLSTM.
- Full-scale skips gain 0.0029 over the plain U-Net (0.0001 to 0.0058). One run each, so this is not yet a finding.

## What it depends on

Permutation importance on 2020 (run with additional inputs): fire radiative power changes 65.5 % of the flagged pixels
(AUC-PR -27 %), fire history 64.1 % (-28 %); each of the more inputs changes less than 6 %.

## Limits

- The U-Net scored on 2020 reads more than the ConvLSTM and the XGBoost model. Say so wherever its 2020 numbers are used.
- Population, one of its inputs, is a map of 2020.
- One training run for each variant.
- The recipe comes from the ConvLSTM, including settings chosen with 2020 in view (see the info sheet).
- Weights and the additional input data are not published, so these results cannot be reproduced from public material.
- Scores are not probabilities.
