# Model Card: U-Net Variants

Part of the [SMOLDER Model Info Sheet](../../MODEL_INFO_SHEET.md) (Kapoor & Narayanan 2022; Mitchell et al. 2019). Full details: [docs/unet.md](../unet.md).

## 1. Model Variants Covered

Three U-Net runs were trained with the exact loss, patch size (`384 px`), 50-epoch cosine schedule (`LR=3e-4`), `seed=123`, and top-3 checkpoint averaging of ConvLSTM:

| variant | inputs | decoder skips | params | train time (1 A100) | years scored |
|---|---|---|---|---|---|
| **U-Net (additional inputs)** (`unet_inputs_paperloss_seed123`) | paper inputs + 6 extra groups (`30` fast, `14` slow) | standard U-Net | `3.9 M` | `21.5 h` | 2019 & 2020 |
| **U-Net Run A (paper inputs)** (`unet_paperinputs_paperloss_seed123`) | exact paper inputs (`23` fast, `11` slow) | standard U-Net | `3.9 M` | `13 h 12 min` | **2019 only** |
| **U-Net Run B (full-scale skips, paper inputs)** (`unet_fullskip_paperinputs_paperloss_seed123`) | exact paper inputs (`23` fast, `11` slow) | full-scale skips (U-Net 3+ style) | `3.5 M` | `14 h 53 min` | **2019 only** |

## 2. Quantitative Performance

### Primary 2019 and 2020 Model: U-Net (additional inputs)
Scored once on 2019 and once on 2020 (job `1909716`, 13 Dec) with checkpoint and thresholds frozen on 2019. Full-grid national 2020 AUC-PR (`0.1247`) matches the weighted sample (`0.1247`).

| metric | 2019 (val) | 2020 (test) |
|---|---|---|
| Pooled AUC-PR | `0.2100` | `0.1247` |
| Pooled ROC-AUC | `0.9415` | `0.9322` |
| AUC-PR of new fire | `0.0119` | `0.0067` |
| Brier skill (isotonic) | `0.129` (`0.109` to `0.148`) | `0.071` (`0.057` to `0.086`) |
| Deviance explained (McFadden R²) | `0.408` | `0.351` |
| Fire caught at 2019 best-F2 threshold (sample / national) | `40.6 %` / `41.2 %` | `30.0 %` / `30.5 %` |
| Share of land flagged (sample / national) | `0.112 %` / `0.115 %` | `0.066 %` / `0.069 %` |
| Difference vs ConvLSTM (95 % 7-day block CI) | `+0.0008` (`-0.0054` to `+0.0068`) | `+0.0041` (`-0.0005` to `+0.0082`) |

### Apples-to-Apples Same-Inputs Controls (2019 Only)
To separate architecture from the six extra input groups without touching 2020:

| 2019 metric (same sample) | ConvLSTM (paper) | U-Net Run A (paper) | U-Net Run B full-skip (paper) | U-Net (extra inputs) |
|---|---|---|---|---|
| AUC-PR (all pixels) | `0.2091` | `0.2099` | `0.2128` | `0.2100` |
| 0 to 2 km | `0.4384` | `0.4299` | `0.4365` | `0.4290` |
| 2 to 5 km | `0.1540` | `0.1643` | `0.1643` | `0.1716` |
| 5 to 25 km | `0.0168` | `0.0243` | `0.0251` | `0.0251` |
| beyond 25 km | `0.0030` | `0.0029` | `0.0031` | `0.0029` |
| AUC-PR of new fire | `0.0093` | `0.0119` | `0.0117` | `0.0119` |
| ROC-AUC | `0.9299` | `0.9446` | `0.9430` | `0.9415` |
| Diff vs ConvLSTM (95 % CI) | - | `+0.0007` (`-0.0052` to `+0.0070`, 7-day block) | `+0.0036` (`-0.0017` to `+0.0087`, single-day) | `+0.0008` (`-0.0054` to `+0.0068`, 7-day block) |

- **Run A takeaway:** removing all six extra input groups leaves the U-Net's 2019 AUC-PR (`-0.0001`), Brier skill (`0.1291` vs `0.1292`), and new-fire AUC-PR (`0.0119`) unchanged (and slightly raises ROC-AUC and R²).
- **Run B takeaway:** adding U-Net 3+ full-scale skip connections recovers the `0 to 2 km` sharpness (`0.4365`) while preserving `2 to 25 km` (`0.0251`) and new-fire (`0.0117`) skill; its `+0.0036` gain over ConvLSTM on 2019 still has a 95 % CI crossing zero and was not scored on 2020.

## 3. Known Limitations and Caveats
- **Inputs asymmetry in 2020:** the U-Net scored on 2020 reads six additional input groups; always state this wherever 2020 U-Net numbers appear.
- **No deep supervision (`T=1`):** unlike ConvLSTM (which gets `aux_loss_weight=0.3` on earlier daily steps), the stacked-channel U-Net predicts only the issue day.
- **Single training run per variant:** each U-Net variant was trained once (`seed=123`); no run-to-run variance was measured.
- **Score compression:** shares ConvLSTM's `soft_neg=0.02` floor (median non-fire land score `0.29`).
- **Input dependence (2020 permutation, extra-inputs U-Net):** splits evenly between FRP (`65.5 %`, `-27.4 %` AUC-PR) and fire history (`64.1 %`, `-27.6 %`); each additional input group changes `< 6 %` of flagged pixels.
