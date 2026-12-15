# Model Card: ConvLSTM (SMOLDER)

Part of the [SMOLDER Model Info Sheet](../../MODEL_INFO_SHEET.md) (Kapoor & Narayanan 2022; Mitchell et al. 2019).

## 1. Model Identity
- **Name:** SMOLDER (referred to as `ConvLSTM` in this repository, `SMOLDER` in the paper).
- **Architecture:** dual-branch ConvLSTM (`smolder/models/conv_lstm_lit_dual.py`, `ConvLSTMSegDual`):
  - Slow branch: 18 8-day steps (144 days), `11` input channels + `10` embedding dims (`4` Koppen-Geiger + `6` land cover).
  - Fast branch: 14 daily steps, `23` input channels + `10` embedding dims.
  - Fusion: per-pixel 4-head cross-attention (`hidden_dim=64`, `5x5` kernel, 1 layer per branch) with deep supervision (`aux_loss_weight=0.3` across all 14 daily steps).
- **Parameters:** `1.19 M` trainable (`4.75 MB`).
- **Checkpoint:** `causal_b_50ep_seed123` (average of top-3 checkpoints by 2019 validation AP).
- **Training cost:** `17 h 21 min` on one GPU (50 epochs, `batch_size=2`, `accum=4`, `patch_size=384`, `LR=3e-4` cosine, `seed=123`). National scoring: ~38 s/day (16 workers).

## 2. Inputs and Training Loss
- **Inputs:** exact paper inputs (23 fast daily channels, 11 slow 8-day channels, static embeddings; `use_ffdi=False`, `use_fmc=False`, `use_lightning=False`). Full audit: [docs/leak-audit.md](../leak-audit.md).
- **Loss:** `bce_dice_bce_focal` with `soft_neg=0.02`, `soft_pos=0.9`, `pos_weight` annealed `100 -> 20` over 8 epochs, `dice_weight=0.3` for epochs 0 to 3, `focal_start_epoch=999` (off), `isolation_gamma=2.0`, `isolation_kernel=9`.

## 3. Quantitative Performance (2019 Validation, 2020 Held-Out Test)

Evaluated on all fire pixels + 1-in-500 weighted non-fire land pixels (verified equal to full-grid national scoring: `0.2091` in 2019, `0.1206` in 2020). Thresholds and isotonic map fixed on 2019.

| metric | 2019 (val) | 2020 (test) |
|---|---|---|
| Pooled AUC-PR | `0.2091` | `0.1206` |
| Pooled ROC-AUC | `0.9299` | `0.9302` |
| AUC-PR of new fire | `0.0093` | `0.0058` |
| Brier skill (isotonic) | `0.128` (`0.107` to `0.147`) | `0.067` (`0.053` to `0.083`) |
| Deviance explained (McFadden R²) | `0.396` | `0.349` |
| Fire caught at 2019 best-F2 threshold (sample / national) | `39.5 %` / `39.8 %` | `30.1 %` / `30.5 %` |
| Share of land flagged (sample / national) | `0.107 %` / `0.111 %` | `0.068 %` / `0.071 %` |
| Precision / F2 (national) | `0.1946` / `0.3294` | `0.1365` / `0.2445` |

## 4. Controls, Seed Variance, and Ablations (2019 Only)
- **Multi-seed spread (3 seeds, 2019 only):** seed 123 = `0.2091`, seed 456 = `0.2066`, seed 789 = `0.2064` (range `0.0027`). Averaging two seeds gains ~`0.002`.
- **Additional inputs control (`convlstm_inputs_paperloss_seed123`, 2019 only):** `0.2104` (`+0.0013`, 95 % 7-day block CI `-0.0018` to `+0.0057`).
- **Removing loss floor (`soft_neg=0.0`, 2019 only):** AUC-PR drops to `0.1913` (`-0.0179`), while ROC-AUC rises to `0.9473`.

## 5. Known Limitations and Caveats
- **Score compression:** `soft_neg=0.02` compresses 97 % of non-fire land scores into `0.29` to `0.32`; do not interpret raw outputs as probabilities.
- **Distance decay:** `91.1 %` of caught 2020 fire lies within 3 km of recent fire; fire beyond 10 km is rarely caught.
- **Input dependence (2020 permutation):** leans primarily on fire history (`83.1 %` no longer flagged, `-52.4 %` AUC-PR) and FRP (`52.0 %`, `-28.9 %`).
- **Elevation scaling caveat:** elevation normalization included sea-floor pixels.
- **2020 test-set access:** final model scored once on 2020; seeds 456/789 and ablations were never scored on 2020.
