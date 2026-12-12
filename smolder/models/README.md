# Model Type 1: SMOLDER (Dual-Branch ConvLSTM)

SMOLDER (`smolder.models`) is a dual-timescale convolutional recurrent neural network (`ConvLSTMLitDual` wrapping `ConvLSTMSegDual` in `smolder/models/conv_lstm_lit_dual.py` and `smolder/models/backbones/conv_lstm.py`) predicting next-3-day wildfire occurrence (days `D+1` to `D+3`) across continental Australia at 1 km resolution (`0.01 deg`).

## Architecture and Setup

* **Parameters:** `1,187,842` floating-point parameters (`hidden_layers=1`, `hidden_dim=64`, `kernel_size=(5, 5)`, `dilation=1`).
* **Slow encoder (144 days):** reads `18` consecutive 8-day causal steps ending on issue day `D`:
  * `LAI` (HiQ-LAI 500 m aggregated to 1 km, 8-day `mean`, 31-day causal lag)
  * `SM` (SMIPS soil moisture index, 8-day `mean`)
  * `PPT` (ANUClimate precipitation, 8-day `sum`)
* **Fast encoder (14 days):** reads `14` consecutive daily steps ending on issue day `D`:
  * Fire record: 3 rolling fire-history windows (`fire_d0_2`, `fire_d1_3`, `fire_d2_4`), clipped spatial proximity `exp(-d / 5 px)`, VIIRS radiative power (`frp_sum`, `frp_ndet`, `frp_night`), and 3-year `fuel_age` (capped at `1095` days).
  * Meteorology and vegetation: BARRA-C2 `VPD`, `TMAX`, 10 m wind speed `WIND`, wind components (`wind_u`, `wind_v`), `wind_align`, and MODIS 500 m `NDVI` (newest ended causal composite).
* **Static maps and embeddings:** `biomass` (`Y-1`), `landcover` (`Y-2`, 6-dim embedding), Koppen-Geiger climate zones (4-dim embedding), `elevation`, `slope`, `aspect` (`sin`/`cos`), `landmask`, and cyclic day-of-year (`sin`/`cos`). Note: `elevation` was standardised using whole-grid statistics including the sea floor (`mean = -1261 m`, `std = 2192 m`), giving a land standard deviation of `0.087` after scaling (`results/v26/sources/audit.json`).
* **Fusion and receptive field:** at every fast step, per-pixel 4-head cross-attention (`FUSE=cross_attn`, `ATTN_HEADS=4`) queries the slow encoder's final state and concatenates into 128 channels followed by a 5x5 classification head. Because cross-attention is pointwise in space, the spatial receptive field is `2 * kernel - 1 = 9 px`. Deep supervision (`aux_loss_weight=0.3`) applies the classification head across all 14 fast steps; predictions use the final fast step.

## Loss and Training Protocol

Exact hyperparameters are specified by sourcing the three configs in order:

```bash
set -a
source configs/smolder.env
source configs/smolder_new_runs.env
source configs/smolder_final.env
set +a
SMOLDER_DATA=/path/to/cubes python -m smolder.training.train
```

* **Splits:** trained strictly on `2015` to `2018` (`1,283` valid issue days); validated on `2019` (`349` valid issue days, `1,024` patches). The test year `2020` is never read during training or checkpoint selection.
* **Sampling:** `2,000` `384 x 384 px` patches per epoch (effective batch `8`: `BATCH_SIZE=2`, `ACCUM=4`), `50 %` required to have at least `45` positive pixels and `30 %` required to contain new fire beyond `3 px` of prior fire; `30 %` fire-history dropout.
* **Loss schedule:** weighted BCE + `0.3 * Dice` for epochs `0` to `2`, then weighted BCE (`FOCAL_START_EPOCH` disabled via `50` / `999`), annealing `pos_weight` linearly from `100.0` to `20.0` over the first `8` epochs with spatial isolation weighting (`ISOLATION_GAMMA=2.0`, kernel `9`) and target smoothing (`SOFT_POS=0.9`, `SOFT_NEG=0.02`). Note that `pos_weight=20` with `soft_neg=0.02` places the minimum expected loss for non-fire land near predicted probability `20 * 0.02 / (20 * 0.02 + 0.98) = 0.29`, explaining SMOLDER's background score floor (`0.29`).
* **Optimization and checkpointing:** AdamW (`lr=3e-4`, `weight_decay=0.01`), cosine schedule over `50` epochs, `bf16-mixed`. The released weights in `checkpoints/smolder_causal_swa.ckpt` average the top-3 validation AP checkpoints (`epoch 20`, `val_ap=0.3529`; `epoch 34`, `0.3524`; `epoch 37`, `0.3520`).

## Verification Results

* **2019 validation (`349` days):** national sample `AUC-PR = 0.2091`, `ROC-AUC = 0.9299`, new-fire `AUC-PR = 0.0093`, best-F2 threshold (`0.3441` exact probability on the evaluation sample; bin midpoint `0.323` in `adaptive_budget_2019.json`) catches `39.5 %` (`39.48 %`) of fire on `0.107 %` of land.
* **2020 held-out test (`350` days):** national sample `AUC-PR = 0.1206`, `ROC-AUC = 0.9302`, new-fire `AUC-PR = 0.0058`, catching `30.1 %` (`30.14 %`) of fire on `4,867` flagged pixels (`5,388 km^2` per day) at the 2019 best-F2 rule.
* **Input permutation (`results/experiments/smolder/causal_b_50ep_seed123/test_2020/slow_joint/explain_2020_slowjoint.json`):** jointly permuting `LAI`, `SM`, and `PPT` within patches retains `94.2 %` of flagged pixels and reduces sample `AUC-PR` by `1.0 %` (`0.0101`), similar to permuting `LAI` alone (`95.3 %` retained, `1.2 %` drop). Permuting all fire-history inputs reduces `AUC-PR` by `52.4 %` and leaves `83.1 %` of flagged pixels unflagged.
