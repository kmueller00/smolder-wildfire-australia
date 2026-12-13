# The ConvLSTM model: inputs and training

Architecture, input timing and training settings of the dual-branch ConvLSTM.

[Back to the overview](../README.md)

## Model Type 1: ConvLSTM (dual-branch)

Details and runnable setup: [smolder/models/README.md](../smolder/models/README.md).

Fire needs fuel that is dry enough and weather that lets it ignite and
spread. The two change on different time scales: the fuel over months, the
fire weather over days. ConvLSTM therefore has two branches.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_model_inputs_dark.png">
    <img src="../figures/docs/fig_model_inputs.png" width="100%" alt="Inputs of the ConvLSTM per sample">
  </picture>
</p>

- **Slow branch:** 18 consecutive 8-day steps (144 days): means of leaf area
  index and soil moisture, and sums of precipitation, plus the static layers.
  Input tensor `(18, 384, 384, 11)`.
- **Fast branch:** 14 daily steps of wind (speed and direction), vapour
  pressure deficit, maximum air temperature, NDVI, fire history and distance
  to recent fire, fire radiative power, fuel age (days since the pixel last
  burned) and the alignment of the wind with the direction to the nearest
  fire, plus the static layers. Input tensor `(14, 384, 384, 23)`.
- **Both:** biomass, land mask, elevation, slope, aspect, day of year, and
  land cover and climate zone as learned embeddings (10 channels).

Each branch is a ConvLSTM (one layer, 64 hidden channels, 5 x 5 kernels) that
runs over its time steps. At every fast step, a learned projection of the
slow state is added to the fast state and normalised. With one slow state per
pixel this is what cross-attention reduces to, so the model is formally a
cross-attention fusion with a single key. The fused state and the slow state
(128 channels) go through a 5 x 5 convolution to the score. 1.19 M parameters
(1,187,842).

**Inputs and their timing** (all on the 0.01 degree SMIPS grid, 3474 x 4110 px,
EPSG:4326, origin 112.905 E / 9.005 S):

| input | source | native resolution | as the model reads it on issue day D |
|---|---|---|---|
| fire history (3 maps), distance to recent fire | VIIRS S-NPP 375 m active fire (NASA FIRMS), nominal and high confidence vegetation fires | 375 m, daily | detections up to day D |
| fire radiative power (3 channels) | same | same | sums over days D-2 to D |
| fuel age | same, since 2015 | daily | days since the pixel last burned, up to day D, capped at three years |
| wind speed, u, v | BARRA-C2 (Bureau of Meteorology) | 4.4 km, daily | day D |
| vapour pressure deficit at Tmax | BARRA-C2 | 4.4 km, daily | day D |
| maximum air temperature | BARRA-C2 | 4.4 km, daily | day D |
| NDVI | MODIS MOD09A1 | 500 m, 8-day composites | the newest composite whose 8 days have all passed (7-day lag) |
| leaf area index | HiQ-LAI (Yan et al. 2024) | 500 m, 8-day | delayed by 31 days, because the product is smoothed over three composites on either side |
| soil moisture | SMIPS (TERN) | 1 km, daily | 8-day averages ending on or before D |
| precipitation | ANUClimate 2.0 | 1 km, daily | 8-day sums ending on or before D |
| above-ground biomass | ESA CCI Biomass | 100 m, yearly | the map of the year before |
| land cover | Copernicus LC100 v3.0.1 | 100 m, yearly | the map of two years before (2015 for the first years) |
| elevation, slope, aspect | ETOPO1 | 1 arc-minute | static |
| climate zone | Koppen-Geiger 1991-2020 (Beck et al. 2023) | 1 km | static |

## Model Type 3: U-Net (a comparison model with additional inputs)

A U-Net replaces the two ConvLSTMs; everything else (loss, validation, checkpoint rule, thresholds, evaluation) is the same. Every daily and
every 8-day step is compressed to a few features by a 1 x 1 convolution shared over time (8 per daily step, 4 per slow step), these are stacked
next to all channels of the issue day (about 220 channels), and a U-Net with four levels (widths 64, 96, 128 and 192, a bottom block, two
3 x 3 convolutions with group normalisation and a residual skip per block, max pooling, bilinear upsampling with skip concatenation) predicts the
issue day. 3.9 M parameters against the ConvLSTM's 1.19 M. It reads the inputs of the ConvLSTM and in addition lightning climatology,
population and distance to roads, live fuel moisture, a fire danger index built without look-ahead and terrain statistics over land. One training
run (seed 123, 21.5 hours on an A100). The code (a patch of four files), the settings and the scripts are in [unet/](../unet/README.md); the results in
[unet.md](unet.md).

## Training

| setting | value |
|---|---|
| data | 2015 to 2018 for training (1283 issue days), 2019 for validation and every choice, 2020 for the test |
| patches | 384 x 384 px, 2000 per epoch; half of the draws contain at least 45 fire pixels, 30 % contain fire that is absent from the fire history |
| batch | 2, gradient accumulation 4 (effective batch 8) |
| optimiser | AdamW, learning rate 3e-4, weight decay 0.01, cosine schedule over 50 epochs, no early stopping |
| loss | binary cross-entropy on soft labels (fire 0.9, background 0.02), plus 0.3 x Dice for epochs 0 to 2; positive weight annealed from 100 to 20 over 8 epochs; isolated fire pixels weighted up (gamma = 2); auxiliary loss on every fast step (weight 0.3) |
| regularisation | fire-history inputs set to zero for 30 % of samples, so the model also has to learn from weather and fuel |
| weights | mean of the weights of epochs 20, 34 and 37, the three best by validation AP |

Configuration: [configs/smolder.env](../configs/smolder.env),
[configs/smolder_new_runs.env](../configs/smolder_new_runs.env) and
[configs/smolder_final.env](../configs/smolder_final.env); weights:
`checkpoints/smolder_causal_swa.ckpt`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_training_v2_dark.png">
    <img src="../figures/docs/fig_training_v2.png" width="100%" alt="Training of the final ConvLSTM">
  </picture>
</p>

The loss (weighted binary cross-entropy of the main output, training and validation) falls in steps over
the first 8 epochs while the positive weight is annealed from 100 to 20, and stays level afterwards, so the
loss scale follows the weight and validation AP is the measure of progress. Validation AP rises to about
0.35 by epoch 20 (about 950 times the base rate of 0.037 %) and changes little after that; the run with
random flips and rotations (dashed) ends at the same level. AP for new fire stays below 0.006 throughout.
Numbers: `results/experiments/final/causal_b_50ep_seed123/training_figure_numbers.json`.
