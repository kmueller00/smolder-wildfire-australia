# Supplementary figures

Figures that accompany the paper but are not part of it. The result figures
(`fig_*`) show the final model (results in
`results/experiments/smolder/causal_b_50ep_seed123/test_2020/` and
`results/experiments/final/causal_b_50ep_seed123/`). The maps of the input
data (`map_*`) describe the data and do not depend on the model.
Scripts: `figures/make_national_figures.py`, `make_gt_vs_pred.py`,
`make_convergence_figure.py`, `make_explain_figures.py`, `make_input_maps.py`.

## Results

**fig_national_maps.png.** Annual picture for 2020. (a) Mean predicted risk
score over all issue days. (b) Number of issue days with fire in the three-day
target window.

**fig_gt_vs_pred_2020.png.** Observed fire and predicted risk for four
forecasts of 2020 at full resolution (384 x 384 pixels each), chosen by a
deterministic rule (fire-active patches, one per month, the four with the most
fire). For each forecast, the left panel shows the fire detected in the three
days after the issue day, with the location of the patch in Australia (inset,
red outline), and the right panel the risk map issued on that day as a
percentile within the patch. Hatched: the pixels whose score lies above the
threshold chosen on 2019 (best F2), the same threshold for every forecast, so
the flagged area varies with the situation. Observed fire is green inside this
area and purple outside it; black lines are the coastline.

**fig_convergence.png.** Training convergence. (a) Training and validation
loss. (b) Average precision on the 1024 validation patches of 2019 at every
epoch; the orange markers show the three epochs whose weights were averaged
into the model.

**fig_explain_prefire.png.** How the pixels of each forecast outcome in 2020
differed beforehand from other land of the same patch and issue day: fire
SMOLDER caught, fire it missed and its false alarms (threshold chosen on 2019,
best F2; outcomes from the stored national scores), for (a) soil moisture
index, (b) rain per 8 days, (c) leaf area index, (d) vapour pressure deficit,
(e) maximum air temperature and (f) NDVI. Lines: mean difference over 1500
fire-active patches, weighted by the outcome's pixels in each patch; bands:
95 % bootstrap interval over patches. Slow inputs are 8-day periods drawn at
their centre; leaf area index is drawn at the date it was observed, 31 days
before the model receives it, and NDVI at the date of the composite the model
reads, 7 days before.

**fig_explain_conditions.png.** Where the forecast outcomes of 2020 lie
relative to fire already burning, with the threshold chosen on 2019 (best
F2): share of the fire that SMOLDER caught, of the fire it missed, of its
false alarms and of all other land, by distance to the nearest fire detected
on the issue day or the two days before. Pixels are weighted to the true size
of their outcome in each patch.

## Input data, 2015 to 2020

**map_landcover.png.** Land cover 2018 (Copernicus Global Land Cover LC100
v3.0.1, 100 m; the map the final model uses for issue days in 2020), grouped
into nine classes.

**map_koppen_geiger.png.** Köppen-Geiger climate zones 1991 to 2020 (Beck et
al. 2023, 1 km).

**map_agb_mean.png.** Above-ground biomass, mean of the ESA CCI Biomass maps
2015 to 2020 (Mg ha-1). The model uses the map of the year before the issue day.

**map_fire_days.png.** Number of days with a VIIRS active-fire detection
(S-NPP, 375 m, nominal and high confidence vegetation fires), 2015 to 2020,
maximum over 2 x 2 km blocks for display.

**map_sm_mean.png.** Mean SMIPS soil moisture index (fraction of the 90 cm
soil store that is filled), mean of the 8-day averages 2015 to 2020.

**map_precip_annual.png.** Mean annual precipitation 2015 to 2020 (ANUClimate
2.0, mm per year).

**map_lai_mean.png.** Mean leaf area index 2015 to 2020 (HiQ-LAI 500 m,
averaged to the 1 km grid; mean of the 8-day averages that the model reads,
with the 31-day delay).

**map_ndvi_mean.png.** Mean NDVI 2015 to 2020 (MODIS MOD09A1 8-day composites,
500 m).

**map_wind_mean.png.** Mean 10 m wind speed 2015 to 2020 (BARRA-C2 daily
means on the 1 km grid).

**map_vpd_mean.png.** Mean vapour pressure deficit at the daily maximum
temperature 2015 to 2020 (BARRA-C2, 4.4 km; es(Tmax) - e of the UTC day).

**map_tmax_mean.png.** Mean daily maximum 2 m air temperature 2015 to 2020
(BARRA-C2, 4.4 km).

## Paper v23 figures (redrawn plots, no retraining)

### Example events, Figs. C1 and C2

Script: figures/make_event_maps.py (plotting only; event selection and numbers unchanged). The events ranked 5 to 8
(EVENT_CACHE=data/event_maps_2020_final8.npz EVENT_OFFSET=4 EVENT_KINDS=well) are drawn the same way, fig_events_well_more_2020_v2.
Run from figures/ with SMOLDER_FONT_DIR set, YEAR=2020 and EVENT_CACHE=data/event_maps_2020_final.npz:

    python make_event_maps.py          # fig_events_well_2020_v2 and fig_events_poorly_2020_v2, .png and .pdf
    python make_event_maps.py --cvd    # deuteranopia and protanopia views next to them

The files are 13 cm wide (300 dpi PNG and vector PDF), all text is 7 pt or larger, four events as
2 x 2 pairs (persistence left, SMOLDER right). The old fig_events_*_2020.png are kept.

Colours: green #33BD80 fire caught, red #A60E00 fire missed, orange #E8710A flagged land without
fire, dark grey #505055 fire on the issue day and the two days before, land #ECECEE, sea white.
The shades differ from the first suggestion (#1FA34A, #D62728, #F28E2B): with those, green against
red has a CIEDE2000 distance of only 8 under a deuteranopia simulation (Machado et al. 2009), and green
against orange 5 under protanopia. With the shades above, green against red is 29 (deuteranopia) and 45
(protanopia), and every pair of the map colours is at least 17.7 apart in both views
(figures/cvd_palette_check.py, results/experiments/smolder/causal_b_50ep_seed123/test_2020/event_map_colours_cvd.json).
Draw order: flagged land without fire, then caught and missed fire, then the fire of the three days
before. A pixel with fire in the target window is always green or red, so grey means "burned before,
not burning again".

Suggested captions.

Fig. C1: The four fire events of 2020 in which SMOLDER improved most on persistence (192 x 192 km
each). Left: persistence, right: SMOLDER, each flagging at its threshold chosen on 2019. Green: fire
caught, red: fire missed, orange: flagged land without fire, grey: fire of the three days before. The
number gives the share of the fire of the next three days that was caught.

Fig. C2: As Fig. C1, for the four fire-active events of 2020 in which SMOLDER did worst.

Appendix C sentence: A good forecast shows much green (fire caught), little red (fire missed) and
little orange (flagged land without fire).

Share caught (persistence, SMOLDER): Fig. C1 28 and 76 %, 26 and 79 %, 41 and 84 %, 47 and 93 %;
Fig. C2 18 and 24 %, 13 and 13 %, 3 and 1 %, 14 and 12 %. They are hits divided by the fire pixels of the
next three days in the 192 px window, computed from the cached flags.

Place names come from the window centre with a simple box lookup of states and territories
(region_name in make_event_maps.py), for example "N Queensland". Please check them, in particular
"N Northern Territory", which could be replaced by "Top End" by hand.
The scale bar is 50 pixels. One pixel is 0.01 degrees, which is 1.11 km north to south and 0.9 to 1.1 km
east to west in these windows, so the 192 px windows are about 213 km north to south.

### Training and evaluation, Fig. B1

Script: figures/make_training_figure.py. It writes supplement/fig_training_v2.png (300 dpi), .pdf and
fig_training_v2.csv (the plotted per-epoch values). The figure is 17.7 cm wide, text 7 pt or larger.
Data: the epoch rows of results/experiments/final/causal_b_50ep_seed123/training_metrics.csv and of
causal_b_aug_50ep_seed123/training_metrics.csv.

Panel (a) uses train_loss_bce and val_loss_bce, the weighted binary cross-entropy of the main output
for both curves. The old fig_convergence.png plotted train_loss_epoch, which also contains the auxiliary
loss (about 1.11 at the end), against the validation BCE (about 0.84), so its two curves were not
comparable. The loss falls from 1.9 to 0.85 in the first 8 epochs and is flat afterwards, exactly while
the fire weight falls from 100 to 20; the loss scale follows the weight, so the validation average
precision in panel (b) is the measure of progress.

Panel (b) base rate: val_y_mean = 0.000373 (0.037 %), identical in every epoch. The best validation AP
is 0.353 at epoch 20 (about 950 times the base rate). The averaged epochs are 20, 34 and 37.
Panel (c): the new-fire AP stays below 0.006 (maximum 0.00586 for the final run at epoch 16, 0.00557
for the run with flips and rotations at epoch 42).

Suggested caption.

Fig. B1: Training of SMOLDER. (a) Training and validation loss (weighted binary cross-entropy) after
each epoch, the fire weight of the loss (falling from 100 to 20 over the first 8 epochs, right axis) and
the learning rate (below). Grey band: epochs 0 to 2, in which a Dice loss was added. (b) Average
precision on the validation patches of 2019, final model (solid) and with random flips and rotations
(dashed). Orange: the three epochs averaged into the final model. Dotted: base rate of fire. (c) Average
precision for new fire on the same patches.

The 1024 validation patches in the suggested caption are confirmed: the validation set has
max(1024, samples_per_epoch / 4) patches (smolder/data/zarr_dual_datamodule.py), 2000 samples per epoch.
The numbers of the figure are written to results/experiments/final/causal_b_50ep_seed123/training_figure_numbers.json.
