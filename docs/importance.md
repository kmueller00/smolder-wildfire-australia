# What the forecast depends on

Permutation importance and conditions of caught and missed fire.

[Back to the overview](../README.md)

## What the forecast depends on

To see what the flagged pixels depend on, each input was shuffled across the
land pixels of a patch (every pixel keeps a realistic time series but loses
its location), on 1500 fire-active patches of 2020, and two things were
measured: the share of flagged pixels that are no longer flagged, and the
relative fall of AUC-PR. The patches were also split into 5 blocks of time and
5 regions to check that the result holds across season and space
(`explain_2020_adaptive_f2.json`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/readme/fig_importance_dark.png">
    <img src="../figures/readme/fig_importance.png" width="100%" alt="Permutation importance of the ConvLSTM, of XGBoost and of the U-Net">
  </picture>
</p>

| input | flagged pixels no longer flagged | fall of AUC-PR |
|---|---|---|
| fire history | 83.1 % | 52.4 % |
| fire radiative power | 52.0 % | 28.9 % |
| NDVI | 15.8 % | 7.1 % |
| fuel age | 13.3 % | 7.0 % |
| aspect, slope | 7.8 %, 7.5 % | 0.9 %, 1.3 % |
| vapour pressure deficit | 7.0 % | 0.3 % |
| downwind alignment | 5.6 % | 1.2 % |
| biomass, leaf area index | 5.0 %, 4.7 % | 1.0 %, 1.2 % |
| wind direction, wind speed | 3.6 %, 1.6 % | 0.5 %, 0.05 % |
| land cover, climate zone | 2.9 %, 2.2 % | 0.2 %, below 0 |
| maximum air temperature, soil moisture | 2.8 %, 2.7 % | 0.8 %, below 0 |
| elevation, precipitation | 1.0 %, 0.9 % | 0.1 %, below 0 |

The fire inputs decide the selection: fire history and fire radiative power
by far, then fuel age, which is also built from the fire record. Of the
weather and vegetation inputs, only NDVI moves the ranking noticeably.
When the three slow-branch inputs (`LAI`, `soil moisture` and `precipitation`)
are permuted together (`results/v26/sources/explain_2020_slowjoint.json`),
`94.2 %` of flagged pixels remain flagged and pooled sample AUC-PR falls by
`1.0 %` (`0.0101`), about as little as permuting `LAI` alone (`95.3 %` retained,
`1.2 %` drop). Note two methodological caveats: first, inputs are permuted among
pixels of the same `384 x 384` patch, measuring sensitivity to spatial contrast
within a patch rather than whole-patch levels; second, `elevation` was
standardised using whole-grid statistics including the sea floor (`mean = -1261 m`,
`std = 2192 m`), leaving a land standard deviation of `0.087` after scaling
(`results/v26/sources/audit.json`), so low permutation importance does not show
that terrain is irrelevant.

### The same test for XGBoost

The tuned XGBoost model was tested in the same way on the weighted evaluation sample of 2020
(`results/v28/make_xgboost_importance.py`, results in `results/v28/xgboost_importance_2020.json`). A group of inputs is all
features of one input: the value of the pixel, the window means around it and the direction windows. Every sampled
pixel takes the group of another pixel of the same day and the same 384 x 384 tile, drawn with the weights of the
sample so that the partner comes from all land of the tile, not only from the fire pixels. Retention is measured at the
best-F2 threshold of 2019, and the folds (5 blocks of days, 5 west-east bands) give the whiskers of the figure. The
sample AUC-PR of the unshuffled model is 0.1254. The day of year is an input of both models, but the stored importance of the ConvLSTM did not test it; it is constant
within a day and was therefore shuffled across days.

| input | ConvLSTM: flagged pixels no longer flagged | ConvLSTM: fall of AUC-PR | XGBoost: flagged pixels no longer flagged | XGBoost: fall of AUC-PR | U-Net: flagged pixels no longer flagged | U-Net: fall of AUC-PR |
|---|---|---|---|---|---|---|
| fire radiative power | 52.0 % | 28.9 % | 94.0 % | 74.1 % | 65.5 % | 27.4 % |
| fire history | 83.1 % | 52.4 % | 84.5 % | 58.0 % | 64.1 % | 27.6 % |
| fuel age | 13.3 % | 7.0 % | 17.3 % | 11.0 % | 13.5 % | 9.1 % |
| NDVI (fast branch) | 15.8 % | 7.0 % | 14.2 % | 5.1 % | 18.2 % | 6.6 % |
| leaf area index (500 m) | 4.7 % | 1.2 % | 13.0 % | 2.7 % | 6.4 % | 0.5 % |
| aspect | 7.8 % | 0.9 % | 0.2 % | 0.1 % | 6.1 % | 0.9 % |
| slope | 7.4 % | 1.3 % | 3.8 % | 0.7 % | 6.7 % | 1.1 % |
| vapour pressure deficit | 7.0 % | 0.3 % | 3.6 % | 0.8 % | 4.2 % | 0.8 % |
| day of year | not tested |  | 6.8 % | 0.6 % | not tested |  |
| downwind alignment | 5.6 % | 1.2 % | 5.5 % | 1.4 % | 4.7 % | 1.6 % |
| biomass | 5.0 % | 1.0 % | 4.1 % | 1.1 % | 3.4 % | 0.8 % |
| wind direction (u, v) | 3.6 % | 0.5 % | 2.8 % | 0.2 % | 2.5 % | 0.6 % |
| land cover | 2.9 % | 0.2 % | 3.6 % | 0.9 % | 3.1 % | 0.2 % |
| elevation | 1.0 % | 0.1 % | 3.4 % | 0.5 % | 3.1 % | 0.1 % |
| soil moisture | 2.7 % | -0.0 % | 3.3 % | 0.5 % | 3.7 % | 0.5 % |
| precipitation | 0.9 % | -0.1 % | 2.9 % | 0.1 % | 2.6 % | 0.0 % |
| maximum air temperature | 2.8 % | 0.8 % | 2.2 % | -0.2 % | 2.5 % | 0.2 % |
| climate zone | 2.2 % | -0.2 % | 1.2 % | 0.1 % | 1.5 % | 0.2 % |
| wind speed | 1.6 % | 0.1 % | 2.1 % | 0.0 % | 1.4 % | 0.1 % |
| road distance | not an input |  | not an input |  | 5.3 % | 1.4 % |
| live fuel moisture | not an input |  | not an input |  | 4.5 % | 0.5 % |
| population | not an input |  | not an input |  | 3.3 % | 0.7 % |
| lightning | not an input |  | not an input |  | 2.2 % | 0.2 % |
| fire danger index | not an input |  | not an input |  | 0.6 % | 0.1 % |
| three slow inputs together (leaf area index, soil moisture, rain) | 5.8 % | 1.0 % | 15.1 % | 3.4 % | 8.5 % | 0.8 % |

The U-Net was tested with the script and the draws of the ConvLSTM on the same 1500 patches (`results/experiments/unet/unet_inputs_paperloss_seed123/test_2020/explain_2020_adaptive_f2.json`,
`slow_joint/explain_2020_slowjoint.json`), flagged above its own best-F2 threshold of 2019, with groups added for its additional inputs; the base AUC-PR of the
unshuffled U-Net on these patches is 0.1377 (ConvLSTM 0.1346).

Both models rest on the fire inputs, but not in the same way. XGBoost depends more on fire radiative power (94 % of its
flagged pixels change, AUC-PR falls by 74 %) than on fire history (85 % and 58 %); the ConvLSTM is the other way round
(52 % and 29 % for radiative power, 83 % and 52 % for fire history). XGBoost also uses fuel age (AUC-PR falls by 11 %
against 7 %) and the three slow inputs (3.4 % against 1.0 %) more, while NDVI matters about equally (14 % and 16 % of the
flagged pixels change). The day of year changes 6.8 % of the flagged pixels and the AUC-PR by 0.6 %, so the XGBoost model does not
lean on the calendar here. The two tests differ in what is shuffled (all land pixels of a 384 x 384 patch on 1500 fire-active patches against
the weighted sample), so the numbers of the two columns are comparable in order, not exactly in size.

The U-Net rests on the same two inputs and splits its dependence evenly between them: shuffling fire radiative power changes 65.5 % of the
flagged pixels and lowers AUC-PR by 27.4 %, fire history 64.1 % and 27.6 %; NDVI and fuel age follow
(18.2 % and 13.5 %). Its additional inputs hardly matter: road distance 5.3 % (AUC-PR falls by 1.4 %), live fuel moisture
4.5 % (0.5 %), population 3.3 % (0.7 %), lightning 2.2 % (0.2 %) and the fire danger index 0.6 % (0.1 %), which
fits their lack of effect on AUC-PR. The three slow inputs together change 8.5 % (0.8 %), between the ConvLSTM and XGBoost.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_explain_conditions_dark.png">
    <img src="../figures/docs/fig_explain_conditions.png" width="100%" alt="Distance to recent fire by forecast outcome of the ConvLSTM">
  </picture>
</p>

*Where the outcomes lie: 87.0 % of the caught fire pixels and 78.2 % of the
false alarms are within 3 km of recent fire, while 59.6 % of the missed fire
is more than 10 km away.* Within a climate zone, caught pixels are also drier
than other land: in the temperate zone soil moisture
0.337 against 0.549 and vapour pressure deficit 2.31 against 1.42 kPa
(`explain_figures_numbers.json`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_explain_prefire_dark.png">
    <img src="../figures/docs/fig_explain_prefire.png" width="100%" alt="What precedes fire that the ConvLSTM caught, missed and its false alarms">
  </picture>
</p>

*Fire that the ConvLSTM caught, fire it missed and its false alarms, each minus other
land of the same patch and day, over the model's look-back window (1500
fire-active patches, outcomes from the stored national scores at the 2019
threshold; 95 % interval over patches; `prefire_inputs_2020_numbers.json`).*
The fire that the ConvLSTM caught burned where the vegetation was greenest and densest
relative to its surroundings (NDVI +0.068, leaf area index +0.24) and the
soil had dried out (soil moisture -0.015 in the last 8-day average). The fire
it missed burned on soil that was moister than the surroundings (+0.006) with
less vegetation (NDVI +0.041, leaf area index +0.13). False alarms lie in
between. Air temperature does not separate caught from missed fire. All
burned pixels had more rain three to four months before, which fits fuel that
grew after a wet period. So the model catches fire where the fuel signals
point to it and, beyond being far from earlier fire, misses fire where these
signals are weak.
