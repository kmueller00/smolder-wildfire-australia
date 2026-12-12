# Further analyses, limitations and earlier versions

What was tried, what the forecast cannot do, and what changed since version 1.

[Back to the overview](../README.md)

## Further analyses

**How far back the inputs carry information**
(`results/lag_analysis_causal.json`, `results/lag_analysis_causal_long.json`).
For each input, the value at day t - lag is compared with fire on days t+1 to
t+3 (ROC-AUC over random pixels and days of 2015 to 2019; note the lag test
uses daily values whereas the slow branch reads 8-day means of LAI and soil
moisture and 8-day sums of precipitation). Soil moisture and precipitation
separate burning from non-burning pixels better the longer the lag, up to the
longest lag tested for them (180 days). LAI and NDVI, tested up to three
years, peak at 180 days; their skill then falls and recurs,
weaker, one and two years later, following the seasonal cycle (LAI 0.7901 at
180 days, 0.7708 at 550 days, 0.6811 at 730 days). Vapour pressure
deficit and maximum air temperature are most informative at lags of days
(best 1 and 10 days). While an earlier lag analysis included 2020, this causal
2015 to 2019 check supports the same split: 144 days in the slow branch and
14 days in the fast branch (`figures/supplement/fig_input_timescales.png`).

**Would perfect weather forecasts help?** A test run received, in addition,
the actual weather of the three target days (maximum wind speed, mean wind
components, maximum vapour pressure deficit, precipitation). Its 2019 AUC-PR
rose only from 0.2062 to 0.2153, and the fire caught at 0.5 % of the land from
54.2 % to 55.2 % (`results/experiments/smolder/full_model_cos40_seed123/`,
`full_model_perfect_forecast_seed123/`). Both runs used the earlier inputs;
the size of the gain is the information. Real forecasts would add less than
this upper bound.

## Limitations

- **New ignitions far from fire are not predictable with these inputs.**
  Skill is concentrated near recent fire: spread, flare-ups and
  re-detection. Fire danger indices, live fuel moisture, roads, population
  and lightning climatology were tested during development and did not
  change this.
- **Labels are satellite detections.** VIIRS misses fires under cloud or
  canopy, small or short-lived fires and fires between overpasses; missed
  detections enter as negatives, both as targets and in the fire history.
- **One validation year, one test year, one training seed.** 2020 includes
  the end of the 2019/20 Black Summer season.
- **The scale may be the wrong one for the predictable part.** In 2020, 58.3 %
  of the fire lay within 10 km of fire of the three days before; SMOLDER
  caught 51.8 % of it (persistence 47.6 %) and almost nothing of the rest
  (`report_derived_2020.json`: within_10km). Fire spread near active fires
  happens at hundreds of metres and hours, below the 1 km daily resolution.
  A model of spread in a window of about 25 km around active fires, at higher
  spatial and temporal resolution (375 m fire detections from both daily
  overpasses or geostationary satellites, hourly weather), is a more
  promising way to forecast that part; where new fires start remains a
  probabilistic problem for fire danger ratings.
- **Scores are rankings, not probabilities.** The positive-class weighting
  (weight 20) and soft target of 0.02 for land without fire place the loss
  minimum at 0.29, compressing the lowest 99 % of pixel-days into 0.29 to 0.32;
  `smolder.evaluation.fit_recalibration` fits an isotonic map on 2019 if
  probabilities are needed.
- **Elevation scaling.** Elevation was standardised with statistics that include
  the sea floor, leaving little variation over land (standard deviation 0.087
  after scaling), so its low permutation importance does not show that terrain
  is irrelevant.

## Earlier versions

Version 1.0 of this repository (September 2026) released a model whose
inputs contained later information in several places (LAI smoothing, the
gap-filled land surface temperature, the newest 8-day average reaching past
the issue day, multi-year biomass and land cover), and an earlier, withdrawn
version had a one-day overlap between the fire-history input and the target.
Its weights are kept as `checkpoints/smolder_v1_swa.ckpt` for reference, and
commit f53c893 holds its code and results. Everything above is from the
final model.
