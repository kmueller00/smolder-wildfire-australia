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
- **One validation year and one later year, and 2020 is not an untouched test
  set.** Early development compared variants on it (see the
  [model info sheet](../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set)).
  2020 includes the end of the 2019/20 Black Summer season; the 2020 results
  come from one training run per model.
- **The scale may be the wrong one for the predictable part.** In 2020, 58.3 %
  of the fire lay within 10 km of fire of the three days before; ConvLSTM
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


## Wind direction near fire

How the check works (`results/wind/wind_direction_check.py`, 2019 only): on every sixth issue day, in fire-active
windows of 192 x 192 km, every pixel that is 1 to 15 km from the nearest fire of days D-2 to D and not burning itself
gets an alignment, the cosine of the angle between the day's 10 m wind (BARRA-C2, as the model reads it) and the
direction from that nearest fire pixel to the pixel: +1 downwind, -1 upwind, 0 across. The alignment agrees with the
model's own downwind alignment input (correlation 1.000), so the sign convention is the same. Mean alignment, with
the share of pixels on the downwind side in brackets (`results/wind/wind_check_2019.json`):

| distance from recent fire | all ring pixels | observed new fire, wind of day D | observed new fire, mean wind of D+1 to D+3 | ConvLSTM high risk (class 3 and up), wind of day D | U-Net high risk (class 3 and up), wind of day D |
|---|---|---|---|---|---|
| 1 to 2 km | -0.05 (47 %) | -0.15 (40 %) | -0.12 (42 %) | -0.10 (43 %) | -0.12 (43 %) |
| 3 to 5 km | -0.02 (49 %) | -0.02 (49 %) | +0.05 (53 %) | +0.06 (54 %) | +0.02 (51 %) |
| 6 to 10 km | -0.01 (49 %) | -0.01 (49 %) | +0.12 (56 %) | +0.29 (69 %) | +0.13 (58 %) |
| 11 to 15 km | -0.02 (49 %) | -0.11 (42 %) | +0.03 (51 %) | +0.30 (67 %) | +0.19 (63 %) |

Right next to recent fire, new fire lies on average slightly upwind of it (-0.15 (40 %); in the tropics
-0.22 (36 %)), and the models' high-risk pixels do the same. The pixels in this ring have a small bias of their own at 1 to 2 km
(-0.05 (47 %)), which does not explain the gap. Further out the picture changes: with the mean wind of the
following three days, new fire at 3 to 15 km is mildly downwind, and ConvLSTM's high-risk pixels lie clearly downwind
beyond 5 km. Because most pixels lie in the first band, any mean pooled over all distances is dominated by it and is
close to zero or negative.

**Is it an artefact of the detections? A test with burn dates.** Fire detections sample the fire only at the overpass
times, so the check was repeated with fire defined by burn date (ESA Fire CCI pixel product FireCCI51, MODIS 250 m, area 6
of the open CEDA archive; day of the first detection of burning per pixel, taken as the earliest date within each 1 km
pixel; January to September 2019, because the 2019 release on the archive ends in September; no confidence threshold;
`results/wind/burndate_check.py`, `results/wind/burndate_check_2019.json`). Recent fire is burned on days D-2 to D and
new fire burned on days D+1 to D+3, in the same windows and with the same wind. Mean alignment, share of pixels on the
downwind side in brackets, number of pixels in square brackets:

| distance from recent fire | VIIRS detections, wind of day D | burn date, wind of day D | VIIRS detections, mean wind of D+1 to D+3 | burn date, mean wind of D+1 to D+3 |
|---|---|---|---|---|
| 1 to 2 km | -0.25 (34 %) [7,689] | -0.21 (37 %) [14,482] | -0.23 (35 %) [7,610] | -0.19 (39 %) [14,486] |
| 3 to 5 km | -0.02 (49 %) [3,896] | -0.05 (46 %) [5,534] | +0.02 (51 %) [3,892] | -0.02 (49 %) [5,511] |
| 6 to 10 km | +0.06 (55 %) [2,954] | +0.01 (51 %) [3,432] | +0.12 (58 %) [2,954] | +0.00 (51 %) [3,412] |
| 11 to 15 km | +0.09 (54 %) [1,746] | -0.04 (48 %) [1,529] | +0.12 (58 %) [1,720] | -0.11 (45 %) [1,507] |

The upwind skew in the first band is as strong with burn dates (-0.21) as with detections
(-0.25), so overpass sampling alone does not explain it. Further out the burn-date result is close to zero,
not downwind. The two definitions agree only loosely on which pixels are new: of 24,838 new-fire detection
pixels in these windows, 7,113 (29 %) also have a burn date in days D+1 to D+3, and 21,008
(85 %) have a burn date at some time from January to September. Burn dates are accurate to about a day or
two (a literature search found this stated for the MODIS products; not checked against the originals here), and the
product misses small and cool fires.

**An idealised simulation shows how detections alone could produce such a pattern, but not this one**
(`results/wind/simulate_ellipse.py`). A fire spreads as a growing ellipse in steady wind (grass model shape for 10 km/h
wind, backing spread from the model), flaming for 3 hours, sampled at 01:30 and 13:30 like VIIRS, and the same 1 to 15 km
metric is applied (mean alignment of new pixels, mean over three issue days):

| head speed (km/h) | detections, 1 to 15 km | burned area, 1 to 15 km | detections, 1 to 2 km band only | burned area, 1 to 2 km band only |
|---|---|---|---|---|
| 0.25 | +0.61 | +0.55 | +0.25 | +0.12 |
| 0.5 | +0.48 | +0.40 | -0.12 | +0.07 |
| 1 | +0.22 | +0.25 | -0.41 | +0.06 |
| 2 | +0.06 | +0.13 | -0.31 | +0.06 |
| 4 | -0.09 | +0.05 | -0.58 | +0.06 |

A fast head fire moves past the ring between two overpasses, so the ring is filled by the slow flank and back parts of the
fire, which lie upwind of earlier detections. Defined by burned area instead of detections, the simulated first band
stays slightly positive (+0.06 to +0.12), unlike the burn-date data above (-0.21), so the simulation does not
explain the pattern in the data. Constant spread rate, steady wind, a point ignition and deterministic detection are
assumptions of the simulation.

**What is left.** The upwind lean near fire is present in two different fire records and is followed by the models'
high-risk pixels, so it is more likely a property of how fire grows near existing fire (slow spread against the wind
next to an advancing front, fingered and patchy fire shapes, several ignition points, wind changes within hours, fire
management) than of one satellite's sampling. None of these was tested, and burn-date errors cannot be excluded.
Published tests of fire spread direction against wind with satellite detections are few and weak (a literature search
found none for Australian VIIRS data), so the direction of the models' risk near fire should not be read as a statement
about how fire spreads.

## Earlier versions

Version 1.0 of this repository (September 2026) released a model whose
inputs contained later information in several places (LAI smoothing, the
gap-filled land surface temperature, the newest 8-day average reaching past
the issue day, multi-year biomass and land cover), and an earlier, withdrawn
version had a one-day overlap between the fire-history input and the target.
Its weights are kept as `checkpoints/smolder_v1_swa.ckpt` for reference, and
commit f53c893 holds its code and results. Everything above is from the
final model.
