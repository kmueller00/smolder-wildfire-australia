# SMOLDER

**Where will fire be detected in the next three days?** A daily forecast for every 1 km pixel of Australia, made by a
dual-branch ConvLSTM, by an XGBoost model that reads the same inputs, and by a U-Net that reads those and
some more. The project is called SMOLDER
(**S**low-**M**emory **O**perator with **L**inked **D**ual branches for **E**stimating fire **R**isk).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_events_dark.png">
    <img src="figures/readme/fig_events.png" width="100%" alt="Risk classes of persistence, ConvLSTM, XGBoost and U-Net for two fire events of 2020">
  </picture>
</p>

*Two events of the test year 2020. Colours say where each pixel ranks among all land and days of 2019. Dark grey is
fire of the three days before, stripes mark the fire of the following three days, ocean is blue and the coastline
black. Where fire spreads (top), the ConvLSTM, XGBoost and U-Net put most of it in the two highest classes, persistence 22 %.
Where fire starts away from earlier fire (bottom), all four rank it low.*

## The result in one minute

Every day each land pixel gets a score for fire in the next three days, from what is known up to that day: the
weather of the last two weeks, vegetation and soil moisture of the last five months, and where fire burned recently.
The yardstick is **persistence**, the rule a fire manager would use without a model: fire is likely next to fire that
is already burning.

On 2020, the year after the validation year, with thresholds fixed on 2019. 2020 was also looked at during early
development, when some input and sampling choices were made, so read these numbers as results on a later year, not on an
untouched test set ([what exactly](MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set)):

- The ConvLSTM catches **30.5 %** of the fire that follows and flags **0.071 %** of the land a day. XGBoost catches
  29.8 % on 0.067 % and the U-Net 30.5 % on 0.069 %. Persistence catches 27.8 % and needs 0.140 %. Precision is 0.1365
  (ConvLSTM), 0.140 (XGBoost), 0.140 (U-Net) and 0.0630 (persistence).
- Pooled AUC-PR is **0.1206** for the ConvLSTM, **0.125** for XGBoost and **0.125** for the U-Net against 0.0361 for
  persistence (a random ranking scores 0.0317 %). The ConvLSTM ranks better than persistence on 348 of 350 days.
- **An XGBoost model (Optuna-tuned) and a U-Net on the same task match the ConvLSTM in AUC-PR:** 0.125 and
  0.125 against 0.121 in 2020 and 0.210 and 0.210 against 0.209 in 2019, with confidence intervals that include zero. The
  U-Net also reads lightning climatology, population and roads, live fuel moisture and a fire danger index; on 2019, both
  a ConvLSTM with those additional inputs (0.210) and a U-Net on the exact inputs of the ConvLSTM (0.210) reached the same
  AUC-PR. What the models add to persistence can be learned from the same inputs by any of the three model types, so better
  skill is more likely to come from new information than from a new architecture.
- **Averaging the ranks of the three models helps a little, at the cost of running all three.** The mean of their ranks has an AUC-PR of 0.132 in 2020, +0.011 above the ConvLSTM, +0.006 above the XGBoost model and +0.007 above the U-Net (intervals exclude zero). The XGBoost model is the cheapest of the three to set up and tune, which is why the figures show the three models separately; the ensemble, why it works and what it costs are in [docs/ensemble.md](docs/ensemble.md).
- **None can predict a fire that starts far from earlier fire.** Of the fire the ConvLSTM catches, 91.1 % lies within
  3 km of fire detected in the previous three days (XGBoost: 92.8 %, U-Net: 89.0 %). Beyond 10 km, where 41.7 % of the 2020 fire lay, hardly any fire
  is caught.

Every input that changes with time holds only what was known on the issue day; two static maps are not strictly earlier
(the climate zone of 1991 to 2020, and the population of 2020 in the U-Net). This was checked input by input
([docs/leak-audit.md](docs/leak-audit.md)), because satellite products are often smoothed or gap-filled with later
data, which makes a forecast look better than it can be in practice. What could have leaked, how 2020 was used and what
can be reproduced: [model info sheet](MODEL_INFO_SHEET.md), with one [card per model](docs/model-cards/).

## Model use case demonstrator

The whole test year 2020 as an interactive replay. Pick a day, switch the layers on and off and compare the models on
the same map: the risk classes of the ConvLSTM, XGBoost, the U-Net and persistence for the next three days, in the colours of the
figures above, next to the fire that followed, with a score card for the day and for the year so far. The page shows one
model at a time, the models side by side, under a swipe bar, or as a map of where two of them agree, and has land cover
as an optional basemap.

[Open the demonstrator](https://kmueller00.github.io/smolder-wildfire-australia/demonstrator/), or run it on your own
computer with `cd demonstrator && python3 -m http.server`. What it shows and how it is built:
[demonstrator/README.md](demonstrator/README.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_demonstrator_dark.png">
    <img src="figures/readme/fig_demonstrator.png" width="100%" alt="The model use case demonstrator showing ConvLSTM, XGBoost, persistence and the U-Net over south eastern Australia on 23 January 2020">
  </picture>
</p>

*The demonstrator on 23 January 2020, in the Black Summer: ConvLSTM, XGBoost, persistence and U-Net next to each other with the
fire of the following three days in red.*

## The forecast over time

Four fire situations of 2020, each played day by day from the stored scores (`figures/make_timelapse.py`, no
re-scoring, `224 x 224 km` windows): south-eastern Australia in January and February, northern Queensland in November,
the Top End of the Northern Territory in August and September, and south-western Western Australia from late January to
February. Each frame shows the risk classes of the ConvLSTM next to those of persistence, with the 10 m wind as arrows
towards where it blows. Fire of the 3 days before is dark grey, fire of the next 3 days is striped, the ocean is blue and
the coastline black. The overview adds the daily share of fire caught against persistence (2019 best-F2 threshold)
and the trends of weather and fuel moisture.

![2020 wildfire risk animation, ConvLSTM](figures/fig_risk_timelapse_2020.gif)

[MP4](figures/fig_risk_timelapse_2020.mp4) | [Overview of all four situations](figures/fig_risk_timelapse_strip.png)

The same animation with the tuned XGBoost classes in place of the ConvLSTM:
[GIF](figures/fig_risk_timelapse_xgboost_2020.gif) |
[MP4](figures/fig_risk_timelapse_xgboost_2020.mp4) |
[Overview](figures/fig_risk_timelapse_xgboost_strip.png)

The slow inputs of the same four situations (fuel age, biomass, leaf area, elevation, slope, land cover) and the 144 day
lead up of soil moisture, 8 day rain and leaf area that the slow branch reads:
[figures/fig_risk_timelapse_inputs_context.png](figures/fig_risk_timelapse_inputs_context.png)

## The story in figures

### 1. Where fire burns

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_study_area_dark.png">
    <img src="figures/readme/fig_study_area.png" width="100%" alt="Climate groups and days with fire in Australia">
  </picture>
</p>

Climate groups and days with fire in Australia. The two numbered boxes are the example events above. Skill follows the
fire seasons: high in the northern dry season and spring, low in late summer and autumn, when there is little fire to
predict ([docs/results.md](docs/results.md)).

### 2. What the model reads

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_model_overview_dark.png">
    <img src="figures/readme/fig_model_overview.png" width="100%" alt="The ConvLSTM, its inputs and target, and the XGBoost and U-Net comparison models">
  </picture>
</p>

Fuel changes over months, fire weather over days, so the ConvLSTM has two branches: a **slow branch** with 144 days of leaf
area index, soil moisture and rain in 18 steps of 8 days, and a **fast branch** with 14 daily maps of wind, vapour
pressure deficit, maximum temperature, NDVI and fire. Each is a ConvLSTM; the slow state is added to every fast step.
The output is one score per pixel (1.19 M parameters). Panel (c) shows a comparison model: XGBoost reads the same
inputs as 562 features per pixel (664 trees) and is flagged with the same kind of fixed threshold. Panel (d) shows the
other: a U-Net (3.9 M parameters) that stacks the days as channels and also reads lightning climatology, population and
roads, live fuel moisture and a fire danger index. Inputs and their timing:
[docs/model-and-training.md](docs/model-and-training.md).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_input_timescales_dark.png">
    <img src="figures/readme/fig_input_timescales.png" width="100%" alt="How far back each input separates fire from no fire">
  </picture>
</p>

The split is not arbitrary. Soil moisture and precipitation separate burning from non-burning pixels better the longer
the lag (tested up to 180 days); LAI and NDVI peak at 180 days; vapour pressure deficit and maximum temperature are
most informative at lags of 1 and 10 days.

### 3. The bar to beat: persistence

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_persistence_rule_dark.png">
    <img src="figures/readme/fig_persistence_rule.png" width="34%" alt="The persistence rule on a 7 by 7 pixel grid">
  </picture>
</p>

Persistence flags recent fire and its eight neighbours and ranks all other land by distance to the nearest fire of
days D-2 to D. It is hard to beat because fire spreads and is re-detected: at its best threshold it catches all fire
up to 1 km from recent fire and nothing beyond 2 km.

### 4. What the models add

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_area_flagged_dark.png">
    <img src="figures/readme/fig_area_flagged.png" width="48%" alt="Fire caught against the share of land flagged">
  </picture>
</p>

The ConvLSTM, XGBoost and the U-Net all catch more fire than persistence at every flagged area up to about a fifth of the
land, and below 0.3 % of the land their curves lie on top of each other. The dots are the thresholds chosen on 2019: 30.5 %
of the fire on 0.071 % of the land for the ConvLSTM, 29.8 % on 0.067 % for XGBoost, 30.5 % on 0.069 % for the U-Net, 27.8 %
on 0.140 % for persistence. To catch 75 % of the fire the U-Net needs 4.1 % of the land a day (ConvLSTM 3.6 %, XGBoost 2.6 %).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_added_over_persistence_dark.png">
    <img src="figures/readme/fig_added_over_persistence.png" width="100%" alt="Where the fire that persistence, the ConvLSTM, XGBoost and the U-Net catch lies, by distance to recent fire">
  </picture>
</p>

The gain sits away from the fire front. Within 2 km of recent fire the ConvLSTM catches slightly less than persistence
(24.7 % against 27.8 % of all fire, XGBoost 24.8 %, U-Net 24.0 %); beyond 2 km the ConvLSTM catches 5.8 % that persistence cannot
(5.05 % at 2 to 5 km, 0.74 % further), XGBoost 5.0 % (4.5 % and 0.5 %) and the U-Net 6.5 % (5.5 % and 1.1 %), while all flag half as much land overall. Of all fire of 2020, 53.2 % lay more than 5 km from recent fire.

### 5. Reading the risk classes

The maps use **risk classes**, which are ranks, not probabilities. Each model ranks all land and days of 2019; the
class limits are fixed there and applied unchanged to 2020. The table says how often a pixel of that class burned
within three days in 2019 (the average pixel and day: 1 in 1,800).

| class | share of land and days | ConvLSTM | XGBoost | U-Net | persistence |
|---|---|---|---|---|---|
| highest | top 0.05 % | 1 in 3.2 | 1 in 3.2 | 1 in 3.2 | 1 in 7.2 |
| very high | 0.05 to 0.1 % | 1 in 9.2 | 1 in 9.5 | 1 in 8.9 | 1 in 11 |
| high | 0.1 to 0.3 % | 1 in 27 | 1 in 26 | 1 in 26 | 1 in 25 |
| raised | 0.3 to 1 % | 1 in 100 | 1 in 92 | 1 in 99 | 1 in 82 |
| slightly raised | 1 to 3 % | 1 in 350 | 1 in 330 | 1 in 370 | 1 in 310 |
| low | the other 97 % | 1 in 7,200 | 1 in 8,200 | 1 in 7,500 | 1 in 5,900 |

In 2019 the highest class of the ConvLSTM held 28.5 % of all fire on 0.05 % of land and days, that of the U-Net 28.6 %, that of persistence 13.7 %
(XGBoost: the same hit rate, 1 in 3.2).
Persistence fills whole distance rings, so its classes are slightly larger than the shares given.
Values: [results/v28/risk_classes_2019.json](results/v28/risk_classes_2019.json).

The event figure at the top reads accordingly. On 21 November 2020 (northern Queensland, 479 fire pixels) the ConvLSTM,
XGBoost and U-Net have 74 %, 71 % and 78 % of the fire in the two highest classes, persistence 22 %, but persistence has 99 % in some
colour: the gain is in the ranking at the top. On 6 February 2020 (south-western Western Australia, 1,065 fire pixels)
the fire was not preceded by detections nearby and all four rank it low (0.6 % to 2.7 % in the two highest classes,
the U-Net the most, persistence 2.3 %).

### 6. What the forecast depends on

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/readme/fig_importance_dark.png">
    <img src="figures/readme/fig_importance.png" width="80%" alt="Permutation importance of the ConvLSTM, XGBoost and the U-Net">
  </picture>
</p>

All three models rest on the fire inputs. For the ConvLSTM, shuffling fire history changes 83.1 % of the flagged pixels, fire
radiative power 52.0 %, NDVI 15.8 % and fuel age 13.3 %; the three slow inputs permuted together change 5.8 % (AUC-PR
falls by 1.0 %). For XGBoost, fire radiative power changes 94.0 % (AUC-PR falls by 74 %), fire history 84.5 % (58 %), fuel
age 17.3 % (11 %), NDVI 14.2 %, the leaf area index 13.0 % and the three slow inputs together 15.1 % (3.4 %), so the XGBoost model uses
fuel age and the slow inputs more than the network does. The U-Net splits its dependence evenly: fire radiative power changes
65.5 % (AUC-PR falls by 27.4 %) and fire history 64.1 % (27.6 %), then NDVI 18.2 % and fuel age 13.5 %; its additional
inputs matter little (road distance 5.3 %, live fuel moisture 4.5 %, population 3.3 %, lightning 2.2 %, fire danger index
0.6 %) and the three slow inputs together change 8.5 %. The day of year, which all models read but only the XGBoost model was tested for, changes 6.8 % of
the flagged pixels and AUC-PR by 0.6 %. Whiskers are the standard deviation over five folds in time and space. The tests
shuffle slightly differently (all land pixels of a patch for the ConvLSTM and the U-Net, a weighted draw from the evaluation sample for
XGBoost), so compare the order of the bars rather than their exact size. More in [docs/importance.md](docs/importance.md).

### 7. An XGBoost model and a U-Net as comparison models

| ranking | AUC-PR 2019 | AUC-PR 2020 |
|---|---|---|
| persistence | 0.060 | 0.035 |
| XGBoost model, fire inputs only | 0.195 | not scored |
| XGBoost model, all inputs (562 features) | 0.210 | 0.125 |
| ConvLSTM | 0.209 | 0.121 |
| U-Net (same inputs as ConvLSTM) | 0.210 | not scored |
| U-Net (additional inputs) | 0.210 | 0.125 |

Weather, vegetation and terrain add skill beyond fire history (all inputs minus fire inputs: +0.0144 in 2019, 95 %
interval +0.0083 to +0.0222), but the XGBoost model gets there as well as the network. It was tuned on 2019 only. Four
XGBoost settings were scored on 2020 across experiments; the full disclosure, intervals and sources are in
[docs/xgboost.md](docs/xgboost.md). The U-Net scored on both years reads the inputs of the ConvLSTM and also lightning
climatology, population and roads, live fuel moisture, a fire danger index and terrain statistics, and was trained once
and scored once on each year. Its AUC-PR differs from the ConvLSTM's by +0.0008 in 2019 and +0.0041 in 2020 (intervals
include zero). To separate architecture from inputs on 2019, both cross-controls were trained once with the same loss and
schedule (2019 only): a ConvLSTM with the same additional inputs reached 0.2104 (+0.0013 against the paper run, interval
-0.0018 to +0.0057) and a U-Net on the exact inputs of the ConvLSTM reached 0.2099 (+0.0007 against the paper run,
interval -0.0052 to +0.0070; -0.0001 against the U-Net with additional inputs; Brier skill 0.129; new-fire AUC-PR 0.0119).
The additional inputs add nothing clear to either architecture; the U-Net ranks fire 2 to 25 km from recent fire and new
fire somewhat better, and fire beyond 25 km somewhat worse (see [docs/unet.md](docs/unet.md) and [docs/results.md](docs/results.md)).

**Scored as probabilities.** The scores are rankings, so each ranking was first mapped to the observed fire frequency
(isotonic map, 2019 scored out of fold in blocks of 7 days, 2020 with the map fitted on 2019 and applied once).
Brier skill is the gain over always forecasting the base rate; R² is the deviance explained (McFadden):

| ranking | Brier skill 2019 | Brier skill 2020 | R² (deviance explained) 2019 | R² (deviance explained) 2020 |
|---|---|---|---|---|
| persistence | 0.040 | 0.017 | 0.321 | 0.284 |
| XGBoost model, all inputs | 0.129 | 0.071 | 0.419 | 0.381 |
| ConvLSTM | 0.128 | 0.067 | 0.396 | 0.349 |
| U-Net | 0.129 | 0.071 | 0.408 | 0.351 |

All three models have about three to four times the Brier skill of persistence. The XGBoost model and the ConvLSTM tie on Brier skill
(XGBoost minus ConvLSTM +0.002 in 2019 and +0.004 in 2020, intervals include zero), but the XGBoost model
is ahead on R² (+0.023 and +0.032, intervals exclude zero). R² is a log loss, so it weighs the many
low risk pixels, where the ConvLSTM's scores are compressed into 0.29 to 0.32; whether that loss flaw explains the gap has
not been tested. Details: [docs/xgboost.md](docs/xgboost.md).

## What the forecast cannot do

- **New ignitions far from fire are not predictable with these inputs.** A lightning strike or a spark leaves no trace
  in 1 km daily weather and vegetation data. Fire danger indices, live fuel moisture, roads, population and lightning
  climatology did not change this.
- **Labels are satellite detections.** VIIRS misses fires under cloud or canopy, small or short-lived fires and fires
  between overpasses.
- **One validation year, one test year, one training seed.** 2020 includes the end of the 2019/20 Black Summer season.
- **Direction near fire is blurred.** Within 1 to 2 km of recent fire, new fire in the data lies slightly upwind of the nearest
  recent fire (2019: mean alignment -0.15, 40 % downwind; with burn dates from a burned area product -0.21), and so do the models'
  high-risk pixels; beyond 5 km the ConvLSTM's high-risk pixels lie clearly downwind (mean alignment +0.29 at 6 to 10 km), the U-Net's less so (+0.13). A simulation shows that detection sampling
  could produce such a lean, but the burn-date check says it is not the main cause, and the cause is not known
  ([docs/limitations.md](docs/limitations.md)).
- **Scores are rankings, not probabilities.** The loss places the score of land without fire at 0.29, so 97 % of
  pixel-days score between 0.29 and 0.32; read the maps as rank classes.

All limitations: [docs/limitations.md](docs/limitations.md).

## Run it

```bash
git clone https://github.com/kmueller00/smolder-wildfire-australia
cd smolder-wildfire-australia
pip install -e .                  # core data + ConvLSTM; add .[trees,video] for XGBoost and the animation

export SMOLDER_DATA=/path/to/extracted/archives          # Zenodo record, see docs/data.md
set -a; source configs/smolder.env; source configs/smolder_new_runs.env; source configs/smolder_final.env; set +a
python -m smolder.evaluation.evaluate_national           # national evaluation of 2020 (~3.5 h on one A100)

FIG_WEB=1 FIG_OUT=figures/readme python figures/make_v28_figures.py   # the figures above, from the stored results
FIG_WEB=1 FIG_DARK=1 FIG_OUT=figures/readme python figures/make_v28_figures.py   # the same for dark pages (*_dark.png)
python results/v28/make_model_curves.py && python results/v28/make_xgboost_importance.py   # XGBoost curves and importance for these figures (need the evaluation samples)
FIG_WEB=1 FIG_OUT=figures/docs python figures/make_v28_figures.py fig_budget_curves fig_national_skill fig_distance_bands fig_pr_curves fig_score_reliability   # figures of docs/
```

The XGBoost model, training, explanations and the repository layout: [docs/usage.md](docs/usage.md).

## Documentation

| page | content |
|---|---|
| [MODEL_INFO_SHEET.md](MODEL_INFO_SHEET.md) | leakage, every use of 2020, uncertainty and reproducibility (after Kapoor and Narayanan, 2022), and the [model cards](docs/model-cards/) |
| [environment.lock.txt](environment.lock.txt) | pinned Python/PyTorch/XGBoost package versions (`firecastnet_py310`) |
| [demonstrator/README.md](demonstrator/README.md) | the model use case demonstrator, an interactive replay of 2020 |
| [docs/results.md](docs/results.md) | all tables for 2019 and 2020, thresholds, distance bands, events, curves |
| [docs/ensemble.md](docs/ensemble.md) | the mean of the ranks of the three models: results, why it works, and what it costs (no figures) |
| [docs/unet.md](docs/unet.md) | the same analyses for the U-Net, and the 2019 same-inputs and additional-inputs controls |
| [docs/model-and-training.md](docs/model-and-training.md) | architecture, every input with source and timing, training settings |
| [docs/xgboost.md](docs/xgboost.md) | XGBoost features, tuning, comparison and the 2020 scoring disclosure |
| [docs/evaluation.md](docs/evaluation.md) | terms, evaluation design, moving-block bootstrap |
| [docs/importance.md](docs/importance.md) | permutation importance and the conditions of caught and missed fire |
| [docs/leak-audit.md](docs/leak-audit.md) | checks against later information in the inputs |
| [docs/limitations.md](docs/limitations.md) | further analyses, limitations, earlier versions |
| [docs/data.md](docs/data.md) | Zenodo record, archives, licences |
| [docs/usage.md](docs/usage.md) | installation, commands, repository layout |
| [docs/references.md](docs/references.md) | sources of the inputs and methods |

## Citation

Please cite the software (metadata in [CITATION.cff](CITATION.cff)) and the data record
([10.5281/zenodo.23158319](https://doi.org/10.5281/zenodo.23158319)).

```bibtex
@software{mueller_smolder_2026,
  author  = {Müller, Korbinian},
  title   = {SMOLDER: next-3-day wildfire risk for continental Australia at 1 km},
  year    = {2026},
  version = {2.1},
  url     = {https://github.com/kmueller00/smolder-wildfire-australia}
}
```

## License

MIT for the code (see [LICENSE](LICENSE)). Data: see [docs/data.md](docs/data.md).
