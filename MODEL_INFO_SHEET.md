# Model info sheet

What was predicted, how the data were separated, what could have leaked, and what you can and cannot reproduce. It follows
the model info sheets of Kapoor and Narayanan (2022, *Leakage and the reproducibility crisis in ML-based science*,
arXiv:2207.07048) and the model cards of Mitchell et al. (2019, *Model cards for model reporting*).
[Back to the overview](README.md)

One card per model: [ConvLSTM](docs/model-cards/convlstm.md), [XGBoost model](docs/model-cards/xgboost.md),
[U-Net](docs/model-cards/unet.md), [ensemble](docs/model-cards/ensemble.md), [persistence](docs/model-cards/persistence.md).

## Read this first: 2020 is not an untouched test set

Thresholds, checkpoint averaging, risk class limits and probability maps of the final models are fixed on 2019. But 2020
was looked at many times while the project was developed, and some design choices that are still in the final models were
made with 2020 scores in view:

- In July and August 2026, before the first release of this repository, model variants, input groups, sampler settings and
  checkpoints were compared on 2020. Elevation, slope and aspect, days since the last fire and wind alignment were kept
  because they raised the 2020 score in an XGBoost screening; a population input and a road distance input were dropped for
  the opposite result. Fire history dropout (0.3) together with new fire sampling (0.3) was adopted after it scored higher
  on the 2019 validation patches and on 2020. The patch size of 384 px was compared on both years.
- Those early models also had a one day label leak, found on 26 September. Their 2020 results (AUC-PR up to 0.4485) are
  withdrawn. The models were retrained, but we found no record that the choices above were tested again on 2019 alone.
- Later versions were scored on 2020 as well (table below).

So read the 2020 numbers as results on a later year than the training data, not as results on data that had no influence on
the design. How much this flatters them is unknown. A clean test needs a year that nobody has looked at, and that has not
been done.

## 1. Claim, intended use and limits

**Target.** A VIIRS active fire detection (vegetation fire, nominal or high confidence) in a 1 km pixel on any of the days
D+1 to D+3, from what is known up to day D, for 6,885,750 land pixels of Australia per issue day.

**Claim.** The ConvLSTM, the XGBoost model and the U-Net rank fire about equally well, and far better than persistence.
Pooled AUC-PR:

| | ConvLSTM | XGBoost model | U-Net (additional inputs) | persistence |
|---|---|---|---|---|
| 2019 (validation year) | 0.209 | 0.210 | 0.210 | 0.060 |
| 2020 (later year) | 0.121 | 0.125 | 0.125 | 0.035 |

The 95 % intervals of the differences between the three models include zero in both years.

**Intended use.** A research benchmark for ranking fire risk over the next three days.

**Not for.**
- Calibrated probabilities. The raw scores of the two networks are compressed: land without fire sits near 0.29 because of
  the loss floor. Read the maps as rank classes, or map the scores to probabilities as in the README.
- Operational warning or dispatch.
- New ignitions far from fire. 41.7 % of the 2020 fire lay more than 10 km from recent fire and is largely missed; 89 to
  93 % of the fire that the models catch lies within 3 km of recent fire.
- Use outside Australia, or in other years, without testing it there.

**Baseline.** Persistence: fire is likely next to fire seen in the last three days ([card](docs/model-cards/persistence.md)).

## 2. [L1] Separation of training and test data

### L1.1 Splits

| split | years | issue days | used for |
|---|---|---|---|
| training | 2015 to 2018 | 1,283 (25 June 2015 to 28 December 2018) | fitting weights and trees |
| validation | 2019 | 349 | checkpoint averaging, XGBoost search, thresholds, class limits, probability and rank maps |
| later year | 2020 | 350 | evaluation; see the caveat above |

2019 is used for selection, so its numbers are validation numbers, not test numbers.

### Every score on 2020 that we have a record of

| date (2026) | what was scored | 2020 AUC-PR | note |
|---|---|---|---|
| July and August | many early variants | up to 0.4485 (another protocol) | used to choose between variants; label leak; withdrawn |
| 26 and 27 September | first ConvLSTM after the label leak fix | 0.083 to 0.090 (two protocols) | some inputs still looked past the issue day |
| 6 October | provisional ConvLSTM | 0.117 | some inputs still looked past the issue day |
| 8 October | final ConvLSTM | 0.121 | after the look-ahead audit |
| 10 December | XGBoost first grid, three settings (fire inputs; all inputs without windows; all inputs) | 0.107, 0.093, 0.111 | a mean of ConvLSTM and XGBoost scores was also computed (0.124) |
| 10 and 11 December | XGBoost model after the search | 0.125 | the setting was chosen on 70 days of 2019; the search was run after the grid had been scored on 2020 |
| 13 December | U-Net with additional inputs, once | 0.125 | checkpoint and thresholds fixed on 2019 |
| 13 December | ensemble of the three models, once | 0.132 | rank maps and threshold fixed on 2019 |
| never | the two U-Nets on the ConvLSTM's inputs, ConvLSTM seeds 456 and 789, ConvLSTM with additional inputs, the loss without floor, all input tests | | 2019 only |

After the final models were fixed, more analyses were run on their 2020 scores without refitting anything: permutation
importance, distance bands, events, curves, risk classes, the probability scores, the maps of the demonstrator and the
agreement between the models. An earlier model was also used for a sensitivity study of the new fire definition on 2020.

### L1.2 Pre-processing

- Channel statistics come from patches of 2015 to 2018
  (`smolder/data/channel_stats_2015_2018.json`, MD5 `a0681783712da06e90d8ab5736398005`).
- Best-F2 thresholds, risk class limits, isotonic probability maps and the rank maps of the ensemble are fitted on 2019.
  The 2019 probability scores are made out of fold (five folds of 7 day blocks).
- Two static inputs are not strictly earlier than the data they are used with. The **climate zone** is the Koppen-Geiger
  classification of 1991 to 2020, which includes 2019 and 2020; all three models use it, and permuting it changes 1.2 to
  2.2 % of the flagged pixels and AUC-PR by at most 0.2 %. **Population** is the WorldPop map of 2020; only the U-Net with
  additional inputs and the ConvLSTM control read it. Biomass is the map of the year before and land cover that of two years
  before.
- Elevation was standardised with statistics that include the sea floor. This leaks nothing, but it leaves little variation
  over land ([docs/limitations.md](docs/limitations.md)).

### L1.3 Selection and tuning

- **ConvLSTM:** the model is the average of the three best epochs by validation AUC-PR on patches of 2019. Changes to the
  loss (no switch to focal loss, annealed positive weight) were chosen on the 2019 validation patches. For the settings that
  2020 had a part in, see the top of this page.
- **XGBoost model:** a search of 30 settings on every fifth issue day of 2019 (70 days). On the other 279 days of 2019 the
  chosen model reaches 0.2089 (ConvLSTM 0.2098).
- **U-Net:** the recipe of the ConvLSTM, with no search of its own.

### L1.4 Duplicates

Each pixel and issue day occurs once. The target windows of consecutive issue days overlap, so intervals come from a
bootstrap of 7 day blocks, not of single pixels.

## 3. [L2] Is every input allowed?

| inputs | what may be seen on issue day D | note |
|---|---|---|
| weather (BARRA-C2 maximum temperature, vapour pressure deficit, 10 m wind) | up to day D | replaced a land surface temperature that was gap filled with later data |
| NDVI | the newest complete composite (7 day lag) | |
| leaf area index; soil moisture and rain | 31 day delay; 8 day averages that end on or before D | |
| fire detections, fire radiative power, distance to fire, days since last fire | up to day D | allowed for a three day forecast; new fire and distance bands are reported separately, so that spread is not read as ignition |
| elevation, slope, aspect, biomass, land cover, climate zone | static or an earlier year | climate zone: see L1.2 |
| additional inputs (U-Net and ConvLSTM control only): lightning climatology, population, road distance, live fuel moisture, fire danger index, terrain statistics | static maps, or built from data up to day D | population: see L1.2 |

The check of each input and an event study that looks for information from after the issue day:
[docs/leak-audit.md](docs/leak-audit.md) and `tests/leak_audit_model_inputs.py`. The event study finds strong look-ahead and
cannot prove that there is no weak one.

## 4. [L3] Does the test set match the question?

- **Forward in time.** Training, validation and the later year follow each other; no folds are shuffled across years.
- **Not independent in space.** The same land pixels appear in every year, and fire persists over days and neighbouring
  pixels. That fits the question (the next days in Australia, given past years), and intervals use 7 day blocks. Results by
  climate zone, latitude band and season are in the `by_group` entry of the national result files of the two networks.
- **No selection of regions.** All land pixels are evaluated. Comparisons between models use all fire pixels and a 1 in 500
  sample of the others, weighted back; on 2020 the sample gives the same AUC-PR as the full grid (ConvLSTM 0.1206, U-Net
  0.1247).
- **Shift and reach.** Fire was rarer in 2020 (0.032 % of pixel days) than in 2019 (0.054 %), 2020 starts with the end of the
  2019/20 Black Summer, there is one later year, and nothing was tested outside Australia.

## 5. Metrics and uncertainty

- Main measures: AUC-PR (all fire, new fire, by distance to recent fire), Brier skill, deviance explained, and fire caught,
  precision and F2 at a threshold fixed on 2019. Accuracy is not used, because fire is so rare. ROC-AUC is reported but
  is dominated by the many easy pixels without fire.
- Intervals are 95 % intervals of a moving block bootstrap (7 day blocks, 4,000 resamples). The seed runs and the loss floor
  test resample single days (1,000 resamples).
- Run to run variation was measured for the ConvLSTM only: 0.2091, 0.2066 and 0.2064 for three seeds on 2019. The XGBoost
  model and every U-Net were trained once.

## 6. What did not help

- Six more input groups: ConvLSTM +0.0013 (-0.0018 to +0.0057) on 2019; the U-Net without them is at -0.0001
  (-0.0034 to +0.0035) from the U-Net with them; the XGBoost model gained nothing, and its fuel moisture group lowered AUC-PR
  by 0.009.
- Removing the loss floor: ConvLSTM -0.0179 (-0.0229 to -0.0130) on 2019, with a higher ROC-AUC.
- Changing the model type between ConvLSTM, XGBoost model and U-Net: no clear change.
- Denser skip connections in the U-Net: +0.0029 over the plain U-Net (0.0001 to 0.0058) and +0.0036 over the ConvLSTM
  (-0.0019 to +0.0098), on 2019, one run each.
- Averaging the three models does help (+0.006 to +0.011 on 2020), but needs all three ([card](docs/model-cards/ensemble.md)).

## 7. What you can reproduce

| | from public material? |
|---|---|
| ConvLSTM on 2020 | yes: `checkpoints/smolder_causal_swa.ckpt`, the Zenodo record [10.5281/zenodo.23158319](https://doi.org/10.5281/zenodo.23158319) and `tests/test_archive.py` |
| XGBoost model on 2020 | the model is in `checkpoints/`, and it reads the inputs of the ConvLSTM; we have not tested a run from the archive alone |
| training, and every number of 2019 | the inputs of 2015 to 2019 are not archived; they can be built from the public sources with `smolder/data/` |
| U-Net | the code is a patch in [unet/](unet/README.md); its weights and its additional inputs are not published |
| tables and figures | the stored result files are in `results/`; several scripts in `results/v28/` also need sample files of the cluster run that are not published |

Software versions: [environment.lock.txt](environment.lock.txt).

| model | to set up | to score all land pixels for one day |
|---|---|---|
| XGBoost model | search of 30 settings, 6.3 h on one 72 core CPU node (building the features not counted) | 46 s of features and 212 s of prediction on one 72 core node |
| ConvLSTM | about 13 h of training on one GPU | about 38 s with 16 data workers and a GPU |
| U-Net | 13 h (ConvLSTM's inputs) to 21.5 h (additional inputs) on one A100 | about 36 to 41 s with 12 to 16 data workers and a GPU |

The hardware differs, so these times are a guide. The XGBoost model is the cheapest to set up, not to map the whole country.

## 8. AI assistance

Code, evaluation scripts, documentation and the replay were written with help from Claude Code, Claude Cowork and Google
Antigravity (with Gemini and Claude models). If you find a number here that does not match its result file, please open an
issue.
