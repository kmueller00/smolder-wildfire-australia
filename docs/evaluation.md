# How the forecast is evaluated

Terms, test design and the moving-block bootstrap.

[Back to the overview](../README.md)

## Terms used below

- **Issue day D.** The day a forecast is made. The target is fire on days D+1
  to D+3.
- **Base rate.** The share of land pixels that burn in a three-day window:
  0.0543 % in 2019, about one pixel in 1800. Any skill has to be judged
  against this rarity.
- **Persistence.** Ranks every pixel by its distance to the nearest fire
  detected on days D-2 to D. It is hard to beat because fire spreads and is
  re-detected.
- **AUC-PR (average precision).** Summarises how well burning pixels are
  ranked above non-burning ones over all thresholds; a random ranking scores
  the base rate, a perfect one 1. "Pooled" means all days and all land pixels
  of the year are ranked together, as in a national product.
- **Threshold, flagged area.** A pixel is flagged when its score is above one
  threshold, the same on every day. The threshold is chosen on 2019 and used
  unchanged on 2020, so the test year cannot influence it. The flagged area
  therefore changes from day to day with the fire situation.
- **Fire caught (recall), precision, F1, F2.** Fire caught is the share of
  burning pixels that were flagged; precision the share of flagged pixels
  that burned. F1 weighs both equally, F2 counts a missed fire twice as much
  as a false alarm, which suits a warning product. We report both operating
  points; F2 is the main one.
- **Distance bands.** Fire within 3 km, 3 to 10 km and more than 10 km of the
  nearest fire detected on days D-2 to D, to separate fire spreading from
  existing fires from new ignitions.

## How it is evaluated

ConvLSTM runs over the whole continent for every issue day, in overlapping
384 px tiles blended towards the tile centres, and every land pixel of the
year is ranked against every other, as in an operational product. Because
wildfire conditions persist from day to day, uncertainty of daily metrics and
cross-model AUC-PR differences is estimated with a **moving-block bootstrap**
over blocks of 7 consecutive issue days (`4,000` resamples, `seed = 0`). The
evaluation reports:

1. AUC-PR and ROC-AUC, pooled and per day, against persistence on the same
   days, with the share of days on which ConvLSTM is higher and a 7-day
   moving-block bootstrap 95 % interval of the difference;
2. pooled AUC-PR, ROC-AUC, new-fire AUC-PR, and moving-block bootstrap
   comparisons between ConvLSTM, Optuna-tuned XGBoost (`all` and `fire`
   variants), and persistence scored on the identical weighted national pixel
   sample (all fire pixels plus `1 in 500` other land pixels, weighted back);
3. fire caught, precision, false alarms per fire pixel caught, F1 and F2 at
   the two thresholds chosen on 2019 (best F1, best F2);
4. fire caught by distance to recent fire;
5. which inputs the flagged pixels depend on (permutation importance,
   including joint permutation of all slow inputs), and the conditions of
   caught, missed and falsely flagged pixels;
6. maps and a 20-day 2020 timelapse of wildfire risk clustering.

Thresholds and the choice of checkpoints were fixed on 2019. 2020 is not an
untouched test set: early development compared variants on it, and several
ConvLSTM versions were scored on it (see the
[model info sheet](../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set)).
For XGBoost, four XGBoost settings had a 2020 score computed across jobs `4598495`
(3 baseline grid variants) and `4599458`/`4599800` (Optuna Trial 18); Trial 18
was chosen strictly on the 70 validation days of 2019 (`days[::5]`), with zero
2020 input to hyperparameter choice. The search was run after the first grid
had been scored on 2020.
