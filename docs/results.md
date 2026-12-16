# Results for 2019 and 2020

All tables, thresholds, distance bands, events and curves behind the overview.

[Back to the overview](../README.md). The same analyses for the U-Net: [unet.md](unet.md).

## Summary of both years

| | test year 2020: ConvLSTM | persistence | validation year 2019: ConvLSTM | persistence |
|---|---|---|---|---|
| issue days | 350 | 350 | 349 | 349 |
| base rate | 0.0317 % | | 0.0543 % | |
| pooled AUC-PR | 0.1206 | 0.0361 | 0.2091 | 0.0609 |
| pooled ROC-AUC | 0.9302 | 0.9358 | 0.9299 | 0.9355 |
| days with the higher daily AUC-PR | 99.4 % | | 100 % | |
| at the best-F2 threshold of 2019: fire caught | 30.5 % | 27.8 % | 39.8 % | 33.3 % |
| mean share of land flagged per day | 0.071 % | 0.140 % | 0.111 % | 0.191 % |
| precision | 0.1365 | 0.0630 | 0.1946 | 0.0945 |
| F2 | 0.2445 | 0.1651 | 0.3294 | 0.2214 |

Files: 2020 in `results/experiments/smolder/causal_b_50ep_seed123/test_2020/`
and `results/experiments/final/persistence_2020/`; 2019 in
`results/experiments/final/causal_b_50ep_seed123/` and
`results/experiments/final/persistence_2019/` (`national_<year>.json`,
`comparison_<year>.json`, `adaptive_budget_<year>.json`: adaptive_best).

## Results

### Validation year 2019

| 2019, 349 issue days | ConvLSTM | persistence |
|---|---|---|
| pooled AUC-PR | 0.2091 | 0.0609 |
| mean daily AUC-PR | 0.1808 | 0.0595 |
| pooled ROC-AUC | 0.9299 | 0.9355 |
| AUC-PR for new fire (more than 3 px from fire of days D-2 to D) | 0.0093 | 0.0036 |
| fire caught at 0.5 % of the land | 54.1 % | 46.2 % |
| new fire caught at 0.5 % of the land | 24.9 % | 8.7 % |

ConvLSTM has the higher daily AUC-PR on all 349 days (mean difference +0.1212,
7-day moving-block 95 % interval +0.1069 to +0.1362; ConvLSTM mean daily AUC-PR
0.1808, 95 % interval 0.1584 to 0.2041). To catch as much fire as persistence does
with 0.5 % of the land, it needs 0.246 % (54 % fewer false alarms).
Persistence has the slightly higher ROC-AUC. In 2020 the gap (0.0058) comes
from fire 10 to 25 km from earlier fire: persistence ranks it above all land
further away by construction, while ConvLSTM's proximity input exp(-d/5 km)
has faded there; within each distance band up to 25 km ConvLSTM orders the
land better (ROC-AUC 0.86 against 0.70 within 3 km;
`test_2020/roc_by_distance_2020.json`). AUC-PR weighs the few top-ranked
pixels, which matter for a warning.

| 2019, thresholds | ConvLSTM best F1 | ConvLSTM best F2 | persistence best F1 | persistence best F2 |
|---|---|---|---|---|
| mean area flagged per day | 0.052 % | 0.111 % | 0.138 % | 0.191 % |
| fire caught | 29.2 % | 39.8 % | 28.0 % | 33.3 % |
| precision | 0.3036 | 0.1946 | 0.1100 | 0.0945 |
| false alarms per fire pixel caught | 2.3 | 4.1 | 8.1 | 9.6 |
| F1 | 0.2977 | 0.2615 | 0.1580 | 0.1473 |
| F2 | 0.2943 | 0.3294 | 0.2140 | 0.2214 |

| 2019, best-F2 threshold, fire caught | within 3 km | 3 to 10 km | more than 10 km |
|---|---|---|---|
| share of all fire in the band | 46.3 % | 21.1 % | 32.6 % |
| ConvLSTM | 78.5 % | 15.7 % | 0.6 % |
| persistence | 72.0 % | 0.0 % | 0.0 % |

Persistence flags only the pixels that burned on the previous three days and
their eight neighbours at its best-F2 threshold, so it cannot catch anything
further away. ConvLSTM's advantage
comes from ranking pixels near fire better and from the 3 to 10 km band;
beyond 10 km neither ranking has useful skill.

Sources: `results/experiments/final/causal_b_50ep_seed123/national_2019.json`,
`comparison_2019.json`, `adaptive_budget_2019.json` (adaptive_best),
`operating_point_2019.json` (bands.fire_share), `report_derived_2019.json`;
persistence in `results/experiments/final/persistence_2019/`.

### Test year 2020

The final model was evaluated once on 2020, with the thresholds of 2019
unchanged. Earlier versions of the model had been scored on 2020 before; see the
[model info sheet](../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set).

| 2020, 350 issue days | ConvLSTM | persistence |
|---|---|---|
| pooled AUC-PR | 0.1206 | 0.0361 |
| mean daily AUC-PR | 0.1127 | 0.0377 |
| pooled ROC-AUC | 0.9302 | 0.9358 |
| AUC-PR for new fire (more than 3 px from fire of days D-2 to D) | 0.0058 | 0.0022 |
| fire caught at 0.5 % of the land | 45.9 % | 39.3 % |
| new fire caught at 0.5 % of the land | 20.7 % | 8.3 % |

ConvLSTM has the higher daily AUC-PR on 348 of 350 days (mean difference
+0.0750, 7-day moving-block 95 % interval +0.0623 to +0.0894; ConvLSTM mean
daily AUC-PR 0.1127, 95 % interval 0.0934 to 0.1348).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_national_skill_dark.png">
    <img src="../figures/docs/fig_national_skill.png" width="100%" alt="Lift over random and daily AUC-PR of persistence, the ConvLSTM, XGBoost and the U-Net">
  </picture>
</p>

*(a) Lift over a random selection against the share of land flagged, mean
over the days of 2020. (b) Daily AUC-PR, 7-day running mean.* Persistence, ConvLSTM, XGBoost and the U-Net are all computed from the
same weighted evaluation sample, so the mean daily AUC-PR of this figure (0.044, 0.155, 0.160 and 0.158) is not the value of the
national run quoted above. XGBoost follows the ConvLSTM day by day. Skill follows
the fire seasons: high in the northern dry season and spring, low in late
summer and autumn, when there is little fire to predict.

| 2020, thresholds of 2019 | ConvLSTM best F1 | ConvLSTM best F2 | persistence best F1 | persistence best F2 |
|---|---|---|---|---|
| mean area flagged per day | 0.028 % | 0.071 % | 0.096 % | 0.140 % |
| fire caught | 21.0 % | 30.5 % | 23.0 % | 27.8 % |
| precision | 0.2374 | 0.1365 | 0.0754 | 0.0630 |
| false alarms per fire pixel caught | 3.2 | 6.3 | 12.3 | 14.9 |
| F1 | 0.2228 | 0.1885 | 0.1135 | 0.1027 |
| F2 | 0.2149 | 0.2445 | 0.1629 | 0.1651 |

The thresholds chosen on 2019 flag less land in 2020 (0.071 % against
0.111 % for ConvLSTM) because there was less fire: the flagged area follows
the fire situation, and its daily size is rank-correlated with the amount of
fire that followed (0.78). The threshold is close to the best possible on
2020: no threshold would have reached an F2 above 0.2447 (0.2445 at the 2019
threshold). Fire caught is lower than in 2019 for both rankings (ConvLSTM 30.5
against 39.8 %), mainly because more of the 2020 fire lay more than 10 km from
earlier fire (41.7 against 32.6 %), which no ranking catches; this accounts for
about 6 of the 9.4 points, lower catch rates near fire for the rest
(`report_derived_2020.json`: f2_hindsight, decline_from_2019).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_budget_curves_dark.png">
    <img src="../figures/docs/fig_budget_curves.png" width="100%" alt="Fire caught and false alarms against the area flagged for persistence, the ConvLSTM, XGBoost and the U-Net">
  </picture>
</p>

*(a) Fire caught and (b) false alarms per fire pixel caught against the mean
daily area flagged, 2020. Solid: the same share of land every day; dashed:
one threshold for all days. Circles: the thresholds chosen on 2019 (best F2).* To
catch half of the 2020 fire with one threshold, ConvLSTM flags 0.468 % of the
land per day on average, XGBoost 0.422 % and the U-Net 0.426 % and persistence 0.979 %; for three quarters 3.632 %,
2.572 %, 4.150 % and 7.015 % (diamonds; XGBoost from the evaluation sample, the others from the national run). Catching 90 % or more needs a fifth of the land or
more for both (`fine_bands_area_2020.json`: area_for_recall).

| 2020, best-F2 threshold, fire caught | within 3 km | 3 to 10 km | more than 10 km |
|---|---|---|---|
| share of all fire in the band | 38.6 % | 19.8 % | 41.7 % |
| ConvLSTM | 72.0 % | 12.5 % | 0.6 % |
| persistence | 72.0 % | 0.0 % | 0.0 % |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_distance_bands_dark.png">
    <img src="../figures/docs/fig_distance_bands.png" width="80%" alt="Fire caught by distance to recent fire for persistence, the ConvLSTM, XGBoost and the U-Net">
  </picture>
</p>

In finer bands (`fine_bands_area_2020.json`), persistence catches all fire
up to 1 km from recent fire and nothing beyond 2 km; ConvLSTM catches somewhat
less right at the fire (90 % and 79 %) but 45 % at 2 to 3 km and 24 % at 3 to
5 km (XGBoost: 90 % and 79 % close to the fire, 42 % at 2 to 3 km, 19 % at 3 to 5 km, 3.0 % at 5 to 10 km; U-Net: 87 % and 76 %, 46 %, 28 % and 7.6 %). Close to recent fire both rankings catch the same share, but ConvLSTM does it
with half the area; between 3 and 10 km only ConvLSTM catches fire; beyond
10 km, where 41.7 % of the 2020 fire lay, hardly any fire was caught
(ConvLSTM 0.4 % at 10 to 25 km and 0.7 % further away, persistence none).

**Events.** Fire-active 192 x 192 km windows, chosen automatically, at the
thresholds of 2019: where ConvLSTM improved most on persistence, and where it
did worst (`event_maps_2020.json`).

The event maps of the README (two events of 2020, risk classes of persistence, ConvLSTM, XGBoost and the U-Net) and the animation show the same
fires; the numbers below are those of the stored event windows.

Where ConvLSTM works well, all four windows are savanna fires in the north.
Persistence flags only the last detections and their direct neighbours; ConvLSTM flags
the area into which the fire spreads. On 21 November 2020 (17.6 S 144.6 E, 479 fire
pixels) ConvLSTM caught 75.8 % with 290 false alarms, persistence 28.2 % with
689.

Where it works poorly, fire appears far from earlier detections or as many
small, scattered fires. On 6 February 2020 (33.0 S 119.6 E, 1065 fire pixels)
the fire was not preceded by detections nearby; ConvLSTM caught 0.7 %,
persistence 3.1 %.

**Precision-recall curves and score reliability.** From the stored scores, with the sampling of the
national evaluation (every fire pixel and a 1-in-500 sample of the other pixels; `smolder.evaluation.pr_reliability`,
`figures/make_eval_figures.py`). The AUC-PR of the curves is the one of `national_2019.json` and `national_2020.json`
(ConvLSTM 0.209 and 0.121, persistence 0.061 and 0.036). The ConvLSTM value of 2019 depends on which random sample of the
non-fire pixels is drawn: five samples give 0.203 to 0.213 (standard deviation 0.005), so the third decimal is not
reliable. Over all pixels (no subsample, 8000 score bins, `roc_by_distance_*.json`) it is 0.205 and 0.128 for ConvLSTM,
0.058 and 0.033 for persistence.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_pr_curves_dark.png">
    <img src="../figures/docs/fig_pr_curves.png" width="50%" alt="Precision-recall curves of persistence, the ConvLSTM, XGBoost and the U-Net, 2020">
  </picture>
</p>

ConvLSTM has the higher precision at every recall up to about 0.9 (2.5 to 6 times that of persistence up to a
recall of 0.3, 1.5 to 2.2 times at 0.7 to 0.8); the curves cross at a recall of about 0.9 (2019: 0.90 to 0.91,
2020: 0.88 to 0.90), above which persistence is slightly ahead, as in the pooled ROC-AUC. The curves of the figure
are 2020, from the evaluation sample. XGBoost is level with the ConvLSTM up to a recall of about 0.4 and ahead of it at
higher recall (precision 0.013 against 0.010 at a recall of 0.7, 0.0025 against 0.0013 at 0.9). The U-Net curve lies on the ConvLSTM's up to a
recall of about 0.6 and slightly below it at higher recall.

The score ranks pixels; it is not a probability. In 2020, 97 % of all pixel-days have a mean score of 0.29 to
0.32, yet the fraction of pixels that burned differs by a factor of about 40 among them (0.00006 to 0.002); the
highest 0.01 % of scores (mean 0.91) burned in 37 % of the cases, in 2019 (mean 0.94) in 58 %.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/fig_score_reliability_dark.png">
    <img src="../figures/docs/fig_score_reliability.png" width="50%" alt="Reliability of the scores of the ConvLSTM, XGBoost and the U-Net">
  </picture>
</p>

XGBoost's margin, turned into a probability, spreads over the whole range, but it is too high at every rank: in 2020 the
highest 0.01 % of its scores have a mean probability of 0.69 and burned in 36 % of the cases, and the bulk of the land
(mean 0.0003) burned in 0.004 %. As with the ConvLSTM the score ranks pixels; it should not be read as a probability. The U-Net's scores
behave like the ConvLSTM's, whose loss they share: its highest 0.01 % have a mean score of 0.91 and burned in 37 % of the cases.

Sources: `results/experiments/smolder/causal_b_50ep_seed123/test_2020/`
(`national_2020.json`, `comparison_2020.json`, `adaptive_budget_2020.json`,
`operating_point_2020.json`, `report_derived_2020.json`, `event_maps_2020.json`),
persistence in `results/experiments/final/persistence_2020/`.
