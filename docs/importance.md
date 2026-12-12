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

![input importance](../figures/fig_explain_importance.png)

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

![conditions by forecast outcome](../figures/fig_explain_conditions.png)

*Where the outcomes lie: 87.0 % of the caught fire pixels and 78.2 % of the
false alarms are within 3 km of recent fire, while 59.6 % of the missed fire
is more than 10 km away.* Within a climate zone, caught pixels are also drier
than other land: in the temperate zone soil moisture
0.337 against 0.549 and vapour pressure deficit 2.31 against 1.42 kPa
(`explain_figures_numbers.json`).

![what precedes fire](../figures/fig_explain_prefire.png)

*Fire SMOLDER caught, fire it missed and its false alarms, each minus other
land of the same patch and day, over the model's look-back window (1500
fire-active patches, outcomes from the stored national scores at the 2019
threshold; 95 % interval over patches; `prefire_inputs_2020_numbers.json`).*
The fire SMOLDER caught burned where the vegetation was greenest and densest
relative to its surroundings (NDVI +0.068, leaf area index +0.24) and the
soil had dried out (soil moisture -0.015 in the last 8-day average). The fire
it missed burned on soil that was moister than the surroundings (+0.006) with
less vegetation (NDVI +0.041, leaf area index +0.13). False alarms lie in
between. Air temperature does not separate caught from missed fire. All
burned pixels had more rain three to four months before, which fits fuel that
grew after a wet period. So the model catches fire where the fuel signals
point to it and, beyond being far from earlier fire, misses fire where these
signals are weak.
