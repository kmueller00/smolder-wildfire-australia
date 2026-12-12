# Keeping later information out of the inputs

The checks against look-ahead in the inputs.

[Back to the overview](../README.md)

## Keeping later information out of the inputs

A forecast for days D+1 to D+3 must not see anything that happened after day
D. Gridded satellite and reanalysis products often break this rule quietly:
composites span several days, products are smoothed over time, gaps are
filled from later observations. Each input was therefore checked against how
it is built, and then in an event study on the inputs exactly as the model
reads them.

**What was found and changed.** NDVI composites that had not yet ended were
replaced by the newest complete composite (7-day lag). HiQ-LAI, which smooths
over three composites on either side, is delayed by 31 days. Land surface
temperature, gap-filled with a spline over the whole year, was replaced by
the maximum air temperature of BARRA-C2. Biomass and land cover use the map
of an earlier year instead of a multi-year mean or mode. The 8-day averages
of the slow branch end on or before the issue day, and no target window
crosses the end of a split. The fire inputs match the raw VIIRS detections
pixel for pixel (`results/leak_audit_fire.json`).

**Event study** (`results/leak_audit_model_inputs_2019.json`,
`tests/leak_audit_model_inputs.py`). Around 320 new fires of 2019 in eight
fire regions, each input is compared between the fire pixel and a ring 15 to
40 px around it, for issue days from 16 days before to 40 days after the
first detection. For an issue day one to three days before the fire, the
fire lies inside the target window, so an input without look-ahead cannot yet
show it.

| input | final inputs: largest abs(z), 1 to 3 days before the fire | earlier inputs (control) |
|---|---|---|
| NDVI | 2.3, clean | 3.0, look-ahead |
| leaf area index | 0.5, clean | 4.7, look-ahead |
| maximum air temperature (earlier: land surface temperature) | 2.4, clean | 2.7 |
| vapour pressure deficit | 1.7, clean | 1.7 |
| wind speed, u, v | 1.6, 1.1, 0.6, clean | same |
| soil moisture, precipitation, biomass | 0.7, 2.0, 0.0, clean | same |

The test finds the look-ahead the fixes removed (NDVI, LAI). It does not flag
the earlier land surface temperature, whose look-ahead shows only from the
issue day on, so it finds strong look-ahead and cannot prove the absence of a
weak one. Removing the look-ahead did not lower the skill on 2019: on the
same 349 days the mean daily AUC-PR is 0.1808 with the final inputs and
0.1799 with the earlier ones (`report_derived_2019.json`, common_days).
