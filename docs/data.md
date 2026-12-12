# Data

Zenodo record, archives and licences of the inputs.

[Back to the overview](../README.md)

## Data

| Zenodo record | content |
|---|---|
| [10.5281/zenodo.23158319](https://doi.org/10.5281/zenodo.23158319) (version 2.0; all versions: [10.5281/zenodo.21749289](https://doi.org/10.5281/zenodo.21749289)) | every input the final model reads for 2020, 24.1 GB, CC BY-SA 4.0 |

| archive (version 2) | content | size |
|---|---|---|
| `cube_2020_zenodo.tar` | daily cube 2020: 10 m wind speed, the target `y_fire_3d`, land mask, climate zone, elevation, slope, aspect | 0.75 GB |
| `cube_slow_8day_lai500m_lag31.tar` | 8-day averages 2015-2020: LAI 500 m (31-day delay), soil moisture, precipitation | 15.06 GB |
| `fire_inputs_continental.tar` | fire history, fuel age and fire radiative power, 2015-2020 | 4.63 GB |
| `barra_c2_fast_tmax_2020.tar` | BARRA-C2 daily VPD at Tmax, u, v, maximum air temperature, from 31 December 2019 | 2.54 GB |
| `ndvi_composites_2020.tar` | MOD09A1 NDVI composites from December 2019 and the composite each day shows | 1.07 GB |
| `agb_yearly.tar`, `landcover_yearly.tar` | biomass maps 2010 and 2015-2020, land cover maps 2015-2019 | 0.02 GB, 0.01 GB |

Extract every archive into one directory and set `SMOLDER_DATA` to it. That
is enough to run the model on 2020; `tests/test_archive.py` checks that the
inputs built from the archives alone are identical to those built from the
full data (they are, for all 349 issue days). The training and validation
years 2015 to 2019 are not archived because of their size; they are built
from the public sources above with the scripts in `smolder/data/`.

`y_fire_3d` is 1 over the ocean; apply `landmask` before any metric or
distance computation.

The record is licensed CC BY-SA 4.0 because the precipitation is derived
from ANUClimate 2.0 (CC BY-SA 4.0). The other sources are CC BY 4.0 or open
data; please cite them (references below).
