# Comparison scripts of the U-Net and the ensemble

| file | what it does |
|---|---|
| `ensemble_rankmean.py` | fits the rank map of the ensemble on 2019, scores it on 2019 and, with `--year2020`, once on 2020 |
| `build_four_models.py` | persistence, ConvLSTM, XGBoost model and U-Net on the same sample, both years |
| `bootstrap_helpers.py` | sample metrics and the 7 day moving block bootstrap |

They read the evaluation samples and national score files of the cluster run, which are not published, so they document the
method and cannot be run from the public files alone. Results: [docs/ensemble.md](../docs/ensemble.md).
