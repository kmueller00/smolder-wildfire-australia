Operating points 2020 (350 days; budget = top k % of land pixels per day)

| ranking | criterion | budget | recall | precision | false alarms per fire px | new-fire recall | recall 0-3 km | recall 3-10 km | recall > 10 km | false alarms 0-3 km | 3-10 km | > 10 km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence | best F1 | 0.0725 % | 0.166 | 0.0724 | 12.8 | 0.000 | 0.430 | 0.000 | 0.000 | 98 % | 2 % | 0 % |
| persistence | best F2 | 0.146 % | 0.256 | 0.0554 | 17.1 | 0.002 | 0.663 | 0.003 | 0.000 | 94 % | 6 % | 0 % |
| unet | best F1 | 0.0319 % | 0.193 | 0.1911 | 4.2 | 0.019 | 0.475 | 0.045 | 0.001 | 87 % | 10 % | 3 % |
| unet | best F2 | 0.0815 % | 0.292 | 0.1134 | 7.8 | 0.053 | 0.684 | 0.132 | 0.005 | 74 % | 18 % | 7 % |

Recall and false alarms per fire pixel caught at selected budgets:

| budget | persistence recall | persistence FA/TP | unet recall | unet FA/TP |
|---|---|---|---|---|
| 0.051 % | 0.129 | 11.5 | 0.241 | 5.7 |
| 0.103 % | 0.208 | 14.6 | 0.318 | 9.2 |
| 0.208 % | 0.303 | 20.7 | 0.393 | 15.7 |
| 0.472 % | 0.405 | 35.9 | 0.482 | 29.9 |
| 0.953 % | 0.481 | 61.6 | 0.565 | 52.3 |
| 1.92 % | 0.559 | 107.8 | 0.652 | 92.2 |
| 4.91 % | 0.682 | 226.4 | 0.760 | 203.1 |
| 9.91 % | 0.788 | 396.2 | 0.829 | 376.6 |
