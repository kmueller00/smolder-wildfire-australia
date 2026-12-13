Operating points 2019 (349 days; budget = top k % of land pixels per day)

| ranking | criterion | budget | recall | precision | false alarms per fire px | new-fire recall | recall 0-3 km | recall 3-10 km | recall > 10 km | false alarms 0-3 km | 3-10 km | > 10 km |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence | best F1 | 0.13 % | 0.235 | 0.0981 | 9.2 | 0.001 | 0.508 | 0.001 | 0.000 | 99 % | 1 % | 0 % |
| persistence | best F2 | 0.234 % | 0.340 | 0.0790 | 11.7 | 0.005 | 0.731 | 0.007 | 0.000 | 96 % | 4 % | 0 % |
| unet | best F1 | 0.0574 % | 0.266 | 0.2513 | 3.0 | 0.037 | 0.537 | 0.078 | 0.002 | 85 % | 14 % | 1 % |
| unet | best F2 | 0.13 % | 0.385 | 0.1606 | 5.2 | 0.091 | 0.737 | 0.194 | 0.008 | 74 % | 23 % | 3 % |

Recall and false alarms per fire pixel caught at selected budgets:

| budget | persistence recall | persistence FA/TP | unet recall | unet FA/TP |
|---|---|---|---|---|
| 0.051 % | 0.111 | 7.5 | 0.249 | 2.8 |
| 0.103 % | 0.198 | 8.6 | 0.350 | 4.4 |
| 0.208 % | 0.318 | 11.0 | 0.454 | 7.4 |
| 0.472 % | 0.462 | 17.8 | 0.564 | 14.4 |
| 0.953 % | 0.564 | 30.1 | 0.643 | 26.3 |
| 1.92 % | 0.645 | 53.9 | 0.714 | 48.6 |
| 4.91 % | 0.740 | 121.1 | 0.797 | 112.4 |
| 9.91 % | 0.812 | 223.7 | 0.851 | 213.3 |
