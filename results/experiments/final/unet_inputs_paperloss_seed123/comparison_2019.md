| metric | persistence | U-Net |
|---|---|---|
| pooled AUC-PR | 0.0609 | 0.2100 |
| pooled ROC-AUC | 0.935 | 0.941 |
| pooled AUC-PR new fire | 0.0036 | 0.0119 |
| mean daily AUC-PR | 0.0595 | 0.1836 |
| capture top 0.1 % | 0.214 | 0.358 |
| lift top 0.1 % | 213.7 | 358.2 |
| new-fire capture top 0.1 % | 0.001 | 0.086 |
| capture top 0.5 % | 0.462 | 0.552 |
| lift top 0.5 % | 92.5 | 110.5 |
| new-fire capture top 0.5 % | 0.087 | 0.273 |
| capture top 1 % | 0.547 | 0.623 |
| lift top 1 % | 54.7 | 62.3 |
| new-fire capture top 1 % | 0.231 | 0.378 |
| capture top 5 % | 0.712 | 0.777 |
| lift top 5 % | 14.2 | 15.5 |
| new-fire capture top 5 % | 0.521 | 0.624 |
| capture top 10 % | 0.789 | 0.835 |
| lift top 10 % | 7.9 | 8.3 |
| new-fire capture top 10 % | 0.650 | 0.719 |

Against persistence (per day; share of days won, mean difference, day-bootstrap 95 % CI):

| run | metric | days won | mean diff | 95 % CI |
|---|---|---|---|---|
| U-Net | auc_pr | 100 % | +0.1241 | [+0.1179, +0.1306] |
| U-Net | lift_0.005 | 98 % | +18 | [+17.09, +18.9] |
| U-Net | lift_0.01 | 95 % | +7.599 | [+7.131, +8.044] |
| U-Net | tpr_new_0.01 | 96 % | +0.1467 | [+0.1384, +0.1546] |

False alarms per detected fire pixel at each budget (top k % of land pixels):

| budget | persistence | U-Net |
|---|---|---|
| top 0.1 % | 8.5 | 4.3 |
| top 0.5 % | 18.5 | 15.1 |
| top 1 % | 31.3 | 27.4 |
| top 5 % | 123.1 | 114.3 |
| top 10 % | 225.5 | 215.1 |

Budget needed to capture as much fire as persistence does with the top k % (TPR interpolated linearly in log k between evaluated budgets), and the change in false alarms:

| run | ref budget | ref capture | budget needed | false alarms |
|---|---|---|---|---|
| U-Net | 0.5 % | 0.462 | 0.227 % | -57 % |
| U-Net | 1 % | 0.547 | 0.478 % | -54 % |
| U-Net | 5 % | 0.712 | 2.48 % | -51 % |
| U-Net | 10 % | 0.789 | 5.83 % | -42 % |
