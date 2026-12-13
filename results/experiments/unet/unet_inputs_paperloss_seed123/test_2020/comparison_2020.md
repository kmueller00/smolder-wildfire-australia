| metric | persistence | U-Net |
|---|---|---|
| pooled AUC-PR | 0.0361 | 0.1247 |
| pooled ROC-AUC | 0.936 | 0.932 |
| pooled AUC-PR new fire | 0.0022 | 0.0067 |
| mean daily AUC-PR | 0.0377 | 0.1133 |
| capture top 0.1 % | 0.217 | 0.309 |
| lift top 0.1 % | 217.0 | 308.6 |
| new-fire capture top 0.1 % | 0.001 | 0.069 |
| capture top 0.5 % | 0.393 | 0.459 |
| lift top 0.5 % | 78.5 | 91.7 |
| new-fire capture top 0.5 % | 0.083 | 0.212 |
| capture top 1 % | 0.457 | 0.529 |
| lift top 1 % | 45.7 | 52.9 |
| new-fire capture top 1 % | 0.186 | 0.308 |
| capture top 5 % | 0.643 | 0.705 |
| lift top 5 % | 12.9 | 14.1 |
| new-fire capture top 5 % | 0.474 | 0.563 |
| capture top 10 % | 0.753 | 0.781 |
| lift top 10 % | 7.5 | 7.8 |
| new-fire capture top 10 % | 0.637 | 0.673 |

Against persistence (per day; share of days won, mean difference, day-bootstrap 95 % CI):

| run | metric | days won | mean diff | 95 % CI |
|---|---|---|---|---|
| U-Net | auc_pr | 99 % | +0.07561 | [+0.06959, +0.08174] |
| U-Net | lift_0.005 | 92 % | +13.23 | [+12.12, +14.35] |
| U-Net | lift_0.01 | 90 % | +7.163 | [+6.532, +7.841] |
| U-Net | tpr_new_0.01 | 91 % | +0.122 | [+0.1126, +0.1317] |

False alarms per detected fire pixel at each budget (top k % of land pixels):

| budget | persistence | U-Net |
|---|---|---|
| top 0.1 % | 14.5 | 9.0 |
| top 0.5 % | 37.4 | 31.3 |
| top 1 % | 64.0 | 54.3 |
| top 5 % | 229.7 | 206.4 |
| top 10 % | 399.2 | 379.7 |

Budget needed to capture as much fire as persistence does with the top k % (TPR interpolated linearly in log k between evaluated budgets), and the change in false alarms:

| run | ref budget | ref capture | budget needed | false alarms |
|---|---|---|---|---|
| U-Net | 0.5 % | 0.393 | 0.246 % | -52 % |
| U-Net | 1 % | 0.457 | 0.491 % | -52 % |
| U-Net | 5 % | 0.643 | 2.85 % | -43 % |
| U-Net | 10 % | 0.753 | 7.77 % | -22 % |
