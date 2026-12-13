Thresholds fixed in results/experiments/final/unet_inputs_paperloss_seed123/adaptive_budget_2019.json, applied unchanged; 'mean budget' of the adaptive rows is the area they flag in this year. 
Fixed vs adaptive daily budget, 2020 (350 days). Adaptive: one score threshold for all days.

| ranking | mean budget | rule | fire caught | precision | false alarms per hit | F2 | new-fire caught | caught 0-3 km | caught 3-10 km | caught > 10 km | daily area p5 / p50 / p95 / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence | 0.06 % | fixed | 0.145 | 0.077 | 12.1 | 0.123 | 0.000 | 0.377 | 0.000 | 0.000 | constant |
| persistence | 0.0321 % | adaptive | 0.104 | 0.103 | 8.7 | 0.104 | 0.000 | 0.271 | 0.000 | 0.000 | 0.00468 % / 0.0293 % / 0.0704 % / 0.0855 % |
| persistence | 0.13 % | fixed | 0.240 | 0.058 | 16.1 | 0.148 | 0.001 | 0.620 | 0.002 | 0.000 | constant |
| persistence | 0.0964 % | adaptive | 0.230 | 0.075 | 12.3 | 0.163 | 0.000 | 0.596 | 0.000 | 0.000 | 0.0175 % / 0.0881 % / 0.19 % / 0.246 % |
| persistence | 0.23 % | fixed | 0.317 | 0.044 | 21.9 | 0.141 | 0.009 | 0.813 | 0.016 | 0.000 | constant |
| persistence | 0.187 % | adaptive | 0.316 | 0.053 | 17.7 | 0.159 | 0.000 | 0.821 | 0.000 | 0.000 | 0.0383 % / 0.168 % / 0.356 % / 0.464 % |
| persistence | 0.5 % | fixed | 0.411 | 0.026 | 37.4 | 0.104 | 0.068 | 0.984 | 0.159 | 0.000 | constant |
| persistence | 0.395 % | adaptive | 0.404 | 0.032 | 29.9 | 0.123 | 0.048 | 1.000 | 0.091 | 0.000 | 0.0942 % / 0.359 % / 0.739 % / 0.918 % |
| persistence | 1 % | fixed | 0.486 | 0.015 | 64.0 | 0.068 | 0.180 | 1.000 | 0.505 | 0.002 | constant |
| persistence | 0.822 % | adaptive | 0.481 | 0.019 | 53.0 | 0.080 | 0.171 | 1.000 | 0.482 | 0.000 | 0.229 % / 0.781 % / 1.49 % / 1.77 % |
| SMOLDER | 0.06 % | fixed | 0.258 | 0.136 | 6.3 | 0.219 | 0.039 | 0.616 | 0.097 | 0.003 | constant |
| SMOLDER | 0.0319 % | adaptive | 0.224 | 0.222 | 3.5 | 0.224 | 0.032 | 0.537 | 0.085 | 0.001 | 0.00214 % / 0.0258 % / 0.086 % / 0.145 % |
| SMOLDER | 0.13 % | fixed | 0.343 | 0.084 | 11.0 | 0.212 | 0.080 | 0.776 | 0.199 | 0.011 | constant |
| SMOLDER | 0.0793 % | adaptive | 0.320 | 0.128 | 6.8 | 0.246 | 0.068 | 0.733 | 0.176 | 0.006 | 0.00631 % / 0.071 % / 0.194 % / 0.319 % |
| SMOLDER | 0.23 % | fixed | 0.404 | 0.056 | 17.0 | 0.179 | 0.125 | 0.864 | 0.304 | 0.026 | constant |
| SMOLDER | 0.155 % | adaptive | 0.388 | 0.079 | 11.6 | 0.218 | 0.108 | 0.849 | 0.272 | 0.016 | 0.0142 % / 0.146 % / 0.376 % / 0.528 % |
| SMOLDER | 0.5 % | fixed | 0.489 | 0.031 | 31.3 | 0.123 | 0.217 | 0.941 | 0.487 | 0.072 | constant |
| SMOLDER | 0.386 % | adaptive | 0.488 | 0.040 | 24.0 | 0.151 | 0.215 | 0.943 | 0.483 | 0.070 | 0.0359 % / 0.333 % / 0.831 % / 1.25 % |
| SMOLDER | 1 % | fixed | 0.571 | 0.018 | 54.3 | 0.080 | 0.329 | 0.974 | 0.664 | 0.154 | constant |
| SMOLDER | 0.867 % | adaptive | 0.587 | 0.021 | 45.6 | 0.094 | 0.353 | 0.979 | 0.689 | 0.176 | 0.155 % / 0.743 % / 1.87 % / 2.85 % |

Best adaptive threshold:

| ranking | criterion | mean budget | fire caught | precision | false alarms per hit | daily area p5 / p50 / p95 / max | rank corr. daily area vs daily fire |
|---|---|---|---|---|---|---|---|
| persistence | F1 | 0.0964 % | 0.230 | 0.075 | 12.3 | 0.0175 % / 0.0881 % / 0.19 % / 0.246 % | 0.75 |
| persistence | F2 | 0.14 % | 0.278 | 0.063 | 14.9 | 0.0273 % / 0.126 % / 0.266 % / 0.352 % | 0.74 |
| SMOLDER | F1 | 0.0282 % | 0.211 | 0.237 | 3.2 | 0.00182 % / 0.0223 % / 0.0777 % / 0.13 % | 0.69 |
| SMOLDER | F2 | 0.0688 % | 0.305 | 0.140 | 6.1 | 0.00527 % / 0.0608 % / 0.17 % / 0.284 % | 0.73 |
