
Fixed vs adaptive daily budget, 2019 (349 days). Adaptive: one score threshold for all days, set so the mean flagged area equals the fixed budget.

| ranking | mean budget | rule | fire caught | precision | false alarms per hit | F2 | new-fire caught | caught 0-3 km | caught 3-10 km | caught > 10 km | daily area p5 / p50 / p95 / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence | 0.06 % | fixed | 0.127 | 0.115 | 7.7 | 0.124 | 0.000 | 0.274 | 0.000 | 0.000 | constant |
| persistence | 0.0531 % | adaptive | 0.137 | 0.140 | 6.1 | 0.138 | 0.000 | 0.296 | 0.000 | 0.000 | 0.0168 % / 0.0456 % / 0.113 % / 0.208 % |
| persistence | 0.13 % | fixed | 0.235 | 0.098 | 9.2 | 0.184 | 0.001 | 0.507 | 0.001 | 0.000 | constant |
| persistence | 0.138 % | adaptive | 0.280 | 0.110 | 8.1 | 0.214 | 0.000 | 0.606 | 0.000 | 0.000 | 0.046 % / 0.13 % / 0.251 % / 0.42 % |
| persistence | 0.23 % | fixed | 0.337 | 0.080 | 11.6 | 0.205 | 0.005 | 0.725 | 0.007 | 0.000 | constant |
| persistence | 0.251 % | adaptive | 0.380 | 0.082 | 11.1 | 0.221 | 0.000 | 0.822 | 0.000 | 0.000 | 0.0899 % / 0.233 % / 0.426 % / 0.644 % |
| persistence | 0.5 % | fixed | 0.471 | 0.051 | 18.5 | 0.178 | 0.069 | 0.959 | 0.129 | 0.000 | constant |
| persistence | 0.496 % | adaptive | 0.484 | 0.053 | 17.9 | 0.184 | 0.063 | 1.000 | 0.098 | 0.000 | 0.182 % / 0.479 % / 0.814 % / 1.06 % |
| persistence | 1 % | fixed | 0.570 | 0.031 | 31.3 | 0.127 | 0.220 | 1.000 | 0.505 | 0.001 | constant |
| persistence | 0.996 % | adaptive | 0.575 | 0.031 | 30.9 | 0.129 | 0.229 | 1.000 | 0.531 | 0.000 | 0.38 % / 0.965 % / 1.6 % / 1.91 % |
| SMOLDER | 0.06 % | fixed | 0.272 | 0.246 | 3.1 | 0.266 | 0.039 | 0.547 | 0.082 | 0.002 | constant |
| SMOLDER | 0.0599 % | adaptive | 0.315 | 0.286 | 2.5 | 0.309 | 0.051 | 0.630 | 0.110 | 0.001 | 0.00888 % / 0.0457 % / 0.166 % / 0.264 % |
| SMOLDER | 0.13 % | fixed | 0.385 | 0.161 | 5.2 | 0.301 | 0.090 | 0.737 | 0.194 | 0.008 | constant |
| SMOLDER | 0.13 % | adaptive | 0.429 | 0.179 | 4.6 | 0.335 | 0.116 | 0.805 | 0.256 | 0.007 | 0.0255 % / 0.107 % / 0.315 % / 0.513 % |
| SMOLDER | 0.23 % | fixed | 0.468 | 0.111 | 8.0 | 0.284 | 0.150 | 0.852 | 0.320 | 0.019 | constant |
| SMOLDER | 0.23 % | adaptive | 0.503 | 0.119 | 7.4 | 0.305 | 0.179 | 0.895 | 0.393 | 0.018 | 0.0578 % / 0.202 % / 0.495 % / 0.822 % |
| SMOLDER | 0.5 % | fixed | 0.571 | 0.062 | 15.1 | 0.216 | 0.263 | 0.946 | 0.543 | 0.057 | constant |
| SMOLDER | 0.498 % | adaptive | 0.590 | 0.064 | 14.5 | 0.224 | 0.285 | 0.961 | 0.591 | 0.062 | 0.141 % / 0.473 % / 0.918 % / 1.37 % |
| SMOLDER | 1 % | fixed | 0.648 | 0.035 | 27.4 | 0.145 | 0.376 | 0.981 | 0.728 | 0.124 | constant |
| SMOLDER | 1.01 % | adaptive | 0.664 | 0.036 | 26.9 | 0.147 | 0.401 | 0.986 | 0.760 | 0.145 | 0.277 % / 0.988 % / 1.74 % / 2.06 % |

Best adaptive threshold:

| ranking | criterion | mean budget | fire caught | precision | false alarms per hit | daily area p5 / p50 / p95 / max | rank corr. daily area vs daily fire |
|---|---|---|---|---|---|---|---|
| persistence | F1 | 0.138 % | 0.280 | 0.110 | 8.1 | 0.046 % / 0.13 % / 0.251 % / 0.42 % | 0.68 |
| persistence | F2 | 0.191 % | 0.333 | 0.095 | 9.6 | 0.0666 % / 0.181 % / 0.332 % / 0.525 % | 0.65 |
| SMOLDER | F1 | 0.0538 % | 0.299 | 0.302 | 2.3 | 0.00764 % / 0.0403 % / 0.153 % / 0.241 % | 0.74 |
| SMOLDER | F2 | 0.115 % | 0.412 | 0.194 | 4.2 | 0.0212 % / 0.094 % / 0.285 % / 0.462 % | 0.76 |
