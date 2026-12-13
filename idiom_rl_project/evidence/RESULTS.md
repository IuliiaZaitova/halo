# Paired results on fixed checkpoints

All values are percentages or percentage-point differences. Intervals resample whole variant groups 10,000 times, weighting sentences equally. Macro gives each group equal weight. Complete cases across eight runs and three draws per judge. Majority requires all judges. Main is grpo1. Pooled averages training seeds 13–15.

| Split / judge / subset | Items | Groups | Base | Main | Main − base [95%] | Macro Δ | Pooled − base [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| test_seen/Gemma/all | 402 | 397 | 64.92 | 76.53 | +11.61 [+8.04, +15.29] | +11.54 | +10.81 [+7.23, +14.51] |
| test_seen/Gemma/natural | 44 | 43 | 69.70 | 83.33 | +13.64 [+3.03, +24.82] | +12.40 | +13.64 [+3.10, +24.50] |
| test_seen/Gemma/synthetic | 358 | 354 | 64.34 | 75.70 | +11.36 [+7.57, +15.14] | +11.44 | +10.46 [+6.68, +14.30] |
| test_seen/GPT-OSS/all | 401 | 396 | 63.34 | 77.47 | +14.13 [+10.36, +18.08] | +13.97 | +13.30 [+9.61, +17.22] |
| test_seen/GPT-OSS/natural | 44 | 43 | 61.36 | 86.36 | +25.00 [+12.40, +37.88] | +23.26 | +23.74 [+11.63, +36.30] |
| test_seen/GPT-OSS/synthetic | 357 | 353 | 63.59 | 76.38 | +12.79 [+8.86, +16.81] | +12.84 | +12.01 [+8.15, +16.00] |
| test_seen/DeepSeek/all | 402 | 397 | 59.78 | 71.64 | +11.86 [+8.08, +15.64] | +11.80 | +11.44 [+7.82, +15.14] |
| test_seen/DeepSeek/natural | 44 | 43 | 60.61 | 80.30 | +19.70 [+6.20, +33.33] | +17.83 | +20.71 [+7.58, +34.04] |
| test_seen/DeepSeek/synthetic | 358 | 354 | 59.68 | 70.58 | +10.89 [+7.04, +14.80] | +11.06 | +10.30 [+6.50, +14.12] |
| test_seen/Majority/all | 401 | 396 | 63.59 | 75.64 | +12.05 [+8.40, +15.88] | +11.91 | +11.53 [+7.94, +15.29] |
| test_seen/Majority/natural | 44 | 43 | 65.15 | 84.09 | +18.94 [+6.20, +31.92] | +17.05 | +18.69 [+6.46, +31.61] |
| test_seen/Majority/synthetic | 357 | 353 | 63.40 | 74.60 | +11.20 [+7.38, +15.08] | +11.28 | +10.64 [+6.88, +14.45] |
| test_unseen/Gemma/all | 651 | 140 | 65.13 | 73.68 | +8.55 [+4.58, +12.50] | +8.86 | +7.97 [+4.03, +11.89] |
| test_unseen/Gemma/natural | 117 | 60 | 66.10 | 75.21 | +9.12 [+0.58, +18.16] | +8.94 | +8.83 [+0.58, +17.38] |
| test_unseen/Gemma/synthetic | 534 | 140 | 64.92 | 73.35 | +8.43 [+4.57, +12.33] | +8.52 | +7.78 [+3.90, +11.70] |
| test_unseen/GPT-OSS/all | 648 | 140 | 62.50 | 72.84 | +10.34 [+6.14, +14.53] | +10.51 | +9.76 [+5.66, +13.85] |
| test_unseen/GPT-OSS/natural | 117 | 60 | 62.96 | 74.93 | +11.97 [-0.30, +23.59] | +12.43 | +12.35 [+0.08, +23.88] |
| test_unseen/GPT-OSS/synthetic | 531 | 140 | 62.40 | 72.38 | +9.98 [+5.90, +14.08] | +10.07 | +9.19 [+5.31, +13.15] |
| test_unseen/DeepSeek/all | 651 | 140 | 60.22 | 69.43 | +9.22 [+5.65, +12.67] | +8.75 | +8.36 [+4.84, +11.81] |
| test_unseen/DeepSeek/natural | 117 | 60 | 58.12 | 74.36 | +16.24 [+7.67, +24.94] | +16.04 | +15.10 [+6.90, +23.41] |
| test_unseen/DeepSeek/synthetic | 534 | 140 | 60.67 | 68.35 | +7.68 [+4.03, +11.28] | +7.81 | +6.89 [+3.27, +10.41] |
| test_unseen/Majority/all | 648 | 140 | 63.37 | 72.94 | +9.57 [+5.68, +13.40] | +9.62 | +8.68 [+4.89, +12.37] |
| test_unseen/Majority/natural | 117 | 60 | 63.53 | 76.64 | +13.11 [+3.54, +23.08] | +13.22 | +12.16 [+3.01, +21.68] |
| test_unseen/Majority/synthetic | 531 | 140 | 63.34 | 72.13 | +8.79 [+4.88, +12.66] | +9.00 | +7.91 [+4.07, +11.71] |
