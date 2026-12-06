# Complementarity (200 train_dev questions)

Oracle = right if either reader is right. Gain = oracle minus the better reader. Agree = same answer after the official normalisation. Wrong when agree = share of agreed answers that are wrong. McNemar p compares only-A vs only-B counts. Abstaining counts as wrong (plain EM).

### A = qwen3b zero-shot, B = qwen3b J1

| Condition | A EM | B EM | Both right | Only A | Only B | Neither | Oracle | Gain | Agree | Wrong when agree | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.590 | 0.785 | 103 | 15 | 54 | 28 | 0.860 | +0.075 | 0.59 | 0.13 | 0.000 |
| noisy2 | 0.540 | 0.770 | 97 | 11 | 57 | 35 | 0.825 | +0.055 | 0.54 | 0.10 | 0.000 |
| noisy4 | 0.445 | 0.675 | 74 | 15 | 61 | 50 | 0.750 | +0.075 | 0.45 | 0.17 | 0.000 |
| noisy8 | 0.395 | 0.630 | 63 | 16 | 63 | 58 | 0.710 | +0.080 | 0.39 | 0.19 | 0.000 |
| hotpot | 0.465 | 0.645 | 70 | 23 | 59 | 48 | 0.760 | +0.115 | 0.40 | 0.12 | 0.000 |
| missing_hop8 | 0.225 | 0.145 | 18 | 27 | 11 | 144 | 0.280 | +0.055 | 0.31 | 0.71 | 0.014 |

### A = qwen3b zero-shot, B = qwen3b J5_smart_abstain

| Condition | A EM | B EM | Both right | Only A | Only B | Neither | Oracle | Gain | Agree | Wrong when agree | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.590 | 0.820 | 104 | 14 | 60 | 22 | 0.890 | +0.070 | 0.59 | 0.12 | 0.000 |
| noisy2 | 0.540 | 0.805 | 98 | 10 | 63 | 29 | 0.855 | +0.050 | 0.54 | 0.09 | 0.000 |
| noisy4 | 0.445 | 0.750 | 78 | 11 | 72 | 39 | 0.805 | +0.055 | 0.45 | 0.12 | 0.000 |
| noisy8 | 0.395 | 0.685 | 68 | 11 | 69 | 52 | 0.740 | +0.055 | 0.42 | 0.19 | 0.000 |
| hotpot | 0.465 | 0.695 | 72 | 21 | 67 | 40 | 0.800 | +0.105 | 0.41 | 0.11 | 0.000 |
| missing_hop8 | 0.225 | 0.330 | 33 | 12 | 33 | 122 | 0.390 | +0.060 | 0.41 | 0.60 | 0.002 |

### A = qwen3b zero-shot, B = qwen3b J6_smart_abstain_cmp

| Condition | A EM | B EM | Both right | Only A | Only B | Neither | Oracle | Gain | Agree | Wrong when agree | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | 0.590 | 0.815 | 104 | 14 | 59 | 23 | 0.885 | +0.070 | 0.59 | 0.13 | 0.000 |
| noisy2 | 0.540 | 0.785 | 95 | 13 | 62 | 30 | 0.850 | +0.065 | 0.53 | 0.10 | 0.000 |
| noisy4 | 0.445 | 0.765 | 79 | 10 | 74 | 37 | 0.815 | +0.050 | 0.44 | 0.10 | 0.000 |
| noisy8 | 0.395 | 0.685 | 67 | 12 | 70 | 51 | 0.745 | +0.060 | 0.41 | 0.17 | 0.000 |
| hotpot | 0.465 | 0.720 | 75 | 18 | 69 | 38 | 0.810 | +0.090 | 0.42 | 0.11 | 0.000 |
| missing_hop8 | 0.225 | 0.325 | 34 | 11 | 31 | 124 | 0.380 | +0.055 | 0.42 | 0.60 | 0.003 |
