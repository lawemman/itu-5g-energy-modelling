# itu-5g-energy-modelling

Solution for the base-station (BS) energy consumption modelling task of the ITU AI/ML in 5G
Challenge 2023. The models predict the hourly energy use of a 5G BS from its cell configuration,
hourly cell load and energy-saving (ES) modes. Energy is never used as a feature.

The challenge data is not included in this repository and must not be added to it; obtain it from the challenge organisers and follow their terms of use. The scripts expect the data files renamed to `bs_config.csv` (BS configuration), `cell_load.csv` (hourly cell load and ES modes), `energy.csv` (hourly BS energy) and, for `solve.py` only, `test_template.csv`.

## Files

- `solve_v2.py`: main experiment. Ridge, random forest, gradient boosting and a small PyTorch MLP,
  5 seeds, a split by time and a split by unseen BSs. Run: `python solve_v2.py <data_dir> <out_dir>`.
- `solve.py`: first baseline (random hold-out of hours, scikit-learn models only, test-template predictions).

## Features

Per (BS, hour): number of cells, sum/mean/max load, ES-mode activity, antennas, bandwidth, TX power,
frequency, load x antennas, load x bandwidth, RU type, hour of day, day of week.

## Results (WMAPE %, lower is better; mean +/- standard deviation over runs)

Same training rows for every model. The MLP uses a validation set only for early stopping.

**A. Split by time** (train on the first 4 days, validate on day 5, test on the remaining days; 5 seeds)

| Model | WMAPE | RMSE |
|---|---|---|
| Gradient boosting | 5.86 +/- 0.03 | 2.47 |
| Random forest | 6.76 +/- 0.02 | 2.89 |
| PyTorch MLP (128-64-32, log-target, Huber loss) | 9.78 +/- 0.15 | 4.15 |
| Per-BS mean | 12.74 | 5.33 |
| Ridge regression | 14.91 | 5.74 |

**B. Unseen base stations** (5-fold by BS, repeated twice with different BS shuffles; 10 runs)

| Model | WMAPE | RMSE |
|---|---|---|
| PyTorch MLP | 10.32 +/- 0.84 | 4.24 |
| Random forest | 10.55 +/- 0.77 | 4.31 |
| Gradient boosting | 10.79 +/- 0.73 | 4.39 |
| Ridge regression | 15.36 +/- 0.65 | 6.00 |
| Per-BS mean (falls back to the global mean) | 39.30 +/- 1.13 | 13.95 |

## What the results say

- On new hours of known BSs, gradient boosting is clearly best; the MLP is about 4 points worse.
- On new BSs the three non-linear models are within about 0.5 points, less than the fold-to-fold
  spread (0.7-0.8), so the MLP's small lead there is not a reliable win.
- Non-linear models beat the linear model and the per-BS mean by a wide margin in both splits.

## Limitations

- Not official challenge scores: the real test labels and per-row weights are not available.
- A short period of data, hand-made features, no hyperparameter search for any model.
- Seeds vary model randomness (and BS shuffles in B); they do not give confidence intervals on the data itself.
- The MLP prediction is clipped to a range derived from the training targets; an earlier run without the
  clip produced one absurd prediction on an unseen BS.
