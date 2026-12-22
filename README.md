# itu-5g-energy-modelling

Baseline solution for the base-station energy consumption modelling task of the ITU AI/ML in 5G
Challenge 2023. The model predicts the hourly energy use of a 5G base station (BS) from its cell
configuration, hourly cell load and energy-saving (ES) modes.

The challenge data is not included in this repository; obtain it from the challenge organisers.

## Method

Per (BS, hour) features: number of cells, sum/mean/max load, ES-mode activity, antennas, bandwidth,
TX power, frequency, load x antennas, load x bandwidth, RU type, hour of day, day of week. Energy is
never used as a feature. Models: ridge regression, random forest, histogram gradient boosting
(scikit-learn). Run: `python solve.py <data_dir> <out_dir>`.

## Results (my own hold-out splits of the labelled data)

| Model | WMAPE, held-out hours of seen BSs | WMAPE, unseen BSs (5-fold by BS) |
|---|---|---|
| Per-BS mean | 14.4% | n/a |
| Ridge regression | 15.8% | 15.3% |
| Random forest | 5.5% | 11.1% |
| Gradient boosting | 5.6% | 10.9% |

Gradient boosting RMSE: 2.29 on held-out hours, 4.41 on unseen BSs (energy range about 1 to 100).

## Limitations

- These are not official challenge scores: the real test labels and per-row weights are not available.
- One week of data; held-out hours sit next to training hours of the same BS, so that column is
  optimistic. The unseen-BS column is the better estimate of generalisation.
- One random split and one seed, no confidence intervals, no hyperparameter search.
- Tree models on hand-made features, not deep learning.
