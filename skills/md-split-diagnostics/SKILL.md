---
name: md-split-diagnostics
description: Check whether a train/test split of time-correlated molecular dynamics frames is defensible before training or scoring a model on it. Use when splitting per-frame MD features (dihedrals, distances, learned embeddings) from one or more trajectories for ML, when choosing between a random and a time-blocked split, or when a test score on simulation data looks too good.
---

# md-split-diagnostics

Consecutive MD frames are strongly correlated, so a random frame-level split scores a model on near-copies of its training frames. Use the `md_split_diagnostics` package to build splits that respect time and trajectory boundaries and to measure how leaky a split is.

## Setup

```bash
pip install git+https://github.com/ninaphatak/md-split-diagnostics
```

## Inputs

- A feature matrix `X` of shape `(n_frames, n_features)`, feature names, and an integer `traj_ids` array with one value per frame. Frames of one trajectory must be contiguous and in time order (one run of frames per label). Wrap them in `Dataset(X, feature_names, traj_ids)`.
- For a single trajectory saved as `.npy` or `.csv`, use `load_features(path)`.
- Pass dihedral angles (radians) through `dihedrals_to_features(angles, names)` first, to remove the ±π wraparound.
- `load_alanine_dipeptide()` gives a demo dataset (mdshare, 3 × 250 ns).

## Steps

1. Load the features into a `Dataset`, with one `traj_ids` value per trajectory. Never let frames from different trajectories be treated as neighbours.
2. Run `integrated_autocorrelation_time(ds.X, ds.traj_ids)` and `effective_sample_size(ds.X, ds.traj_ids)`. Report the slowest feature and how few independent samples the data holds.
3. Run `drift_test(ds.X, ds.traj_ids)`. A large KS statistic on a feature means its distribution changes within trajectories, so any time-blocked test set will differ from train on that feature.
4. Build the split the user plans to use, and a `blocked_split(ds.n_frames, test_frac, gap=4 * np.nanmax(tau), traj_ids=ds.traj_ids)` to compare it with (`np.nanmax` skips features that never vary). A gap of 4 tau_int usually leaves a margin, but not when a feature's memory exceeds its tau_int (step 6).
5. Run `validate_split(ds.X, train_idx, test_idx, ds.traj_ids, ds.feature_names)` on each and print the report.
6. Report, for each split, whether it passed, the limiting feature and the reason. If a blocked split fails on leakage (`report.adjacent_fraction > 0`), rebuild it with `gap=4 * report.window / 3` and validate again: a feature's memory can exceed its tau_int.

## Outputs

- Splits: `(train_idx, test_idx)`, sorted integer index arrays.
- `integrated_autocorrelation_time`: tau_int per feature, in frames (0.5 for uncorrelated data, NaN for a constant feature).
- `effective_sample_size`: `n / (2 * tau_int)` per feature.
- `validate_split`: a `SplitReport` with `passed`, `limiting_feature`, `reason`, `tau_int`, `memory`, `window`, `adjacent_fraction`, `ks_statistic`, `ks_pvalue` and `autocorrelation_pvalue` (only features with a small `autocorrelation_pvalue` can set the leakage window, of `round(gap_factor * (memory - 0.5))` frames). `print(report)` gives a table.
- `split_test`: dict with `ks_statistic`, `ks_pvalue` (per feature) and `adjacent_fraction` (float in [0, 1]).
- `drift_test`: `(statistic, pvalue)`, per feature.

## Reading the results

- Leakage failure: the test score is inflated by near-duplicate frames. Use a blocked split or a larger gap.
- Shift failure with no leakage: the split is honest and test sits in a different region than train. Expect a lower score and say so.
- Drift flagged: those features are not equilibrated, and no split fixes that alone.

## Limitations

- tau_int is only trustworthy when the trajectories are much longer than tau_int. The package raises a `DiagnosticWarning` when more than 2% of the frames lie within tau_int - 1/2 frames of the start of their trajectory (for one trajectory, shorter than 50 (tau_int - 1/2) frames), when the trajectory ends cost more than 5% of tau_int at the lags summed, or when the autocorrelation never decayed; pass it on to the user and call tau_int a lower bound. A process slower than the trajectories cannot be detected from them.
- A `DiagnosticWarning` about block averaging, or about an autocorrelation that "dips and recovers", means the correlation oscillates (for example, frames resolve vibrations) or Sokal's window closed early, and a corrected tau_int was used; mention it.
- No warning is not a guarantee: a slow motion with a small share of the variance can be half its true value or less without one.
- When a leakage failure says "tau_int = X frames, but ..." the feature's memory is more than 1.25 times its tau_int, and the window is real: its ranks stay correlated longer (heavy-tailed noise hides a slow motion from tau_int), its autocorrelation changes sign (anticorrelated or oscillating motion, whose tau_int can be near zero), or the values it takes away from its usual value (a mostly-zero feature) stay correlated longer over frame distances. A memory from ranks can also come from trajectories that differ in spread, when the feature is skewed; say so if the data are independent within each trajectory.
- Bad input (NaN, interleaved `traj_ids`, out-of-range indices) raises `ValueError` with a fix in the message; relay the fix rather than working around it.
- The distribution-shift check in `validate_split` is conservative for Gaussian-like features and much weaker for discrete ones (a binary feature going from 1% to 2% can be missed); with slow features it can miss moderate shifts. A pass means "no evidence of a shift". See docs/validation.md.
- `blocked_split` always puts the test block at the end of each trajectory.
- p-values from `split_test` and `drift_test` treat frames as independent and are too small on correlated data; treat them as relative. `validate_split` corrects for this.
- No command-line entry point; use the Python API.
