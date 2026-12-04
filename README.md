# md-split-diagnostics

[![CI](https://github.com/ninaphatak/md-split-diagnostics/actions/workflows/ci.yml/badge.svg)](https://github.com/ninaphatak/md-split-diagnostics/actions/workflows/ci.yml)

Check whether a train/test split of molecular dynamics frames is defensible.

Consecutive MD frames are almost copies of each other. If you shuffle frames
into train and test sets, nearly every test frame has a near-duplicate in the
training set, and the test score measures memorisation rather than
generalisation. This package measures how long your features stay correlated,
builds splits that respect that time scale, and tells you whether a given split
passes.

It works on any per-frame feature matrix (dihedrals, distances, collective
variables, learned embeddings) and needs only NumPy and SciPy.

## Install

```bash
pip install git+https://github.com/ninaphatak/md-split-diagnostics
```

Python 3.10 or newer.

## Quick start

```python
import numpy as np
from md_split_diagnostics import blocked_split, integrated_autocorrelation_time, validate_split

X = np.load("features.npy")          # shape (n_frames, n_features), in time order

tau = integrated_autocorrelation_time(X)          # per feature, in frames
train_idx, test_idx = blocked_split(len(X), test_frac=0.2, gap=4 * np.nanmax(tau))

report = validate_split(X, train_idx, test_idx)
print(report)
if not report.passed:
    print(report.limiting_feature, report.reason)
```

`validate_split` asks for 3 correlation times between train and test; a gap of
4 leaves a margin, since the correlation time is itself an estimate.
`np.nanmax` skips features that never vary, whose `tau_int` is NaN.

For several trajectories, concatenate them and pass `traj_ids`, an integer
label per frame. Every function then keeps lags, gaps and neighbourhoods inside
one trajectory.

Bad input fails loudly: NaN or infinite values, interleaved trajectories,
fractional or out-of-range indices raise a `ValueError` that says how to fix
them. Many results that may not be trustworthy come with a
`DiagnosticWarning`: for example, a correlation time from trajectories too
short to measure it (for one trajectory, shorter than 50 correlation times).
No warning is not a guarantee; see the limits below.

## Example: alanine dipeptide

`scripts/alanine_dipeptide_demo.py` runs three splits of the 3 x 250 ns
alanine dipeptide data set from [mdshare](https://markovmodel.github.io/mdshare/)
(sin and cos of the backbone dihedrals, one frame per ps):

```text
750000 frames in 3 trajectories
  sin_phi: tau_int =   809.7 frames, effective samples =      463
  cos_phi: tau_int =    65.1 frames, effective samples =     5763
  sin_psi: tau_int =    30.6 frames, effective samples =    12273
  cos_psi: tau_int =   103.0 frames, effective samples =     3642

--- random frames ---
Split FAILED: 100.0% of test frames have a train frame within 2427 frame(s), which is 3 correlation times of 'sin_phi' (tau_int = 809.7 frames)

--- blocked, no gap ---
Split FAILED: 4.9% of test frames have a train frame within 2426 frame(s), which is 3 correlation times of 'sin_phi' (tau_int = 809.2 frames)

--- blocked, gap = 3239 frames ---
Split PASSED: no leakage or distribution shift found
```

750,000 frames hold only about 460 independent samples of `sin_phi`. The random
split fails outright, and a blocked split only passes once the gap covers the
slowest feature.

To run it, from a clone of this repository (the first run downloads about 6 MB
into `./data`):

```bash
pip install -e ".[examples]"
python scripts/alanine_dipeptide_demo.py
```

## Example notebook

[`examples/01_check_your_split.ipynb`](examples/01_check_your_split.ipynb)
walks through the same data, then trains models on a controlled example where
the truth is known, repeated over 10 simulations.

- **The random split misleads.** For a gradient-boosting model it reports
  R² = 0.78 ± 0.01, while the same model scores 0.37 ± 0.09 on a new
  trajectory. A nearest-neighbour model looks perfect (0.98) and scores
  below zero.
- **The blocked split is right on average.** It reports 0.38, against 0.36 on
  new trajectories, but a single blocked estimate scatters by about ±0.15.
- **Error bars.** On the real data, the honest standard error of a test score
  is ten times the naive one. To compare two models, put the error bar on
  their paired difference.

How much a leaky split inflates a score depends on the data. On the real
alanine dipeptide and pentapeptide sets, simple models scored within about 10%
of their new-trajectory scores even with a random split; there the problem was
mainly the error bars.

## Validation

[`docs/validation.md`](docs/validation.md) compares the estimators with exact
results and with emcee and pymbar, and cites the methods. In brief:

- **Correlation time.** For a single time scale with an exact answer, the mean
  over 20 repeats is within about 2% of it, in line with emcee (pymbar is about
  3% high); a single estimate from a trajectory 2000 `tau_int` long scatters by
  7-13%. Geyer's estimator recovers a slow process that carries only 10% of the
  variance, which Sokal's window misses by a factor of 8 at `c = 5` in this
  package's convention (2.7 at emcee's default, which is `c = 10` here). Two
  checks catch oscillating autocorrelations, gross misses only for the block
  average.
- **Uncertainty.** Averaged over many repeats, it predicts the spread of a
  sample mean to within 2% (the observed spread itself carries about 3%
  sampling error); from one trajectory, its prediction scatters by about 19%
  (one standard deviation).
- **Leakage check.** Random splits of independent frames fail on leakage at
  most at about the test's level, 5%: 1% or fewer for continuous features with
  1000 or more frames, a few percent for short data and for discrete features
  such as contact flags. Random splits of anticorrelated, oscillating or
  spread-switching features, whose `tau_int` alone can be near or below 0.5,
  fail as they should.
- **Distribution-shift check.** For Gaussian-like features it is conservative:
  it almost never flagged a stationary blocked split, including sets that use
  only every 10th frame, and with slow features it can miss moderate shifts.
  Binary features lose much more power. The uncorrected KS test flags 73-99%
  of stationary splits.

## What it provides

| Function | What it does |
| --- | --- |
| `integrated_autocorrelation_time(x, traj_ids, *, method, check_blocks)` | Correlation time per feature, in frames. Geyer's initial monotone sequence estimator by default, with a block-average cross-check; `method="sokal"` for Sokal's automatic window. |
| `effective_sample_size(x, traj_ids)` | Number of independent samples per feature, `n / (2 * tau_int)`. |
| `drift_test(x, traj_ids)` | KS test between the first and second half of each trajectory. |
| `random_split(n_frames, test_frac, seed)` | Frame-level shuffle; the leaky baseline. |
| `blocked_split(n_frames, test_frac, gap, traj_ids)` | Contiguous train and test blocks per trajectory, with `gap` frames dropped between them. |
| `adjacent_fraction(n_frames, train_idx, test_idx, traj_ids, window)` | Fraction of test frames with a train frame within `window` frames. |
| `split_test(x, train_idx, test_idx, traj_ids, window)` | Per-feature KS test between train and test, plus the adjacent fraction. |
| `validate_split(x, train_idx, test_idx, traj_ids, feature_names)` | Pass/fail `SplitReport` naming the limiting feature and the reason. |
| `load_features(path)` | Load a `.npy` or `.csv` feature matrix as a `Dataset`. |
| `dihedrals_to_features(angles, names)` | Turn angles into sin/cos pairs so the wraparound at pi disappears. |
| `load_alanine_dipeptide(data_dir)` | Download and load the demo data set (needs the `examples` extra). |
| `Dataset(X, feature_names, traj_ids)` | Container for a feature matrix, its feature names and a trajectory id per frame. |
| `DiagnosticWarning` | Warning class for results that may not be trustworthy; make it an error with `warnings.simplefilter("error", DiagnosticWarning)`. |

## How `validate_split` decides

A split passes when both checks pass.

1. **Leakage.** No test frame may have a train frame within
   `round(gap_factor * (tau_int - 0.5))` frames in the same trajectory, using
   the slowest feature that is autocorrelated at all. `gap_factor` defaults to 3.
   A feature counts as autocorrelated when a test at lags 1-10 rejects
   independence at `alpha / n_features`: Ljung-Box on its normal scores (ranks
   within each trajectory, mapped to a normal distribution) and on their size
   for continuous features, and a count of events falling close together,
   against random placement, for discrete ones such as contact flags. So
   independent frames need no gap, except when a feature passes the test by
   chance. A feature's memory, used in place of `tau_int` in the window, is
   the longest of `tau_int` of the feature, of its normal scores and of their
   size, which stays correlated for anticorrelated or oscillating motion.
2. **Distribution shift.** Each feature's train and test distributions are
   compared with a two-sample KS test. Correlated frames make the ordinary
   p-value far too small, so the test uses each set's effective sample size
   instead of its frame count: `n^2 / (n + 2 sum_k P(k) rho(k))`, where `P(k)`
   counts the set's frame pairs `k` apart. For a contiguous block that is about
   `n / (2 * tau_int)`. The size is computed for the feature and for its
   indicators `1{x <= u}` at five quantiles, and the smallest is used, because
   the KS statistic is built from those indicators. The split fails if any
   feature has `p < alpha / n_features` (`alpha` defaults to 0.05).

Here `tau_int` and `rho(k)` are estimated on each trajectory's span from its
first to its last train or test frame, with each frame centred on the mean of
its own set. Frames skipped by strided or sparse sets, and short gaps, are
centred with the set they follow; a long gap gets its own mean when that
removes a level change inside it. A shift between train and test then shows up
as a shift, rather than as a long correlation time that would hide it.

## Reading the results

- **Leakage failure:** the test score would be inflated by near-duplicate
  frames. Use a blocked split or a larger gap.
- **Shift failure with no leakage:** the split is honest, and the test block
  sits in a different region than train. Expect a lower score.
- **Drift flagged by `drift_test`:** the trajectories are not equilibrated on
  those features, and no split fixes that alone.

## Conventions and limits

- `tau_int = 1/2 + sum of rho(k) for k >= 1`, so uncorrelated data gives 0.5
  and the variance of a mean is `var(x) * 2 * tau_int / n`.
- Frames of one trajectory must be contiguous and in time order.
- Estimating `tau_int` needs trajectories much longer than `tau_int` itself. A
  `DiagnosticWarning` says when the trajectory ends cost the sum more than 2%:
  for one trajectory, when it is shorter than 50 `tau_int`; otherwise when the
  trajectory ends cost more than 5% of `tau_int` at the lags summed (short
  trajectories next to long ones, or a slow tail). It also warns when the
  autocorrelation never decayed to noise. A process slower than your
  trajectories cannot be detected from them, and a slow motion with a small
  share of the variance can be half of its true value or less without any
  warning.
- Version 0.1.0 used Sokal's window by default. It can miss a slow process
  that carries little of the variance, so from 0.2.0 Geyer's estimator is the
  default (see [validation](docs/validation.md#2-two-time-scales-why-geyer-is-the-default)).
  When the autocorrelation oscillates (frames that resolve vibrations), Geyer's
  sum can stop early or its monotone step can cut a slow tail. The package
  catches gross cases and warns, but the block-average check needs
  trajectories many times longer than the slowest motion, and milder cases can
  stay 25-65% low.
- On short single trajectories, centring train and test on their own means
  biases `tau_int` a little low (about 7% at 50-75 `tau_int`); use a
  `gap_factor` of 4 or more there.
- The distribution-shift check is conservative for Gaussian-like features, and
  much more so for discrete ones; a pass on a slow feature means no evidence of
  a shift, not proof there is none.
- `tau_int` is floored at `1 / (2 log10 n)`, as Stan caps its effective sample
  size, so an anticorrelated feature never gets an error bar of zero.
- With several trajectories, each is centred on the mean of all the data, so
  trajectories stuck in different states show up as a long correlation time.
- The p-values from `drift_test` and `split_test` treat frames as independent.
  Use them to rank features; use `validate_split` for a verdict.
- Periodic features such as angles should be converted with
  `dihedrals_to_features` first.
- `blocked_split` always puts the test block at the end of each trajectory;
  there is no blocked k-fold.
- There is no command-line entry point; use the Python API.

## Claude skill

A Claude skill for this package is in
[`skills/md-split-diagnostics/SKILL.md`](skills/md-split-diagnostics/SKILL.md).

## Development

```bash
git clone https://github.com/ninaphatak/md-split-diagnostics
cd md-split-diagnostics
pip install -e ".[dev,validation]"   # validation: emcee and pymbar, for the reference tests
pytest
ruff check .
```

## License

MIT; see [LICENSE](LICENSE).
