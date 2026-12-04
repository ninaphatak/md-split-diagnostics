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

`validate_split` asks for 3 correlation times between train and test, so a
gap of 4 `tau_int` usually leaves a margin. `np.nanmax` skips features that
never vary, whose `tau_int` is NaN.

A feature's correlation time, its memory in `report.memory`, is usually its
`tau_int`, but it can be longer: when its ranks stay correlated for longer
(heavy-tailed noise can hide a slow motion from `tau_int`), when its
autocorrelation changes sign, or when a feature that sits at one value most of
the time has other values that stay correlated for longer. Alanine dipeptide's
`cos_phi` alone has `tau_int` = 65 frames but a memory of 103, so 4 `tau_int`
is too short for it. If a split fails on leakage, rebuild it with a gap a
third longer than the window the report asked for:

```python
if report.adjacent_fraction > 0:  # failed on leakage
    train_idx, test_idx = blocked_split(len(X), test_frac=0.2, gap=4 * report.window / 3)
```

For several trajectories, concatenate them and pass `traj_ids`, an integer
label per frame. Every function then keeps lags, gaps and neighbourhoods inside
one trajectory.

Bad input fails loudly: NaN or infinite values, interleaved trajectories,
fractional or out-of-range indices raise a `ValueError` that says how to fix
them. Many results that may not be trustworthy come with a
`DiagnosticWarning`: for example, a correlation time from trajectories too
short to measure it (for one trajectory, shorter than about 50 correlation
times).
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
- **Leakage check.** Random splits of independent frames fail on leakage in
  at most about 5% of cases (the test's level), whether there is one
  trajectory or a hundred short ones, symmetric features differ in spread
  between trajectories, or the features are heavy-tailed, binary, counts or
  mostly zero. Random splits that leak are caught in the tests: trajectories
  stuck at different levels, persistent contacts, slow values of a feature
  that is mostly zero, and anticorrelated, oscillating or heavy-tailed
  features. Honest blocked splits of features that are zero except in short
  bursts pass.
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
   `round(gap_factor * (memory - 0.5))` frames in the same trajectory, using
   the feature with the longest memory among those that are autocorrelated at
   all. `gap_factor` defaults to 3. A feature counts as autocorrelated when a
   test at lags 1-10 rejects independence at `alpha / n_features`: a
   Ljung-Box statistic that stays valid when the variance changes between
   frames or trajectories (Dalla, Giraitis and Phillips 2022), on its normal
   scores (ranks over all frames, mapped to a normal distribution), with
   permutation p-values near the threshold on data of up to 1000 frames.
   Features that sit at one value most of the time with too few other frames
   for that test (contact flags, counts, mostly-zero features) are tested by
   how often those frames fall 1-10 frames apart, against placing them at
   random, and by whether their values persist. So independent frames need no
   gap, except when a feature passes the test by chance. A feature's memory is
   its `tau_int`, unless its ranks stay correlated more than 1.25 times
   longer, its autocorrelation changes sign and `1/2 + sum |rho(k)|` over the
   lags clear of noise is that much longer, or the values it takes away from
   its usual value pass the persistence test and stay correlated that much
   longer, measured over frame distances.
2. **Distribution shift.** Each feature's train and test distributions are
   compared with a two-sample KS test. Correlated frames make the ordinary
   p-value far too small, so the test uses each set's effective sample size
   instead of its frame count: `n^2 / (n + 2 sum_k P(k) rho(k))`, where `P(k)`
   counts the set's frame pairs `k` apart. For a contiguous block that is about
   `n / (2 * tau_int)`. For a feature that this size would fail, the size is
   also computed for its indicators `1{x <= u}` at five quantiles, and each set
   uses the smallest, because the KS statistic is built from those indicators.
   Smaller sizes can only raise p, so a passing feature's `ks_pvalue` is a
   lower bound. The split fails if any feature has `p < alpha / n_features`
   (`alpha` defaults to 0.05).

Here `tau_int` and `rho(k)` are estimated on each trajectory's span from its
first to its last train or test frame, with each frame centred on the mean of
its own set. Frames in neither set are centred with the set they follow. Long
gaps (longer than 50 frames and than 5 times the spacing of the frames around
them) are also cut out, and that estimate is used when it is reliable and
more than 1.5 times lower, the mark of a level change or transient inside a
gap. A shift between train and test then shows up as a shift, rather than as a
long correlation time that would hide it.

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
  `DiagnosticWarning` says when more than 2% of the frames lie within
  `tau_int - 1/2` frames of the start of their trajectory (for one trajectory,
  when it is shorter than 50 (`tau_int` - 1/2) frames), or when the trajectory ends cost more
  than 5% of `tau_int` at the lags summed (short trajectories next to long
  ones, or a slow tail). It also warns when the autocorrelation never decayed
  to noise. A process slower than your trajectories cannot be detected from
  them, and a slow motion with a small share of the variance can be half of
  its true value or less without any warning.
- Version 0.1.0 used Sokal's window by default. It can miss a slow process
  that carries little of the variance, so from 0.2.0 Geyer's estimator is the
  default (see [validation](docs/validation.md#2-two-time-scales-why-geyer-is-the-default)).
  When the autocorrelation oscillates (frames that resolve vibrations), Geyer's
  sum can stop early or its monotone step can cut a slow tail. The package
  catches gross cases and warns, but the block-average check needs
  trajectories many times longer than the slowest motion, and milder cases can
  stay well below the truth without a warning (by as much as 78% in the
  tests).
- On short single trajectories, centring train and test on their own means
  biases `tau_int` low (about 7% on average at 50-75 `tau_int`, more on some
  draws); use a `gap_factor` of 4 or more there.
- Ranks over all frames treat a difference of spread between trajectories as
  a difference of level when a feature is skewed (distances, energies,
  counts): a wider spread also moves the median. Random splits of such data
  then fail, as for trajectories stuck at different levels, even when the
  frames are independent within each trajectory; for symmetric features they
  pass.
- A feature that sits at one value most of the time gets a memory from how
  long its other values stay correlated over frame distances, but
  correlations carried only from one burst of events to the next count only
  when they stand clear of noise. Weak correlations between separate
  episodes, such as 0.1-0.4 across 100-200 frames, can be missed.
- A feature that changes sign quickly (anticorrelated or oscillating) gets a
  memory of `1/2 + sum |rho(k)|`. For an oscillation, that is shorter than the
  time its envelope takes to decay (about half of it for a period of 4 frames),
  so use a larger `gap_factor` for features that resolve vibrations.
- The distribution-shift check is conservative for Gaussian-like features, and
  much more so for discrete ones; a pass on a slow feature means no evidence of
  a shift, not proof there is none. A binary feature that is 1 in 1% of train
  frames and 2% of test frames usually passes; a two-proportion test would
  catch it.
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
