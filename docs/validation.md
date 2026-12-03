# Validation

This page records how the estimators in `md-split-diagnostics` were checked:
against processes whose answer is known exactly, and against two widely used
implementations. Every number here comes from synthetic data and can be
regenerated with

```bash
pip install -e ".[validation]"
python scripts/validation_report.py
```

The same checks run as tests in [`tests/test_validation.py`](../tests/test_validation.py)
on every commit.

## Conventions

`tau_int = 1/2 + sum_{k>=1} rho(k)`, in frames. Uncorrelated data give 0.5, and
the variance of a mean of `n` frames is `var(x) * 2 * tau_int / n`. Other tools
report `1 + 2 sum rho(k)`, which is **twice** this number: emcee's
`integrated_time` and pymbar's `statistical_inefficiency` both do. The tables
below halve their output so the columns are comparable.

## 1. Single time scale

An AR(1) process `x_t = phi x_{t-1} + noise` has `rho(k) = phi^k` and
`tau_int = (1 + phi) / (2 (1 - phi))` exactly. Each row is the mean ± standard
deviation over 20 independent trajectories, each 2000 `tau_int` long.

| phi | exact | geyer (default) | sokal, c=5 | pymbar | emcee |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 1.50 | 1.53 ± 0.14 | 1.49 ± 0.12 | 1.55 ± 0.16 | 1.51 ± 0.19 |
| 0.9 | 9.50 | 9.63 ± 1.21 | 9.38 ± 0.97 | 9.81 ± 1.62 | 9.53 ± 1.74 |
| 0.99 | 99.50 | 100.88 ± 7.10 | 99.53 ± 6.96 | 102.27 ± 8.78 | 97.09 ± 9.92 |

All five agree with the exact value to within about 2%, well inside the
spread between repeats. The tests also check that:

* with Sokal's window and matched settings (emcee applies `c` to the doubled
  convention, so emcee's `c=5` is `c=10` here), the result matches emcee to
  within 1% on the same data;
* 100 trajectories of only 100 `tau_int` each, pooled with `traj_ids`, give
  the exact value to within 10%.

## 2. Two time scales: why Geyer is the default

MD features usually mix fast motions (bond and angle vibrations, librations)
with slow ones (basin changes). For a sum of independent AR(1) processes, `rho(k)`
is the variance-weighted sum of each part's `phi^k`, and `tau_int` is the
variance-weighted mean of each part's `tau_int`. Below, a fast process
(`tau_int` 1.5) is added to a slow one; mean ± standard deviation over 3 runs
of 1,000,000 frames.

| slow tau | slow share of variance | exact | geyer (default) | sokal, c=5 |
| --- | --- | --- | --- | --- |
| 49.5 | 30% | 15.9 | 15.56 ± 0.24 | 11.09 ± 0.07 |
| 199.5 | 10% | 21.3 | 20.64 ± 1.24 | 2.74 ± 0.02 |
| 999.5 | 50% | 500.5 | 496.17 ± 51.06 | 448.48 ± 48.95 |

Sokal's window stops at the first lag `M` with `M >= c * tau_int(M)`. When a
fast process carries most of the variance, the running sum looks converged long
before the slow tail has been added, and the window closes early: in the second
row it reports 2.7 frames when the truth is 21.3. A split built on that number
would leak.

Geyer's initial monotone sequence estimator keeps summing while the
autocorrelation is still positive, so it picks up the slow tail. Version 0.1.0
used Sokal's window; the default is now `method="geyer"`, and
`method="sokal"` remains available.

This matters on real data. On the alanine dipeptide set, `cos_phi` is
dominated by fast fluctuations within a basin, with a small slow part from rare
basin changes. Sokal's window gives `tau_int` = 3.4 frames; Geyer's gives
65 frames.

## 3. `tau_int` means what it claims

The point of `tau_int` is to predict how much a statistic of correlated frames
varies. 2000 independent AR(1) trajectories (`tau_int` 9.5) of 5000 frames
each:

| | variance of the sample mean |
| --- | --- |
| observed across repeats | 3.93e-03 |
| predicted, var(x) * 2 tau_int / n | 3.86e-03 |
| predicted if frames were independent | 1.99e-04 |

The prediction from `tau_int` is within 2% of the observed spread. Treating
frames as independent understates it 20-fold.

## 4. Distribution-shift check in `validate_split`

The KS test assumes independent samples. `validate_split` replaces the frame
counts with effective sample sizes `n / (2 tau_int)`, where `tau_int` is
estimated from pairs of frames in the same set (train with train, test with
test), each set centred on its own mean. A shift between train and test is
therefore not mistaken for a long correlation time.

Each row below is 300 independent AR(1) trajectories of 20,000 frames, split
into blocks with a gap of 10 `tau_int`. The test block is then shifted by the
given number of standard deviations. The columns show the share of splits
flagged at alpha = 0.05.

| tau_int | test block shifted by | validate_split | uncorrected KS (split_test) |
| --- | --- | --- | --- |
| 9.5 | 0.0 SD | 0% | 73% |
| 9.5 | 0.25 SD | 52% | 100% |
| 9.5 | 0.5 SD | 100% | 100% |
| 9.5 | 1.0 SD | 100% | 100% |
| 99.5 | 0.0 SD | 0% | 99% |
| 99.5 | 0.25 SD | 1% | 100% |
| 99.5 | 0.5 SD | 13% | 100% |
| 99.5 | 1.0 SD | 76% | 100% |

* The uncorrected test flags 73-99% of perfectly stationary splits, which is
  why `split_test` p-values should only be used to rank features.
* The corrected check never flagged a stationary split in these runs. It is
  **conservative**: the false-alarm rate is below alpha, not equal to it.
  The likely reason is that the KS statistic depends on the correlation of
  indicator functions `1{x <= u}`, which is weaker than that of `x` itself.
* The price is power when the data hold few independent samples. With
  `tau_int` = 99.5, the test block holds only about 20 effective samples, so a
  half-SD shift is caught 13% of the time. A passing shift check on a slow
  feature means "no evidence of a shift", not "no shift".

## Known limits

* **Slow processes the trajectory cannot see.** No estimator can detect a
  motion slower than the trajectory. `integrated_autocorrelation_time` warns
  (`DiagnosticWarning`) when the longest trajectory is shorter than 50
  `tau_int`, the rule of thumb of Sokal (1997) and emcee, and the estimate
  should then be read as a lower bound.
* **The leakage rule is a convention.** Requiring 3 `tau_int` between train and
  test frames is a judgement, not a theorem. The `gap_factor` argument changes
  it.
* **Blocked splits are not the only honest option.** With many independent
  trajectories, holding out whole trajectories is simpler and needs no gap.

## References

* A. D. Sokal, "Monte Carlo methods in statistical mechanics: foundations and
  new algorithms", in *Functional Integration*, Springer (1997). Automatic
  windowing for `tau_int`.
* C. J. Geyer, "Practical Markov chain Monte Carlo", *Statistical Science* 7,
  473-483 (1992). The initial positive and monotone sequence estimators.
* H. Flyvbjerg and H. G. Petersen, "Error estimates on averages of correlated
  data", *J. Chem. Phys.* 91, 461 (1989). Block averaging, an independent route
  to the same quantity.
* J. D. Chodera, "A simple method for automated equilibration detection in
  molecular simulations", *J. Chem. Theory Comput.* 12, 1799 (2016). The
  statistical inefficiency used by pymbar.
* A. Grossfield et al., "Best practices for quantification of uncertainty and
  sampling quality in molecular simulations", *Living J. Comp. Mol. Sci.* 1,
  5067 (2018).
* D. Foreman-Mackey et al., "emcee: the MCMC hammer", *PASP* 125, 306 (2013).
* D. R. Roberts et al., "Cross-validation strategies for data with temporal,
  spatial, hierarchical, or phylogenetic structure", *Ecography* 40, 913 (2017).
  Blocked cross-validation with buffers between blocks.
* S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in
  machine-learning-based science", *Patterns* 4, 100804 (2023).
