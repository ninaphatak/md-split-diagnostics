"""Checks of the estimators against known answers and against reference tools.

These tests back the claims in docs/validation.md:

* tau_int matches the exact value for processes where it is known in closed
  form, including a process with two time scales and data split across many
  trajectories. Sokal's window, the older default, fails on two time scales.
* tau_int means what it claims: var(x) * 2 * tau_int / n predicts the
  spread of the sample mean across independent repeats.
* tau_int agrees with two widely used implementations, emcee and pymbar.
* The distribution-shift check in validate_split does not fail splits of
  stationary data more often than alpha, while the uncorrected KS test does.
"""

import numpy as np
import pytest
from conftest import ar1, ar1_tau_int

from md_split_diagnostics import (
    DiagnosticWarning,
    blocked_split,
    integrated_autocorrelation_time,
    split_test,
    validate_split,
)


def two_timescale(n: int, seed: int) -> tuple[np.ndarray, float]:
    """Sum of a fast and a slow independent AR(1); returns (x, exact tau_int).

    rho(k) = w_fast * phi_fast^k + w_slow * phi_slow^k with weights equal to
    the variance fractions, so tau_int is the weighted mean of the two.
    """
    w_fast, w_slow = 0.7, 0.3
    fast = np.sqrt(w_fast) * ar1(0.5, n, seed=seed)
    slow = np.sqrt(w_slow) * ar1(0.98, n, seed=seed + 1000)
    exact = w_fast * ar1_tau_int(0.5) + w_slow * ar1_tau_int(0.98)
    return fast + slow, exact


@pytest.mark.parametrize("phi", [0.5, 0.9, 0.99])
def test_mean_estimate_over_repeats_is_close_to_exact(phi):
    # 20 independent trajectories, each 2000 tau_int long. Over 30 seeds the
    # mean of the 20 estimates was always within 6% of the exact value, so 8%
    # does not depend on the seed chosen here.
    n = int(2000 * ar1_tau_int(phi))
    x = ar1(phi, n, n_features=20, seed=2)
    tau = integrated_autocorrelation_time(x)
    assert tau.mean() == pytest.approx(ar1_tau_int(phi), rel=0.08)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_timescale_process_reports_the_weighted_tau(seed):
    x, exact = two_timescale(1_000_000, seed=seed)
    assert integrated_autocorrelation_time(x)[0] == pytest.approx(exact, rel=0.1)


def test_sokal_window_misses_a_slow_process_with_little_variance():
    # Documented weakness, and the reason "geyer" is the default: 90% of the
    # variance is fast (tau 1.5), 10% is slow (tau 199.5); exact tau is 21.3.
    rng_seed = 5
    fast = np.sqrt(0.9) * ar1(0.5, 1_000_000, seed=rng_seed)
    slow = np.sqrt(0.1) * ar1(0.995, 1_000_000, seed=rng_seed + 1000)
    exact = 0.9 * ar1_tau_int(0.5) + 0.1 * ar1_tau_int(0.995)
    x = fast + slow
    geyer = integrated_autocorrelation_time(x)[0]
    sokal = integrated_autocorrelation_time(x, method="sokal", check_blocks=False)[0]
    assert geyer == pytest.approx(exact, rel=0.15)
    assert sokal < exact / 4
    # The block-average cross-check catches the early stop and says so.
    with pytest.warns(DiagnosticWarning, match="averaging over blocks"):
        checked = integrated_autocorrelation_time(x, method="sokal")[0]
    assert checked == pytest.approx(exact, rel=0.35)


def test_many_short_trajectories_pool_to_the_exact_value():
    # 100 trajectories, each 100 tau_int long: none long enough to give a
    # tight estimate alone, but the pooled estimate should be.
    phi, length, n_traj = 0.9, 950, 100
    x = np.concatenate([ar1(phi, length, seed=s) for s in range(n_traj)])
    traj_ids = np.repeat(np.arange(n_traj), length)
    tau = integrated_autocorrelation_time(x, traj_ids)[0]
    assert tau == pytest.approx(ar1_tau_int(phi), rel=0.1)


def test_tau_predicts_the_variance_of_the_mean():
    phi, n, repeats = 0.9, 5000, 2000
    x = ar1(phi, n, n_features=repeats, seed=7)  # each column is one repeat
    observed = x.mean(axis=0).var()
    predicted = np.mean(x.var(axis=0) * 2 * integrated_autocorrelation_time(x) / n)
    naive = np.mean(x.var(axis=0) / n)
    assert predicted == pytest.approx(observed, rel=0.1)
    assert observed / naive > 15  # treating frames as independent is off ~19x


@pytest.mark.parametrize("phi", [0.5, 0.9, 0.99])
def test_sokal_method_agrees_with_emcee(phi):
    emcee = pytest.importorskip("emcee")
    x = ar1(phi, 200_000, seed=3)[:, 0]
    # emcee also uses Sokal's window, but with c applied to 1 + 2 * sum rho(k),
    # twice our convention, so c=5 there is c=10 here.
    reference = emcee.autocorr.integrated_time(x, c=5, quiet=True)[0] / 2
    ours = integrated_autocorrelation_time(x, c=10, method="sokal", check_blocks=False)[0]
    assert ours == pytest.approx(reference, rel=0.01)


@pytest.mark.parametrize("phi, rel", [(0.5, 0.05), (0.9, 0.05), (0.99, 0.15)])
def test_agrees_with_pymbar(phi, rel):
    timeseries = pytest.importorskip("pymbar.timeseries")
    x = ar1(phi, 200_000, seed=3)[:, 0]
    # pymbar's statistical inefficiency g = 1 + 2 * sum rho(k) = 2 * tau_int.
    # pymbar stops its sum at the first negative rho(k), Geyer at the first
    # negative pair, so single series differ by noise in where each stops:
    # over 30 seeds, at most 2%, 4% and 12% for phi = 0.5, 0.9 and 0.99.
    reference = timeseries.statistical_inefficiency(x, fft=False) / 2
    assert integrated_autocorrelation_time(x)[0] == pytest.approx(reference, rel=rel)


@pytest.fixture(scope="module")
def null_splits():
    """300 stationary AR(1) repeats (tau_int = 9.5) with a well-gapped blocked split."""
    n, repeats = 20_000, 300
    x = ar1(0.9, n, n_features=repeats, seed=11)
    train, test = blocked_split(n, 0.2, gap=100)
    return x, train, test


def test_shift_check_false_failure_rate_is_at_most_alpha(null_splits):
    x, train, test = null_splits
    p = np.array([validate_split(x[:, j], train, test).ks_pvalue[0] for j in range(x.shape[1])])
    assert np.mean(p < 0.05) <= 0.05


def test_uncorrected_ks_test_fails_most_stationary_splits(null_splits):
    x, train, test = null_splits
    p = np.array([split_test(x[:, j], train, test)["ks_pvalue"][0] for j in range(x.shape[1])])
    assert np.mean(p < 0.05) > 0.5


def test_shift_check_detects_a_half_standard_deviation_shift(null_splits):
    x, train, test = null_splits
    x = x.copy()
    x[test] += 0.5
    p = np.array([validate_split(x[:, j], train, test).ks_pvalue[0] for j in range(x.shape[1])])
    assert np.mean(p < 0.05) > 0.95
