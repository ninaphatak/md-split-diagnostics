"""Regression tests for problems found in the review of pull request #1.

Each test states the failure it guards against.
"""

import warnings

import numpy as np
import pytest
from conftest import ar1, ar1_tau_int, ar2, ar2_tau_int

from md_split_diagnostics import (
    DiagnosticWarning,
    adjacent_fraction,
    blocked_split,
    effective_sample_size,
    integrated_autocorrelation_time,
    random_split,
    validate_split,
)
from md_split_diagnostics.diagnostics import _geyer_tau

SLOW = 0.99  # AR(1) coefficient with tau_int = 99.5 frames


# --- Leakage must be caught however the train and test frames interleave ---


@pytest.mark.parametrize(
    "pattern",
    [
        (0, 1),  # even frames train, odd frames test
        (0, 1, 0, -1),  # train, test, train, unused
        (0, -1, 1, -1),  # train, unused, test, unused
        (0, 0, 1, 1),  # alternating blocks of two
    ],
)
def test_interleaved_splits_fail_with_the_right_tau(pattern):
    n = 20_000
    x = ar1(SLOW, n, seed=1)
    labels = np.resize(np.array(pattern), n)
    train, test = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    report = validate_split(x, train, test)
    assert not report.passed
    assert report.tau_int[0] == pytest.approx(ar1_tau_int(SLOW), rel=0.25)


def test_random_split_of_a_random_subset_fails():
    n = 50_000
    x = ar1(SLOW, n, seed=2)
    rng = np.random.default_rng(0)
    subset = np.sort(rng.choice(n, size=n // 10, replace=False))
    is_test = rng.random(subset.size) < 0.2
    report = validate_split(x, subset[~is_test], subset[is_test])
    assert not report.passed
    assert report.window > 100


def test_strided_blocked_split_of_stationary_data_passes():
    # Every 10th frame, train block then test block with a 10 tau_int gap. Each
    # set's effective size must come from its own sparse frames; with
    # n / (2 tau_int) on contiguous frames the shift check fails ~70% of these.
    n = 50_000
    train, test = np.arange(0, 40_000, 10), np.arange(41_000, n, 10)
    failures = sum(
        not validate_split(ar1(SLOW, n, seed=100 + s), train, test).passed for s in range(20)
    )
    assert failures <= 2


def test_strided_random_split_fails():
    n = 50_000
    x = ar1(SLOW, n, seed=3)
    frames = np.arange(0, n, 10)
    is_test = np.random.default_rng(1).random(frames.size) < 0.2
    assert not validate_split(x, frames[~is_test], frames[is_test]).passed


# --- A large offset must not make a feature look constant ---


@pytest.mark.parametrize("offset, scale", [(1e7, 1.0), (1e3, 1e-3), (1e6, 1.0)])
def test_offset_does_not_change_tau(offset, scale):
    z = ar1(SLOW, 100_000, seed=4)
    plain = integrated_autocorrelation_time(z)[0]
    shifted = integrated_autocorrelation_time(offset + scale * z)[0]
    assert shifted == pytest.approx(plain, rel=1e-3)
    report = validate_split(offset + scale * z, *random_split(100_000, 0.2, seed=0))
    assert not report.passed
    assert report.window > 200


def test_constant_columns_are_detected_exactly():
    x = np.column_stack([np.full(100_000, 0.1), ar1(0.5, 100_000), np.full(100_000, 3.3)])
    with pytest.warns(DiagnosticWarning, match="never vary"):
        tau = integrated_autocorrelation_time(x)
    assert np.isnan(tau[0]) and np.isnan(tau[2])
    assert tau[1] == pytest.approx(1.5, rel=0.1)


# --- The short-trajectory warning must see every trajectory, not the longest ---


@pytest.mark.parametrize(
    "phi, lengths",
    [(0.9, [30] * 1000 + [2000]), (0.99, [200] * 4500 + [100_000])],
)
def test_many_short_trajectories_warn_even_with_one_long_one(phi, lengths):
    # Most frames sit in trajectories a few tau_int long, which bias the pooled
    # estimate low (about 6.7 instead of 9.5, and 61 instead of 99.5), however
    # long the one long trajectory is.
    x = np.concatenate([ar1(phi, m, seed=s) for s, m in enumerate(lengths)])
    traj_ids = np.repeat(np.arange(len(lengths)), lengths)
    with pytest.warns(DiagnosticWarning, match="too short"):
        integrated_autocorrelation_time(x, traj_ids)


def test_only_short_trajectories_warn():
    lengths = [30] * 1000  # each about 3 tau_int long
    x = np.concatenate([ar1(0.9, m, seed=s) for s, m in enumerate(lengths)])
    traj_ids = np.repeat(np.arange(len(lengths)), lengths)
    with pytest.warns(DiagnosticWarning, match="too short"):
        integrated_autocorrelation_time(x, traj_ids)


def test_a_stray_short_trajectory_does_not_warn():
    lengths = [10_000, 10_000, 10_000, 100]
    x = np.concatenate([ar1(0.9, m, seed=s) for s, m in enumerate(lengths)])
    traj_ids = np.repeat(np.arange(len(lengths)), lengths)
    integrated_autocorrelation_time(x, traj_ids)  # filterwarnings turns a warning into an error


# --- Independent frames must pass a random split, whatever the feature count ---


@pytest.mark.parametrize("n_frames, n_features", [(1000, 50), (2000, 20), (1000, 1)])
def test_random_split_of_independent_frames_rarely_fails(n_frames, n_features):
    failures = 0
    for s in range(40):
        x = np.random.default_rng(1000 + s).normal(size=(n_frames, n_features))
        train, test = random_split(n_frames, 0.2, seed=2000 + s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DiagnosticWarning)
            failures += not validate_split(x, train, test).passed
    # Two checks at alpha = 0.05 each: about 10% at most; allow for noise.
    assert failures <= 6


# --- Oscillating fast motion must not hide a slow one ---


def test_oscillating_fast_motion_does_not_hide_a_slow_component():
    # 90% of the variance is a vibration with a 10-frame period (AR(2) with
    # complex roots of modulus 0.9); 10% is a slow AR(1) with tau 199.5.
    r, period = 0.9, 10
    a1, a2 = 2 * r * np.cos(2 * np.pi / period), -(r**2)
    n = 200_000
    x = np.sqrt(0.9) * ar2(a1, a2, n, seed=5) + np.sqrt(0.1) * ar1(0.995, n, seed=6)
    exact = 0.9 * ar2_tau_int(a1, a2) + 0.1 * ar1_tau_int(0.995)
    raw = integrated_autocorrelation_time(x, check_blocks=False)[0]
    assert raw < exact / 4  # Geyer's sum alone stops at the first negative pair
    with pytest.warns(DiagnosticWarning, match="averaging over blocks"):
        tau = integrated_autocorrelation_time(x)[0]
    assert tau == pytest.approx(exact, rel=0.35)


# --- validate_split must use Geyer's estimator, not Sokal's window ---


def test_validate_split_sees_a_slow_component_with_little_variance():
    # Exact tau_int 21.3; Sokal's window gives about 2.7, which would allow a
    # 20-frame gap. The package's rule needs about 3 * 20.8 = 62 frames.
    n = 200_000
    x = np.sqrt(0.9) * ar1(0.5, n, seed=7) + np.sqrt(0.1) * ar1(0.995, n, seed=8)
    report = validate_split(x, *blocked_split(n, 0.2, gap=20))
    assert not report.passed
    assert report.window > 40


def test_geyer_monotone_step():
    # Pairs: 1.2, 0.15, 0.7, -1.0. The sum stops before the negative pair, and
    # the monotone step caps 0.7 at 0.15: tau = 1.2 + 0.15 + 0.15 - 0.5 = 1.0.
    rho = np.array([1.0, 0.2, 0.1, 0.05, 0.4, 0.3, -1.0, 0.0])
    tau, truncated, last_lag = _geyer_tau(rho)
    assert tau == pytest.approx(1.0)
    assert truncated
    assert last_lag == 5


# --- Input checks ---


def test_fractional_and_non_finite_indices_are_rejected():
    x = ar1(0.5, 1000)
    for bad in (np.array([0.5, 1.0]), np.array([np.nan, 1.0]), np.array([np.inf, 2.0])):
        with pytest.raises(ValueError, match="whole numbers"):
            validate_split(x, bad, np.arange(900, 1000))


def test_huge_unsigned_indices_are_rejected_not_wrapped():
    with pytest.raises(ValueError):
        adjacent_fraction(10, np.array([2**64 - 1], dtype=np.uint64), np.array([1]))


@pytest.mark.parametrize("labels", [np.full(1000, np.inf), np.full(1000, 2.0**60)])
def test_labels_that_floats_cannot_hold_exactly_are_rejected(labels):
    with pytest.raises(ValueError, match="whole numbers"):
        integrated_autocorrelation_time(ar1(0.5, 1000), labels)


def test_c_needs_sokal():
    x = ar1(0.5, 10_000)
    with pytest.raises(ValueError, match="method='sokal'"):
        integrated_autocorrelation_time(x, None, 10)  # positional c, as on 0.1.0
    assert np.isfinite(integrated_autocorrelation_time(x, None, 10, method="sokal")[0])


def test_adjacent_fraction_matches_brute_force():
    rng = np.random.default_rng(9)
    for _ in range(200):
        n = int(rng.integers(5, 60))
        traj_ids = np.sort(rng.integers(0, 3, size=n))
        labels = rng.integers(-1, 2, size=n)
        train, test = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
        window = int(rng.integers(0, 6))
        expected = 0.0
        if test.size:
            hits = [
                any(abs(t - s) <= window and traj_ids[t] == traj_ids[s] for s in train)
                for t in test
            ]
            expected = float(np.mean(hits))
        assert adjacent_fraction(n, train, test, traj_ids, window) == pytest.approx(expected)


def test_blocked_split_returns_sorted_indices_for_unsorted_labels():
    traj_ids = np.repeat([1, 0], 50)
    train, test = blocked_split(100, 0.2, traj_ids=traj_ids)
    assert np.all(np.diff(train) > 0) and np.all(np.diff(test) > 0)


def test_nan_gap_is_rejected_with_a_hint():
    with pytest.raises(ValueError, match="nanmax"):
        blocked_split(100, 0.2, gap=float("nan"))


def test_random_split_refuses_an_empty_set():
    with pytest.raises(ValueError, match="empty"):
        random_split(2, 0.2)


@pytest.mark.parametrize("kwargs", [{"alpha": 0.0}, {"alpha": 1.5}, {"gap_factor": -1.0}])
def test_validate_split_checks_its_parameters(kwargs):
    x = ar1(0.5, 1000)
    with pytest.raises(ValueError):
        validate_split(x, np.arange(800), np.arange(900, 1000), **kwargs)


def test_warnings_point_at_the_caller():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DiagnosticWarning)
        effective_sample_size(np.ones((100, 1)))
    assert caught and caught[0].filename == __file__


def test_anticorrelated_feature_warns_and_tau_is_not_negative():
    x = ar1(-0.9, 20_000, seed=10)
    tau = integrated_autocorrelation_time(x, method="sokal")[0]
    assert tau >= 0
    with pytest.warns(DiagnosticWarning, match="anticorrelated"):
        validate_split(x, *random_split(20_000, 0.2, seed=0))
