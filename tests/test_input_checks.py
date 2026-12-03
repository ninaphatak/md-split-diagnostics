"""Bad input must fail loudly, not return a plausible-looking wrong number."""

import numpy as np
import pytest
from conftest import ar1

from md_split_diagnostics import (
    DiagnosticWarning,
    adjacent_fraction,
    blocked_split,
    drift_test,
    effective_sample_size,
    integrated_autocorrelation_time,
    random_split,
    split_test,
    validate_split,
)

X = ar1(0.5, 1000, n_features=2)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "call",
    [
        lambda x: integrated_autocorrelation_time(x),
        lambda x: effective_sample_size(x),
        lambda x: drift_test(x),
        lambda x: split_test(x, np.arange(800), np.arange(900, 1000)),
        lambda x: validate_split(x, np.arange(800), np.arange(900, 1000)),
    ],
)
def test_non_finite_values_are_rejected(call, bad):
    x = X.copy()
    x[123, 1] = bad
    with pytest.raises(ValueError, match=r"NaN or infinite.*column\(s\) \[1\].*frame 123"):
        call(x)


def test_interleaved_trajectories_are_rejected():
    traj_ids = np.tile([0, 1], 500)
    with pytest.raises(ValueError, match="contiguous"):
        integrated_autocorrelation_time(X, traj_ids)
    with pytest.raises(ValueError, match="contiguous"):
        blocked_split(1000, 0.2, traj_ids=traj_ids)
    with pytest.raises(ValueError, match="contiguous"):
        validate_split(X, np.arange(800), np.arange(900, 1000), traj_ids=traj_ids)


def test_contiguous_but_unsorted_trajectory_labels_are_accepted():
    traj_ids = np.repeat([2, 0, 1], [300, 300, 400])
    tau = integrated_autocorrelation_time(X, traj_ids)
    assert np.all(np.isfinite(tau))
    train, test = blocked_split(1000, 0.2, traj_ids=traj_ids)
    assert len(test) == 60 + 60 + 80


def test_non_integer_trajectory_labels_are_rejected():
    with pytest.raises(ValueError, match="integer trajectory labels"):
        integrated_autocorrelation_time(X, np.full(1000, 0.5))
    with pytest.raises(ValueError, match="integer trajectory labels"):
        integrated_autocorrelation_time(X, np.array(["a"] * 1000))
    # Whole-number floats, e.g. read from a CSV, are fine.
    integrated_autocorrelation_time(X, np.zeros(1000))


@pytest.mark.parametrize("idx", [np.array([-1, 5]), np.array([5, 1000])])
def test_out_of_range_indices_are_rejected(idx):
    with pytest.raises(ValueError, match=r"must lie in \[0, 1000\)"):
        adjacent_fraction(1000, np.arange(500), idx)
    with pytest.raises(ValueError, match=r"must lie in \[0, 1000\)"):
        validate_split(X, idx, np.arange(900, 1000))


def test_boolean_masks_are_rejected_with_a_hint():
    mask = np.zeros(1000, dtype=bool)
    mask[:800] = True
    with pytest.raises(ValueError, match="flatnonzero"):
        validate_split(X, mask, ~mask)


def test_negative_window_is_rejected():
    with pytest.raises(ValueError, match="window"):
        adjacent_fraction(1000, np.arange(500), np.arange(600, 700), window=-1)


def test_split_test_rejects_empty_sets():
    with pytest.raises(ValueError, match="non-empty"):
        split_test(X, np.arange(10), np.array([], dtype=int))


def test_random_split_needs_two_frames():
    with pytest.raises(ValueError, match="at least 2"):
        random_split(1, 0.5)


def test_short_trajectory_warns_that_tau_is_a_lower_bound():
    # True tau_int is 99.5 frames, but the trajectory is only 300 frames long.
    with pytest.warns(DiagnosticWarning, match="lower bound"):
        integrated_autocorrelation_time(ar1(0.99, 300, seed=0))


def test_long_enough_trajectory_does_not_warn():
    integrated_autocorrelation_time(ar1(0.9, 50_000, seed=0))  # tau 9.5, 5000x longer


def test_warnings_can_be_made_errors():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", DiagnosticWarning)
        with pytest.raises(DiagnosticWarning):
            integrated_autocorrelation_time(np.ones(100))
