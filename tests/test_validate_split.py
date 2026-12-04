import numpy as np
import pytest
from conftest import ar1

from md_split_diagnostics import (
    DiagnosticWarning,
    SplitReport,
    blocked_split,
    random_split,
    validate_split,
)

N = 50_000


@pytest.fixture(scope="module")
def correlated():
    """Two stationary AR(1) features; 'slow' has tau_int = 9.5 frames."""
    return np.column_stack([ar1(0.5, N, seed=0), ar1(0.9, N, seed=1)])


def test_random_split_of_correlated_data_fails_on_leakage(correlated):
    train, test = random_split(N, 0.2, seed=0)
    report = validate_split(correlated, train, test, feature_names=["fast", "slow"])
    assert isinstance(report, SplitReport)
    assert not report.passed
    assert report.limiting_feature == "slow"
    assert "slow" in report.reason and "train frame within" in report.reason
    assert report.adjacent_fraction > 0.9
    assert report.window == round(3 * (report.tau_int[1] - 0.5))


def test_blocked_split_with_enough_gap_passes(correlated):
    train, test = blocked_split(N, 0.2, gap=100)
    report = validate_split(correlated, train, test)
    assert report.passed
    assert report.limiting_feature is None
    assert report.adjacent_fraction == 0.0
    assert report.feature_names == ["f0", "f1"]


def test_blocked_split_with_too_small_gap_fails(correlated):
    train, test = blocked_split(N, 0.2, gap=5)
    report = validate_split(correlated, train, test)
    assert not report.passed
    assert report.limiting_feature == "f1"


def test_gap_factor_sets_the_required_separation(correlated):
    train, test = blocked_split(N, 0.2, gap=5)
    assert validate_split(correlated, train, test, gap_factor=0.5).passed


def test_random_split_of_independent_frames_passes():
    x = np.random.default_rng(0).normal(size=(N, 2))
    train, test = random_split(N, 0.2, seed=0)
    report = validate_split(x, train, test)
    assert report.passed
    assert report.window == 0


def test_distribution_shift_names_the_shifted_feature(correlated):
    x = correlated.copy()
    x[int(0.8 * N):, 0] += 1.0  # only the test block of 'fast' moves
    train, test = blocked_split(N, 0.2, gap=100)
    report = validate_split(x, train, test, feature_names=["fast", "slow"])
    assert not report.passed
    assert report.limiting_feature == "fast"
    assert "distributions of 'fast' differ" in report.reason
    assert np.argmin(report.ks_pvalue) == 0


def test_correlation_alone_is_not_reported_as_shift(correlated):
    # A naive KS test rejects far too often on correlated frames; the
    # effective-sample-size correction must not.
    rejections = 0
    for seed in range(40):
        x = ar1(0.95, 20_000, seed=seed)
        train, test = blocked_split(20_000, 0.2, gap=200)
        rejections += not validate_split(x, train, test).passed
    assert rejections <= 6


def test_constant_feature_is_ignored(correlated):
    x = np.column_stack([correlated, np.ones(N)])
    train, test = blocked_split(N, 0.2, gap=100)
    with pytest.warns(DiagnosticWarning, match="never vary"):
        report = validate_split(x, train, test)
    assert report.passed
    assert np.isnan(report.tau_int[2])
    assert report.ks_pvalue[2] == 1.0


def test_trajectory_boundaries_are_respected():
    x = np.concatenate([ar1(0.9, 10_000, seed=s) for s in range(3)])
    traj_ids = np.repeat([0, 1, 2], 10_000)
    train, test = blocked_split(30_000, 0.2, gap=100, traj_ids=traj_ids)
    assert validate_split(x, train, test, traj_ids=traj_ids).passed
    # Read as one long trajectory, each test block touches the next train block.
    assert not validate_split(x, train, test).passed


def test_report_prints_verdict_and_table(correlated):
    train, test = random_split(N, 0.2, seed=0)
    text = str(validate_split(correlated, train, test, feature_names=["fast", "slow"]))
    assert text.startswith("Split FAILED")
    assert "tau_int" in text and "slow" in text
    train, test = blocked_split(N, 0.2, gap=100)
    assert str(validate_split(correlated, train, test)).startswith("Split PASSED")


def test_rejects_bad_input(correlated):
    train, test = blocked_split(N, 0.2, gap=100)
    with pytest.raises(ValueError, match="overlap"):
        validate_split(correlated, train, train[:10])
    with pytest.raises(ValueError, match="non-empty"):
        validate_split(correlated, train, np.array([], dtype=int))
    with pytest.raises(ValueError, match="feature names"):
        validate_split(correlated, train, test, feature_names=["only_one"])


def test_shift_between_train_and_test_is_not_mistaken_for_slow_correlation(correlated):
    # A step at the start of the test block must be reported as a shift. If
    # tau were estimated across the step, the step itself would look like a
    # very slow process and hide the shift behind a huge leakage window.
    x = correlated.copy()
    train, test = blocked_split(N, 0.2, gap=100)
    x[test, 0] += 1.0
    report = validate_split(x, train, test, feature_names=["fast", "slow"])
    assert report.tau_int[0] == pytest.approx(1.5, rel=0.1)
    assert report.adjacent_fraction == 0.0
    assert report.limiting_feature == "fast"
    assert "distributions of 'fast' differ" in report.reason


def test_tau_is_estimated_correctly_from_a_random_split(correlated):
    # With a random split, train and test frames interleave; tau must still
    # come out right so the leakage window is right.
    train, test = random_split(N, 0.2, seed=1)
    report = validate_split(correlated, train, test)
    np.testing.assert_allclose(report.tau_int, [1.5, 9.5], rtol=0.1)


def test_feature_constant_within_sets_but_different_between_them_fails():
    x = np.zeros((N, 1))
    train, test = blocked_split(N, 0.2, gap=100)
    x[test] = 1.0
    report = validate_split(x, train, test, feature_names=["state"])
    assert not report.passed
    assert "distributions of 'state' differ" in report.reason


def test_tiny_leakage_is_not_printed_as_zero_percent(correlated):
    # The window is about 27 frames, so a 20-frame gap leaves ~7 of 10,000
    # test frames too close to train.
    train, test = blocked_split(N, 0.2, gap=20)
    report = validate_split(correlated, train, test)
    assert 0 < report.adjacent_fraction < 0.001
    assert "<0.1% of test frames" in report.reason
    assert "0.0%" not in str(report)


@pytest.mark.parametrize("test_frac", [0.2, 0.5, 0.8])
def test_random_split_fails_whatever_the_test_fraction(correlated, test_frac):
    # Train/test pairs at each lag drop to half the frames at test_frac = 0.5;
    # the correlation time must still be measured over enough lags.
    train, test = random_split(N, test_frac, seed=0)
    report = validate_split(correlated, train, test)
    assert not report.passed
    assert report.tau_int[1] == pytest.approx(9.5, rel=0.15)
