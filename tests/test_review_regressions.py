"""Regression tests for problems found in the review of pull request #1.

Each test states the failure it guards against.
"""

import re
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


def test_geyer_monotone_step_uses_the_running_minimum():
    # Pairs: 1.2, 0.5, 0.6, 0.7, -1.0. The sum stops before the negative pair,
    # and each later pair is capped by the running minimum, 0.5:
    # tau = 1.2 + 0.5 + 0.5 + 0.5 - 0.5 = 2.2. Capping by the previous raw pair
    # instead would give 2.3; no cap at all, 2.5.
    rho = np.array([1.0, 0.2, 0.3, 0.2, 0.3, 0.3, 0.4, 0.3, -0.5, -0.5])
    tau, truncated, last_lag, uncapped = _geyer_tau(rho, n=10**6)
    assert tau == pytest.approx(2.2)
    assert truncated and not uncapped
    assert last_lag == 7


def test_geyer_drops_the_cap_when_pairs_dip_and_recover():
    # Pairs: 1.2, 0.15, 0.7, -1.0. The capped sum (1.0) is far below the
    # uncapped one (1.55), and with many frames the rise of 0.55 is far above
    # noise, so the uncapped sum is used. With few frames it is not.
    rho = np.array([1.0, 0.2, 0.1, 0.05, 0.4, 0.3, -1.0, 0.0])
    tau, _, _, uncapped = _geyer_tau(rho, n=10**6)
    assert uncapped and tau == pytest.approx(1.55)
    tau, _, _, uncapped = _geyer_tau(rho, n=100)
    assert not uncapped and tau == pytest.approx(1.0)


# --- Input checks ---


def test_fractional_and_non_finite_indices_are_rejected():
    x = ar1(0.5, 1000)
    for bad in (np.array([0.5, 1.0]), np.array([np.nan, 1.0]), np.array([np.inf, 2.0])):
        with pytest.raises(ValueError, match="whole numbers|NaN or infinite"):
            validate_split(x, bad, np.arange(900, 1000))


def test_huge_unsigned_indices_are_rejected_not_wrapped():
    with pytest.raises(ValueError):
        adjacent_fraction(10, np.array([2**64 - 1], dtype=np.uint64), np.array([1]))


@pytest.mark.parametrize("labels", [np.full(1000, np.inf), np.full(1000, 2.0**60)])
def test_labels_that_floats_cannot_hold_exactly_are_rejected(labels):
    with pytest.raises(ValueError, match="NaN or infinite|too large to hold exactly"):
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


def test_anticorrelated_feature_is_caught_and_tau_is_positive():
    # tau_int of x is about 0.03, so it alone sets no window, but the size of
    # its rank scores stays correlated and does.
    x = ar1(-0.9, 20_000, seed=10)
    tau = integrated_autocorrelation_time(x, method="sokal")[0]
    assert tau > 0  # floored at 1 / (2 log10 n), so error bars are never zero
    report = validate_split(x, *random_split(20_000, 0.2, seed=0))
    assert not report.passed and report.window > 5
    assert validate_split(x, *blocked_split(20_000, 0.2, gap=100)).passed


# --- Second review: problems found in the first round of fixes ---


def test_strided_sets_report_a_real_shift_as_a_shift():
    # Unused frames inside the train and test regions used to share one mean,
    # so a level difference between the regions looked like slow correlation
    # (tau ~ 250 instead of 99.5) and was blamed on leakage, or passed once
    # the gap was widened.
    n = 50_000
    train, test = np.arange(0, 30_000, 10), np.arange(40_000, n, 10)
    for seed in range(5):
        x = ar1(SLOW, n, seed=3000 + seed)
        x[40_000:] += 1.0
        report = validate_split(x, train, test)
        assert not report.passed
        assert "distributions of 'f0' differ" in report.reason
        assert report.tau_int[0] < 1.6 * ar1_tau_int(SLOW)  # it was about 2.5 times


def test_trajectories_of_different_amplitude_do_not_inflate_the_block_check():
    lengths = [100_000] + [1000] * 900
    x = np.concatenate(
        [ar1(0.9, m, seed=s) * (2.0 if s == 0 else 1.0) for s, m in enumerate(lengths)]
    )
    traj_ids = np.repeat(np.arange(len(lengths)), lengths)
    assert integrated_autocorrelation_time(x, traj_ids)[0] == pytest.approx(9.5, rel=0.15)
    split = blocked_split(len(x), 0.2, gap=40, traj_ids=traj_ids)
    assert validate_split(x, *split, traj_ids=traj_ids).passed


def test_sparse_sets_keep_their_effective_size_when_the_block_value_is_used():
    r, period = 0.9, 10
    a1, a2 = 2 * r * np.cos(2 * np.pi / period), -(r**2)
    n = 200_000
    train, test = blocked_split(n, 0.2, gap=2000)
    train, test = train[::50], test[::50]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)
        stationary = [
            np.sqrt(0.9) * ar2(a1, a2, n, seed=s) + np.sqrt(0.1) * ar1(0.995, n, seed=1000 + s)
            for s in range(3)
        ]
        assert all(validate_split(x, train, test).passed for x in stationary)
        for x in stationary:
            shifted = x.copy()
            shifted[test] += 0.5
            assert not validate_split(shifted, train, test).passed


def test_an_extreme_value_cannot_hide_a_shift_elsewhere():
    n = 40_000
    sentinel = ar1(0.9, n, seed=1)[:, 0]
    sentinel[123] = 1e200
    shifted = np.random.default_rng(0).normal(size=n)
    shifted[32_000:] += 1.0
    report = validate_split(np.column_stack([sentinel, shifted]), *blocked_split(n, 0.2, gap=8000))
    assert not report.passed
    assert "distributions of 'f1' differ" in report.reason
    assert np.isfinite(integrated_autocorrelation_time(sentinel)[0])
    assert np.isfinite(integrated_autocorrelation_time(1e-170 * ar1(0.9, n, seed=2))[0])


@pytest.mark.parametrize(
    "make",
    [
        lambda g: (g.random((1000, 10)) < 0.005).astype(float),
        lambda g: g.lognormal(0, 2, (1000, 50)),
    ],
    ids=["rare binary", "lognormal"],
)
def test_independent_non_gaussian_features_need_no_gap(make):
    leaks = 0
    for s in range(30):
        x = make(np.random.default_rng(70_000 + s))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DiagnosticWarning)
            report = validate_split(x, *random_split(len(x), 0.2, seed=s))
        leaks += report.adjacent_fraction > 0
    assert leaks <= 2


def test_oscillation_that_stays_positive_keeps_its_slow_tail():
    # Geyer's monotone step cut this to about 9.7 (exact 15.5), silently.
    a1, a2 = 2 * 0.8 * np.cos(2 * np.pi / 10), -0.64
    n = 200_000
    x = np.sqrt(0.7) * ar2(a1, a2, n, seed=0) + np.sqrt(0.3) * ar1(0.98, n, seed=500)
    exact = 0.7 * ar2_tau_int(a1, a2) + 0.3 * ar1_tau_int(0.98)
    with pytest.warns(DiagnosticWarning, match="dips and recovers"):
        assert integrated_autocorrelation_time(x)[0] == pytest.approx(exact, rel=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)
        assert not validate_split(x, *blocked_split(n, 0.2, gap=36)).passed


def test_per_set_centring_costs_little_near_the_length_limit():
    ratios = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)  # some draws are near the limit
        for s in range(20):
            x = ar1(SLOW, 7462, seed=s)  # 75 tau_int
            split_tau = validate_split(x, *blocked_split(7462, 0.2, gap=600)).tau_int[0]
            ratios.append(split_tau / integrated_autocorrelation_time(x)[0])
    assert np.mean(ratios) > 0.85


def test_shift_check_is_sized_by_the_most_persistent_indicator():
    # A slow switch hidden under rare large excursions: x itself looks barely
    # correlated, but 1{x <= u} is slow. Sizing the KS test by x alone failed
    # most of these stationary splits.
    failures = 0
    for s in range(20):
        rng = np.random.default_rng(s)
        flips = rng.random(20_000) < 0.01
        x = 0.1 * np.where(np.cumsum(flips) % 2 == 0, 1.0, -1.0) + rng.normal(0, 0.01, 20_000)
        big = rng.random(20_000) < 0.01
        x[big] = rng.normal(0, 3, big.sum())
        failures += not validate_split(x, *blocked_split(20_000, 0.2, gap=1000)).passed
    assert failures <= 2


def test_slow_tail_lost_to_short_trajectories_warns():
    lengths = [200_000] + [1000] * 400
    x = np.concatenate(
        [
            np.sqrt(0.9) * ar1(0.5, m, seed=s) + np.sqrt(0.1) * ar1(0.995, m, seed=10_000 + s)
            for s, m in enumerate(lengths)
        ]
    )
    traj_ids = np.repeat(np.arange(len(lengths)), lengths)
    with pytest.warns(DiagnosticWarning, match="too short"):
        integrated_autocorrelation_time(x, traj_ids)


def test_short_data_message_does_not_contradict_itself():
    with pytest.warns(DiagnosticWarning) as caught:
        integrated_autocorrelation_time(ar1(SLOW, 4900, seed=0))
    text = " ".join(str(w.message) for w in caught)
    assert "more than the 2% allowed" in text
    assert re.search(r"\d\.\d%", text)


def test_sokal_block_warning_blames_the_window():
    n = 1_000_000
    x = np.sqrt(0.9) * ar1(0.5, n, seed=5) + np.sqrt(0.1) * ar1(0.995, n, seed=1005)
    with pytest.warns(DiagnosticWarning, match="window closed"):
        integrated_autocorrelation_time(x, method="sokal")


# --- Third review: problems found in the second round of fixes ---


@pytest.mark.parametrize(
    "lengths, phis",
    [([100], (0.95, 0.95, 0.95)), ([60, 60], (0.99, 0.95, 0.9))],
    ids=["100 frames", "two trajectories of 60"],
)
def test_short_continuous_data_still_gets_a_leakage_window(lengths, phis):
    # A participation-ratio cut excluded every continuous feature below about
    # 145 frames, so leaky random splits of short data passed.
    n = sum(lengths)
    x = np.column_stack(
        [np.concatenate([ar1(phi, m, seed=10 * j + t) for t, m in enumerate(lengths)])
         for j, phi in enumerate(phis)]
    )
    traj_ids = np.repeat(np.arange(len(lengths)), lengths)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)  # short data warn, as they should
        report = validate_split(x, *random_split(n, 0.2, seed=0), traj_ids=traj_ids)
    assert not report.passed and report.window > 0


def test_persistent_rare_contacts_set_a_window():
    # 20 contact flags, each on for one or two stretches of 10-19 frames in
    # 2000: rare, but strongly persistent. A random split leaks.
    rng = np.random.default_rng(0)
    n = 2000
    x = np.zeros((n, 20))
    for j in range(20):
        for _ in range(rng.integers(1, 3)):
            start = rng.integers(0, n - 20)
            x[start : start + rng.integers(10, 20), j] = 1.0
    report = validate_split(x, *random_split(n, 0.2, seed=1))
    assert not report.passed and report.window > 0


def test_independent_binary_features_with_tens_of_events_need_no_gap():
    # About 55 events each: above any rare-event cut, where the chi-squared
    # test still rejected 3-32 times too often.
    leaks = 0
    for s in range(50):
        x = (np.random.default_rng(80_000 + s).random((1000, 50)) < 0.055) * 1.0
        report = validate_split(x, *random_split(1000, 0.2, seed=s))
        leaks += report.adjacent_fraction > 0
    assert leaks <= 2


def test_level_change_inside_a_long_gap_is_reported_as_a_shift():
    # Gap frames used to be centred with the train set, so a step inside the
    # gap looked like slow correlation and a real shift passed (46 of 50).
    for seed in range(5):
        x = ar1(0.9, 20_000, seed=seed)
        train, test = blocked_split(20_000, 0.2, gap=4000)
        x[train.max() + 1 :] += 1.0
        report = validate_split(x, train, test)
        assert not report.passed
        assert "distributions of 'f0' differ" in report.reason


def test_frames_before_the_split_do_not_inflate_tau():
    # The first 2000 frames of each trajectory (an equilibration transient)
    # are left out of both sets; they must not change tau_int.
    n_traj, m, skip = 5, 20_000, 2000
    t = np.arange(m)
    x = np.concatenate(
        [ar1(0.95, m, seed=s)[:, 0] - 3.0 * np.exp(-t / 300.0) for s in range(n_traj)]
    )
    traj_ids = np.repeat(np.arange(n_traj), m)
    keep = np.tile(t >= skip, n_traj)
    rows = np.flatnonzero(keep)
    train_k, test_k = blocked_split(len(rows), 0.2, gap=88, traj_ids=traj_ids[rows])
    report = validate_split(x, rows[train_k], rows[test_k], traj_ids=traj_ids)
    assert report.tau_int[0] < 1.2 * ar1_tau_int(0.95)
    assert report.passed


def test_an_extreme_fill_trajectory_left_out_of_both_sets_changes_nothing():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=2000), np.full(300, 1e300)])
    traj_ids = np.repeat([0, 1, 2], [1000, 1000, 300])
    train, test = blocked_split(2000, 0.2, gap=0, traj_ids=traj_ids[:2000])
    x[test] += 1.0
    report = validate_split(x, train, test, traj_ids=traj_ids)
    assert not report.passed
    smooth = np.concatenate([ar1(0.9, 2000, seed=1)[:, 0], np.full(300, 1e300)])
    validate_split(smooth, *random_split(2000, 0.2, seed=0), traj_ids=traj_ids)  # no crash


def test_a_constant_extreme_test_set_fails_instead_of_crashing():
    x = ar1(0.9, 5000, seed=2)[:, 0]
    train, test = blocked_split(5000, 0.2, gap=100)
    x[test] = 1e200
    assert not validate_split(x, train, test).passed


def test_end_loss_message_names_equal_lengths_correctly():
    # 100 trajectories of exactly 2000 frames with a slow, low-variance tail.
    for seed in range(12):
        x = np.concatenate(
            [np.sqrt(0.9) * ar1(0.5, 2000, seed=1000 * seed + s)
             + np.sqrt(0.1) * ar1(0.995, 2000, seed=1000 * seed + 500 + s) for s in range(100)]
        )
        traj_ids = np.repeat(np.arange(100), 2000)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", DiagnosticWarning)
            integrated_autocorrelation_time(x, traj_ids)
        texts = [str(w.message) for w in caught if "ends of" in str(w.message)]
        if texts:
            assert "the 2000-frame trajectories" in texts[0]
            assert "next to longer ones" not in texts[0]
            return
    pytest.skip("no seed tripped the end-loss rule")


def test_blocked_split_advice_matches_the_problem():
    with pytest.raises(ValueError, match="raise test_frac") as caught:
        blocked_split(4, 0.1)
    assert "trajectory 0" not in str(caught.value)
    with pytest.raises(ValueError, match="lower test_frac or gap"):
        blocked_split(10, 0.2, gap=8)
    with pytest.raises(ValueError, match="trajectory 1"):
        blocked_split(1004, 0.1, traj_ids=np.repeat([0, 1], [1000, 4]))


def test_float_labels_are_checked_against_their_own_precision():
    labels = np.repeat(np.array([23456788, 23456789], dtype=np.float32), 500)
    with pytest.raises(ValueError, match="too large to hold exactly"):
        blocked_split(1000, 0.2, traj_ids=labels)
    small = np.repeat(np.array([0, 1], dtype=np.float16), 500)
    blocked_split(1000, 0.2, traj_ids=small)


def test_trajectories_of_different_spread_do_not_trip_the_gate():
    leaks = 0
    for s in range(30):
        rng = np.random.default_rng(90_000 + s)
        sd = np.repeat(np.tile([0.5, 2.0], 5), 100)[:, None]
        x = rng.normal(size=(1000, 50)) * sd
        traj_ids = np.repeat(np.arange(10), 100)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DiagnosticWarning)
            report = validate_split(x, *random_split(1000, 0.2, seed=s), traj_ids=traj_ids)
        leaks += report.adjacent_fraction > 0
    assert leaks <= 2


def test_docstring_states_the_end_loss_limit():
    from md_split_diagnostics.diagnostics import MIXED_LOSS_LIMIT

    assert f"{MIXED_LOSS_LIMIT:.0%}" in integrated_autocorrelation_time.__doc__


# --- Fourth review: problems found in the third round of fixes ---


def _quiet_report(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DiagnosticWarning)
        return validate_split(*args, **kwargs)


@pytest.mark.parametrize("n_traj, length", [(100, 20), (50, 20)])
def test_many_short_trajectories_of_independent_frames_need_no_gap(n_traj, length):
    # Ranks taken within each trajectory sum to a fixed value, which biased
    # every lag by about -1/(m - 1): 44% of these random splits failed.
    leaks = 0
    for s in range(30):
        x = np.random.default_rng(110_000 + s).normal(size=(n_traj * length, 50))
        traj_ids = np.repeat(np.arange(n_traj), length)
        report = _quiet_report(x, *random_split(len(x), 0.2, seed=s), traj_ids=traj_ids)
        leaks += report.adjacent_fraction > 0
    assert leaks <= 3


def test_trajectories_stuck_at_different_levels_leak():
    # Within-trajectory ranks removed the levels, so these random splits passed.
    rng = np.random.default_rng(0)
    traj_ids = np.repeat(np.arange(10), 500)
    levels = np.repeat(rng.normal(size=(10, 3)), 500, axis=0)
    x = levels + rng.normal(size=(5000, 3))
    # The levels never decay within a trajectory, which also draws a warning.
    report = _quiet_report(x, *random_split(5000, 0.2, seed=0), traj_ids=traj_ids)
    assert not report.passed and report.window > 0
    occupancy = np.repeat(rng.choice([0.02, 0.3], (10, 3)), 500, axis=0)
    flags = (rng.random(occupancy.shape) < occupancy) * 1.0
    report = _quiet_report(flags, *random_split(5000, 0.2, seed=1), traj_ids=traj_ids)
    assert not report.passed and report.window > 0


def test_strided_train_next_to_a_dense_test_set():
    # The frames skipped by the strided set were judged against the spacing of
    # the dense one, given their own means, and tau_int halved: this leaky
    # split passed, and honest ones failed the shift check.
    x = ar1(SLOW, 20_000, seed=0)
    report = validate_split(x, np.arange(0, 15_801, 100), np.arange(16_000, 20_000))
    assert not report.passed and report.tau_int[0] > 60
    failures = 0
    honest = (np.arange(0, 14_901, 100), np.arange(16_000, 20_000))
    for s in range(20):
        x = ar1(SLOW, 20_000, n_features=5, seed=500 + s)
        failures += not validate_split(x, *honest).passed
    assert failures <= 2


@pytest.mark.parametrize("chunk, buffer", [(150, 150), (100, 100), (300, 200)])
def test_buffers_between_chunks_do_not_hide_leakage(chunk, buffer):
    # Each buffer got its own mean, and that lowered tau_int by 40-90%.
    x = ar1(SLOW, 20_000, seed=1)
    labels = np.resize([0] * chunk + [-1] * buffer + [1] * chunk + [-1] * buffer, 20_000)
    report = validate_split(x, np.flatnonzero(labels == 0), np.flatnonzero(labels == 1))
    assert not report.passed
    assert report.tau_int[0] == pytest.approx(ar1_tau_int(SLOW), rel=0.25)


def test_a_transient_inside_a_long_gap_does_not_fail_an_honest_split():
    for seed in range(5):
        x = ar1(0.9, 20_000, seed=seed)[:, 0]
        x[6000:10_000] += 2.0
        train = np.r_[np.arange(6000), np.arange(10_000, 14_000)]
        assert validate_split(x, train, np.arange(15_000, 20_000)).passed


@pytest.mark.parametrize("zeros, phi", [(0.55, 0.99), (0.9, 0.995)])
def test_slow_values_of_a_feature_that_is_mostly_zero_leak(zeros, phi):
    # Only where the non-zero frames fell was tested, so these leaky splits passed.
    for s in range(3):
        rng = np.random.default_rng(s)
        values = 2.0 + ar1(phi, 4000, n_features=3, seed=10 + s)
        x = np.where(rng.random((4000, 3)) < zeros, 0.0, values)
        # 4000 frames are short for a memory of about 200 frames, which also warns.
        report = _quiet_report(x, *random_split(4000, 0.2, seed=s))
        assert not report.passed and report.window > 0


def _markov_flag(n, on, lag1, rng):
    up, down = on * (1 - lag1), (1 - on) * (1 - lag1)
    flag = np.zeros(n)
    flag[0] = rng.random() < on
    u = rng.random(n)
    for t in range(1, n):
        flag[t] = (u[t] >= down) if flag[t - 1] else (u[t] < up)
    return flag


def test_persistent_dense_contact_is_caught():
    # Events this dense are less variable than a Poisson count, so its tail
    # hid the persistence: 11 of 30 such random splits passed.
    for s in range(10):
        rng = np.random.default_rng(s)
        x = np.column_stack([_markov_flag(300, 0.5, 0.5, rng), rng.normal(size=(300, 49))])
        report = _quiet_report(x, *random_split(300, 0.2, seed=s))
        assert not report.passed and report.limiting_feature == "f0"


def test_independent_dense_binary_features_need_no_gap():
    # |z| is affine in z for two values, so adding its Ljung-Box statistic to
    # z's counted the same evidence twice (12 times too many rejections).
    leaks = 0
    for s in range(20):
        rng = np.random.default_rng(120_000 + s)
        x = (rng.random((5000, 50)) < 0.45) * 1.0
        traj_ids = np.repeat(np.arange(4), 1250)
        report = validate_split(
            x, *random_split(5000, 0.2, seed=s), traj_ids=traj_ids, gap_factor=10
        )
        leaks += report.adjacent_fraction > 0
    assert leaks <= 2


def test_alternating_feature_sets_a_window_at_100_frames():
    caught = 0
    for s in range(10):
        x = (-1.0) ** np.arange(100) + 0.3 * np.random.default_rng(s).normal(size=100)
        report = _quiet_report(x, *random_split(100, 0.2, seed=s))
        caught += not report.passed and report.window > 0
    assert caught >= 8


def test_memory_message_appears_only_when_memory_is_much_longer():
    # Noise made the ranks look "correlated for 10.5" next to tau_int = 10.5.
    for s in range(10):
        report = validate_split(ar1(0.9, 5000, seed=s), *random_split(5000, 0.2, seed=s))
        assert not report.passed and ", but" not in report.reason
        assert report.memory[0] == report.tau_int[0]


def test_tau_floor_is_documented_and_applied():
    tau = integrated_autocorrelation_time(ar1(-0.9, 10_000, seed=0))[0]
    assert tau == pytest.approx(1 / (2 * np.log10(10_000)))
    assert "1 / (2 log10 n)" in integrated_autocorrelation_time.__doc__


def test_independent_frames_in_short_trajectories_do_not_warn():
    x = np.random.default_rng(0).normal(size=(40_000, 2))
    integrated_autocorrelation_time(x, np.repeat(np.arange(2000), 20))  # a warning is an error


def test_validate_split_needs_a_feature():
    with pytest.raises(ValueError, match="no feature columns"):
        validate_split(np.zeros((10, 0)), [0, 1, 2], [8, 9])


def test_unsplittable_trajectories_get_advice_that_can_be_followed():
    with pytest.raises(ValueError, match="leave it out") as caught:
        blocked_split(101, 0.2, traj_ids=[0] * 100 + [1])
    assert "raise test_frac" not in str(caught.value)
    with pytest.raises(ValueError, match="lower gap to at most 1"):
        blocked_split(3, 0.1, gap=5)
    with pytest.raises(ValueError, match="lower gap to at most 3"):
        blocked_split(2005, 0.05, gap=10, traj_ids=np.repeat([0, 1, 2], [1000, 1000, 5]))


def test_many_trajectories_with_gaps_stay_fast():
    import time

    traj_ids = np.repeat(np.arange(5000), 100)
    x = np.random.default_rng(0).normal(size=(500_000, 2))
    split = blocked_split(500_000, 0.1, gap=55, traj_ids=traj_ids)
    start = time.perf_counter()
    validate_split(x, *split, traj_ids=traj_ids)
    assert time.perf_counter() - start < 10


# --- Fifth review: problems found in the fourth round of fixes ---


def _bursts(n, starts, length, rng):
    """Zero except bursts of `length` frames, each at its own level."""
    x = np.zeros(n)
    for start in starts:
        x[start : start + length] = 1 + rng.exponential() + 0.1 * rng.normal(size=length)
    return x


def test_bursts_with_unrelated_levels_need_only_a_short_gap():
    # The values' memory multiplied their correlation in order of events by
    # the mean spacing of events: 20 bursts of 5 frames got a memory of 229
    # frames, and this honest split failed every time.
    for s in range(10):
        rng = np.random.default_rng(s)
        x = _bursts(20_000, rng.choice(19_990, 20, replace=False), 5, rng)
        report = validate_split(x, *blocked_split(20_000, 0.2, gap=50))
        assert report.passed and report.window < 50


def test_slow_values_of_a_feature_that_is_mostly_zero_leak_on_either_path():
    # Above 5000 expected event pairs (55% zeros here) the values' persistence
    # was never measured, so this blocked split passed with a window of 16.
    for s in range(3):
        rng = np.random.default_rng(s)
        values = 2.0 + ar1(0.99, 4000, seed=300 + s)[:, 0]
        x = np.where(rng.random(4000) < 0.63, 0.0, values)
        report = _quiet_report(x, *blocked_split(4000, 0.2, gap=120))
        assert not report.passed and report.window > 120


def test_two_valued_slow_values_of_a_feature_that_is_mostly_zero_leak():
    # The value test needed three distinct values, so these leaky splits passed.
    caught = 0
    for s in range(5):
        rng = np.random.default_rng(s)
        state = np.zeros(3000, dtype=bool)
        flips = rng.random(3000) < 0.005  # a slow two-state chain, tau_int about 100
        state = np.cumsum(flips) % 2 == 1
        x = np.column_stack(
            [np.where(rng.random(3000) < 0.6, 0.0, np.where(state, 2.0, 1.0)),
             rng.normal(size=(3000, 9))]
        )
        report = _quiet_report(x, *random_split(3000, 0.2, seed=s))
        caught += not report.passed and report.limiting_feature == "f0"
    assert caught >= 4


def test_values_in_a_discarded_gap_do_not_set_the_memory():
    # The values' memory was measured over the gap frames too, so a level
    # change there failed this honest split with a window of about 1300.
    for s in range(5):
        rng = np.random.default_rng(s)
        x = np.where(rng.random(20_000) < 0.9, 0.0, 2 + rng.normal(size=20_000))
        x[6000:10_000] = np.where(x[6000:10_000] != 0, x[6000:10_000] + 2, 0.0)
        train = np.r_[np.arange(6000), np.arange(10_000, 14_000)]
        report = validate_split(x, train, np.arange(15_000, 20_000))
        assert report.window < 50


def test_ranks_get_their_own_decision_about_a_discarded_gap():
    # Spikes hide a level change in the gap from x but not from its ranks; the
    # rank estimate kept the gap and asked for a window of about 700.
    for s in range(5):
        rng = np.random.default_rng(s)
        x = ar1(0.5, 20_000, seed=200 + s)[:, 0]
        x[6000:10_000] += 1.5
        spikes = rng.random(20_000) < 0.02
        x[spikes] += 100 * rng.normal(size=spikes.sum())
        train = np.r_[np.arange(6000), np.arange(10_000, 14_000)]
        report = validate_split(x, train, np.arange(14_500, 20_000))
        assert report.window < 50


def test_rare_independent_events_do_not_inflate_the_memory():
    # 30 events with independent values got a memory of thousands of frames,
    # and the documented recipe then threw away half the training data.
    split = blocked_split(100_000, 0.2, gap=400)
    for s in range(6):
        rng = np.random.default_rng(s)
        rare = np.zeros(100_000)
        rare[rng.choice(100_000, 30, replace=False)] = 1 + rng.exponential(size=30)
        x = np.column_stack([ar1(SLOW, 100_000, seed=5)[:, 0], rare])
        assert validate_split(x, *split).memory[1] < 10


def test_events_that_avoid_each_other_are_caught_when_simulation_is_too_costly(monkeypatch):
    # With too little simulation budget, a one-sided Poisson tail gave events
    # that never fall close together p = 1.
    from md_split_diagnostics import diagnostics

    monkeypatch.setattr(diagnostics, "SIMULATION_WORK", 1e4)
    x = (np.arange(50_000) % 11 == 0) * 1.0
    report = _quiet_report(x, *random_split(50_000, 0.2, seed=0))
    assert not report.passed and report.window > 0


def test_weakly_correlated_short_data_stays_fast():
    # Permutation p-values ran every allowed draw for features that really are
    # autocorrelated: 16 s for this, against 0.2 s before.
    import time

    x = ar1(0.15, 1000, n_features=50, seed=0)
    start = time.perf_counter()
    validate_split(x, *random_split(1000, 0.2, seed=0))
    assert time.perf_counter() - start < 5
