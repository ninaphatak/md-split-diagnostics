"""Diagnostics for time-correlated per-frame features.

Shape conventions used throughout:
    x         : (n_frames, n_features) array; a 1-D array is one feature.
    traj_ids  : (n_frames,) non-decreasing int array, or None for a single
                trajectory. No lag, half, or neighbourhood may span two
                trajectories.
    returns   : per-feature arrays of shape (n_features,).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp, kstwobign

from ._checks import DiagnosticWarning, as_index_array, as_traj_ids, check_finite

__all__ = [
    "DiagnosticWarning",
    "SplitReport",
    "adjacent_fraction",
    "drift_test",
    "effective_sample_size",
    "integrated_autocorrelation_time",
    "split_test",
    "validate_split",
]


# A trajectory should be at least this many tau_int long for the estimate to
# be trusted. 50 is the rule of thumb of Sokal (1997) and of emcee.
MIN_TAUS_PER_TRAJECTORY = 50


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    elif x.ndim != 2:
        raise ValueError(f"x must be 1-D or 2-D, got shape {x.shape}")
    check_finite(x)
    return x


def _pooled_autocovariance(x: np.ndarray, traj_ids: np.ndarray) -> np.ndarray:
    """Autocovariance per lag and feature, summed within trajectories.

    Returns an array of shape ``(longest_trajectory, n_features)``. Products
    are only formed between frames of the same trajectory; the sum at every
    lag is divided by the total number of frames (the usual biased
    estimator, which keeps the noisy long lags small).
    """
    n_frames, n_features = x.shape
    centered = x - x.mean(axis=0)
    segments = [centered[traj_ids == t] for t in np.unique(traj_ids)]
    acov = np.zeros((max(len(s) for s in segments), n_features))
    for seg in segments:
        m = len(seg)
        nfft = 1 << (2 * m - 1).bit_length()  # zero-pad so lags do not wrap
        spectrum = np.fft.rfft(seg, n=nfft, axis=0)
        acov[:m] += np.fft.irfft(spectrum * spectrum.conj(), n=nfft, axis=0)[:m]
    return acov / n_frames


def _cross_correlate(a: np.ndarray, b: np.ndarray, n_lags: int) -> np.ndarray:
    """sum_t a[t] * b[t + k] for k = 0 .. n_lags - 1, along axis 0, via FFT."""
    nfft = 1 << (2 * len(a) - 1).bit_length()  # zero-pad so lags do not wrap
    spectrum = np.fft.rfft(a, n=nfft, axis=0).conj() * np.fft.rfft(b, n=nfft, axis=0)
    return np.fft.irfft(spectrum, n=nfft, axis=0)[:n_lags]


def _within_set_autocovariance(
    x: np.ndarray, traj_ids: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    """Autocovariance using only pairs of frames from the same set.

    ``groups`` labels each frame 0 (train), 1 (test) or -1 (unused, e.g. a
    gap). Each set is centred on its own mean, and only pairs inside one set
    and one trajectory count, each lag averaged over the pairs available.
    A mean shift between train and test therefore cannot masquerade as slow
    correlation, while trajectories at different levels within a set still
    show up as slow. Lags with fewer than a quarter of the lag-0 pairs are
    dropped, since their average is too noisy. (A random split keeps at least
    half of the pairs at every lag, so it is never cut short.)
    """
    n_features = x.shape[1]
    longest = _longest_run(traj_ids)
    total = np.zeros((longest, n_features))
    pairs = np.zeros(longest)
    for g in (0, 1):
        in_set = groups == g
        mean = x[in_set].mean(axis=0)
        for t in np.unique(traj_ids[in_set]):
            rows = traj_ids == t
            mask = in_set[rows].astype(float)
            y = (x[rows] - mean) * mask[:, None]
            m = len(y)
            total[:m] += _cross_correlate(y, y, m)
            pairs[:m] += _cross_correlate(mask, mask, m)
    usable = np.flatnonzero(np.round(pairs) < 0.25 * pairs[0])
    n_lags = int(usable[0]) if usable.size else longest
    return total[:n_lags] / np.maximum(np.round(pairs[:n_lags]), 1)[:, None]


def _geyer_tau(rho: np.ndarray) -> tuple[float, bool]:
    """Geyer's initial monotone sequence estimate of tau_int from rho(0..).

    Pairs Gamma_m = rho(2m) + rho(2m+1) are positive and decreasing for a
    reversible process; the sum stops at the first non-positive pair, and
    later pairs are capped by earlier ones. Returns (tau, truncated), where
    truncated is False if no pair ever turned non-positive.
    """
    m = len(rho) // 2
    if m == 0:
        return 0.5, False
    gamma = rho[0 : 2 * m : 2] + rho[1 : 2 * m : 2]
    nonpositive = np.flatnonzero(gamma <= 0)
    stop = int(nonpositive[0]) if nonpositive.size else m
    gamma = np.minimum.accumulate(gamma[:stop])
    # 1/2 + sum_{k>=1} rho(k) = sum_{k>=0} rho(k) - 1/2
    return float(gamma.sum() - 0.5), bool(nonpositive.size)


def _sokal_tau(rho: np.ndarray, c: float) -> tuple[float, bool]:
    """Sokal's self-consistent window: the smallest M with M >= c * tau_int(M)."""
    running = np.cumsum(rho) - 0.5  # running[M] = 1/2 + sum_{k=1..M} rho(k)
    ok = np.arange(len(rho)) >= c * running
    window = int(np.argmax(ok)) if ok.any() else len(rho) - 1
    return float(running[window]), bool(ok.any())


def integrated_autocorrelation_time(
    x: np.ndarray,
    traj_ids: np.ndarray | None = None,
    method: str = "geyer",
    c: float = 5.0,
) -> np.ndarray:
    """Integrated autocorrelation time per feature, in frames.

    Uses the convention tau_int = 1/2 + sum_{k>=1} rho(k), so an
    uncorrelated series has tau_int = 0.5 and the variance of the mean is
    var(x) * 2 * tau_int / n. (emcee and pymbar report 1 + 2 sum rho(k),
    which is twice this.)

    The sum over lags has to be cut off, because rho(k) at long lags is
    mostly noise. Two rules are offered:

    ``"geyer"`` (default)
        Geyer's initial monotone sequence estimator (Geyer 1992): sum pairs
        rho(2m) + rho(2m+1) until the first non-positive pair, forcing the
        pairs to decrease. It keeps summing while the autocorrelation is
        still positive, so a slow process that carries only a small part of
        the variance is not cut off. This is the usual situation in MD, where
        fast vibrations sit on top of slow conformational changes.
    ``"sokal"``
        Sokal's automatic window (Sokal 1997): the smallest M with
        M >= c * tau_int(M). Also used by emcee. It works well for a single
        time scale but can stop far too early when a fast process dominates
        the variance; see docs/validation.md.

    With several trajectories, rho(k) is estimated within each trajectory
    and the estimates are combined before truncation. Every trajectory is
    centred on the mean of the whole data set, so trajectories that sit at
    different levels show up as a long correlation time rather than being
    hidden.

    The estimate is only trustworthy when each trajectory is much longer
    than tau_int (a common rule of thumb is 50 times longer). A process
    slower than the trajectory cannot be detected at all.

    Parameters
    ----------
    x : (n_frames,) or (n_frames, n_features) array
    traj_ids : (n_frames,) int array or None
    method : {"geyer", "sokal"}
    c : float
        Window constant for ``method="sokal"``; 5 is Sokal's usual choice.

    Returns
    -------
    tau : (n_features,) float array
        NaN for a feature that never varies.

    Warns
    -----
    DiagnosticWarning
        If a feature never varies, or if the longest trajectory is shorter
        than 50 tau_int, in which case the estimate is probably too small.
    """
    x = _as_2d(x)
    if x.shape[0] < 2:
        raise ValueError("need at least 2 frames to estimate an autocorrelation time")
    if method not in ("geyer", "sokal"):
        raise ValueError(f"method must be 'geyer' or 'sokal', got {method!r}")
    if c <= 0:
        raise ValueError(f"c must be positive, got {c}")
    traj_ids = as_traj_ids(traj_ids, x.shape[0])

    acov = _pooled_autocovariance(x, traj_ids)
    return _tau_from_acov(acov, _longest_run(traj_ids), x, method, c)


def _longest_run(traj_ids: np.ndarray) -> int:
    return int(np.max(np.unique(traj_ids, return_counts=True)[1]))


def _tau_from_acov(
    acov: np.ndarray,
    longest: int,
    x: np.ndarray,
    method: str = "geyer",
    c: float = 5.0,
    warn_constant: bool = True,
) -> np.ndarray:
    """tau_int per feature from an autocovariance array; warns if unreliable."""
    tau = np.full(acov.shape[1], np.nan)
    no_window = np.zeros(acov.shape[1], dtype=bool)
    for j in range(acov.shape[1]):
        if acov[0, j] <= 1e-12 * max(np.mean(x[:, j] ** 2), np.finfo(float).tiny):
            continue
        rho = acov[:, j] / acov[0, j]
        if method == "geyer":
            tau[j], found = _geyer_tau(rho)
        else:
            tau[j], found = _sokal_tau(rho, c)
        no_window[j] = not found

    constant = np.flatnonzero(np.isnan(tau))
    if constant.size and warn_constant:
        warnings.warn(
            f"feature column(s) {constant.tolist()[:10]} never vary; their tau_int is NaN "
            "and they are ignored by validate_split",
            DiagnosticWarning,
            stacklevel=3,
        )
    too_short = np.flatnonzero(no_window | (longest < MIN_TAUS_PER_TRAJECTORY * tau))
    if too_short.size:
        worst = too_short[np.nanargmax(tau[too_short])]
        warnings.warn(
            f"the longest trajectory has {longest} frames, but feature column {worst} has "
            f"tau_int ~ {tau[worst]:.1f} frames; trajectories shorter than "
            f"{MIN_TAUS_PER_TRAJECTORY} tau_int give estimates that are probably too small "
            f"(feature column(s) {too_short.tolist()[:10]} affected). Treat tau_int as a "
            "lower bound, or use longer trajectories.",
            DiagnosticWarning,
            stacklevel=3,
        )
    return tau


def effective_sample_size(
    x: np.ndarray,
    traj_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Effective number of independent samples per feature: n / (2 * tau_int).

    tau_int is floored at 0.5 (its value for uncorrelated data), so the
    result never exceeds the number of frames.

    Returns
    -------
    ess : (n_features,) float array
        NaN for a feature that never varies.
    """
    x = _as_2d(x)
    tau = integrated_autocorrelation_time(x, traj_ids)
    return x.shape[0] / (2.0 * np.maximum(tau, 0.5))


def drift_test(
    x: np.ndarray,
    traj_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sample KS test between the first and second half of each feature.

    With several trajectories, each trajectory is split at its own midpoint,
    and the pooled first halves are compared with the pooled second halves.

    The p-values treat frames as independent, so on correlated data they
    are too small; compare the statistics between features rather than
    reading the p-values literally.

    Returns
    -------
    statistic : (n_features,) float array
    pvalue : (n_features,) float array
    """
    x = _as_2d(x)
    traj_ids = as_traj_ids(traj_ids, x.shape[0])

    first_idx = []
    second_idx = []
    for trajectory in np.unique(traj_ids):
        rows = np.flatnonzero(traj_ids == trajectory)
        half = len(rows) // 2
        first_idx.append(rows[:half])
        second_idx.append(rows[half:])
    first_idx = np.concatenate(first_idx)
    second_idx = np.concatenate(second_idx)

    statistic = np.empty(x.shape[1], dtype=float)
    pvalue = np.empty(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        statistic[j], pvalue[j] = ks_2samp(x[first_idx, j], x[second_idx, j])

    return statistic, pvalue


def adjacent_fraction(
    n_frames: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    traj_ids: np.ndarray | None = None,
    window: int = 1,
) -> float:
    """Fraction of test frames that have a train frame within ``window`` frames.

    Neighbours are only counted inside the same trajectory, so frames on
    either side of a trajectory boundary are not adjacent. A random
    frame-level split gives a value near 1 (leaky); a blocked split with
    ``gap >= window`` gives 0.

    Parameters
    ----------
    n_frames : int
        Total number of frames (rows of x).
    train_idx, test_idx : int arrays
        Frame indices of the train and test sets.
    traj_ids : (n_frames,) int array or None
        Trajectory label per frame; None means a single trajectory.
    window : int
        How many frames before and after each test frame to check.

    Returns
    -------
    float in [0, 1]; 0.0 if there are no test frames.
    """
    traj_ids = as_traj_ids(traj_ids, n_frames)
    train_idx = as_index_array(train_idx, n_frames, "train_idx")
    test_idx = as_index_array(test_idx, n_frames, "test_idx")
    window = int(window)
    if window < 0:
        raise ValueError(f"window must be >= 0, got {window}")

    if test_idx.size == 0:
        return 0.0

    is_train = np.zeros(n_frames, dtype=bool)
    is_train[train_idx] = True

    has_train_neighbor = np.zeros(len(test_idx), dtype=bool)
    for s in range(1, window + 1):
        for shift in (s, -s):
            nb = test_idx + shift
            valid = (nb >= 0) & (nb < n_frames)
            is_train_neighbor = is_train[nb[valid]]
            same = traj_ids[nb[valid]] == traj_ids[test_idx[valid]]
            has_train_neighbor[valid] |= is_train_neighbor & same

    return float(np.mean(has_train_neighbor))


def split_test(
    x: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    traj_ids: np.ndarray | None = None,
    window: int = 1,
) -> dict:
    """Compare the train and test distributions, and measure temporal adjacency.

    The KS p-values treat frames as independent, so on correlated data they
    are too small. ``validate_split`` corrects them for the correlation time.

    Returns
    -------
    dict with keys
        "ks_statistic" : (n_features,) array
        "ks_pvalue"    : (n_features,) array
        "adjacent_fraction" : float, fraction of test frames with at least
            one train frame within ``window`` frames in the same trajectory.
    """
    x = _as_2d(x)
    train_idx = as_index_array(train_idx, len(x), "train_idx")
    test_idx = as_index_array(test_idx, len(x), "test_idx")
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("train_idx and test_idx must both be non-empty")

    statistic = np.empty(x.shape[1])
    pvalue = np.empty(x.shape[1])
    for j in range(x.shape[1]):
        statistic[j], pvalue[j] = ks_2samp(x[train_idx, j], x[test_idx, j])

    return {
        "ks_statistic": statistic,
        "ks_pvalue": pvalue,
        "adjacent_fraction": adjacent_fraction(
            len(x), train_idx, test_idx, traj_ids, window
        ),
    }


def _percent(fraction: float) -> str:
    """Format a fraction so that a small non-zero value never reads as 0.0%."""
    if 0 < fraction < 0.001:
        return "<0.1%"
    if 0.999 < fraction < 1:
        return ">99.9%"
    return f"{fraction:.1%}"


@dataclass(frozen=True)
class SplitReport:
    """Outcome of ``validate_split``.

    Attributes
    ----------
    passed : bool
        True if the split passed every check.
    limiting_feature : str or None
        The feature behind the first failed check; None if the split passed.
    reason : str
        One sentence per failed check, or a short note that the split passed.
    feature_names : list of str
    tau_int : (n_features,) array
        Integrated autocorrelation time per feature, in frames.
    window : int
        Frames either side of a test frame that must hold no train frame.
    adjacent_fraction : float
        Fraction of test frames with a train frame inside ``window``.
    ks_statistic : (n_features,) array
        KS distance between the train and test distributions.
    ks_pvalue : (n_features,) array
        KS p-value computed from effective, not raw, sample sizes.
    alpha : float
        Significance level, shared across features (Bonferroni).
    """

    passed: bool
    limiting_feature: str | None
    reason: str
    feature_names: list[str]
    tau_int: np.ndarray
    window: int
    adjacent_fraction: float
    ks_statistic: np.ndarray
    ks_pvalue: np.ndarray
    alpha: float

    def __str__(self) -> str:
        width = max(len(name) for name in self.feature_names + ["feature"])
        lines = [
            f"Split {'PASSED' if self.passed else 'FAILED'}: {self.reason}",
            f"  leakage: {_percent(self.adjacent_fraction)} of test frames have a train "
            f"frame within {self.window} frame(s)",
            f"  {'feature':<{width}}  {'tau_int':>10}  {'KS stat':>8}  {'KS p':>9}",
        ]
        for name, tau, stat, p in zip(
            self.feature_names, self.tau_int, self.ks_statistic, self.ks_pvalue, strict=True
        ):
            lines.append(f"  {name:<{width}}  {tau:>10.1f}  {stat:>8.3f}  {p:>9.2g}")
        return "\n".join(lines)


def validate_split(
    x: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    traj_ids: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    gap_factor: float = 3.0,
    alpha: float = 0.05,
) -> SplitReport:
    """Combine the diagnostics into a pass/fail ``SplitReport``.

    The report names the limiting feature and gives the reason it failed.
    Two checks are made:

    Leakage
        No test frame may have a train frame within ``window`` frames in the
        same trajectory, where ``window = round(gap_factor * (tau - 1/2))``
        and tau is the largest tau_int over the features. ``tau - 1/2`` is
        the summed autocorrelation, which is 0 for uncorrelated data, so
        independent frames need no gap at all. The limiting feature is the
        slowest one.

    Distribution shift
        The train and test distributions of every feature are compared with
        a two-sample KS test. Frames are correlated, so the p-value uses
        effective sample sizes ``n / (2 * tau_int)`` in place of the raw
        frame counts. The split fails if any p-value is below
        ``alpha / n_features``. The limiting feature is the one with the
        smallest p-value.

    tau_int is estimated with Geyer's estimator from pairs of frames that
    lie in the same set (both train or both test), each set centred on its
    own mean. A shift between train and test therefore shows up as a shift,
    not as a long correlation time that would hide it.

    Parameters
    ----------
    x : (n_frames,) or (n_frames, n_features) array
    train_idx, test_idx : int arrays
        Frame indices of the train and test sets; they must not overlap.
    traj_ids : (n_frames,) int array or None
    feature_names : list of str or None
        Defaults to ``f0, f1, ...``.
    gap_factor : float
        Required train/test separation in units of the correlation time.
    alpha : float
        Significance level for the distribution-shift check.

    Returns
    -------
    SplitReport
    """
    x = _as_2d(x)
    n_frames, n_features = x.shape
    train_idx = as_index_array(train_idx, n_frames, "train_idx")
    test_idx = as_index_array(test_idx, n_frames, "test_idx")
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("train_idx and test_idx must both be non-empty")
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("train_idx and test_idx overlap")
    if feature_names is None:
        feature_names = [f"f{j}" for j in range(n_features)]
    feature_names = list(feature_names)
    if len(feature_names) != n_features:
        raise ValueError(
            f"got {len(feature_names)} feature names for {n_features} features"
        )

    traj_ids = as_traj_ids(traj_ids, n_frames)
    groups = np.full(n_frames, -1)
    groups[train_idx] = 0
    groups[test_idx] = 1
    acov = _within_set_autocovariance(x, traj_ids, groups)
    tau = _tau_from_acov(acov, _longest_run(traj_ids), x, warn_constant=False)
    used = np.concatenate([train_idx, test_idx])
    varying = np.ptp(x[used], axis=0) > 0
    constant = np.flatnonzero(~varying)
    if constant.size:
        warnings.warn(
            f"feature(s) {[feature_names[j] for j in constant[:10]]} never vary; "
            "they are ignored",
            DiagnosticWarning,
            stacklevel=2,
        )
    # A feature that is constant within train and within test but differs
    # between them (say 0 in train, 1 in test) has no within-set correlation
    # to measure; treat its frames as independent so the shift check sees it.
    tau[varying & np.isnan(tau)] = 0.5
    tau[~varying] = np.nan
    failures = []
    limiting = None

    # Leakage: are test frames separated from train frames by the correlation time?
    window = 0
    slowest = None
    if varying.any():
        slowest = int(np.nanargmax(tau))
        window = max(int(round(gap_factor * (tau[slowest] - 0.5))), 0)
    adjacent = adjacent_fraction(n_frames, train_idx, test_idx, traj_ids, window)
    if adjacent > 0:
        limiting = feature_names[slowest]
        failures.append(
            f"{_percent(adjacent)} of test frames have a train frame within {window} "
            f"frame(s), which is {gap_factor:g} correlation times of "
            f"'{limiting}' (tau_int = {tau[slowest]:.1f} frames)"
        )

    # Distribution shift: KS test with effective sample sizes.
    statistic = np.zeros(n_features)
    pvalue = np.ones(n_features)
    for j in np.flatnonzero(varying):
        statistic[j] = ks_2samp(x[train_idx, j], x[test_idx, j]).statistic
        inefficiency = 2.0 * max(tau[j], 0.5)
        n_train = train_idx.size / inefficiency
        n_test = test_idx.size / inefficiency
        scale = np.sqrt(n_train * n_test / (n_train + n_test))
        pvalue[j] = kstwobign.sf(statistic[j] * scale)
    worst = int(np.argmin(pvalue))
    threshold = alpha / n_features
    if pvalue[worst] < threshold:
        if limiting is None:
            limiting = feature_names[worst]
        failures.append(
            f"train and test distributions of '{feature_names[worst]}' differ "
            f"(KS statistic = {statistic[worst]:.3f}, p = {pvalue[worst]:.2g} "
            f"< {threshold:.2g})"
        )

    return SplitReport(
        passed=not failures,
        limiting_feature=limiting,
        reason="; ".join(failures) if failures else "no leakage or distribution shift found",
        feature_names=feature_names,
        tau_int=tau,
        window=window,
        adjacent_fraction=adjacent,
        ks_statistic=statistic,
        ks_pvalue=pvalue,
        alpha=alpha,
    )
