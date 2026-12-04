"""Diagnostics for time-correlated per-frame features.

Shape conventions used throughout:
    x         : (n_frames, n_features) array; a 1-D array is one feature.
    traj_ids  : (n_frames,) int array, or None for a single trajectory. Each
                trajectory's frames are contiguous and in time order. No lag,
                half, or neighbourhood may span two trajectories.
    returns   : per-feature arrays of shape (n_features,).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, ks_2samp, kstwobign, norm, rankdata

from ._checks import (
    DiagnosticWarning,
    as_index_array,
    as_traj_ids,
    check_finite,
    list_some,
    runs,
)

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


# Our rule of thumb for a trustworthy tau_int: a trajectory at least 50 tau_int
# long. In general, a feature is flagged when more than 1/50 of the frames lie
# within one tau_int of the start of their trajectory; for a single trajectory
# that is exactly "shorter than 50 tau_int", and it also catches many short
# trajectories next to a long one, which bias the pooled estimate low. emcee's
# default check is stricter: 50 of its own tau, which is 100 tau_int in this
# package's convention.
MIN_TAUS_PER_TRAJECTORY = 50

# A block average is trusted when its blocks are at least this many tau_int long.
MIN_BLOCK_TAUS = 10

# Share of tau_int that short trajectories next to long ones may cost before a
# warning. Noise at long lags reaches about 2.5% even for equal lengths; real
# losses from mixed lengths in the tests were 10% or more.
MIXED_LOSS_LIMIT = 0.05

# Block-averaging cross-check: at least this many blocks, and the block
# estimate must exceed the autocorrelation sum by this factor to replace it.
MIN_BLOCKS = 64
BLOCK_RATIO = 2.0

# Geyer's monotone step is dropped when the sum without it is this much larger.
UNCAP_RATIO = 1.25

# Number of lags in the Ljung-Box test that decides whether a feature is
# autocorrelated at all before it may set a leakage window.
LJUNG_BOX_LAGS = 10

# A feature whose variance is carried by fewer frames than this (its
# participation ratio) cannot be tested for autocorrelation reliably.
MIN_PARTICIPATION = 50

# Quantiles at which the shift check also sizes the KS test by indicators.
INDICATOR_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

# Group label of frames in neither the train nor the test set.
UNUSED = 2


def _as_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    elif x.ndim != 2:
        raise ValueError(f"x must be 1-D or 2-D, got shape {x.shape}")
    check_finite(x)
    return x


def _autocorrelate(a: np.ndarray, n_lags: int) -> np.ndarray:
    """sum_t a[t] * a[t + k] for k = 0 .. n_lags - 1, along axis 0, with one FFT."""
    nfft = 1 << (2 * len(a) - 1).bit_length()  # zero-pad so lags do not wrap
    spectrum = np.fft.rfft(a, n=nfft, axis=0)
    return np.fft.irfft(spectrum.real**2 + spectrum.imag**2, n=nfft, axis=0)[:n_lags]


def _centre(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Scale each column to at most 1 in size, then subtract each frame's group mean.

    Every quantity computed from the result is a ratio to the variance, so the
    scaling changes nothing except that very large or very small values cannot
    overflow or underflow. The group's first frame is subtracted before the
    mean is taken, so a column that is constant within a group becomes
    exactly zero there, and a large offset does not cost precision.
    """
    scale = np.max(np.abs(x), axis=0)
    scale[scale == 0] = 1.0
    x = x / scale
    out = np.empty_like(x)
    for g in np.unique(groups):
        sel = groups == g
        block = x[sel]
        block = block - block[0]
        out[sel] = block - block.mean(axis=0)
    return out


def _pairs_per_lag(lengths: np.ndarray, n_lags: int) -> np.ndarray:
    """Number of pairs of frames k apart inside one trajectory, k = 0 .. n_lags - 1."""
    pairs = np.zeros(n_lags)
    for m in lengths:
        top = min(int(m), n_lags)
        pairs[:top] += m - np.arange(top)
    return pairs


def _autocovariance(
    centred: np.ndarray, segments: list[slice]
) -> tuple[np.ndarray, np.ndarray]:
    """Autocovariance per lag and feature, from pairs inside one trajectory.

    Returns ``(acov, pairs)``, of shapes ``(longest_trajectory, n_features)``
    and ``(longest_trajectory,)``, where ``pairs`` counts the pairs of frames
    at each lag. The sum at every lag is divided by the total number of frames
    (the usual biased estimator). Dividing by the pairs at each lag instead
    removes the shrinkage of long lags that only long trajectories reach, but
    lets the noisiest lags through to the truncation rule, which keeps positive
    noise: with very unequal trajectory lengths that gave estimates 30% too
    high, silently, where this choice gives them too low and warns.
    """
    lengths = np.array([s.stop - s.start for s in segments])
    longest = int(lengths.max())
    acov = np.zeros((longest, centred.shape[1]))
    for s in segments:
        m = s.stop - s.start
        acov[:m] += _autocorrelate(centred[s], m)
    return acov / len(centred), _pairs_per_lag(lengths, longest)


def _geyer_tau(rho: np.ndarray, n: int | None = None) -> tuple[float, bool, int, bool]:
    """Geyer's initial monotone sequence estimate of tau_int from rho(0..).

    Pairs Gamma_m = rho(2m) + rho(2m+1) are positive and decreasing for a
    reversible process; the sum stops at the first non-positive pair, and
    later pairs are capped by earlier ones (the monotone step). When the
    pairs dip and then recover, as an oscillating autocorrelation that stays
    positive does, the cap discards a real slow tail. So the uncapped
    (initial positive sequence) sum is returned instead when it is more than
    UNCAP_RATIO times the capped one and some pair rises above the running
    minimum by more than 4 standard errors, so that noise alone does not
    trigger it. The standard error comes from Bartlett's formula,
    var(rho_k) ~ (1 + 2 sum rho^2) / n, with n the number of frames.

    Returns (tau, truncated, last_lag, uncapped): truncated is False if no
    pair ever turned non-positive, last_lag is the largest lag in the sum,
    and uncapped says whether the monotone step was dropped.
    """
    m = len(rho) // 2
    if m == 0:
        return 0.5, False, 0, False
    gamma = rho[0 : 2 * m : 2] + rho[1 : 2 * m : 2]
    nonpositive = np.flatnonzero(gamma <= 0)
    stop = int(nonpositive[0]) if nonpositive.size else m
    # 1/2 + sum_{k>=1} rho(k) = sum_{k>=0} rho(k) - 1/2
    running_min = np.minimum.accumulate(gamma[:stop])
    capped = float(running_min.sum() - 0.5)
    uncapped = float(gamma[:stop].sum() - 0.5)
    last_lag = max(2 * stop - 1, 0)
    if n and stop > 1 and uncapped > UNCAP_RATIO * max(capped, 0.5):
        var_rho = (1.0 + 2.0 * np.sum(rho[1 : last_lag + 1] ** 2)) / n
        # A pair's error is about twice rho's (its two terms err together), and
        # a rise compares two pairs, so its standard error is about sqrt(8 var).
        rise = float(np.max(gamma[:stop] - running_min))
        if rise > 4.0 * np.sqrt(8.0 * var_rho):
            return uncapped, bool(nonpositive.size), last_lag, True
    return capped, bool(nonpositive.size), last_lag, False


def _sokal_tau(rho: np.ndarray, c: float) -> tuple[float, bool, int, bool]:
    """Sokal's self-consistent window: the smallest M with M >= c * tau_int(M)."""
    running = np.cumsum(rho) - 0.5  # running[M] = 1/2 + sum_{k=1..M} rho(k)
    ok = np.arange(len(rho)) >= c * running
    window = int(np.argmax(ok)) if ok.any() else len(rho) - 1
    return float(running[window]), bool(ok.any()), window, False


def _block_tau(centred: np.ndarray, segments: list[slice]) -> tuple[np.ndarray | None, int]:
    """tau_int from the variance of block means (Flyvbjerg and Petersen 1989).

    Uses the largest power-of-two block length b that still gives at least
    MIN_BLOCKS whole blocks inside trajectories:
    tau_int ~ b * mean(block mean^2) / (2 * mean square of the frames in whole blocks).
    Normalising by the frames that form the blocks, not by all frames, keeps
    trajectories of different amplitude from distorting the ratio.
    Returns (None, 0) when there is too little data.
    """
    lengths = np.array([s.stop - s.start for s in segments])
    b = 1 << int(np.log2(lengths.max()))
    while b >= 2 and np.sum(lengths // b) < MIN_BLOCKS:
        b //= 2
    if b < 2:
        return None, 0
    means = []
    square = np.zeros(centred.shape[1])
    count = 0
    for s in segments:
        k = (s.stop - s.start) // b
        if k:
            blocks = centred[s][: k * b]
            means.append(blocks.reshape(k, b, -1).mean(axis=1))
            square += (blocks**2).sum(axis=0)
            count += k * b
    means = np.concatenate(means)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = b * np.mean(means**2, axis=0) / (2.0 * square / count)
    return tau, b


@dataclass
class _TauEstimate:
    tau: np.ndarray  # final tau_int per feature, NaN where the centred feature is all zero
    acov: np.ndarray  # (lags, n_features) autocovariance of the centred data
    pairs: np.ndarray  # number of pairs of frames at each lag
    last_lag: np.ndarray  # largest lag in the truncated sum, per feature
    truncated: np.ndarray  # False where the sum never reached noise
    uncapped: np.ndarray  # True where Geyer's monotone step was dropped
    from_blocks: np.ndarray  # True where the block-average value replaced the sum
    tau_sum: np.ndarray  # the truncated-sum estimate before any replacement
    block_size: int
    lengths: np.ndarray  # trajectory lengths
    zero: np.ndarray  # True where the centred feature is exactly zero
    method: str


def _estimate_tau(
    x: np.ndarray,
    traj_ids: np.ndarray,
    groups: np.ndarray | None = None,
    method: str = "geyer",
    c: float = 5.0,
    check_blocks: bool = True,
) -> _TauEstimate:
    """Estimate tau_int per feature; see integrated_autocorrelation_time."""
    if groups is None:
        groups = np.zeros(len(x), dtype=int)
    segments = runs(traj_ids)
    lengths = np.array([s.stop - s.start for s in segments])
    centred = _centre(x, groups)
    zero = ~np.any(centred != 0, axis=0)
    acov, pairs = _autocovariance(centred, segments)

    n_features = x.shape[1]
    tau_sum = np.full(n_features, np.nan)
    last_lag = np.zeros(n_features, dtype=int)
    truncated = np.ones(n_features, dtype=bool)
    uncapped = np.zeros(n_features, dtype=bool)
    for j in np.flatnonzero(~zero):
        rho = acov[:, j] / acov[0, j]
        if method == "geyer":
            tau_sum[j], truncated[j], last_lag[j], uncapped[j] = _geyer_tau(rho, len(x))
        else:
            tau_sum[j], truncated[j], last_lag[j], uncapped[j] = _sokal_tau(rho, c)

    tau_blocks, block_size = _block_tau(centred, segments) if check_blocks else (None, 0)
    from_blocks = np.zeros(n_features, dtype=bool)
    if tau_blocks is not None:
        from_blocks = ~zero & (tau_blocks > BLOCK_RATIO * np.maximum(tau_sum, 0.5))
    tau = np.where(from_blocks, tau_blocks if tau_blocks is not None else 0.0, tau_sum)
    # tau_int of a stationary process is never negative; estimates can be.
    tau = np.where(zero, np.nan, np.maximum(tau, 0.0))
    return _TauEstimate(
        tau=tau,
        acov=acov,
        pairs=pairs,
        last_lag=last_lag,
        truncated=truncated,
        uncapped=uncapped & ~from_blocks,
        from_blocks=from_blocks,
        tau_sum=tau_sum,
        block_size=block_size,
        lengths=lengths,
        zero=zero,
        method=method,
    )


def _warn_unreliable(est: _TauEstimate, names: list[str], stacklevel: int) -> None:
    """Emit DiagnosticWarnings for replaced estimates and too-short trajectories."""
    stacklevel += 1
    if est.from_blocks.any():
        cols = np.flatnonzero(est.from_blocks)
        details = ", ".join(
            f"{names[j]}: {est.tau_sum[j]:.1f} (sum stopped at lag {est.last_lag[j]}) -> "
            f"{est.tau[j]:.1f}"
            for j in cols[:10]
        )
        if est.method == "sokal":
            cause = (
                "Sokal's window closed before the correlation had decayed. This usually "
                "means a fast motion carries most of the variance and the window closed "
                "before a slow component was summed; method='geyer' avoids this. An "
                "oscillating autocorrelation can also cause it."
            )
        else:
            cause = (
                "Geyer's sum stopped at the first non-positive pair of autocorrelations. "
                "This happens when the autocorrelation oscillates, for example when frames "
                "resolve vibrations."
            )
        warnings.warn(
            f"for feature(s) {list_some(names[j] for j in cols)}, averaging over blocks of "
            f"{est.block_size} frames gives a tau_int more than {BLOCK_RATIO:g} times the "
            f"autocorrelation sum ({details}). {cause} The block-average value is used.",
            DiagnosticWarning,
            stacklevel=stacklevel,
        )
    if est.uncapped.any():
        cols = np.flatnonzero(est.uncapped)
        warnings.warn(
            f"for feature(s) {list_some(names[j] for j in cols)}, the autocorrelation dips "
            "and recovers while staying positive, as an oscillating one does, so Geyer's "
            "monotone step would have cut its slow tail. The sum without that step is used.",
            DiagnosticWarning,
            stacklevel=stacklevel,
        )
    reasons = _unreliable_reasons(est)
    if reasons:
        cols = list(reasons)
        worst = cols[int(np.argmax(np.nan_to_num(est.tau[cols], nan=-1.0)))]
        warnings.warn(
            f"the trajectories are too short to estimate tau_int reliably for feature(s) "
            f"{list_some(names[j] for j in cols)}. For {names[worst]}, tau_int ~ "
            f"{est.tau[worst]:.1f} frames, but {reasons[worst]}. Treat tau_int as a lower "
            "bound, or use longer trajectories.",
            DiagnosticWarning,
            stacklevel=stacklevel,
        )


def _unreliable_reasons(est: _TauEstimate) -> dict[int, str]:
    """Why each feature's tau_int cannot be trusted, if it cannot.

    Two tests measure what the trajectory ends cost the sum. First, the share
    of frames within one tau_int of the start of their trajectory,
    sum_i min(m_i, tau) / n, must not exceed 1/50; for one trajectory that is
    the rule that it be at least 50 tau_int long. Second, short trajectories
    next to long ones shrink the long lags they cannot reach: each lag k of
    the estimator is divided by all n frames, but short trajectories supply
    fewer pairs than one trajectory of n frames would, so the sum loses about
    sum_k rho(k) ((n - k) / pairs_k - 1) over the lags summed. That loss must
    not exceed MIXED_LOSS_LIMIT of tau_int. It is zero for one trajectory, so
    noise at long lags cannot trip it there, and it catches slow tails of any
    shape that the sum reached.
    """
    reasons = {}
    n = est.lengths.sum()
    limit = 1.0 / MIN_TAUS_PER_TRAJECTORY
    for j in np.flatnonzero(~est.zero):
        tau = est.tau[j]
        if est.from_blocks[j]:
            if est.block_size < MIN_BLOCK_TAUS * tau:
                reasons[j] = (
                    f"the block average used blocks of only {est.block_size} frames, "
                    f"fewer than {MIN_BLOCK_TAUS} tau_int"
                )
            continue
        if not est.truncated[j]:
            reasons[j] = "its autocorrelation had not decayed to noise within the trajectories"
            continue
        near_start = float(np.minimum(est.lengths, tau).sum() / n)
        if near_start > limit:
            reasons[j] = (
                f"{near_start:.1%} of the frames lie within one tau_int of the start of their "
                f"trajectory, more than the {limit:.0%} allowed (for one trajectory, that "
                f"means it is shorter than {MIN_TAUS_PER_TRAJECTORY} tau_int)"
            )
            continue
        k = int(est.last_lag[j])
        if k < 1 or tau <= 0:
            continue
        lags = np.arange(1, k + 1)
        weights = np.clip((n - lags) / est.pairs[1 : k + 1] - 1.0, 0.0, None)
        rho = est.acov[1 : k + 1, j] / est.acov[0, j]
        lost = float(np.dot(rho, weights))
        if lost > MIXED_LOSS_LIMIT * tau:
            reasons[j] = (
                f"short trajectories next to longer ones cost an estimated {lost / tau:.1%} "
                f"of it at the lags they cannot reach, more than the {MIXED_LOSS_LIMIT:.0%} "
                "allowed"
            )
    return reasons


def _tau_public(x, traj_ids, c, method, stacklevel, check_blocks=True):
    """Shared body of integrated_autocorrelation_time and effective_sample_size."""
    x = _as_2d(x)
    if x.shape[0] < 2:
        raise ValueError("need at least 2 frames to estimate an autocorrelation time")
    if method not in ("geyer", "sokal"):
        raise ValueError(f"method must be 'geyer' or 'sokal', got {method!r}")
    if method == "geyer" and c is not None:
        raise ValueError(
            "c is the window constant of Sokal's method and has no effect with the default "
            "method='geyer'; pass method='sokal' to use it"
        )
    c = 5.0 if c is None else float(c)
    if not c > 0:
        raise ValueError(f"c must be positive, got {c}")
    traj_ids = as_traj_ids(traj_ids, x.shape[0])
    est = _estimate_tau(x, traj_ids, method=method, c=c, check_blocks=check_blocks)
    names = [f"column {j}" for j in range(x.shape[1])]
    if est.zero.any():
        warnings.warn(
            f"feature column(s) {list_some(np.flatnonzero(est.zero).tolist())} never vary; "
            "their tau_int is NaN",
            DiagnosticWarning,
            stacklevel=stacklevel + 1,
        )
    _warn_unreliable(est, names, stacklevel + 1)
    return x, est


def integrated_autocorrelation_time(
    x: np.ndarray,
    traj_ids: np.ndarray | None = None,
    c: float | None = None,
    *,
    method: str = "geyer",
    check_blocks: bool = True,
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
        the variance is not cut off, as it is by Sokal's window.
    ``"sokal"``
        Sokal's automatic window (Sokal 1997): the smallest M with
        M >= c * tau_int(M), with c = 5 unless given. It works well for a
        single positively correlated time scale, but it can stop far too
        early when a fast process dominates the variance (docs/validation.md),
        and for anticorrelated data it returns about 0.

    Both rules can stop early when the autocorrelation oscillates, for
    example when frames are saved finely enough to resolve vibrations. As a
    cross-check, tau_int is also estimated from the variance of block means
    (Flyvbjerg and Petersen 1989), with blocks as long as the data allow
    (at least 64 blocks); if that estimate is more than twice the sum, it is
    used instead and a DiagnosticWarning says so. When the pairs of Geyer's
    sum dip and recover while staying positive, its monotone step would cut
    a slow tail, so the sum without that step is used, again with a warning.
    Pass ``check_blocks=False`` to get the truncated sum without the block
    check, for example to compare with other implementations.

    With several trajectories, rho(k) is estimated within each trajectory
    and the estimates are combined before truncation: the products at each
    lag are summed over trajectories and divided by the total number of
    frames. Every trajectory is centred on the mean of the whole data set,
    so trajectories that sit at different levels show up as a long
    correlation time rather than being hidden. Estimates below zero are
    raised to zero.

    The estimate is only trustworthy when the trajectories are much longer
    than tau_int; see the Warns section. A process slower than the
    trajectories cannot be detected at all.

    Parameters
    ----------
    x : (n_frames,) or (n_frames, n_features) array
    traj_ids : (n_frames,) int array or None
    c : float or None
        Window constant for ``method="sokal"`` (default 5). Passing it with
        the default method raises an error rather than being ignored.
    method : {"geyer", "sokal"}, keyword only
    check_blocks : bool, keyword only
        Apply the block-average cross-check (default True).

    Returns
    -------
    tau : (n_features,) float array
        NaN for a feature that never varies.

    Warns
    -----
    DiagnosticWarning
        If a feature never varies; if the block-average cross-check replaced
        the sum, or the monotone step was dropped; or if the trajectories are
        too short for the estimate: more than 1/50 of the frames lie within
        one tau_int of the start of their trajectory (for one trajectory,
        shorter than 50 tau_int), short trajectories next to long ones lose
        more than 1/50 of the sum, the autocorrelation never decayed to noise,
        or a block average used blocks shorter than 10 tau_int. The estimate
        is then probably too small. No warning is not a guarantee: a slow
        motion with a small share of the variance can be missed silently.
    """
    return _tau_public(x, traj_ids, c, method, stacklevel=2, check_blocks=check_blocks)[1].tau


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
    x, est = _tau_public(x, traj_ids, None, "geyer", stacklevel=2)
    return x.shape[0] / (2.0 * np.maximum(est.tau, 0.5))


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
    for s in runs(traj_ids):
        half = (s.stop - s.start) // 2
        first_idx.append(np.arange(s.start, s.start + half))
        second_idx.append(np.arange(s.start + half, s.stop))
    first_idx = np.concatenate(first_idx)
    second_idx = np.concatenate(second_idx)

    statistic = np.empty(x.shape[1], dtype=float)
    pvalue = np.empty(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        statistic[j], pvalue[j] = ks_2samp(x[first_idx, j], x[second_idx, j])

    return statistic, pvalue


def _nearest_train_distance(
    n_frames: int, train_idx: np.ndarray, test_idx: np.ndarray, segments: list[slice]
) -> np.ndarray:
    """Distance from each test frame to the nearest train frame in its trajectory.

    np.inf when its trajectory holds no train frame. Runs in O(n_frames).
    """
    is_train = np.zeros(n_frames, dtype=bool)
    is_train[train_idx] = True
    pos = np.arange(n_frames, dtype=float)
    before = np.where(is_train, pos, -np.inf)
    after = np.where(is_train, pos, np.inf)
    for s in segments:
        before[s] = np.maximum.accumulate(before[s])
        after[s] = np.minimum.accumulate(after[s][::-1])[::-1]
    t = test_idx.astype(float)
    return np.minimum(t - before[test_idx], after[test_idx] - t)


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
    distance = _nearest_train_distance(n_frames, train_idx, test_idx, runs(traj_ids))
    # distance 0 means the frame is in both sets; it counts as adjacent.
    return float(np.mean(distance <= window))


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
        "adjacent_fraction": adjacent_fraction(len(x), train_idx, test_idx, traj_ids, window),
    }


def _percent(fraction: float) -> str:
    """Format a fraction so that a small non-zero value never reads as 0.0%."""
    if 0 < fraction < 0.001:
        return "<0.1%"
    if 0.999 < fraction < 1:
        return ">99.9%"
    return f"{fraction:.1%}"


def _normal_scores(x: np.ndarray) -> np.ndarray:
    """Map each column to normal scores of its ranks (ties share their mean rank)."""
    n = len(x)
    return norm.ppf((rankdata(x, axis=0) - 0.5) / n)


def _autocorrelation_test(
    x: np.ndarray, traj_ids: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Ljung-Box p-value per feature for "no autocorrelation at lags 1..10".

    The test uses normal scores of each feature, centred on each set's mean, so
    heavy tails cannot let a few extreme frames dominate it. With several
    trajectories the statistic is sum_k z_k^2, where z_k is rho(k) scaled by
    its standard error under independence, sqrt(pairs_k) / n_frames, and
    pairs_k counts the pairs at lag k inside trajectories; for one
    trajectory this is the Ljung-Box Q. Under independence it follows a
    chi-squared distribution.

    That approximation needs many frames to carry the variance. Ties keep a
    rare binary feature binary after ranking, and a few events then decide
    the statistic. The second array returned is each feature's participation
    ratio (sum c^2)^2 / sum c^4, roughly the number of frames that carry its
    variance (for a rare binary feature, the number of events).
    """
    scores = _normal_scores(x)
    est = _estimate_tau(scores, traj_ids, groups, check_blocks=False)
    centred = _centre(scores, groups)
    squares = centred**2
    with np.errstate(divide="ignore", invalid="ignore"):
        participation = squares.sum(axis=0) ** 2 / (squares**2).sum(axis=0)
    participation = np.nan_to_num(participation, nan=0.0)
    n_frames = len(x)
    p = np.ones(x.shape[1])
    h = min(LJUNG_BOX_LAGS, est.acov.shape[0] - 1)
    if h < 1:
        return p, participation
    ok = ~est.zero
    rho = est.acov[1 : h + 1][:, ok] / est.acov[0, ok]
    q = np.sum(rho**2 * (n_frames**2 / est.pairs[1 : h + 1])[:, None], axis=0)
    p[ok] = chi2.sf(q, df=h)
    return p, participation


def _effective_sizes(
    idx: np.ndarray, segments: list[slice], n_frames: int, est: _TauEstimate
) -> np.ndarray:
    """Effective sample size of one set of frames, per feature.

    For frames with autocorrelation rho, the variance of the set's mean is
    var/n^2 * (n + 2 sum_{k>=1} P(k) rho(k)), where P(k) counts the pairs of
    the set's frames k apart in the same trajectory. So the set holds
    n_eff = n^2 / (n + 2 sum_k P(k) rho(k)) independent frames; for a
    contiguous block this is n / (2 tau_int), and for a sparse or strided set
    it is correspondingly larger. The sum runs to the lag where tau_int's sum
    stopped. Where the block-average value replaced the sum, it runs to the
    block length b with the weights (1 - k/b) that block means apply.
    """
    n = len(idx)
    n_features = est.acov.shape[1]
    max_lag = est.acov.shape[0] - 1
    block_lag = min(est.block_size - 1, max_lag) if est.from_blocks.any() else 0
    n_lags = max(int(est.last_lag.max()), block_lag) + 1
    mask = np.zeros(n_frames)
    mask[idx] = 1.0
    pairs = np.zeros(n_lags)
    for s in segments:
        m = min(s.stop - s.start, n_lags)
        pairs[:m] += _autocorrelate(mask[s], m)
    pairs = np.round(pairs)

    sizes = np.full(n_features, float(n))
    for j in np.flatnonzero(~est.zero):
        if est.from_blocks[j]:
            k = block_lag
            weights = 1.0 - np.arange(1, k + 1) / est.block_size
        else:
            k = int(est.last_lag[j])
            weights = np.ones(k)
        rho = est.acov[1 : k + 1, j] / est.acov[0, j]
        sizes[j] = n**2 / max(n + 2.0 * np.dot(pairs[1 : k + 1] * weights, rho), 1e-12)
    return np.clip(np.nan_to_num(sizes, nan=1.0), 1.0, float(n))


def _absorb_unused(groups: np.ndarray, segments: list[slice]) -> np.ndarray:
    """Give each run of frames in neither set the label of the set it follows.

    A run at the start of a trajectory takes the label of the set it precedes;
    a trajectory with no train or test frame keeps its own label. Strided or
    sparse sets then centre their unused frames with the region they lie in,
    so a level difference between the train and test regions is removed
    rather than left in the unused frames.
    """
    out = groups.copy()
    for s in segments:
        labels = groups[s]
        used = labels != UNUSED
        if not used.any():
            continue
        position = np.where(used, np.arange(len(labels)), -1)
        last = np.maximum.accumulate(position)
        first = int(np.flatnonzero(used)[0])
        out[s] = np.where(last >= 0, labels[np.maximum(last, 0)], labels[first])
    return out


def _indicator_sizes(
    x: np.ndarray,
    traj_ids: np.ndarray,
    groups: np.ndarray,
    used: np.ndarray,
    idx_sets: list[np.ndarray],
    segments: list[slice],
) -> list[np.ndarray]:
    """Effective sizes of each set judged by the indicators 1{x <= u} instead of x.

    The KS statistic is built from these indicators, and they can stay
    correlated longer than x itself: when a slow change of state moves the
    spread or the shape rather than the mean, or when heavy tails let fast
    large excursions carry the variance. For each feature, indicators at the
    0.1, 0.25, 0.5, 0.75 and 0.9 quantiles of the train and test frames are
    analysed like x, and each set's smallest effective size is returned.
    """
    n_frames, n_features = x.shape
    sizes = [np.full(n_features, np.inf) for _ in idx_sets]
    for j in range(n_features):
        cuts = np.unique(np.quantile(x[used, j], INDICATOR_QUANTILES))
        indicators = (x[:, j][:, None] <= cuts[None, :]).astype(float)
        est = _estimate_tau(indicators, traj_ids, groups)
        if est.zero.all():
            continue
        for i, idx in enumerate(idx_sets):
            per_cut = _effective_sizes(idx, segments, n_frames, est)[~est.zero]
            sizes[i][j] = per_cut.min()
    return sizes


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
    autocorrelation_pvalue : (n_features,) array
        Ljung-Box p-value for "this feature is not autocorrelated"; only
        features below ``alpha / n_features`` can set the leakage window.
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
    autocorrelation_pvalue: np.ndarray | None = None

    def __str__(self) -> str:
        names = [str(name) for name in self.feature_names]
        width = max(len(name) for name in names + ["feature"])
        ac = self.autocorrelation_pvalue
        if ac is None:
            ac = np.full(len(names), np.nan)
        lines = [
            f"Split {'PASSED' if self.passed else 'FAILED'}: {self.reason}",
            f"  leakage: {_percent(self.adjacent_fraction)} of test frames have a train "
            f"frame within {self.window} frame(s)",
            f"  {'feature':<{width}}  {'tau_int':>10}  {'AC p':>9}  {'KS stat':>8}  {'KS p':>9}",
        ]
        for name, tau, acp, stat, p in zip(
            names, self.tau_int, ac, self.ks_statistic, self.ks_pvalue, strict=True
        ):
            lines.append(
                f"  {name:<{width}}  {tau:>10.1f}  {acp:>9.2g}  {stat:>8.3f}  {p:>9.2g}"
            )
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

    tau_int is estimated per feature as in ``integrated_autocorrelation_time``
    (Geyer's estimator with its checks), from all frames of ``x``, but with
    every frame centred on the mean of its own set. Frames in neither set are
    centred with the set they follow in their trajectory (the set they
    precede, at a trajectory's start). A mean shift between train and test
    therefore shows up in the shift check rather than as a long correlation
    time, and the lag structure is measured at every lag, however the sets
    interleave. On short data this centring biases tau_int a little low
    (about 7% for one trajectory 75 tau_int long), so use a ``gap_factor`` of
    4 or more for short single trajectories.

    Two checks are made:

    Leakage
        A feature can set the leakage window only if it is autocorrelated:
        a Ljung-Box test on the first 10 autocorrelations of its normal
        scores must reject independence at ``alpha / n_features``. A feature
        whose variance sits in fewer than 50 frames (rare events) cannot be
        tested reliably and does not set the window; a warning says so.
        Among the autocorrelated features, the one with the largest tau_int
        sets ``window = round(gap_factor * (tau - 1/2))``; ``tau - 1/2`` is
        the summed autocorrelation, 0 for uncorrelated data. No test frame
        may have a train frame within ``window`` frames in the same
        trajectory. The limiting feature is that slowest autocorrelated
        feature.

    Distribution shift
        The train and test distributions of every feature are compared with
        a two-sample KS test. Frames are correlated, so the p-value uses each
        set's effective sample size in place of its frame count:
        n^2 / (n + 2 sum_k P(k) rho(k)), with P(k) the number of the set's
        frame pairs k apart; for a contiguous block this is n / (2 tau_int).
        The same size is computed for the indicators 1{x <= u} at the 0.1,
        0.25, 0.5, 0.75 and 0.9 quantiles, from which the KS statistic is
        built, and each set uses the smallest. The split fails if any p-value
        is below ``alpha / n_features``. The limiting feature is the one with
        the smallest p-value. The check is conservative for Gaussian-like
        features and much weaker for discrete ones, whose ties make the KS
        test conservative too.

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
        Significance level for each check, shared across features.

    Returns
    -------
    SplitReport

    Warns
    -----
    DiagnosticWarning
        As for ``integrated_autocorrelation_time``; also when a feature never
        varies over the train and test frames (it is ignored), and when an
        autocorrelated feature is clearly anticorrelated (tau_int < 0.25), for
        which the leakage window may be too small.
    """
    x = _as_2d(x)
    n_frames, n_features = x.shape
    train_idx = as_index_array(train_idx, n_frames, "train_idx")
    test_idx = as_index_array(test_idx, n_frames, "test_idx")
    if train_idx.size == 0 or test_idx.size == 0:
        raise ValueError("train_idx and test_idx must both be non-empty")
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("train_idx and test_idx overlap")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    if not (np.isfinite(gap_factor) and gap_factor >= 0):
        raise ValueError(f"gap_factor must be a finite number >= 0, got {gap_factor}")
    if feature_names is None:
        feature_names = [f"f{j}" for j in range(n_features)]
    feature_names = [str(name) for name in feature_names]
    if len(feature_names) != n_features:
        raise ValueError(f"got {len(feature_names)} feature names for {n_features} features")

    traj_ids = as_traj_ids(traj_ids, n_frames)
    segments = runs(traj_ids)
    groups = np.full(n_frames, UNUSED)
    groups[train_idx] = 0
    groups[test_idx] = 1
    groups = _absorb_unused(groups, segments)
    est = _estimate_tau(x, traj_ids, groups)

    used = np.concatenate([train_idx, test_idx])
    varying = np.ptp(x[used], axis=0) > 0
    if (~varying).any():
        warnings.warn(
            f"feature(s) {list_some(feature_names[j] for j in np.flatnonzero(~varying))} "
            "never vary over the train and test frames; they are ignored",
            DiagnosticWarning,
            stacklevel=2,
        )
    # A feature constant within each set but different between them (say 0 in
    # train and 1 in test) has no correlation left to measure once each set
    # is centred; its frames are treated as independent so the shift check
    # sees it.
    within_constant = varying & est.zero
    tau = est.tau.copy()
    tau[within_constant] = 0.5
    tau[~varying] = np.nan
    active = varying & ~est.zero
    est.zero = ~active
    _warn_unreliable(est, feature_names, stacklevel=2)
    ac_pvalue, participation = _autocorrelation_test(x, traj_ids, groups)
    threshold = alpha / n_features
    testable = participation >= MIN_PARTICIPATION
    untestable = active & ~testable
    if untestable.any():
        names = list_some(feature_names[j] for j in np.flatnonzero(untestable))
        warnings.warn(
            f"the variance of feature(s) {names} sits in fewer than {MIN_PARTICIPATION} "
            "frames (rare events), too few to test for autocorrelation reliably; they were "
            "not used to set the leakage window",
            DiagnosticWarning,
            stacklevel=2,
        )
    autocorrelated = active & testable & (ac_pvalue < threshold)
    # tau_int = 0.25 halves the variance of a mean compared with independent
    # frames: clearly anticorrelated, not noise around 0.5.
    anticorrelated = autocorrelated & (tau < 0.25)
    if anticorrelated.any():
        warnings.warn(
            f"feature(s) {list_some(feature_names[j] for j in np.flatnonzero(anticorrelated))} "
            "are anticorrelated (tau_int < 0.25). The leakage window is set by tau_int and "
            "may be too small for them.",
            DiagnosticWarning,
            stacklevel=2,
        )

    failures = []
    limiting = None

    # Leakage: are test frames separated from train frames by the correlation time?
    window = 0
    slowest = None
    if autocorrelated.any():
        candidates = np.where(autocorrelated, tau, -np.inf)
        slowest = int(np.argmax(candidates))
        window = max(int(round(gap_factor * (tau[slowest] - 0.5))), 0)
    distance = _nearest_train_distance(n_frames, train_idx, test_idx, segments)
    adjacent = float(np.mean(distance <= window)) if window > 0 else 0.0
    if adjacent > 0:
        limiting = feature_names[slowest]
        failures.append(
            f"{_percent(adjacent)} of test frames have a train frame within {window} "
            f"frame(s), which is {gap_factor:g} correlation times of "
            f"'{limiting}' (tau_int = {tau[slowest]:.1f} frames)"
        )

    # Distribution shift: KS test with each set's effective sample size, the
    # smaller of the sizes implied by x and by its quantile indicators.
    statistic = np.zeros(n_features)
    pvalue = np.ones(n_features)
    n_train = _effective_sizes(train_idx, segments, n_frames, est)
    n_test = _effective_sizes(test_idx, segments, n_frames, est)
    columns = np.flatnonzero(active)
    if columns.size:
        ind_train, ind_test = _indicator_sizes(
            x[:, columns], traj_ids, groups, used, [train_idx, test_idx], segments
        )
        n_train[columns] = np.minimum(n_train[columns], ind_train)
        n_test[columns] = np.minimum(n_test[columns], ind_test)
    for j in np.flatnonzero(varying):
        statistic[j] = ks_2samp(x[train_idx, j], x[test_idx, j]).statistic
        if within_constant[j]:
            n_tr, n_te = float(train_idx.size), float(test_idx.size)
        else:
            n_tr, n_te = n_train[j], n_test[j]
        scale = np.sqrt(n_tr * n_te / (n_tr + n_te))
        pvalue[j] = kstwobign.sf(statistic[j] * scale)
    # A p-value that could not be computed must never let a split pass.
    pvalue = np.where(np.isfinite(pvalue), pvalue, 0.0)
    worst = int(np.argmin(pvalue))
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
        autocorrelation_pvalue=ac_pvalue,
    )
