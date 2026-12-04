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
from scipy.stats import binom, chi2, ks_2samp, kstwobign, norm, poisson, rankdata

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
# within tau_int - 1/2 frames (its correlation beyond that of independent
# frames) of the start of their trajectory; for a single trajectory that is
# "shorter than 50 (tau_int - 1/2)", and it also catches many short
# trajectories next to a long one, which bias the pooled estimate low, while
# independent frames never trip it. emcee's default check is stricter: 50 of
# its own tau, which is 100 tau_int in this package's convention.
MIN_TAUS_PER_TRAJECTORY = 50

# A block average is trusted when its blocks are at least this many tau_int long.
MIN_BLOCK_TAUS = 10

# Share of tau_int that the trajectory ends may cost at long lags, compared
# with one trajectory of all the frames, before a warning. It catches short
# trajectories next to long ones, and slow tails that reach a sizeable part of
# equal-length trajectories. Noise reaches about 2.5% when nothing is lost;
# real losses in the tests were 10% or more.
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

# A feature whose most common value covers at least half the frames is tested
# through its events (the other frames) when fewer than this many pairs of
# events are expected within LJUNG_BOX_LAGS frames of each other: with fewer,
# its Ljung-Box lag sums are too far from normal (32 times too many
# rejections at 100 expected pairs, 2 times at 500).
EVENT_PAIRS_LIMIT = 5000

# Up to this many frames, a Ljung-Box p-value near the threshold is replaced by
# a permutation p-value; the chi-squared tail is too liberal there (3 times
# too many rejections at 1e-3 for 100 frames).
PERMUTATION_FRAMES = 1000

# Simulated p-values stop once this many draws reach the observed statistic
# (Besag and Clifford 1991), or once so few have that a p-value above the
# threshold has probability below STOP_SIGNIFICANT, and within this many
# elementary operations.
EXCEEDANCES = 20
STOP_SIGNIFICANT = 1e-3
SIMULATION_WORK = 1e9

# The values of a feature's events (frames away from its most common value)
# are tested by permutation when there are at most this many events, and
# their memory is measured over frame distances binned to hold at least
# VALUE_PAIRS pairs of events each.
VALUE_PERMUTATION_EVENTS = 5000
VALUE_PAIRS = 200
VALUE_SE = 2.0

# A long gap is cut out of the estimate when that lowers tau_int by more than this.
GAP_RATIO = 1.5

# An alternative measure of how long neighbouring frames stay related replaces
# tau_int as a feature's memory when it is this much longer.
MEMORY_RATIO = 1.25

# Runs of frames in neither set longer than both of these (the second times the
# median spacing of the frames around them) are long gaps.
ABSORB_MIN = 50
ABSORB_SPACINGS = 5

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
    """Subtract from each frame the mean of its group, safely scaled.

    Every quantity computed from the result is a ratio to the variance, so
    scaling changes nothing except that very large or very small values cannot
    overflow or underflow. Each column is scaled to at most 1 before centring,
    and the centred values are scaled to at most 1 again, so one extreme group
    (a constant fill value, say) cannot shrink the others to nothing. The
    group's first frame is subtracted before the mean is taken, so a column
    that is constant within a group becomes exactly zero there, and a large
    offset does not cost precision.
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
    spread = np.max(np.abs(out), axis=0)
    spread[spread == 0] = 1.0
    return out / spread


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
    bad = ~zero & ~(np.isfinite(acov[0]) & (acov[0] > 0))
    if bad.any():
        raise ValueError(
            f"feature column(s) {list_some(np.flatnonzero(bad).tolist())} have no finite "
            "variance after centring; look for fill or sentinel values in x"
        )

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
    # tau_int of a stationary process is never negative, but estimates can be,
    # and an estimate of zero would claim a mean with no uncertainty at all.
    # Like Stan's effective sample size, which it caps at n log10(n), the
    # estimate is floored at 1 / (2 log10(n)).
    floor = 1.0 / (2.0 * np.log10(max(len(x), 10)))
    tau = np.where(zero, np.nan, np.maximum(tau, floor))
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


def _warn_unreliable(
    est: _TauEstimate, names: list[str], stacklevel: int, reasons: dict | None = None
) -> None:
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
                "Geyer's sum stopped at the first non-positive pair of autocorrelations, "
                "before a slower component was summed. An oscillating autocorrelation does "
                "this (when frames resolve vibrations, say), and so can noise when a slow "
                "component carries little of the variance."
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
    if reasons is None:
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
    of frames within tau_int - 1/2 frames of the start of their trajectory,
    sum_i min(m_i, tau - 1/2) / n, must not exceed 1/50; for one trajectory
    that is the rule that it be at least 50 (tau_int - 1/2) long, and
    independent frames (tau_int = 1/2) never trip it. Second, short trajectories
    next to long ones shrink the long lags they cannot reach: each lag k of
    the estimator is divided by all n frames, but short trajectories supply
    fewer pairs than one trajectory of n frames would, so the sum loses about
    sum_k rho(k) ((n - k) / pairs_k - 1) over the lags summed. That loss must
    not exceed MIXED_LOSS_LIMIT of tau_int. It is zero for one trajectory, so
    noise at long lags cannot trip it there, and it catches slow tails of any
    shape that the sum reached, including in trajectories of equal length.
    A block-average value is checked by the first test too, and by whether
    its blocks were at least MIN_BLOCK_TAUS tau_int long.
    """
    reasons = {}
    n = est.lengths.sum()
    limit = 1.0 / MIN_TAUS_PER_TRAJECTORY
    for j in np.flatnonzero(~est.zero):
        tau = est.tau[j]
        if est.from_blocks[j] and est.block_size < MIN_BLOCK_TAUS * tau:
            reasons[j] = (
                f"the block average used blocks of only {est.block_size} frames, "
                f"fewer than {MIN_BLOCK_TAUS} tau_int"
            )
            continue
        if not est.from_blocks[j] and not est.truncated[j]:
            reasons[j] = "its autocorrelation had not decayed to noise within the trajectories"
            continue
        excess = max(float(tau) - 0.5, 0.0)
        near_start = float(np.minimum(est.lengths, excess).sum() / n)
        if near_start > limit:
            reasons[j] = (
                f"{near_start:.1%} of the frames lie within {excess:.1f} frames (tau_int - 1/2) "
                f"of the start of their trajectory, more than the {limit:.0%} allowed (for one "
                f"trajectory, that means it is shorter than {MIN_TAUS_PER_TRAJECTORY} "
                "(tau_int - 1/2))"
            )
            continue
        if est.from_blocks[j]:
            continue
        k = int(est.last_lag[j])
        if k < 1 or tau <= 0:
            continue
        lags = np.arange(1, k + 1)
        weights = np.clip((n - lags) / est.pairs[1 : k + 1] - 1.0, 0.0, None)
        rho = est.acov[1 : k + 1, j] / est.acov[0, j]
        lost = float(np.dot(rho, weights))
        if lost > MIXED_LOSS_LIMIT * tau:
            shortest, longest = int(est.lengths.min()), int(est.lengths.max())
            if shortest == longest:
                where = f"the {shortest}-frame trajectories"
            else:
                where = f"trajectories of {shortest} to {longest} frames"
            reasons[j] = (
                f"its sum runs to lag {k}, and at such lags the ends of {where} cost an "
                f"estimated {lost / tau:.1%} of it compared with one trajectory of all {n} "
                f"frames, more than the {MIXED_LOSS_LIMIT:.0%} allowed"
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
        early when a fast process dominates the variance (docs/validation.md).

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
    correlation time rather than being hidden.

    Every estimate is at least 1 / (2 log10 n), with n the number of frames,
    as Stan caps its effective sample size at n log10 n: an anticorrelated
    feature, whose true tau_int can be near zero, never gets an error bar of
    zero. For strongly anticorrelated data the floor is above the true
    value, so error bars from it are conservative.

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
        At least 1 / (2 log10 n_frames); NaN for a feature that never varies.

    Warns
    -----
    DiagnosticWarning
        If a feature never varies; if the block-average cross-check replaced
        the sum, or the monotone step was dropped; or if the trajectories are
        too short for the estimate: more than 1/50 of the frames lie within
        tau_int - 1/2 frames of the start of their trajectory (for one
        trajectory, shorter than 50 (tau_int - 1/2)), the trajectory ends
        cost more than 5% of
        tau_int at the lags summed (short trajectories next to long ones, or
        a slow tail), the autocorrelation never decayed to noise, or a block
        average used blocks shorter than 10 tau_int. The estimate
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
    """Normal scores of each column's ranks over all frames; ties share their mean rank.

    Ranking over all frames, not within each trajectory, keeps differences of
    level between trajectories, which a random split leaks, and adds no bias
    to the lag sums of short trajectories.
    """
    return norm.ppf((rankdata(x, axis=0) - 0.5) / len(x))


def _robust_q(c: np.ndarray, traj: np.ndarray, h: int) -> np.ndarray:
    """Heteroscedasticity-robust Ljung-Box statistic of each column of c.

    For each lag k = 1..h, S_k = sum c_t c_{t+k} over the pairs inside one
    trajectory and V_k = sum (c_t c_{t+k})^2; Q = sum_k S_k^2 / V_k. When
    frames are uncorrelated, Q is chi-squared with h degrees of freedom even
    if their variance changes from frame to frame or from trajectory to
    trajectory (Dalla, Giraitis and Phillips 2022), where the classical
    statistic, which divides by the overall variance, rejects far too often.
    """
    n, p = c.shape
    q = np.zeros(p)
    step = max(1, int(4e6 // max(n, 1)))  # columns per chunk, to bound memory
    for k in range(1, h + 1):
        same = traj[:-k] == traj[k:]
        for a in range(0, p, step):
            prod = c[:-k, a : a + step] * c[k:, a : a + step]
            prod[~same] = 0.0
            s = prod.sum(axis=0)
            v = np.einsum("ij,ij->j", prod, prod)
            q[a : a + step] += np.divide(s * s, v, out=np.zeros_like(s), where=v > 0)
    return q


def _permutation_pvalue(
    c: np.ndarray,
    traj: np.ndarray,
    sets: list[np.ndarray],
    h: int,
    q_obs: float,
    threshold: float,
    rng: np.random.Generator,
) -> float | None:
    """p-value of _robust_q for one column, from permutations within each set.

    Simulation stops once EXCEEDANCES permuted statistics reach the observed
    one (Besag and Clifford 1991), or once so few have that a p-value at or
    above ``threshold`` has probability below STOP_SIGNIFICANT. Returns None
    when the work needed to resolve ``threshold`` would exceed SIMULATION_WORK.
    """
    n = c.size
    n_max = int(min(np.ceil(EXCEEDANCES / threshold), SIMULATION_WORK // (3 * n * h)))
    if n_max * threshold < 1:
        return None
    cap = max(1, int(2e6 // n))
    exceed = done = 0
    while done < n_max:
        # Batches double, so a clearly null feature stops after a few draws.
        b = min(max(50, done), cap, n_max - done)
        sample = np.empty((n, b))
        for idx in sets:
            sample[idx] = rng.permuted(np.repeat(c[idx][:, None], b, axis=1), axis=0)
        exceed += int(np.count_nonzero(_robust_q(sample, traj, h) >= q_obs))
        done += b
        if exceed >= EXCEEDANCES:
            return exceed / done
        if binom.cdf(exceed, done, threshold) < STOP_SIGNIFICANT:
            break
    return (1 + exceed) / (1 + done)


def _shared_null_pvalues(
    q_obs: np.ndarray,
    traj: np.ndarray,
    groups: np.ndarray,
    h: int,
    threshold: float,
    rng: np.random.Generator,
) -> np.ndarray | None:
    """Permutation p-values of _robust_q for features with no ties, from one shared null.

    A feature with no ties has the normal scores Phi^-1((i - 1/2) / n), i = 1..n,
    in some order, so when frames are exchangeable every such feature has the
    same null distribution of Q. It is simulated once, in growing batches, and
    each feature stops as in _permutation_pvalue. Returns None when the work
    needed to resolve ``threshold`` would exceed SIMULATION_WORK.
    """
    n = traj.size
    n_max = int(min(np.ceil(EXCEEDANCES / threshold), SIMULATION_WORK // (3 * n * h)))
    if n_max * threshold < 1:
        return None
    scores = norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    cap = max(1, int(2e6 // n))
    pvalue = np.full(q_obs.size, np.nan)
    exceed = np.zeros(q_obs.size)
    done = 0
    while done < n_max and np.isnan(pvalue).any():
        b = min(max(50, done), cap, n_max - done)
        sample = rng.permuted(np.repeat(scores[:, None], b, axis=1), axis=0)
        null = _robust_q(_centre(sample, groups), traj, h)
        open_ = np.isnan(pvalue)
        exceed[open_] += np.count_nonzero(null[None, :] >= q_obs[open_, None], axis=1)
        done += b
        enough = open_ & (exceed >= EXCEEDANCES)
        pvalue[enough] = exceed[enough] / done
        clear = np.isnan(pvalue) & (binom.cdf(exceed, done, threshold) < STOP_SIGNIFICANT)
        pvalue[clear] = (1 + exceed[clear]) / (1 + done)
    rest = np.isnan(pvalue)
    pvalue[rest] = (1 + exceed[rest]) / (1 + done)
    return pvalue


def _label_pairs(traj: np.ndarray, groups: np.ndarray, h: int, labels: np.ndarray) -> np.ndarray:
    """Pairs of frames k = 1..h apart in one trajectory, by the sets of the earlier and later frame.

    Shape (h, n_labels, n_labels).
    """
    size = labels.size
    lab = np.searchsorted(labels, groups)
    counts = np.zeros((h, size, size))
    for k in range(1, h + 1):
        same = traj[:-k] == traj[k:]
        code = lab[:-k][same] * size + lab[k:][same]
        counts[k - 1] = np.bincount(code, minlength=size * size).reshape(size, size)
    return counts


def _expected_lag_pairs(
    label_pairs: np.ndarray, set_frames: list[np.ndarray], set_events: list[int]
) -> np.ndarray:
    """Expected pairs of events k = 1..h apart, placing each set's events at random in it."""
    n = np.array([f.size for f in set_frames], dtype=float)
    k = np.array(set_events, dtype=float)
    q = np.outer(k / n, k / n)
    within = n > 1
    q[np.diag_indices_from(q)] = np.where(
        within, k * (k - 1) / np.where(within, n * (n - 1), 1.0), 0.0
    )
    return np.sum(label_pairs * q[None], axis=(1, 2))


def _lag_pairs(positions: np.ndarray, traj: np.ndarray, h: int) -> np.ndarray:
    """Per row of sorted positions, the pairs k = 1..h frames apart in one trajectory."""
    n_rows, n_pos = positions.shape
    tr = traj[positions]
    counts = np.zeros(n_rows * (h + 1), dtype=np.int64)
    rows = np.arange(n_rows)[:, None]
    for d in range(1, min(n_pos - 1, h) + 1):
        delta = positions[:, d:] - positions[:, :-d]
        close = (delta <= h) & (tr[:, d:] == tr[:, :-d])
        if close.any():
            code = np.broadcast_to(rows, delta.shape)[close] * (h + 1) + delta[close]
            counts += np.bincount(code, minlength=counts.size)
    return counts.reshape(n_rows, h + 1)[:, 1:]


def _deviance(counts: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Poisson deviance of counts (rows) from their expected values, over lags with any."""
    keep = expected > 0
    c, e = counts[:, keep].astype(float), expected[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(c > 0, c * np.log(c / e), 0.0) - (c - e)
    return 2.0 * terms.sum(axis=1)


def _place_at_random(
    n_sims: int, set_frames: list[np.ndarray], set_events: list[int], rng: np.random.Generator
) -> np.ndarray:
    """Each set's events placed at random among its frames; sorted positions, one row a draw."""
    cols = []
    for frames, k in zip(set_frames, set_events, strict=True):
        m = frames.size
        if k == 0:
            continue
        if k == m:
            idx = np.broadcast_to(np.arange(m), (n_sims, m))
        elif 10 * k <= m:
            # Draw with replacement and redraw repeats; the rule does not depend
            # on how the frames are labelled, so every k-subset is equally likely.
            idx = np.sort(rng.integers(0, m, size=(n_sims, k)), axis=1)
            dup = idx[:, 1:] == idx[:, :-1]
            while dup.any():
                row, col = np.nonzero(dup)
                idx[row, col + 1] = rng.integers(0, m, size=row.size)
                idx.sort(axis=1)
                dup = idx[:, 1:] == idx[:, :-1]
        else:
            idx = np.argpartition(rng.random((n_sims, m)), k - 1, axis=1)[:, :k]
        cols.append(frames[idx])
    positions = np.concatenate(cols, axis=1)
    positions.sort(axis=1)
    return positions


def _coincidence_pvalue(
    events: np.ndarray,
    traj: np.ndarray,
    set_frames: list[np.ndarray],
    set_events: list[int],
    h: int,
    threshold: float,
    rng: np.random.Generator,
    expected: np.ndarray,
) -> float:
    """Test whether a feature's events fall k = 1..h frames apart unusually often or rarely.

    C_k counts the pairs of events k frames apart inside one trajectory, and
    the statistic is their Poisson deviance from the expected counts E_k.
    The null places each set's events at random among that set's frames,
    across all trajectories, so events that cluster in time, events that
    avoid each other, and events that are more frequent in some trajectories
    than in others all raise it. The p-value is simulated, stopping once
    EXCEEDANCES draws reach the observed deviance or so few have that the
    threshold is clearly passed. A Poisson tail for the total sum C_k settles
    clear cases of clustering first, a normal and a chi-squared tail with the
    variance that random placement gives settle clearly null features, and a
    two-sided Poisson tail is the answer when SIMULATION_WORK cannot resolve
    the threshold.
    """
    total_expected = float(expected.sum())
    if total_expected <= 0:
        return 1.0
    observed = _lag_pairs(np.flatnonzero(events)[None, :], traj, h)
    p_poisson = float(poisson.sf(observed.sum() - 1, total_expected))
    if p_poisson < threshold / 100:
        return p_poisson
    deviance = float(_deviance(observed, expected)[0]) - 1e-9
    # Random placement makes the total count less variable than a Poisson one,
    # by about (1 - q)^2 for a largest event fraction q, so a clearly null
    # feature can stop here; both tails used are conservative for that.
    total_count = float(observed.sum())
    q_max = max(k / f.size for f, k in zip(set_frames, set_events, strict=True))
    shrink = max((1.0 - q_max) ** 2, 1e-6)
    z = (total_count - total_expected) / np.sqrt(total_expected * shrink)
    lags = int(np.count_nonzero(expected > 0))
    clear = min(2.0 * norm.sf(abs(z)), chi2.sf(deviance / shrink, df=lags))
    if clear > 10 * threshold:
        return float(clear)
    total = sum(set_events)
    dense = max(
        (f.size for f, k in zip(set_frames, set_events, strict=True) if 10 * k > f.size),
        default=0,
    )
    per_draw = total * (h + 2 + np.log2(total + 1)) + 3 * dense
    n_max = int(min(np.ceil(EXCEEDANCES / threshold), SIMULATION_WORK // per_draw))
    cap = max(1, int(4e6 // max(total, dense, 1)))
    exceed = done = 0
    while done < n_max:
        b = min(max(50, done), cap, n_max - done)
        simulated = _lag_pairs(_place_at_random(b, set_frames, set_events, rng), traj, h)
        exceed += int(np.count_nonzero(_deviance(simulated, expected) >= deviance))
        done += b
        if exceed >= EXCEEDANCES:
            return exceed / done
        if binom.cdf(exceed, done, threshold) < STOP_SIGNIFICANT:
            break
    if exceed == 0 and done * threshold < 1:
        # Too costly to resolve: a two-sided tail of the total decides, so
        # events that avoid each other are not given p = 1. Sparse events are
        # close to Poisson; dense ones are close to normal with the variance
        # that random placement gives, where a Poisson tail is far too wide.
        if q_max < 0.1:
            p_lower = float(poisson.cdf(total_count, total_expected))
            return min(1.0, 2.0 * min(p_poisson, p_lower))
        return float(2.0 * norm.sf(abs(z)))
    return (1 + exceed) / (1 + done)


def _event_value_pvalue(
    x: np.ndarray,
    events: np.ndarray,
    traj: np.ndarray,
    groups: np.ndarray,
    h: int,
    level: float,
    rng: np.random.Generator,
) -> float:
    """Test whether the values of successive events stay correlated.

    The events' values, as normal scores of their ranks and centred on each
    set's mean, are taken in order of occurrence, and _robust_q is computed
    over 1..h events apart, inside one trajectory. This catches a slow
    process that shows only when the feature leaves its common value. When
    the values take at most k/2 distinct levels (a few levels, heavily tied),
    the chi-squared tail can be far too liberal, so any p-value below 10
    times ``level`` is then recomputed by permuting the values within each
    set; otherwise a p-value near ``level`` is, for up to
    VALUE_PERMUTATION_EVENTS events.
    """
    pos = np.flatnonzero(events)
    k = pos.size
    hh = min(h, k - 1)
    if hh < 1:
        return 1.0
    values = x[pos]
    scores = norm.ppf((rankdata(values) - 0.5) / k)
    own = groups[pos]
    c = _centre(scores[:, None], own)
    tr = traj[pos]
    q = float(_robust_q(c, tr, hh)[0])
    p = float(chi2.sf(q, df=hh))
    tied = np.unique(values).size <= k / 2
    near = k <= VALUE_PERMUTATION_EVENTS and level / 1000 <= p < 10 * level
    if (tied and p < 10 * level) or near:
        sets = [np.flatnonzero(own == s) for s in np.unique(own)]
        refined = _permutation_pvalue(c[:, 0], tr, sets, hh, q, level, rng)
        if refined is not None:
            p = refined
    return p


def _value_memory(x: np.ndarray, events: np.ndarray, traj: np.ndarray, groups: np.ndarray) -> float:
    """How long, in frames, the values of a feature's events stay correlated.

    With c the events' values as normal scores of their ranks, centred on each
    set's mean, rho(d) is the mean of c_i c_j over the pairs of events d frames
    apart in one trajectory, divided by the mean of c_i^2. Distances are
    grouped into bins at least d/8 wide that hold at least VALUE_PAIRS pairs.
    A bin counts when its rho is above 2 standard errors; the errors treat
    each run of consecutive events (a burst) as one cluster, since the pairs
    of two bursts share their values. The memory is 1/2 + the sum of rho
    times the bin width over the bins before the second one in a row that
    does not count. Measured over frames rather than the order of events, so
    bursts with unrelated values get a memory of about a burst, however far
    apart the bursts are.
    """
    pos = np.flatnonzero(events)
    k = pos.size
    if k < 2:
        return np.nan
    scores = norm.ppf((rankdata(x[pos]) - 0.5) / k)
    values = _centre(scores[:, None], groups[pos])[:, 0]
    base = float(np.mean(values**2))
    if base <= 0:
        return np.nan
    c = np.zeros(x.size)
    c[pos] = values
    prefix_c = np.r_[0.0, np.cumsum(c)]
    prefix_e = np.r_[0.0, np.cumsum(events)]
    segments = runs(traj)
    end = np.empty(x.size, dtype=np.int64)
    for s in segments:
        end[s] = s.stop
    end = end[pos]
    burst = np.cumsum(np.r_[True, (np.diff(pos) > 1) | (traj[pos[1:]] != traj[pos[:-1]])]) - 1
    longest = max(s.stop - s.start for s in segments)
    indicator = events.astype(float)
    cnt = np.zeros(longest)
    for s in segments:
        m = s.stop - s.start
        cnt[:m] += _autocorrelate(indicator[s][:, None], m)[:, 0]
    cum_cnt = np.cumsum(np.round(cnt))
    memory, pending, misses = 0.5, 0.0, 0
    d = 1
    while d < longest and misses < 2:
        reach = int(np.searchsorted(cum_cnt, cum_cnt[d - 1] + VALUE_PAIRS)) + 1
        hi = max(d + max(1, d // 8), reach)
        if hi > longest:
            break
        lo_frame, hi_frame = np.minimum(pos + d, end), np.minimum(pos + hi, end)
        pairs = float(np.sum(prefix_e[hi_frame] - prefix_e[lo_frame]))
        if pairs <= 0:
            break
        products = values * (prefix_c[hi_frame] - prefix_c[lo_frame])
        clusters = np.bincount(burst, weights=products)
        rho = clusters.sum() / pairs / base
        se = np.sqrt(np.sum(clusters**2)) / pairs / base
        if rho > VALUE_SE * se:
            memory += pending + rho * (hi - d)
            pending, misses = 0.0, 0
        else:
            pending += rho * (hi - d)
            misses += 1
        d = hi
    return memory


@dataclass
class _GateResult:
    pvalue: np.ndarray  # per feature, for "not autocorrelated at lags 1..h"
    by_events: np.ndarray  # True where the feature was tested through its events
    value_memory: np.ndarray  # frames the values of its events stay correlated, or NaN


def _value_check(
    x: np.ndarray,
    traj: np.ndarray,
    groups: np.ndarray,
    h: int,
    level: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """The value test of a feature whose most common value covers at least
    half the frames and whose other frames take at least two values: the
    p-value of _event_value_pvalue and, when it is below ``level``, the value
    memory in frames (NaN otherwise, so noise cannot set a window). (1.0, NaN)
    for any other feature.
    """
    values, counts = np.unique(x, return_counts=True)
    top = int(np.argmax(counts))
    if values.size < 3 or counts[top] < x.size / 2:
        return 1.0, np.nan
    events = x != values[top]
    p = _event_value_pvalue(x, events, traj, groups, h, level, rng)
    memory = _value_memory(x, events, traj, groups) if p < level else np.nan
    return p, memory


def _autocorrelation_test(
    xs: np.ndarray, zs: np.ndarray, traj: np.ndarray, groups: np.ndarray, threshold: float
) -> _GateResult:
    """Test each feature for any autocorrelation at lags 1..LJUNG_BOX_LAGS.

    Features are tested with _robust_q on their normal scores zs (ranks over
    all frames), centred on each set's mean, against chi-squared with h
    degrees of freedom. With at most PERMUTATION_FRAMES frames, a p-value
    near the threshold is replaced by a permutation p-value, because the
    chi-squared tail is too liberal there: from one shared null for features
    without ties, and by permuting frames within each set for the others.

    A feature whose most common value covers at least half the frames, and
    whose other frames (events) are expected to fall within h frames of each
    other fewer than EVENT_PAIRS_LIMIT times, has lag sums too far from
    normal; it is tested through how far apart its events fall
    (_coincidence_pvalue), and, when the events take two or more values,
    also through the values of successive events (_event_value_pvalue),
    combined with Bonferroni. For such a feature on either path, a value test
    that rejects also yields the memory of the values (_value_memory).
    """
    n, p = xs.shape
    longest = max(s.stop - s.start for s in runs(traj))
    h = min(LJUNG_BOX_LAGS, longest - 1)
    pvalue = np.ones(p)
    by_events = np.zeros(p, dtype=bool)
    value_memory = np.full(p, np.nan)
    if h < 1:
        return _GateResult(pvalue=pvalue, by_events=by_events, value_memory=value_memory)
    centred = _centre(zs, groups)
    q = _robust_q(centred, traj, h)
    pvalue = chi2.sf(q, df=h)
    rng = np.random.default_rng(0)
    labels = np.unique(groups)
    set_frames = [np.flatnonzero(groups == s) for s in labels]
    label_pairs = None
    refine = np.zeros(p, dtype=bool)
    tie_free = np.zeros(p, dtype=bool)
    for j in range(p):
        values, counts = np.unique(xs[:, j], return_counts=True)
        top = int(np.argmax(counts))
        if values.size > 1 and counts[top] >= n / 2:
            events = xs[:, j] != values[top]
            set_events = [int(events[f].sum()) for f in set_frames]
            if label_pairs is None:
                label_pairs = _label_pairs(traj, groups, h, labels)
            expected = _expected_lag_pairs(label_pairs, set_frames, set_events)
            varied = values.size >= 3
            if expected.sum() < EVENT_PAIRS_LIMIT:
                by_events[j] = True
                level = threshold / 2 if varied else threshold
                p_pos = _coincidence_pvalue(
                    events, traj, set_frames, set_events, h, level, rng, expected
                )
                if varied:
                    p_val, value_memory[j] = _value_check(xs[:, j], traj, groups, h, level, rng)
                    p_pos = min(1.0, 2.0 * min(p_pos, p_val))
                pvalue[j] = p_pos
                continue
            if varied:
                # Ljung-Box decides; the values' persistence still sets the memory.
                value_memory[j] = _value_check(xs[:, j], traj, groups, h, threshold, rng)[1]
        if n <= PERMUTATION_FRAMES and threshold / 100 <= pvalue[j] < 10 * threshold:
            refine[j] = True
            tie_free[j] = values.size == n
    shared = np.flatnonzero(refine & tie_free)
    if shared.size:
        refined = _shared_null_pvalues(q[shared], traj, groups, h, threshold, rng)
        if refined is not None:
            pvalue[shared] = refined
    for j in np.flatnonzero(refine & ~tie_free):
        refined = _permutation_pvalue(centred[:, j], traj, set_frames, h, q[j], threshold, rng)
        if refined is not None:
            pvalue[j] = refined
    return _GateResult(pvalue=pvalue, by_events=by_events, value_memory=value_memory)


def _set_pairs(idx: np.ndarray, segments: list[slice], n_frames: int) -> np.ndarray:
    """P(k): pairs of the set's frames k apart in the same trajectory, every lag."""
    longest = max(s.stop - s.start for s in segments)
    mask = np.zeros(n_frames)
    mask[idx] = 1.0
    pairs = np.zeros(longest)
    for s in segments:
        m = s.stop - s.start
        pairs[:m] += _autocorrelate(mask[s], m)
    return np.round(pairs)


def _effective_sizes(n: int, pairs: np.ndarray, est: _TauEstimate) -> np.ndarray:
    """Effective sample size of one set of n frames, per feature.

    For frames with autocorrelation rho, the variance of the set's mean is
    var/n^2 * (n + 2 sum_{k>=1} P(k) rho(k)), where P(k) (``pairs``) counts
    the pairs of the set's frames k apart in the same trajectory. So the set
    holds n_eff = n^2 / (n + 2 sum_k P(k) rho(k)) independent frames; for a
    contiguous block this is n / (2 tau_int), and for a sparse or strided set
    it is correspondingly larger. The sum runs to the lag where tau_int's sum
    stopped. Where the block-average value replaced the sum, it runs to the
    block length b with the weights (1 - k/b) that block means apply. A size
    that cannot be computed is NaN, which fails the split rather than passing it.
    """
    n_features = est.acov.shape[1]
    max_lag = min(est.acov.shape[0], len(pairs)) - 1
    sizes = np.full(n_features, float(n))
    for j in np.flatnonzero(~est.zero):
        if est.from_blocks[j]:
            k = min(est.block_size - 1, max_lag)
            weights = 1.0 - np.arange(1, k + 1) / est.block_size
        else:
            k = min(int(est.last_lag[j]), max_lag)
            weights = np.ones(k)
        rho = est.acov[1 : k + 1, j] / est.acov[0, j]
        sizes[j] = n**2 / max(n + 2.0 * np.dot(pairs[1 : k + 1] * weights, rho), 1e-12)
    return np.where(np.isnan(sizes), np.nan, np.clip(sizes, 1.0, float(n)))


def _label_unused(groups: np.ndarray, segments: list[slice]) -> tuple[np.ndarray, np.ndarray]:
    """Centre each run of frames in neither set with the set it follows; mark the long runs.

    Returns ``(labels, long_run)``. A run is long when it is longer than
    max(ABSORB_MIN, ABSORB_SPACINGS x the median spacing) of the frames
    around it: of that set's frames when the same set lies on both sides, of
    all used frames otherwise. So frames skipped by a strided or sparse set
    are short runs, however dense the other set is, while a gap between the
    train and test regions is long. Runs before the first or after the last
    used frame of a trajectory are trimmed off by the caller.
    """
    out = groups.copy()
    long_run = np.zeros(groups.size, dtype=bool)
    for s in segments:
        labels = groups[s]
        used = np.flatnonzero(labels != UNUSED)
        if used.size < 2:
            continue
        last_used = np.maximum.accumulate(np.where(labels != UNUSED, np.arange(labels.size), 0))
        out[s] = labels[last_used]
        gaps = np.flatnonzero(np.diff(used) > 1)
        if gaps.size == 0:
            continue
        a, b = used[gaps], used[gaps + 1]
        limit = np.full(gaps.size, max(ABSORB_MIN, ABSORB_SPACINGS * np.median(np.diff(used))))
        same = labels[a] == labels[b]
        for lab in np.unique(labels[used]):
            mine = used[labels[used] == lab]
            if mine.size > 1:
                spacing = float(np.median(np.diff(mine)))
                limit[same & (labels[a] == lab)] = max(ABSORB_MIN, ABSORB_SPACINGS * spacing)
        long = (b - a - 1) > limit
        if long.any():
            edges = np.zeros(labels.size + 1, dtype=int)
            np.add.at(edges, a[long] + 1, 1)
            np.add.at(edges, b[long], -1)
            long_run[s] = np.cumsum(edges)[:-1] > 0
    return out, long_run


def _columns(est: _TauEstimate, cols: np.ndarray) -> _TauEstimate:
    """The estimate restricted to some feature columns."""
    return _TauEstimate(
        tau=est.tau[cols],
        acov=est.acov[:, cols],
        pairs=est.pairs,
        last_lag=est.last_lag[cols],
        truncated=est.truncated[cols],
        uncapped=est.uncapped[cols],
        from_blocks=est.from_blocks[cols],
        tau_sum=est.tau_sum[cols],
        block_size=est.block_size,
        lengths=est.lengths,
        zero=est.zero[cols].copy(),
        method=est.method,
    )


def _merge_estimates(a: _TauEstimate, b: _TauEstimate, use_b: np.ndarray) -> _TauEstimate:
    """Per feature, take estimate b where use_b is True and a elsewhere.

    The lag tables are padded with zeros to the longer of the two; ``pairs``,
    ``lengths`` and ``block_size`` stay those of a, so use b only where its
    value is a truncated sum (not a block average).
    """
    rows = max(a.acov.shape[0], b.acov.shape[0])

    def pad(acov):
        extra = rows - acov.shape[0]
        return np.vstack([acov, np.zeros((extra, acov.shape[1]))]) if extra else acov

    def pick(u, v):
        return np.where(use_b[None, :] if np.ndim(u) == 2 else use_b, v, u)

    return _TauEstimate(
        tau=pick(a.tau, b.tau),
        acov=pick(pad(a.acov), pad(b.acov)),
        pairs=a.pairs,
        last_lag=pick(a.last_lag, b.last_lag),
        truncated=pick(a.truncated, b.truncated),
        uncapped=pick(a.uncapped, b.uncapped),
        from_blocks=pick(a.from_blocks, b.from_blocks),
        tau_sum=pick(a.tau_sum, b.tau_sum),
        block_size=a.block_size,
        lengths=a.lengths,
        zero=pick(a.zero, b.zero),
        method=a.method,
    )


def _envelope(est: _TauEstimate, j: int, n: int) -> tuple[float, bool]:
    """1/2 + sum |rho(k)| over the lags that stand clear of noise, and whether
    any of them is negative.

    A lag counts when |rho(k)| exceeds 3 standard errors, from Bartlett's
    formula var(rho_k) ~ (1 + 2 sum_{i<k} rho_i^2) / n (that formula assumes
    the variance is the same for every frame, so its errors are too small
    when it is not; 3 of them keep noise from counting there too). Lags are taken in
    pairs (2m, 2m + 1), so that a period-4 oscillation, which is zero at
    every other lag, is not cut short, and the sum stops at the first pair
    after lag 1 with no lag that counts. It measures how long neighbouring
    frames stay related when the autocorrelation changes sign, as for
    anticorrelated or oscillating motion, whose tau_int can be near zero;
    leaving out the lags lost in noise keeps a chance negative correlation
    from asking for more than its positive mirror would.
    """
    rho = est.acov[:, j] / est.acov[0, j]
    m = rho.size // 2
    if m < 2:
        return 0.5, False
    lags = rho[1 : 2 * m]  # lags 1 .. 2m - 1
    before = np.cumsum(np.r_[0.0, lags[:-1] ** 2])
    counts = np.abs(lags) > 3.0 * np.sqrt((1.0 + 2.0 * before) / n)
    pair_counts = counts[1::2][: m - 1] | counts[2::2][: m - 1]  # lags (2, 3), (4, 5), ...
    quiet = np.flatnonzero(~pair_counts)
    stop = int(quiet[0]) + 1 if quiet.size else m
    last = 2 * stop - 1
    total = 0.5 + float(np.abs(lags[:last])[counts[:last]].sum())
    return total, bool(np.any(counts[:last] & (lags[:last] < 0)))


def _indicator_sizes(
    x: np.ndarray,
    traj_ids: np.ndarray,
    groups: np.ndarray,
    used: np.ndarray,
    set_pairs: list[tuple[int, np.ndarray]],
) -> list[np.ndarray]:
    """Effective sizes of each set judged by the indicators 1{x <= u} instead of x.

    The KS statistic is built from these indicators, and they can stay
    correlated longer than x itself: when a slow change of state moves the
    spread or the shape rather than the mean, or when heavy tails let fast
    large excursions carry the variance. For each feature, indicators at the
    0.1, 0.25, 0.5, 0.75 and 0.9 quantiles of the train and test frames are
    analysed like x, and each set's smallest effective size is returned.
    """
    n_features = x.shape[1]
    sizes = [np.full(n_features, np.inf) for _ in set_pairs]
    for j in range(n_features):
        cuts = np.unique(np.quantile(x[used, j], INDICATOR_QUANTILES))
        indicators = (x[:, j][:, None] <= cuts[None, :]).astype(float)
        est = _estimate_tau(indicators, traj_ids, groups)
        if est.zero.all():
            continue
        for i, (n, pairs) in enumerate(set_pairs):
            sizes[i][j] = _effective_sizes(n, pairs, est)[~est.zero].min()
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
        KS p-value computed from effective, not raw, sample sizes. Where the
        feature's own size gives p < alpha / n_features, each set's size is
        the smallest of the feature's and its indicators' (see
        ``validate_split``); elsewhere the feature's own size is used, so a
        passing p-value is a lower bound on the indicator-sized one.
    alpha : float
        Significance level, shared across features (Bonferroni).
    autocorrelation_pvalue : (n_features,) array
        p-value of the test for "this feature is not autocorrelated at lags
        1..10" (see ``validate_split``); only features below
        ``alpha / n_features`` can set the leakage window.
    memory : (n_features,) array
        How many frames each feature's neighbours stay related, the quantity
        the window is built from: tau_int, unless the feature's ranks stay
        correlated much longer, its autocorrelation changes sign, or, for a
        feature that sits at one value most of the time, the values it takes
        otherwise stay correlated much longer (see ``validate_split``). Only
        autocorrelated features set the window. To rebuild a split that
        failed on leakage, use a gap of at least ``window``, for example
        ``4 * window / 3`` for a margin.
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
    memory: np.ndarray | None = None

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


_MEMORY_WORDS = {
    1: "its autocorrelation changes sign, and neighbouring frames stay related for",
    2: "its ranks stay correlated for",
    3: "the autocorrelation of its ranks changes sign, and neighbouring frames stay related for",
    4: "the values it takes away from its most common value stay correlated for",
}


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
    (Geyer's estimator with its checks), on each trajectory's span from its
    first to its last train or test frame, with every frame centred on the
    mean of its own set. Frames before or after that span (an equilibration
    period left out, say) are not used. A run of frames in neither set is
    centred with the set it follows. A long run (a gap between the train
    and test regions, longer than 50 frames and than 5 times the spacing of
    the frames around it) is also cut out, and that estimate is used for a
    feature when it is reliable and lower by more than a factor of 1.5: the
    mark of a level change or transient inside the gap, which the estimate
    over all frames would take for slow correlation. A mean shift between
    train and test therefore shows up in the shift check rather than as a
    long correlation time, and the lag structure is measured at every lag,
    however the sets interleave. On short data this centring biases tau_int
    a little low (about 7% for one trajectory of 50-75 tau_int), so use a
    ``gap_factor`` of 4 or more for short single trajectories.

    Two checks are made:

    Leakage
        A feature can set the leakage window only if it is autocorrelated at
        lags 1..10, at level ``alpha / n_features``. The test is a
        Ljung-Box statistic that stays valid when the variance changes
        between frames or trajectories (Dalla, Giraitis and Phillips 2022),
        on the feature's normal scores: its ranks over all frames, mapped to
        a normal distribution, so heavy tails cannot decide it. On data of
        up to 1000 frames, p-values near the threshold come from
        permutations instead. A feature whose most common value covers at
        least half the frames and whose other frames (events) are too few
        for Ljung-Box is tested by how often its events fall within 10
        frames of each other, against placing each set's events at random
        among its frames, and, if the events take two or more values, by
        whether successive events have similar values. A feature's memory is
        its tau_int, unless one of these is more than 1.25 times longer: the
        tau_int of its ranks (heavy-tailed noise can hide correlation from
        tau_int); 1/2 + sum |rho(k)| over the lags clear of noise, when one of
        them is negative (anticorrelated or oscillating motion, whose tau_int
        can be near zero); or, for a feature that sits at one value at least
        half the time and whose other values pass the persistence test, how
        long those values stay correlated, measured over frame distances. The
        autocorrelated feature with the
        longest memory sets ``window = round(gap_factor * (memory - 1/2))``;
        ``memory - 1/2`` is 0 for uncorrelated data. No test frame may have
        a train frame within ``window`` frames in the same trajectory.
        Independent frames still fail by chance in up to about ``alpha`` of
        random splits, when a feature passes the test by chance.

    Distribution shift
        The train and test distributions of every feature are compared with
        a two-sample KS test. Frames are correlated, so the p-value uses each
        set's effective sample size in place of its frame count:
        n^2 / (n + 2 sum_k P(k) rho(k)), with P(k) the number of the set's
        frame pairs k apart; for a contiguous block this is n / (2 tau_int).
        For a feature that this would fail, the size is also computed for the
        indicators 1{x <= u} at the 0.1, 0.25, 0.5, 0.75 and 0.9 quantiles,
        from which the KS statistic is built, and each set uses the smallest;
        smaller sizes can only raise p, so they cannot change a pass. The
        split fails if any p-value is below ``alpha / n_features``. The
        limiting feature is the one with the smallest p-value. The check is
        conservative for Gaussian-like features and much weaker for discrete
        ones, whose ties make the KS test conservative too.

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
        varies over the train and test frames (it is ignored).
    """
    x = _as_2d(x)
    n_frames, n_features = x.shape
    if n_features == 0:
        raise ValueError(
            f"x has no feature columns (shape {x.shape}); validate_split needs at least one "
            "feature to judge the split"
        )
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
    # Estimate on each trajectory's span from its first to its last train or
    # test frame. Frames outside it (an equilibration period left out, say)
    # say nothing about the split, and a transient there would distort tau_int.
    span = np.zeros(n_frames, dtype=bool)
    for seg in segments:
        here = np.flatnonzero(groups[seg] != UNUSED)
        if here.size:
            span[seg.start + here[0] : seg.start + here[-1] + 1] = True
    position = np.cumsum(span) - 1
    xs, ts = x[span], traj_ids[span]
    span_segments = runs(ts)
    train_s, test_s = position[train_idx], position[test_idx]
    gs, long_run = _label_unused(groups[span], span_segments)

    # Features and their normal scores are estimated together, over all span
    # frames (long gaps centred with the set before them) and, if there are
    # long gaps, with those gaps cut out.
    zs = _normal_scores(xs)
    both = np.hstack([xs, zs])
    xcols, zcols = np.arange(n_features), np.arange(n_features, 2 * n_features)
    est_all = _estimate_tau(both, ts, gs)
    est, est_z = _columns(est_all, xcols), _columns(est_all, zcols)
    use_cut = np.zeros(n_features, dtype=bool)
    cut_reasons = {}
    if long_run.any():
        keep = ~long_run
        kept = np.flatnonzero(keep)
        piece = np.cumsum(np.r_[True, (np.diff(kept) > 1) | (ts[kept[1:]] != ts[kept[:-1]])])
        cut = (xs[keep], piece, gs[keep], np.cumsum(keep) - 1)
        est_cut_all = _estimate_tau(both[keep], piece, gs[keep])
        est_cut, est_cut_z = _columns(est_cut_all, xcols), _columns(est_cut_all, zcols)
        # Cutting a trajectory at one or two gaps costs its pieces little, so a
        # cut estimate is then trusted even if short pieces make it warn. Cut at
        # many gaps (buffers between chunks), the pieces can be too short to
        # measure tau_int at all, so the cut estimate must then raise no warning.
        starts = np.flatnonzero(long_run & ~np.r_[False, long_run[:-1]])
        few = np.unique(ts[starts], return_counts=True)[1].max() <= 2
        cut_reasons = _unreliable_reasons(est_cut)

        def switch(full, part, part_reasons):
            return np.array(
                [
                    (few or j not in part_reasons)
                    and not part.zero[j]
                    and not part.from_blocks[j]
                    and np.isfinite(full.tau[j])
                    and full.tau[j] > GAP_RATIO * max(part.tau[j], 0.5)
                    for j in range(n_features)
                ]
            )

        use_cut = switch(est, est_cut, cut_reasons)
        # The ranks get their own decision: heavy tails can hide a level change
        # in a gap from x but not from its ranks.
        use_cut_z = use_cut | switch(est_z, est_cut_z, _unreliable_reasons(est_cut_z))
        if use_cut.any():
            est = _merge_estimates(est, est_cut, use_cut)
        if use_cut_z.any():
            est_z = _merge_estimates(est_z, est_cut_z, use_cut_z)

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
    reasons = {j: r for j, r in _unreliable_reasons(est).items() if not use_cut[j]}
    reasons.update({j: r for j, r in cut_reasons.items() if use_cut[j] and active[j]})
    _warn_unreliable(est, feature_names, stacklevel=2, reasons=dict(sorted(reasons.items())))

    threshold = alpha / n_features
    gate = _autocorrelation_test(xs, zs, ts, gs, threshold)
    ac_pvalue = np.where(varying, gate.pvalue, np.nan)
    autocorrelated = active & (gate.pvalue < threshold)
    # The values' memory, like tau_int, must not count a level change inside
    # a discarded gap: with long gaps it is measured again with them cut out.
    value_memory = gate.value_memory.copy()
    if long_run.any() and np.isfinite(value_memory).any():
        x_cut, t_cut, g_cut, _ = cut
        h_cut = min(LJUNG_BOX_LAGS, max(s.stop - s.start for s in runs(t_cut)) - 1)
        rng = np.random.default_rng(0)
        for j in np.flatnonzero(np.isfinite(value_memory)):
            level = threshold / 2 if gate.by_events[j] else threshold
            part = np.nan
            if h_cut >= 1:
                part = _value_check(x_cut[:, j], t_cut, g_cut, h_cut, level, rng)[1]
            if use_cut[j] or not np.isfinite(part) or value_memory[j] > GAP_RATIO * max(part, 0.5):
                value_memory[j] = part

    # How long each feature's neighbours stay related: tau_int, unless its
    # ranks stay correlated much longer (heavy-tailed noise hides correlation
    # from tau_int), its autocorrelation changes sign (anticorrelated or
    # oscillating motion, whose tau_int can be near zero), or the values it
    # takes away from its most common value stay correlated much longer.
    memory = tau.copy()
    source = np.zeros(n_features, dtype=int)
    for j in np.flatnonzero(active):
        options = []
        envelope, negative = _envelope(est, j, len(xs))
        if negative:
            options.append((envelope, 1))
        if not est_z.zero[j]:
            options.append((float(est_z.tau[j]), 2))
            envelope, negative = _envelope(est_z, j, len(xs))
            if negative:
                options.append((envelope, 3))
        if np.isfinite(value_memory[j]):
            options.append((float(value_memory[j]), 4))
        if options:
            longest, which = max(options)
            if longest > MEMORY_RATIO * max(tau[j], 0.5):
                memory[j], source[j] = longest, which
    # A memory longer than tau_int needs the same length of data to be trusted.
    lengths = np.array([s.stop - s.start for s in span_segments])
    limit = 1.0 / MIN_TAUS_PER_TRAJECTORY
    short = [
        j
        for j in np.flatnonzero(autocorrelated & (source > 0))
        if np.minimum(lengths, memory[j] - 0.5).sum() / lengths.sum() > limit
    ]
    if short:
        worst = max(short, key=lambda j: memory[j])
        warnings.warn(
            f"the trajectories are too short to measure the memory of feature(s) "
            f"{list_some(feature_names[j] for j in short)}, which is longer than their tau_int: "
            f"for {feature_names[worst]}, {_MEMORY_WORDS[source[worst]]} {memory[worst]:.1f} "
            f"frames, and more than {limit:.0%} of the frames lie within "
            "that of the start of their trajectory. Treat it as a lower bound.",
            DiagnosticWarning,
            stacklevel=2,
        )

    failures = []
    limiting = None

    # Leakage: are test frames separated from train frames by the memory?
    window = 0
    slowest = None
    if autocorrelated.any():
        candidates = np.where(autocorrelated, memory, -np.inf)
        slowest = int(np.argmax(candidates))
        if np.isfinite(candidates[slowest]):
            window = max(int(round(gap_factor * (candidates[slowest] - 0.5))), 0)
    distance = _nearest_train_distance(n_frames, train_idx, test_idx, segments)
    adjacent = float(np.mean(distance <= window)) if window > 0 else 0.0
    if adjacent > 0:
        limiting = feature_names[slowest]
        measure = f"tau_int = {tau[slowest]:.1f} frames"
        if source[slowest]:
            measure += f", but {_MEMORY_WORDS[source[slowest]]} {memory[slowest]:.1f} frames"
        failures.append(
            f"{_percent(adjacent)} of test frames have a train frame within {window} "
            f"frame(s), which is {gap_factor:g} correlation times of "
            f"'{limiting}' ({measure})"
        )

    # Distribution shift: KS test with each set's effective sample size. The
    # indicators 1{x <= u} can only shrink the sizes, so they are computed
    # just for features that would otherwise fail.
    statistic = np.zeros(n_features)
    pvalue = np.ones(n_features)
    n_frames_s = len(xs)
    set_pairs = [
        (train_idx.size, _set_pairs(train_s, span_segments, n_frames_s)),
        (test_idx.size, _set_pairs(test_s, span_segments, n_frames_s)),
    ]
    n_train = _effective_sizes(*set_pairs[0], est)
    n_test = _effective_sizes(*set_pairs[1], est)
    n_train[within_constant] = train_idx.size
    n_test[within_constant] = test_idx.size

    def ks_pvalue(j, n_tr, n_te):
        scale = np.sqrt(n_tr * n_te / (n_tr + n_te))
        return kstwobign.sf(statistic[j] * scale)

    for j in np.flatnonzero(varying):
        statistic[j] = ks_2samp(x[train_idx, j], x[test_idx, j]).statistic
        pvalue[j] = ks_pvalue(j, n_train[j], n_test[j])
    recheck = np.flatnonzero(active & ~(pvalue >= threshold))
    used_s = np.concatenate([train_s, test_s])
    for cut_version in (False, True):
        cols = recheck[use_cut[recheck] == cut_version]
        if not cols.size:
            continue
        if cut_version:
            x_v, t_v, g_v, where = cut
            used_v = where[used_s]
        else:
            x_v, t_v, g_v, used_v = xs, ts, gs, used_s
        ind_train, ind_test = _indicator_sizes(x_v[:, cols], t_v, g_v, used_v, set_pairs)
        for i, j in enumerate(cols):
            n_train[j] = min(n_train[j], ind_train[i])
            n_test[j] = min(n_test[j], ind_test[i])
            pvalue[j] = ks_pvalue(j, n_train[j], n_test[j])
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
        memory=memory,
    )
