"""Input checks shared by the diagnostics and split constructors.

Every check raises ``ValueError`` with a message that says what was wrong and
how to fix it, so that bad input fails loudly instead of producing a
plausible-looking but wrong number.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "DiagnosticWarning",
    "as_index_array",
    "as_traj_ids",
    "check_finite",
    "list_some",
    "runs",
]

# Integer-valued floats are exact up to 2**53; beyond that, distinct labels or
# indices can round to the same integer.
_EXACT_FLOAT_INT = 2.0**53


class DiagnosticWarning(UserWarning):
    """A diagnostic ran, but its result may not be trustworthy.

    Raised, for example, when a trajectory is too short to estimate a
    correlation time, or when a feature never varies. Turn these into errors
    with ``warnings.simplefilter("error", DiagnosticWarning)``.
    """


def list_some(items, limit: int = 10) -> str:
    """``[a, b, c]``, or the first ``limit`` items and how many more there are."""
    items = list(items)
    shown = ", ".join(str(i) for i in items[:limit])
    more = f" and {len(items) - limit} more" if len(items) > limit else ""
    return f"[{shown}]{more}"


def _as_whole_numbers(arr: np.ndarray, name: str, what: str) -> np.ndarray:
    """Return a numeric array of whole numbers as int64, or raise."""
    if arr.dtype == bool or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"{name} must be {what}, got an array of dtype {arr.dtype}")
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size and np.issubdtype(arr.dtype, np.unsignedinteger):
            if arr.max() > np.iinfo(np.int64).max:
                raise ValueError(f"{name} has values too large for {what}: max {arr.max()}")
        return arr.astype(np.int64)
    if np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must be {what}, got complex values")
    flat = arr.ravel()
    # A float holds whole numbers exactly only up to 2**(mantissa bits + 1),
    # 2**24 for float32; capped at 2**53 so the cast to int64 cannot overflow.
    limit = min(2.0 ** (np.finfo(arr.dtype).nmant + 1), _EXACT_FLOAT_INT)
    for bad, problem in (
        (~np.isfinite(flat), "NaN or infinite"),
        (np.abs(flat) >= limit, f"too large to hold exactly as {arr.dtype} (|x| >= {limit:.0f})"),
        (flat != np.round(flat), "not whole numbers"),
    ):
        bad = bad & np.isfinite(flat) if problem != "NaN or infinite" else bad
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"{name} must be {what}, but {int(bad.sum())} value(s) are {problem}; the "
                f"first is {flat[first]!r}, at position {first}"
            )
    return arr.astype(np.int64)


def as_traj_ids(traj_ids: np.ndarray | None, n_frames: int) -> np.ndarray:
    """Return ``traj_ids`` as an int array, checking shape and contiguity.

    ``None`` means a single trajectory. Each trajectory must occupy one
    contiguous run of frames, in time order: ``[0, 0, 1, 1]`` and
    ``[1, 1, 0, 0]`` are fine, ``[0, 1, 0, 1]`` is not, because frames of
    trajectory 0 would then be treated as neighbours of frames of trajectory 1.
    """
    if traj_ids is None:
        return np.zeros(n_frames, dtype=np.int64)
    traj_ids = np.asarray(traj_ids)
    if traj_ids.shape != (n_frames,):
        raise ValueError(f"traj_ids must have shape ({n_frames},), got {traj_ids.shape}")
    traj_ids = _as_whole_numbers(traj_ids, "traj_ids", "integer trajectory labels")
    if traj_ids.size > 1:
        run_starts = np.flatnonzero(traj_ids[1:] != traj_ids[:-1]) + 1
        labels = traj_ids[np.concatenate([[0], run_starts])]
        if len(np.unique(labels)) != len(labels):
            seen: set = set()
            repeated = next(lab for lab in labels.tolist() if lab in seen or seen.add(lab))
            raise ValueError(
                "frames of each trajectory must be contiguous and in time order, but "
                f"trajectory {repeated} appears in more than one run of frames. "
                "Concatenate the trajectories one after another, e.g. sort by "
                "(traj_id, time) before calling."
            )
    return traj_ids


def runs(traj_ids: np.ndarray) -> list[slice]:
    """The contiguous run of frames of each trajectory, in order of appearance."""
    n = len(traj_ids)
    cuts = np.flatnonzero(traj_ids[1:] != traj_ids[:-1]) + 1
    bounds = np.concatenate([[0], cuts, [n]]).astype(int)
    return [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def check_finite(x: np.ndarray) -> None:
    """Raise if ``x`` (2-D, frames x features) holds NaN or infinity."""
    bad = ~np.isfinite(x)
    if bad.any():
        cols = np.flatnonzero(bad.any(axis=0))
        first_row = int(np.flatnonzero(bad.any(axis=1))[0])
        raise ValueError(
            f"x contains {int(bad.sum())} NaN or infinite value(s), in feature column(s) "
            f"{list_some(cols.tolist())} (first at frame {first_row}). Remove or fill "
            "those frames first; dropping frames from the middle of a trajectory breaks "
            "the time spacing, so prefer splitting the trajectory at the gap."
        )


def as_index_array(idx: np.ndarray, n_frames: int, name: str) -> np.ndarray:
    """Return frame indices as an int array, checking they lie in ``[0, n_frames)``."""
    arr = np.asarray(idx)
    if arr.dtype == bool:
        raise ValueError(
            f"{name} must be integer frame indices, not a boolean mask; "
            f"use np.flatnonzero(mask)"
        )
    if arr.size == 0:
        return np.zeros(0, dtype=np.int64)
    arr = _as_whole_numbers(arr, name, "integer frame indices").ravel()
    if arr.min() < 0 or arr.max() >= n_frames:
        raise ValueError(
            f"{name} must lie in [0, {n_frames}), got values from {arr.min()} to {arr.max()}"
        )
    return arr
