"""Input checks shared by the diagnostics and split constructors.

Every check raises ``ValueError`` with a message that says what was wrong and
how to fix it, so that bad input fails loudly instead of producing a
plausible-looking but wrong number.
"""

from __future__ import annotations

import numpy as np

__all__ = ["DiagnosticWarning", "as_index_array", "as_traj_ids", "check_finite"]


class DiagnosticWarning(UserWarning):
    """A diagnostic ran, but its result may not be trustworthy.

    Raised, for example, when a trajectory is too short to estimate a
    correlation time, or when a feature never varies. Turn these into errors
    with ``warnings.simplefilter("error", DiagnosticWarning)``.
    """


def as_traj_ids(traj_ids: np.ndarray | None, n_frames: int) -> np.ndarray:
    """Return ``traj_ids`` as an int array, checking shape and contiguity.

    ``None`` means a single trajectory. Each trajectory must occupy one
    contiguous run of frames: ``[0, 0, 1, 1]`` is fine, ``[0, 1, 0, 1]`` is
    not, because frames of trajectory 0 would then be treated as neighbours
    of frames of trajectory 1.
    """
    if traj_ids is None:
        return np.zeros(n_frames, dtype=int)
    traj_ids = np.asarray(traj_ids)
    if traj_ids.shape != (n_frames,):
        raise ValueError(f"traj_ids must have shape ({n_frames},), got {traj_ids.shape}")
    if traj_ids.size and not np.issubdtype(traj_ids.dtype, np.integer):
        if not np.issubdtype(traj_ids.dtype, np.number) or np.any(traj_ids != np.round(traj_ids)):
            raise ValueError(f"traj_ids must be integer labels, got dtype {traj_ids.dtype}")
        traj_ids = traj_ids.astype(int)
    if traj_ids.size > 1:
        run_starts = np.flatnonzero(np.diff(traj_ids) != 0) + 1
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


def check_finite(x: np.ndarray) -> None:
    """Raise if ``x`` (2-D, frames x features) holds NaN or infinity."""
    bad = ~np.isfinite(x)
    if bad.any():
        cols = np.flatnonzero(bad.any(axis=0))
        first_row = int(np.flatnonzero(bad.any(axis=1))[0])
        raise ValueError(
            f"x contains {int(bad.sum())} NaN or infinite value(s), in feature column(s) "
            f"{cols.tolist()[:10]} (first at frame {first_row}). Remove or fill those "
            "frames first; dropping frames from the middle of a trajectory breaks the "
            "time spacing, so prefer splitting the trajectory at the gap."
        )


def as_index_array(idx: np.ndarray, n_frames: int, name: str) -> np.ndarray:
    """Return frame indices as an int array, checking they lie in ``[0, n_frames)``."""
    arr = np.asarray(idx)
    if arr.dtype == bool:
        raise ValueError(
            f"{name} must be integer frame indices, not a boolean mask; "
            f"use np.flatnonzero(mask)"
        )
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        if not np.issubdtype(arr.dtype, np.number) or np.any(arr != np.round(arr)):
            raise ValueError(f"{name} must be integer frame indices, got dtype {arr.dtype}")
    arr = arr.astype(int).ravel()
    if arr.size and (arr.min() < 0 or arr.max() >= n_frames):
        raise ValueError(
            f"{name} must lie in [0, {n_frames}), got values from {arr.min()} to {arr.max()}"
        )
    return arr
