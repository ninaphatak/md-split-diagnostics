"""Train/test split constructors. Both return (train_idx, test_idx) as sorted int arrays."""

from __future__ import annotations

import numbers

import numpy as np

from ._checks import as_traj_ids, runs

__all__ = ["blocked_split", "random_split"]


def _check_test_frac(test_frac: float) -> None:
    if not 0 < test_frac < 1:
        raise ValueError(f"test_frac must be between 0 and 1, got {test_frac}")


def _check_n_frames(n_frames) -> int:
    if isinstance(n_frames, bool) or not isinstance(n_frames, numbers.Integral):
        raise ValueError(f"n_frames must be an integer, got {n_frames!r}")
    if n_frames < 2:
        raise ValueError(f"need at least 2 frames to split, got {n_frames}")
    return int(n_frames)


def random_split(
    n_frames: int,
    test_frac: float = 0.2,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assign each frame to test independently at random (frame-level split).

    This is the leaky baseline: on correlated data nearly every test frame
    has a train frame as an immediate neighbour.
    """
    _check_test_frac(test_frac)
    n_frames = _check_n_frames(n_frames)
    n_test = int(round(n_frames * test_frac))
    if not 0 < n_test < n_frames:
        raise ValueError(
            f"test_frac={test_frac} of {n_frames} frames leaves an empty train or test set"
        )
    rng = np.random.default_rng(seed)
    frames = rng.permutation(n_frames)
    return np.sort(frames[n_test:]), np.sort(frames[:n_test])


def blocked_split(
    n_frames: int,
    test_frac: float = 0.2,
    gap: float = 0,
    traj_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use contiguous time blocks for train and test, with ``gap`` frames dropped between them.

    The test block is the end of the trajectory. Gap frames belong to
    neither set; a fractional ``gap`` is rounded up. Set ``gap`` to a few
    tau_int. With several trajectories, each trajectory is split the same
    way, so the test set takes about ``test_frac`` of every trajectory.
    """
    _check_test_frac(test_frac)
    n_frames = _check_n_frames(n_frames)
    if not np.isfinite(gap):
        raise ValueError(
            f"gap must be a finite number of frames, got {gap}. If you computed it from "
            "tau_int, use np.nanmax(tau): a feature that never varies has tau_int = NaN."
        )
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap}")

    single = traj_ids is None
    traj_ids = as_traj_ids(traj_ids, n_frames)

    train_indices = []
    test_indices = []
    for run in runs(traj_ids):
        try:
            train_idx, test_idx = _blocked_one(run.stop - run.start, test_frac, gap)
        except ValueError as err:
            if single:
                raise
            raise ValueError(
                f"trajectory {traj_ids[run.start]} (frames {run.start} to {run.stop - 1}): "
                f"{err}; or leave it out"
            ) from None
        train_indices.append(train_idx + run.start)
        test_indices.append(test_idx + run.start)

    return np.sort(np.concatenate(train_indices)), np.sort(np.concatenate(test_indices))


def _blocked_one(
    n_frames: int,
    test_frac: float,
    gap: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Blocked split of one trajectory, as frame offsets from its first frame."""
    n_test = int(round(n_frames * test_frac))
    n_gap = int(np.ceil(gap))
    frames = f"{n_frames} frame is" if n_frames == 1 else f"{n_frames} frames are"
    if n_frames - n_gap < 2:
        # No test_frac leaves one train frame, the gap and one test frame.
        fix = f"; lower gap to at most {n_frames - 2}" if n_frames >= 2 else ""
        raise ValueError(
            f"{frames} too few for gap={gap}: no test_frac leaves room for a training frame, "
            f"{n_gap} gap frames and a test frame{fix}"
        )
    if n_test == 0:
        raise ValueError(
            f"{frames} too few for test_frac={test_frac}: it rounds to 0 test frames; raise "
            f"test_frac above {0.5 / n_frames:.3g}"
        )
    train_idx = np.arange(0, n_frames - n_test - n_gap)
    test_idx = np.arange(n_frames - n_test, n_frames)
    if train_idx.size == 0:
        raise ValueError(
            f"{frames} too few for test_frac={test_frac} and gap={gap}: {n_test} test and "
            f"{n_gap} gap frames leave no training frames; lower test_frac or gap"
        )
    return train_idx, test_idx
