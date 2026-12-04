"""Regenerate the tables in docs/validation.md.

    pip install -e ".[validation,examples]"
    python scripts/validation_report.py

Takes a few minutes. Every table uses synthetic data with a known answer,
except the last, which needs the alanine dipeptide data in ./data (from
scripts/alanine_dipeptide_demo.py) and is skipped when they are missing.
"""

import logging
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from conftest import ar1, ar1_tau_int, ar2, ar2_tau_int  # noqa: E402

from md_split_diagnostics import (  # noqa: E402
    DiagnosticWarning,
    blocked_split,
    integrated_autocorrelation_time,
    load_alanine_dipeptide,
    random_split,
    split_test,
    validate_split,
)
from md_split_diagnostics.data import ALANINE_FILE  # noqa: E402


def tau(x, **kwargs):
    return integrated_autocorrelation_time(x, **kwargs)


def mean_sd(values):
    return f"{np.mean(values):.2f} ± {np.std(values):.2f}"


def single_timescale():
    import emcee
    from pymbar import timeseries

    print("### Single time scale: AR(1), 20 repeats of 2000 tau_int each\n")
    print("| phi | exact | default (Geyer) | Sokal's window, c=5 | pymbar | emcee |")
    print("| --- | --- | --- | --- | --- | --- |")
    for phi in (0.5, 0.9, 0.99):
        n = int(2000 * ar1_tau_int(phi))
        x = ar1(phi, n, n_features=20, seed=2)
        geyer = tau(x)
        sokal = tau(x, method="sokal", check_blocks=False)
        pymbar = [timeseries.statistical_inefficiency(x[:, j], fft=False) / 2 for j in range(20)]
        emc = [emcee.autocorr.integrated_time(x[:, j], quiet=True)[0] / 2 for j in range(20)]
        print(
            f"| {phi} | {ar1_tau(phi):.2f} | {mean_sd(geyer)} | {mean_sd(sokal)} "
            f"| {mean_sd(pymbar)} | {mean_sd(emc)} |"
        )
    print()


def ar1_tau(phi):
    return ar1_tau_int(phi)


def two_timescales():
    print("### Two time scales: fast AR(1) (tau 1.5) plus a slow one, 1,000,000 frames\n")
    print(
        "| slow tau | slow share of variance | exact | default (Geyer) "
        "| Sokal's window alone | Sokal + block check |"
    )
    print("| --- | --- | --- | --- | --- | --- |")
    for slow_phi, slow_w in ((0.98, 0.3), (0.995, 0.1), (0.999, 0.5)):
        exact = (1 - slow_w) * ar1_tau(0.5) + slow_w * ar1_tau(slow_phi)
        geyer, sokal, checked = [], [], []
        for seed in range(3):
            fast = np.sqrt(1 - slow_w) * ar1(0.5, 1_000_000, seed=seed)
            slow = np.sqrt(slow_w) * ar1(slow_phi, 1_000_000, seed=seed + 1000)
            geyer.append(tau(fast + slow)[0])
            sokal.append(tau(fast + slow, method="sokal", check_blocks=False)[0])
            checked.append(tau(fast + slow, method="sokal")[0])
        print(
            f"| {ar1_tau(slow_phi):.1f} | {slow_w:.0%} | {exact:.1f} | {mean_sd(geyer)} "
            f"| {mean_sd(sokal)} | {mean_sd(checked)} |"
        )
    print()


def oscillation():
    print(
        "### Oscillating fast motion: a vibration (AR(2), period 10 frames) plus a slow "
        "AR(1), 200,000 frames\n"
    )
    print("| vibration damping r | slow tau | slow share | exact | Geyer's sum alone | default |")
    print("| --- | --- | --- | --- | --- | --- |")
    cases = ((0.9, 0.995, 0.1), (0.9, 0.98, 0.3), (0.7, 0.995, 0.1), (0.8, 0.98, 0.3))
    for r, slow_phi, slow_w in cases:
        a1, a2 = 2 * r * np.cos(2 * np.pi / 10), -(r**2)
        exact = (1 - slow_w) * ar2_tau_int(a1, a2) + slow_w * ar1_tau(slow_phi)
        raw, default = [], []
        for seed in range(3):
            x = np.sqrt(1 - slow_w) * ar2(a1, a2, 200_000, seed=seed) + np.sqrt(slow_w) * ar1(
                slow_phi, 200_000, seed=seed + 1000
            )
            raw.append(tau(x, check_blocks=False)[0])
            default.append(tau(x)[0])
        print(
            f"| {r} | {ar1_tau(slow_phi):.1f} | {slow_w:.0%} | {exact:.1f} | {mean_sd(raw)} "
            f"| {mean_sd(default)} |"
        )
    print()


def variance_of_mean():
    phi, n, repeats = 0.9, 5000, 2000
    x = ar1(phi, n, n_features=repeats, seed=7)
    observed = x.mean(axis=0).var()
    predicted = np.mean(x.var(axis=0) * 2 * tau(x) / n)
    naive = np.mean(x.var(axis=0) / n)
    print("### Variance of the mean: AR(1), tau 9.5, 2000 repeats of 5000 frames\n")
    print("| | variance of the sample mean |")
    print("| --- | --- |")
    print(f"| observed across repeats | {observed:.2e} |")
    print(f"| predicted, var(x) * 2 tau_int / n | {predicted:.2e} |")
    print(f"| predicted if frames were independent | {naive:.2e} |")
    print()


def shift_check():
    n, repeats = 20_000, 300
    print(
        "### Distribution-shift check: share of 300 blocked splits (gap 10 tau_int) "
        "flagged at alpha = 0.05\n"
    )
    print("| tau_int | test block shifted by | validate_split | uncorrected KS (split_test) |")
    print("| --- | --- | --- | --- |")
    for phi in (0.9, 0.99):
        x = ar1(phi, n, n_features=repeats, seed=11)
        train, test = blocked_split(n, 0.2, gap=int(10 * ar1_tau(phi)))
        for shift in (0.0, 0.25, 0.5, 1.0):
            shifted = x.copy()
            shifted[test] += shift
            ours = [
                validate_split(shifted[:, j], train, test).ks_pvalue[0] < 0.05
                for j in range(repeats)
            ]
            naive = [
                split_test(shifted[:, j], train, test)["ks_pvalue"][0] < 0.05
                for j in range(repeats)
            ]
            print(
                f"| {ar1_tau(phi):.1f} | {shift} SD | {np.mean(ours):.0%} | {np.mean(naive):.0%} |"
            )
    print()


def sparse_sets():
    n, repeats = 50_000, 100
    print(
        "### Sets that use every 10th frame: AR(1) with tau 99.5, 50,000 frames, "
        "100 repeats\n"
    )
    print("| split | test block shifted by | share failed |")
    print("| --- | --- | --- |")
    train, test = np.arange(0, 40_000, 10), np.arange(41_000, n, 10)
    for shift in (0.0, 1.0):
        failed = 0
        for s in range(repeats):
            x = ar1(0.99, n, seed=3000 + s)
            x[41_000:] += shift
            failed += not validate_split(x, train, test).passed
        print(f"| blocked, 10 tau_int gap | {shift} SD | {failed / repeats:.0%} |")
    failed = 0
    frames = np.arange(0, n, 10)
    for s in range(repeats):
        is_test = np.random.default_rng(s).random(frames.size) < 0.2
        failed += not validate_split(
            ar1(0.99, n, seed=4000 + s), frames[~is_test], frames[is_test]
        ).passed
    print(f"| random over the same frames | 0.0 SD | {failed / repeats:.0%} |")
    print()


def bursts(g, n):
    """Zero except 20 bursts of 5 frames, each at its own independent level."""
    x = np.zeros(n)
    for start in g.choice(n - 5, 20, replace=False):
        x[start : start + 5] = 1 + g.exponential() + 0.1 * g.normal(size=5)
    return x


def independent_frames():
    print("### Random splits of independent frames: share failed over 200 repeats\n")
    print("| features | frames | failed | of which on leakage |")
    print("| --- | --- | --- | --- |")

    def spread(g, n):  # 10 trajectories, standard deviation 0.5 or 2
        sd = np.repeat(np.tile([0.5, 2.0], 5), n // 10)[:, None]
        return g.normal(size=(n, 50)) * sd

    kinds = (
        ("1 Gaussian", 1000, 1, lambda g, n: g.normal(size=(n, 1))),
        ("10 Gaussian", 1000, 1, lambda g, n: g.normal(size=(n, 10))),
        ("50 Gaussian", 1000, 1, lambda g, n: g.normal(size=(n, 50))),
        ("50 Gaussian", 5000, 1, lambda g, n: g.normal(size=(n, 50))),
        ("50 Gaussian", 150, 1, lambda g, n: g.normal(size=(n, 50))),
        ("50 Gaussian", 100, 1, lambda g, n: g.normal(size=(n, 50))),
        ("50 Gaussian, 100 trajectories of 20", 2000, 100, lambda g, n: g.normal(size=(n, 50))),
        ("50 Gaussian, spread 0.5 or 2 by trajectory", 1000, 10, spread),
        ("50 lognormal (sigma 2)", 1000, 1, lambda g, n: g.lognormal(0, 2, (n, 50))),
        ("10 binary, 0.5% ones", 1000, 1, lambda g, n: (g.random((n, 10)) < 0.005) * 1.0),
        ("50 binary, 5.5% ones", 1000, 1, lambda g, n: (g.random((n, 50)) < 0.055) * 1.0),
        ("50 binary, 45% ones", 5000, 1, lambda g, n: (g.random((n, 50)) < 0.45) * 1.0),
        ("20 Poisson counts (mean 0.5)", 1000, 1, lambda g, n: g.poisson(0.5, (n, 20)) * 1.0),
        (
            "20 zero 90% of the time, else normal",
            4000,
            1,
            lambda g, n: np.where(g.random((n, 20)) < 0.9, 0.0, g.normal(2, 1, (n, 20))),
        ),
    )
    for label, n, n_traj, make in kinds:
        traj_ids = np.repeat(np.arange(n_traj), n // n_traj)
        failed = leak = 0
        for s in range(200):
            x = make(np.random.default_rng(10_000 + s), n)
            report = validate_split(x, *random_split(n, 0.2, seed=20_000 + s), traj_ids=traj_ids)
            failed += not report.passed
            leak += report.adjacent_fraction > 0
        print(f"| {label} | {n} | {failed / 200:.1%} | {leak / 200:.1%} |")
    print()


def markov_flag(n, on, lag1, g):
    up, down = on * (1 - lag1), (1 - on) * (1 - lag1)
    flag = np.zeros(n)
    flag[0] = g.random() < on
    u = g.random(n)
    for t in range(1, n):
        flag[t] = (u[t] >= down) if flag[t - 1] else (u[t] < up)
    return flag


def episodes(g, n, mean_on, mean_off):
    """A two-state on/off chain with the given mean dwell times, in frames."""
    on = np.zeros(n, dtype=bool)
    on[0] = g.random() < mean_on / (mean_on + mean_off)
    u = g.random(n)
    for t in range(1, n):
        on[t] = (u[t] >= 1 / mean_on) if on[t - 1] else (u[t] < 1 / mean_off)
    return on


def bursty_features():
    print("### Features that are zero except in bursts: share of 50 honest blocked splits failed\n")
    print("| feature | frames | gap | failed | median window |")
    print("| --- | --- | --- | --- | --- |")

    def levels(g):  # 20 bursts of 5 frames, each at its own independent level
        return bursts(g, 20_000)

    def energy(g):  # bursts of about 3 frames, 2% of the time, one level per burst
        on = episodes(g, 20_000, 3, 147)
        x = np.zeros(20_000)
        starts = np.flatnonzero(on & ~np.r_[False, on[:-1]])
        ends = np.flatnonzero(on & ~np.r_[on[1:], False]) + 1
        for a, b in zip(starts, ends, strict=True):
            x[a:b] = g.normal(2, 1) + 0.05 * g.normal(size=b - a)
        return x

    def slow(g):  # episodes of about 20 frames every 220, values AR(1) 0.99 in real time
        on = episodes(g, 20_000, 20, 200)
        return np.where(on, 2 + ar1(0.99, 20_000, seed=int(g.integers(1 << 30)))[:, 0], 0.0)

    kinds = (
        ("20 bursts of 5 frames at independent levels", levels, 50),
        ("bursts of about 3 frames, one level each (2% of frames)", energy, 50),
        ("episodes of about 20 frames, values AR(1) 0.99 (tau_int 99.5)", slow, 400),
    )
    for label, make, gap in kinds:
        failed, windows = 0, []
        for s in range(50):
            g = np.random.default_rng(40_000 + s)
            x = np.column_stack([make(g), g.normal(size=(20_000, 4))])
            report = validate_split(x, *blocked_split(20_000, 0.2, gap=gap))
            failed += not report.passed
            windows.append(report.window)
        print(f"| {label} | 20000 | {gap} | {failed / 50:.0%} | {np.median(windows):.0f} |")
    print()


def leaky_frames():
    print("### Random splits that leak: share caught over 50 repeats\n")
    print("| features | frames | caught | median window |")
    print("| --- | --- | --- | --- |")

    def stuck(g, s):
        levels = np.repeat(g.normal(size=(10, 3)), 500, axis=0)
        return levels + g.normal(size=(5000, 3)), np.repeat(np.arange(10), 500)

    def stuck_flags(g, s):
        occupancy = np.repeat(g.choice([0.02, 0.3], (10, 3)), 500, axis=0)
        return (g.random(occupancy.shape) < occupancy) * 1.0, np.repeat(np.arange(10), 500)

    def dense_contact(g, s):
        return np.column_stack([markov_flag(300, 0.5, 0.5, g), g.normal(size=(300, 49))]), None

    def sparse_slow_values(g, s):
        values = 2.0 + ar1(0.995, 4000, n_features=3, seed=s)
        return np.where(g.random((4000, 3)) < 0.9, 0.0, values), None

    def anticorrelated(g, s):
        return ar1(-0.9, 5000, seed=s), None

    def oscillating(g, s):
        r = 0.98
        return ar2(2 * r * np.cos(np.pi / 2), -r * r, 5000, seed=s), None

    def heavy_noise(g, s):
        return ar1(0.95, 1000, seed=s)[:, 0] + 0.3 * g.standard_cauchy(1000), None

    def short(g, s):
        return ar1(0.6, 100, n_features=3, seed=s), None

    def two_state_values(g, s):
        state = np.cumsum(g.random(3000) < 0.005) % 2 == 1  # tau_int about 100
        x = np.where(g.random(3000) < 0.6, 0.0, np.where(state, 2.0, 1.0))
        return np.column_stack([x, g.normal(size=(3000, 9))]), None

    kinds = (
        ("3 Gaussian, trajectories at different levels (10 x 500)", stuck),
        ("3 binary, trajectories at 2% or 30% ones (10 x 500)", stuck_flags),
        ("persistent contact (50% on, lag-1 correlation 0.5) + 49 Gaussian", dense_contact),
        ("3 zero 90% of the time, values AR(1) 0.995", sparse_slow_values),
        ("anticorrelated AR(1), phi = -0.9", anticorrelated),
        ("oscillation, period 4, damping 0.98", oscillating),
        ("AR(1) 0.95 under Cauchy noise", heavy_noise),
        ("3 AR(1) 0.6", short),
        ("zero 60% of the time, else a slow two-state value, + 9 Gaussian", two_state_values),
    )
    for label, make in kinds:
        caught, windows = 0, []
        for s in range(50):
            g = np.random.default_rng(30_000 + s)
            x, traj_ids = make(g, s)
            report = validate_split(x, *random_split(len(x), 0.2, seed=s), traj_ids=traj_ids)
            caught += report.adjacent_fraction > 0
            windows.append(report.window)
        n = len(x)
        print(f"| {label} | {n} | {caught / 50:.0%} | {np.median(windows):.0f} |")
    print()


def alanine():
    if not (Path("data") / ALANINE_FILE).exists():
        print("(alanine dipeptide skipped: run scripts/alanine_dipeptide_demo.py first)\n")
        return
    try:
        ds = load_alanine_dipeptide("data")
    except Exception as err:  # noqa: BLE001 - any failure here only skips the table
        print(f"(alanine dipeptide skipped: {err})\n")
        return
    j = ds.feature_names.index("cos_phi")
    geyer = tau(ds.X, traj_ids=ds.traj_ids)[j]
    sokal = tau(ds.X, traj_ids=ds.traj_ids, method="sokal", check_blocks=False)[j]
    checked = tau(ds.X, traj_ids=ds.traj_ids, method="sokal")[j]
    print("### Alanine dipeptide cos_phi, 750,000 frames in 3 trajectories\n")
    print("| default (Geyer) | Sokal's window alone | Sokal + block check |")
    print("| --- | --- | --- |")
    print(f"| {geyer:.1f} | {sokal:.1f} | {checked:.1f} |")
    print()


if __name__ == "__main__":
    warnings.simplefilter("ignore", DiagnosticWarning)
    logging.disable(logging.CRITICAL)
    single_timescale()
    two_timescales()
    oscillation()
    variance_of_mean()
    shift_check()
    sparse_sets()
    independent_frames()
    leaky_frames()
    bursty_features()
    alanine()
