"""Regenerate the numbers in docs/validation.md.

    pip install -e ".[validation]"
    python scripts/validation_report.py

Takes about a minute. Every number comes from synthetic data with a known
answer, so the results do not depend on any downloaded data set.
"""

import warnings

import numpy as np
from scipy.signal import lfilter

from md_split_diagnostics import (
    blocked_split,
    integrated_autocorrelation_time,
    split_test,
    validate_split,
)


def ar1(phi, n, n_features=1, seed=0):
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n, n_features)) * np.sqrt(1 - phi**2)
    eps[0] = rng.standard_normal(n_features)
    return lfilter([1.0], [1.0, -phi], eps, axis=0)


def ar1_tau(phi):
    return (1 + phi) / (2 * (1 - phi))


def mean_sd(values):
    return f"{np.mean(values):.2f} ± {np.std(values):.2f}"


def single_timescale():
    import emcee
    from pymbar import timeseries

    print("### Single time scale: AR(1), 20 repeats of 2000 tau_int each\n")
    print("| phi | exact | geyer (default) | sokal, c=5 | pymbar | emcee |")
    print("| --- | --- | --- | --- | --- | --- |")
    for phi in (0.5, 0.9, 0.99):
        n = int(2000 * ar1_tau(phi))
        x = ar1(phi, n, n_features=20, seed=2)
        geyer = integrated_autocorrelation_time(x)
        sokal = integrated_autocorrelation_time(x, method="sokal")
        pymbar = [timeseries.statistical_inefficiency(x[:, j], fft=False) / 2 for j in range(20)]
        emc = [emcee.autocorr.integrated_time(x[:, j], quiet=True)[0] / 2 for j in range(20)]
        print(
            f"| {phi} | {ar1_tau(phi):.2f} | {mean_sd(geyer)} | {mean_sd(sokal)} "
            f"| {mean_sd(pymbar)} | {mean_sd(emc)} |"
        )
    print()


def two_timescales():
    print("### Two time scales: fast AR(1) (tau 1.5) plus a slow one, 1,000,000 frames\n")
    print("| slow tau | slow share of variance | exact | geyer (default) | sokal, c=5 |")
    print("| --- | --- | --- | --- | --- |")
    for slow_phi, slow_w in ((0.98, 0.3), (0.995, 0.1), (0.999, 0.5)):
        exact = (1 - slow_w) * ar1_tau(0.5) + slow_w * ar1_tau(slow_phi)
        geyer, sokal = [], []
        for seed in range(3):
            fast = np.sqrt(1 - slow_w) * ar1(0.5, 1_000_000, seed=seed)
            slow = np.sqrt(slow_w) * ar1(slow_phi, 1_000_000, seed=seed + 1000)
            geyer.append(integrated_autocorrelation_time(fast + slow)[0])
            sokal.append(integrated_autocorrelation_time(fast + slow, method="sokal")[0])
        print(
            f"| {ar1_tau(slow_phi):.1f} | {slow_w:.0%} | {exact:.1f} | {mean_sd(geyer)} "
            f"| {mean_sd(sokal)} |"
        )
    print()


def variance_of_mean():
    phi, n, repeats = 0.9, 5000, 2000
    x = ar1(phi, n, n_features=repeats, seed=7)
    observed = x.mean(axis=0).var()
    predicted = np.mean(x.var(axis=0) * 2 * integrated_autocorrelation_time(x) / n)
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


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    single_timescale()
    two_timescales()
    variance_of_mean()
    shift_check()
