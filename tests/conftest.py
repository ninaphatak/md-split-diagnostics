import numpy as np
import pytest
from scipy.signal import lfilter


def ar1(phi: float, n: int, n_features: int = 1, seed: int = 0) -> np.ndarray:
    """Stationary unit-variance AR(1): x_t = phi * x_{t-1} + sqrt(1 - phi^2) * eps_t."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal((n, n_features)) * np.sqrt(1 - phi**2)
    eps[0] = rng.standard_normal(n_features)  # start in the stationary distribution
    return lfilter([1.0], [1.0, -phi], eps, axis=0)


def ar1_tau_int(phi: float) -> float:
    """Exact integrated autocorrelation time, convention 1/2 + sum rho(k)."""
    return (1 + phi) / (2 * (1 - phi))


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


def ar2(a1: float, a2: float, n: int, seed: int = 0) -> np.ndarray:
    """Stationary unit-variance AR(2): x_t = a1 x_{t-1} + a2 x_{t-2} + noise, shape (n, 1)."""
    rng = np.random.default_rng(seed)
    burn = 2000
    noise = rng.standard_normal(n + burn)
    x = lfilter([1.0], [1.0, -a1, -a2], noise)[burn:]
    var = (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1**2))
    return (x / np.sqrt(var)).reshape(-1, 1)


def ar2_tau_int(a1: float, a2: float, n_lags: int = 100_000) -> float:
    """Exact tau_int of AR(2) from its autocorrelation recursion."""
    rho = np.empty(n_lags)
    rho[0] = 1.0
    rho[1] = a1 / (1 - a2)
    for k in range(2, n_lags):
        rho[k] = a1 * rho[k - 1] + a2 * rho[k - 2]
    return 0.5 + rho[1:].sum()
