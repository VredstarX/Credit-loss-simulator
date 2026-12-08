"""One-period credit losses for a portfolio of n borrowers.

Notation (see docs/math.md):
    ead[i]  exposure at default of borrower i, in dollars       (EAD_i)
    lgd[i]  loss given default, a fraction in [0, 1]            (LGD_i)
    pd[i]   one-year probability of default, in [0, 1]          (p_i)
    D_i     default indicator, Bernoulli(p_i)
    L       portfolio loss, sum_i EAD_i * LGD_i * D_i

This module covers milestone A1: defaults are independent.
"""

import numpy as np


def _validate_portfolio(ead: np.ndarray, lgd: np.ndarray, pd: np.ndarray) -> None:
    """Raise ValueError if the three arrays cannot describe a portfolio."""
    if not (ead.shape == lgd.shape == pd.shape) or ead.ndim != 1:
        raise ValueError("ead, lgd and pd must be 1-D arrays of the same length")
    if np.any(ead < 0):
        raise ValueError("exposures must be non-negative")
    if np.any((lgd < 0) | (lgd > 1)):
        raise ValueError("loss given default must lie in [0, 1]")
    if np.any((pd < 0) | (pd > 1)):
        raise ValueError("probabilities of default must lie in [0, 1]")


def loss_given_default_amounts(ead: np.ndarray, lgd: np.ndarray) -> np.ndarray:
    """Dollar loss w_i = EAD_i * LGD_i if borrower i defaults."""
    return ead * lgd


def expected_loss(ead: np.ndarray, lgd: np.ndarray, pd: np.ndarray) -> float:
    """E[L] = sum_i w_i * p_i.

    Follows from linearity of expectation, so it holds with or without
    independence between defaults.
    """
    _validate_portfolio(ead, lgd, pd)
    w = loss_given_default_amounts(ead, lgd)
    return float(np.sum(w * pd))


def loss_variance_independent(ead: np.ndarray, lgd: np.ndarray, pd: np.ndarray) -> float:
    """Var(L) = sum_i w_i^2 * p_i * (1 - p_i), valid only for independent defaults.

    Independence makes every Cov(D_i, D_j) with i != j zero, so only the
    diagonal terms Var(D_i) = p_i (1 - p_i) survive.
    """
    _validate_portfolio(ead, lgd, pd)
    w = loss_given_default_amounts(ead, lgd)
    return float(np.sum(w**2 * pd * (1.0 - pd)))


def simulate_default_indicators_independent(
    pd: np.ndarray, n_simulations: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw independent default indicators.

    Returns a boolean array of shape (n_simulations, n_borrowers); entry
    [s, i] is True when borrower i defaults in scenario s. Borrower i
    defaults when a Uniform(0, 1) draw falls below p_i, which happens with
    probability exactly p_i.
    """
    uniforms = rng.random((n_simulations, pd.size))
    return uniforms < pd  # pd broadcasts across the scenario axis


def simulate_losses_independent(
    ead: np.ndarray,
    lgd: np.ndarray,
    pd: np.ndarray,
    n_simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate n_simulations independent draws of the portfolio loss L.

    Returns a 1-D array of length n_simulations, in the same units as ead.
    """
    _validate_portfolio(ead, lgd, pd)
    if n_simulations < 1:
        raise ValueError("n_simulations must be at least 1")
    defaults = simulate_default_indicators_independent(pd, n_simulations, rng)
    w = loss_given_default_amounts(ead, lgd)
    # Matrix-vector product: each row of defaults (one scenario) dotted with w.
    return defaults @ w


def monte_carlo_mean(samples: np.ndarray) -> tuple[float, float]:
    """Sample mean and its standard error s / sqrt(N).

    By the central limit theorem, the sample mean is approximately normal
    around the true mean with this standard deviation when N is large.
    """
    n = samples.size
    mean = float(np.mean(samples))
    standard_error = float(np.std(samples, ddof=1) / np.sqrt(n))
    return mean, standard_error


def monte_carlo_variance(samples: np.ndarray) -> tuple[float, float]:
    """Sample variance and an approximate standard error.

    For N independent draws, Var(s^2) is approximately (mu_4 - sigma^4) / N,
    where mu_4 is the fourth central moment. Both are replaced by sample
    estimates. This is a large-N approximation.
    """
    n = samples.size
    centred = samples - np.mean(samples)
    variance = float(np.var(samples, ddof=1))
    fourth_moment = float(np.mean(centred**4))
    standard_error = float(np.sqrt(max(fourth_moment - variance**2, 0.0) / n))
    return variance, standard_error
