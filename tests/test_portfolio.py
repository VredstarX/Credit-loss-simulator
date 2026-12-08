"""Tests for milestone A1: independent defaults.

Analytical tests check the formulas against hand calculations.
Simulation tests check that Monte Carlo estimates agree with the formulas
within a stated number of standard errors, not to an arbitrary tolerance.
"""

import numpy as np
import pytest

from credit_risk.portfolio import (
    expected_loss,
    loss_variance_independent,
    monte_carlo_mean,
    monte_carlo_variance,
    simulate_losses_independent,
)

# A simulation estimate more than this many standard errors from the exact
# value fails. For a normal estimator, |error| > 4 SE has probability about
# 6e-5, so a correct implementation almost never fails by chance.
TOLERANCE_IN_STANDARD_ERRORS = 4.0


def homogeneous_portfolio(n_loans: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worked example from the notes: EAD = 1, LGD = 0.45, PD = 2%."""
    ead = np.full(n_loans, 1.0)
    lgd = np.full(n_loans, 0.45)
    pd = np.full(n_loans, 0.02)
    return ead, lgd, pd


def two_loan_portfolio() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heterogeneous case small enough to check by hand.

    Loan 1: w = 100 * 0.5 = 50,  p = 0.1
    Loan 2: w = 200 * 0.25 = 50, p = 0.3  (same w, different p)
    E[L]   = 50*0.1 + 50*0.3                     = 20
    Var(L) = 50^2 * 0.1*0.9 + 50^2 * 0.3*0.7     = 225 + 525 = 750
    """
    return np.array([100.0, 200.0]), np.array([0.5, 0.25]), np.array([0.1, 0.3])


# ---------- analytical formulas ----------

def test_expected_loss_worked_example():
    assert expected_loss(*homogeneous_portfolio()) == pytest.approx(0.9)


def test_variance_worked_example():
    assert loss_variance_independent(*homogeneous_portfolio()) == pytest.approx(0.3969)


def test_two_loan_portfolio_by_hand():
    assert expected_loss(*two_loan_portfolio()) == pytest.approx(20.0)
    assert loss_variance_independent(*two_loan_portfolio()) == pytest.approx(750.0)


def test_certain_outcomes_have_zero_variance():
    ead, lgd = np.array([10.0, 20.0]), np.array([1.0, 1.0])
    pd = np.array([0.0, 1.0])  # one never defaults, one always does
    assert expected_loss(ead, lgd, pd) == pytest.approx(20.0)
    assert loss_variance_independent(ead, lgd, pd) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "ead, lgd, pd",
    [
        (np.array([1.0]), np.array([0.5]), np.array([1.5])),        # PD > 1
        (np.array([1.0]), np.array([-0.1]), np.array([0.5])),       # LGD < 0
        (np.array([-1.0]), np.array([0.5]), np.array([0.5])),       # EAD < 0
        (np.array([1.0, 2.0]), np.array([0.5]), np.array([0.5])),   # lengths differ
    ],
)
def test_invalid_portfolios_are_rejected(ead, lgd, pd):
    with pytest.raises(ValueError):
        expected_loss(ead, lgd, pd)


# ---------- simulation against the formulas ----------

def test_simulated_mean_matches_expected_loss():
    rng = np.random.default_rng(seed=20261206)
    ead, lgd, pd = homogeneous_portfolio()
    losses = simulate_losses_independent(ead, lgd, pd, n_simulations=200_000, rng=rng)
    mean, se = monte_carlo_mean(losses)
    assert abs(mean - expected_loss(ead, lgd, pd)) < TOLERANCE_IN_STANDARD_ERRORS * se


def test_simulated_variance_matches_formula_heterogeneous():
    rng = np.random.default_rng(seed=7)
    ead, lgd, pd = two_loan_portfolio()
    losses = simulate_losses_independent(ead, lgd, pd, n_simulations=200_000, rng=rng)
    variance, se = monte_carlo_variance(losses)
    assert abs(variance - loss_variance_independent(ead, lgd, pd)) < TOLERANCE_IN_STANDARD_ERRORS * se


def test_homogeneous_losses_are_scaled_binomial():
    """L = 0.45 * N with N ~ Binomial(100, 0.02); check the whole distribution.

    For each k we compare the simulated frequency of N = k with the exact
    binomial probability, using the standard error of a proportion.
    """
    from math import comb

    rng = np.random.default_rng(seed=11)
    ead, lgd, pd = homogeneous_portfolio()
    n_sims = 200_000
    losses = simulate_losses_independent(ead, lgd, pd, n_simulations=n_sims, rng=rng)
    default_counts = np.rint(losses / 0.45).astype(int)
    for k in range(6):
        exact = comb(100, k) * 0.02**k * 0.98 ** (100 - k)
        observed = np.mean(default_counts == k)
        se = np.sqrt(exact * (1 - exact) / n_sims)
        assert abs(observed - exact) < TOLERANCE_IN_STANDARD_ERRORS * se, f"k={k}"


def test_same_seed_gives_identical_results():
    ead, lgd, pd = homogeneous_portfolio()
    first = simulate_losses_independent(ead, lgd, pd, 1_000, np.random.default_rng(123))
    second = simulate_losses_independent(ead, lgd, pd, 1_000, np.random.default_rng(123))
    np.testing.assert_array_equal(first, second)
