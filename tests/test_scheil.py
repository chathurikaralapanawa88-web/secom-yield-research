import inspect

import numpy as np
import pytest

from yieldpred.scheil import (
    C0_MAX,
    C0_MIN,
    G_MAX,
    K_BORON,
    K_OTHERS,
    POSITIONS,
    YIELD_LIMIT,
    draw_noise_and_positions,
    error_metrics,
    fit_scheil,
    linear_yield,
    measure,
    net_impurity,
    paired_comparison,
    scheil,
    scheil_yield,
    simulate_crystals,
    slog,
    true_yield,
)


def test_scheil_equation_and_constants():
    assert (K_BORON, K_OTHERS, YIELD_LIMIT, G_MAX) == (3.07, 0.38, 2e11, 0.99)
    assert POSITIONS.tolist() == [0.02, 0.25, 0.45, 0.99]
    assert scheil(0.5, 3.07, 1e10) == pytest.approx(3.07e10 * 0.5 ** 2.07)
    assert scheil(0.0, 0.38, 1e10) == pytest.approx(0.38e10)


def test_net_impurity_adds_acceptors_and_subtracts_phosphorus():
    g = np.array([0.0, 0.5, 0.99])
    b, al, ga, p = 5e10, 2e10, 3e10, 8e10
    expected = scheil(g, 3.07, b) + scheil(g, 0.38, al) + scheil(g, 0.38, ga) - scheil(g, 0.38, p)
    np.testing.assert_allclose(net_impurity(g, b, al + ga - p), expected)


def test_simulated_crystals_are_reproducible_and_within_limits():
    crystals = simulate_crystals(500, np.random.default_rng(0))
    concentrations = crystals[["B0", "Al0", "Ga0", "P0"]]

    assert len(crystals) == 500 and crystals["crystal_id"].is_unique
    assert concentrations.min().min() >= C0_MIN and concentrations.max().max() <= C0_MAX
    assert crystals.equals(simulate_crystals(500, np.random.default_rng(0)))
    np.testing.assert_allclose(crystals["D"], crystals["Al0"] + crystals["Ga0"] - crystals["P0"])
    np.testing.assert_allclose(crystals["net_melt_impurity"], crystals["B0"] + crystals["D"])


def test_yield_bounds_and_extreme_crystals():
    assert true_yield(1e9, 0.0) == 1.0
    assert true_yield(3e11, 6e11) == 0.0
    crystals = simulate_crystals(50, np.random.default_rng(1))
    yields = [true_yield(b, d) for b, d in zip(crystals["B0"], crystals["D"])]
    assert all(0 <= y <= 1 for y in yields)


def test_yield_matches_the_analytic_boundary():
    boron = 2e11
    g_start = 1 - (YIELD_LIMIT / (K_BORON * boron)) ** (1 / (K_BORON - 1))
    assert true_yield(boron, 0.0) == pytest.approx((G_MAX - g_start) / G_MAX, abs=1e-10)


def test_yield_matches_a_dense_grid():
    g = (np.arange(1_000_000) + 0.5) / 1_000_000 * G_MAX
    crystals = simulate_crystals(20, np.random.default_rng(2))
    for b, d in zip(crystals["B0"], crystals["D"]):
        dense = np.mean(np.abs(net_impurity(g, b, d)) <= YIELD_LIMIT)
        assert true_yield(b, d) == pytest.approx(dense, abs=1e-5)


def test_signed_log_keeps_sign_and_is_symmetric():
    x = np.array([-1e11, -1e9, 0.0, 1e9, 1e11])
    assert np.array_equal(np.sign(slog(x)), np.sign(x))
    np.testing.assert_allclose(slog(-x), -slog(x))
    assert slog(1e9) == pytest.approx(np.log(2))


def test_noise_and_positions_are_reproducible_and_bounded():
    noise, positions = draw_noise_and_positions(500, np.random.default_rng(0))
    again, _ = draw_noise_and_positions(500, np.random.default_rng(0))

    assert np.array_equal(noise, again) and (noise > 0).all()
    assert positions.min() >= 0 and positions.max() <= G_MAX
    assert np.abs(positions - POSITIONS).max() <= 0.1 + 1e-12
    assert (positions[:, 3] < G_MAX).any() and (positions[:, 3] <= G_MAX).all()


def test_noise_preserves_the_sign_of_the_net_impurity():
    noise, _ = draw_noise_and_positions(1, np.random.default_rng(0))
    clean = net_impurity(POSITIONS, 1e9, -3e11)
    assert np.array_equal(np.sign(measure(1e9, -3e11, POSITIONS, noise[0])), np.sign(clean))


def test_linear_interpolation_yield():
    assert linear_yield(np.full(4, 1e11)) == 1.0
    assert linear_yield(np.array([1e11, 1e11, 3e11, 3e11])) == pytest.approx(0.35 / G_MAX)
    assert linear_yield(np.array([3e11, 1e11, 1e11, 1e11])) == pytest.approx(
        (G_MAX - 0.135) / G_MAX)


def test_noiseless_fit_recovers_the_parameters():
    crystals = simulate_crystals(10, np.random.default_rng(3))
    for b, d in zip(crystals["B0"], crystals["D"]):
        fit = fit_scheil(measure(b, d, POSITIONS, 1.0))
        assert fit["success"]
        assert fit["B0_fit"] == pytest.approx(b, rel=1e-6)
        assert fit["D_fit"] == pytest.approx(d, rel=1e-6, abs=1e3)
        assert scheil_yield(fit) == pytest.approx(true_yield(b, d), abs=1e-6)


def test_failed_fit_gives_no_prediction():
    fit = fit_scheil(np.array([1e10, np.nan, 1e10, 1e10]))
    assert not fit["success"] and np.isnan(scheil_yield(fit))
    metrics = error_metrics([np.nan, 0.5], [0.4, 0.4])
    assert (metrics["successful"], metrics["failed"]) == (1, 1)


def test_estimators_only_see_the_measurements():
    assert list(inspect.signature(linear_yield).parameters) == ["measured"]
    assert list(inspect.signature(fit_scheil).parameters) == ["measured", "starts"]


def test_error_metrics_in_percentage_points():
    metrics = error_metrics([0.5, 0.7, 0.2], [0.4, 0.4, 0.4])
    assert metrics["mae"] == pytest.approx(20.0)
    assert metrics["bias"] == pytest.approx(20 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100 + 900 + 400) / 3))
    assert metrics["median_abs_error"] == pytest.approx(20.0)


def test_paired_comparison_counts_and_differences():
    linear = np.array([10.0, -20.0, 5.0, 3.0])
    scheil_error = np.array([1.0, 2.0, 5.0, np.nan])
    result = paired_comparison(linear, scheil_error, n_resamples=200)

    assert result["matched_crystals"] == 3
    assert (result["candidate_better"], result["reference_better"], result["ties"]) == (2, 0, 1)
    assert result["mae_reduction"] == pytest.approx(9.0)
    assert result["relative_mae_reduction"] == pytest.approx(1 - 8 / 35)
