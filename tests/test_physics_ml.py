import inspect

import numpy as np
import pandas as pd
import pytest

from yieldpred.physics_ml import (
    K_BORON_REALISTIC,
    choose_bandwidth,
    fit_hybrid,
    fit_ridge,
    kernel_yield,
    make_network,
    make_realistic_crystals,
    predict_hybrid,
    predict_network,
    realistic_yield,
    run_models,
    split_and_default,
    train_network,
)
from yieldpred.scheil import K_BORON, error_metrics, simulate_crystals, true_yield

BUDGETS = {"pretrain": (30, 1e-2), "fine_tune": (10, 1e-3), "scratch": (30, 1e-2)}


def make_data(seed=6):
    rng = np.random.default_rng(seed)
    crystals = make_realistic_crystals(80, rng)
    train, test, default_value = split_and_default(crystals, rng)
    return crystals, train, test, default_value


def simulated_set(n=100):
    sim = simulate_crystals(n, np.random.default_rng(0))
    sim["true_yield"] = [true_yield(b, d) for b, d in zip(sim["B0"], sim["D"])]
    return sim[["crystal_id", "net_melt_impurity", "true_yield"]]


def test_realistic_and_nominal_boron_coefficients():
    assert (K_BORON_REALISTIC, K_BORON) == (2.5, 3.07)
    assert realistic_yield(2e11, 0.0) != true_yield(2e11, 0.0)


def test_eighty_unique_new_crystals():
    crystals, _, _, _ = make_data()
    task5 = simulate_crystals(500, np.random.default_rng(0))
    assert len(crystals) == 80 and crystals["crystal_id"].is_unique
    assert crystals["crystal_id"].min() == 1000
    assert not crystals["B0"].isin(task5["B0"]).any()
    assert crystals.equals(make_data()[0])


def test_split_defaults_and_training_median():
    crystals, train, test, default_value = make_data()
    assert (len(train), len(test)) == (60, 20)
    assert set(train["crystal_id"]).isdisjoint(test["crystal_id"])
    assert (train["defaulted"].sum(), test["defaulted"].sum()) == (48, 16)
    assert default_value == train["net_melt_impurity"].median()
    assert (test.loc[test["defaulted"], "observed_impurity"] == default_value).all()
    measured = test[~test["defaulted"]]
    assert (measured["observed_impurity"] == measured["net_melt_impurity"]).all()


def test_true_yields_are_not_changed_by_defaulting():
    crystals, train, test, _ = make_data()
    targets = crystals.set_index("crystal_id")["true_yield"]
    both = pd.concat([train, test])
    np.testing.assert_array_equal(both["true_yield"], targets[both["crystal_id"]])


def test_models_only_receive_the_observed_impurity():
    for function in [fit_ridge, kernel_yield, choose_bandwidth, fit_hybrid, predict_hybrid,
                     train_network, predict_network]:
        names = set(inspect.signature(function).parameters)
        assert not names & {"B0", "Al0", "Ga0", "P0", "crystal_id", "defaulted", "test"}


def test_test_targets_do_not_change_predictions():
    _, train, test, _ = make_data()
    sim = simulated_set()
    first, _, _ = run_models(train, test, sim, 0.15, 0, BUDGETS)
    changed = test.copy()
    changed[["true_yield", "B0", "net_melt_impurity"]] = 0.0
    second, _, _ = run_models(train, changed, sim, 0.15, 0, BUDGETS)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])


def test_baseline_bounds_and_identical_inputs():
    _, train, test, _ = make_data()
    predictions, clipped, losses = run_models(train, test, simulated_set(), 0.15, 0, BUDGETS)
    assert (predictions["median baseline"] == train["true_yield"].median()).all()
    defaulted = test["defaulted"].to_numpy()
    for values in predictions.values():
        assert ((values >= 0) & (values <= 1)).all()
        assert np.ptp(values[defaulted]) == 0
    assert len(losses["pretrain"]) == 30 and set(clipped) == set(predictions)


def test_pretrained_weights_are_loaded_and_scratch_is_independent():
    sim = simulated_set()
    pretrained = make_network(0)
    initial = [p.detach().clone() for p in pretrained.parameters()]
    train_network(pretrained, sim["net_melt_impurity"], sim["true_yield"], 20, 1e-2)
    loaded = make_network(0)
    loaded.load_state_dict(pretrained.state_dict())
    scratch = make_network(0)

    for a, b in zip(loaded.parameters(), pretrained.parameters()):
        assert torch_equal(a, b)
    for a, b in zip(scratch.parameters(), initial):
        assert torch_equal(a, b)


def torch_equal(a, b):
    return bool((a == b).all())


def test_network_training_is_reproducible():
    sim = simulated_set(50)
    losses = [train_network(make_network(3), sim["net_melt_impurity"], sim["true_yield"], 20, 1e-2)
              for _ in range(2)]
    assert losses[0] == losses[1]


def test_hybrid_learns_the_residual():
    impurity = np.linspace(-1e11, 3e11, 40)
    physics = np.full(40, 0.5)
    yields = physics + 0.1
    model = fit_hybrid(physics, impurity, yields)
    np.testing.assert_allclose(predict_hybrid(model, physics, impurity), yields, atol=1e-6)


def test_kernel_yield_is_a_weighted_average_of_simulated_yields():
    sim_impurity = np.array([0.0, 1e11, 2e11])
    sim_yields = np.array([1.0, 0.5, 0.0])
    estimate = kernel_yield(sim_impurity, sim_yields, np.array([1e11, 5e13]), 0.1)
    assert estimate[0] == pytest.approx(0.5)
    assert 0 <= estimate.min() and estimate.max() <= 1
    bandwidth, errors = choose_bandwidth(sim_impurity, sim_yields, np.array([0.5, 1.0]))
    assert bandwidth in (0.5, 1.0) and len(errors) == 2


def test_error_metrics_are_reused_in_percentage_points():
    metrics = error_metrics([0.6, 0.4], [0.5, 0.5])
    assert (metrics["mae"], metrics["bias"]) == (pytest.approx(10.0), pytest.approx(0.0))
