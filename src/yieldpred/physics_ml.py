import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn

from yieldpred.scheil import K_OTHERS, scheil, simulate_crystals, yield_fraction

K_BORON_REALISTIC = 2.5
INPUT_SCALE = 1e11
ALPHAS = np.logspace(-3, 3, 13)
BANDWIDTHS = np.linspace(0.05, 1.0, 20)


def realistic_yield(boron, others):
    return yield_fraction(
        lambda g: scheil(g, K_BORON_REALISTIC, boron) + scheil(g, K_OTHERS, others)
    )


def make_realistic_crystals(n_crystals, rng, first_id=1000):
    crystals = simulate_crystals(n_crystals, rng)
    crystals["crystal_id"] += first_id
    crystals["true_yield"] = [realistic_yield(b, d) for b, d in zip(crystals["B0"], crystals["D"])]
    return crystals


def split_and_default(crystals, rng, n_train=60, default_fraction=0.8):
    order = rng.permutation(len(crystals))
    train = crystals.iloc[order[:n_train]].reset_index(drop=True)
    test = crystals.iloc[order[n_train:]].reset_index(drop=True)
    default_value = train["net_melt_impurity"].median()
    for part in (train, test):
        n_default = round(default_fraction * len(part))
        part["defaulted"] = np.isin(np.arange(len(part)), rng.choice(len(part), n_default, replace=False))
        part["observed_impurity"] = part["net_melt_impurity"].where(~part["defaulted"], default_value)
    return train, test, default_value


def scaled(impurity):
    return np.asarray(impurity, dtype=float).reshape(-1, 1) / INPUT_SCALE


def fit_ridge(impurity, yields):
    model = make_pipeline(PolynomialFeatures(3, include_bias=False), StandardScaler(),
                          RidgeCV(alphas=ALPHAS))
    return model.fit(scaled(impurity), yields)


def make_network(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(),
                         nn.Linear(16, 1), nn.Sigmoid())


def train_network(network, impurity, yields, epochs, learning_rate):
    x = torch.tensor(scaled(impurity), dtype=torch.float32)
    y = torch.tensor(np.asarray(yields, dtype=float).reshape(-1, 1), dtype=torch.float32)
    optimiser = torch.optim.Adam(network.parameters(), lr=learning_rate)
    losses = []
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = nn.functional.mse_loss(network(x), y)
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses


def predict_network(network, impurity):
    with torch.no_grad():
        return network(torch.tensor(scaled(impurity), dtype=torch.float32)).numpy().ravel()


def weighted_average(log_weights, values):
    weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    return weights @ np.asarray(values) / weights.sum(axis=1)


def kernel_yield(sim_impurity, sim_yields, impurity, bandwidth):
    distance = (scaled(impurity) - scaled(sim_impurity).T) / bandwidth
    return weighted_average(-0.5 * distance ** 2, sim_yields)


def choose_bandwidth(sim_impurity, sim_yields, bandwidths=BANDWIDTHS):
    sim_yields = np.asarray(sim_yields)
    distance = scaled(sim_impurity) - scaled(sim_impurity).T
    errors = []
    for bandwidth in bandwidths:
        log_weights = -0.5 * (distance / bandwidth) ** 2
        np.fill_diagonal(log_weights, -np.inf)
        errors.append(np.mean(np.abs(weighted_average(log_weights, sim_yields) - sim_yields)))
    return float(bandwidths[int(np.argmin(errors))]), errors


def hybrid_features(physics, impurity):
    return np.column_stack([physics, scaled(impurity)])


def fit_hybrid(physics, impurity, yields):
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS))
    return model.fit(hybrid_features(physics, impurity), np.asarray(yields) - physics)


def predict_hybrid(model, physics, impurity):
    return physics + model.predict(hybrid_features(physics, impurity))


def run_models(train, test, simulated, bandwidth, seed, budgets):
    x_train, y_train = train["observed_impurity"], train["true_yield"]
    x_test = test["observed_impurity"]
    raw = {"median baseline": np.full(len(test), y_train.median())}

    raw["ridge"] = fit_ridge(x_train, y_train).predict(scaled(x_test))

    pretrained = make_network(seed)
    pretrain_loss = train_network(pretrained, simulated["net_melt_impurity"],
                                  simulated["true_yield"], *budgets["pretrain"])
    raw["pretrained only"] = predict_network(pretrained, x_test)
    fine_tuned = make_network(seed)
    fine_tuned.load_state_dict(pretrained.state_dict())
    fine_tune_loss = train_network(fine_tuned, x_train, y_train, *budgets["fine_tune"])
    raw["pretrained + fine-tuned"] = predict_network(fine_tuned, x_test)
    scratch = make_network(seed)
    scratch_loss = train_network(scratch, x_train, y_train, *budgets["scratch"])
    raw["scratch network"] = predict_network(scratch, x_test)

    physics = lambda x: kernel_yield(simulated["net_melt_impurity"], simulated["true_yield"], x, bandwidth)
    raw["physics only"] = physics(x_test)
    hybrid = fit_hybrid(physics(x_train), x_train, y_train)
    raw["hybrid"] = predict_hybrid(hybrid, physics(x_test), x_test)

    predictions = {name: np.clip(values, 0, 1) for name, values in raw.items()}
    clipped = {name: int(np.sum(values != predictions[name])) for name, values in raw.items()}
    losses = {"pretrain": pretrain_loss, "fine_tune": fine_tune_loss, "scratch": scratch_loss}
    return predictions, clipped, losses
