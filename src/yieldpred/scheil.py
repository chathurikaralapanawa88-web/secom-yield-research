import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

K_BORON = 3.07
K_OTHERS = 0.38
C0_MIN, C0_MAX = 1e9, 3e11
YIELD_LIMIT = 2e11
G_MAX = 0.99
POSITIONS = np.array([0.02, 0.25, 0.45, 0.99])
NOISE_SIGMA = np.log(1.8)
MAX_SHIFT = 0.1
SLOG_SCALE = 1e9
B0_BOUNDS = (C0_MIN, C0_MAX)
D_BOUNDS = (2 * C0_MIN - C0_MAX, 2 * C0_MAX - C0_MIN)


def scheil(g, k, c0):
    return k * c0 * (1 - g) ** (k - 1)


def net_impurity(g, boron, others):
    return scheil(g, K_BORON, boron) + scheil(g, K_OTHERS, others)


def simulate_crystals(n_crystals, rng):
    c0 = np.exp(rng.uniform(np.log(C0_MIN), np.log(C0_MAX), size=(n_crystals, 4)))
    crystals = pd.DataFrame(c0, columns=["B0", "Al0", "Ga0", "P0"])
    crystals.insert(0, "crystal_id", np.arange(n_crystals))
    crystals["D"] = crystals["Al0"] + crystals["Ga0"] - crystals["P0"]
    crystals["net_melt_impurity"] = crystals["B0"] + crystals["D"]
    return crystals


def yield_fraction(profile, n_grid=2001):
    g = np.linspace(0, G_MAX, n_grid)
    cuts = [0.0, G_MAX]
    for level in (YIELD_LIMIT, -YIELD_LIMIT):
        above = profile(g) > level
        for i in np.flatnonzero(above[:-1] != above[1:]):
            cuts.append(brentq(lambda x: profile(x) - level, g[i], g[i + 1], xtol=1e-12))
    cuts = np.sort(cuts)
    middles = (cuts[:-1] + cuts[1:]) / 2
    inside = np.abs(profile(middles)) <= YIELD_LIMIT
    return float(np.diff(cuts)[inside].sum() / G_MAX)


def true_yield(boron, others):
    return yield_fraction(lambda g: net_impurity(g, boron, others))


def draw_noise_and_positions(n_crystals, rng):
    noise = rng.lognormal(0, NOISE_SIGMA, size=(n_crystals, len(POSITIONS)))
    shift = rng.uniform(-MAX_SHIFT, MAX_SHIFT, size=(n_crystals, len(POSITIONS)))
    return noise, np.clip(POSITIONS + shift, 0, G_MAX)


def measure(boron, others, positions, noise):
    return net_impurity(positions, boron, others) * noise


def linear_yield(measured):
    return yield_fraction(lambda g: np.interp(g, POSITIONS, measured))


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x) / SLOG_SCALE)


def initial_guess(measured):
    design = np.column_stack([scheil(POSITIONS, K_BORON, 1.0), scheil(POSITIONS, K_OTHERS, 1.0)])
    boron, others = np.linalg.lstsq(design, measured, rcond=None)[0]
    return np.clip(boron, *B0_BOUNDS), np.clip(others, *D_BOUNDS)


def fit_scheil(measured, starts=None):
    failed = {"B0_fit": np.nan, "D_fit": np.nan, "cost": np.nan, "success": False}
    if not np.all(np.isfinite(measured)):
        return failed
    target = slog(measured)
    lower = np.array([B0_BOUNDS[0], D_BOUNDS[0]]) / SLOG_SCALE
    upper = np.array([B0_BOUNDS[1], D_BOUNDS[1]]) / SLOG_SCALE
    best = None
    for start in starts or [initial_guess(measured)]:
        fit = least_squares(
            lambda p: slog(net_impurity(POSITIONS, *(p * SLOG_SCALE))) - target,
            np.clip(np.array(start) / SLOG_SCALE, lower, upper),
            bounds=(lower, upper),
            x_scale="jac",
        )
        if fit.success and (best is None or fit.cost < best.cost):
            best = fit
    if best is None:
        return failed
    boron, others = best.x * SLOG_SCALE
    return {"B0_fit": boron, "D_fit": others, "cost": best.cost, "success": True}


def scheil_yield(fit):
    if not fit["success"]:
        return np.nan
    return true_yield(fit["B0_fit"], fit["D_fit"])


def error_metrics(estimated, true):
    error = 100 * (np.asarray(estimated) - np.asarray(true))
    valid = np.isfinite(error)
    error = error[valid]
    return {
        "successful": int(valid.sum()),
        "failed": int((~valid).sum()),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(np.mean(error)),
        "median_abs_error": float(np.median(np.abs(error))),
    }


def paired_comparison(reference_error, candidate_error, n_resamples=2000, seed=0, tie=0.01):
    reference_abs = np.abs(np.asarray(reference_error))
    candidate_abs = np.abs(np.asarray(candidate_error))
    valid = np.isfinite(reference_abs) & np.isfinite(candidate_abs)
    reference_abs, candidate_abs = reference_abs[valid], candidate_abs[valid]
    gain = reference_abs - candidate_abs
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gain), size=(n_resamples, len(gain)))
    boot_gain = gain[idx].mean(axis=1)
    boot_reduction = 1 - candidate_abs[idx].mean(axis=1) / reference_abs[idx].mean(axis=1)
    return {
        "matched_crystals": int(valid.sum()),
        "candidate_better": int((gain > tie).sum()),
        "reference_better": int((gain < -tie).sum()),
        "ties": int((np.abs(gain) <= tie).sum()),
        "mae_reduction": float(gain.mean()),
        "mae_reduction_95": [float(v) for v in np.percentile(boot_gain, [2.5, 97.5])],
        "relative_mae_reduction": float(1 - candidate_abs.mean() / reference_abs.mean()),
        "relative_mae_reduction_95": [float(v) for v in np.percentile(boot_reduction, [2.5, 97.5])],
    }
