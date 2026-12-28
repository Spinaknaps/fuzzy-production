from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.data_pipeline import FEATURE_BOUNDS, TARGET
from src.fuzzy_systems import MamdaniSystem
from src.membership import term_curve


PARAMETERS = (
    ("low", 3, 25.0, 35.0),
    ("moderate", 1, 35.0, 45.0),
    ("high", 1, 60.0, 70.0),
    ("critical", 1, 83.0, 93.0),
)

RISK_TERMS = ("low", "moderate", "high", "critical")


def apply_parameters(variables: dict, values: np.ndarray) -> dict:
    tuned = deepcopy(variables)
    terms = tuned["risk_score"]["terms"]

    for (term, point_index, _, _), value in zip(PARAMETERS, values, strict=True):
        terms[term]["points"][point_index] = float(value)

    return tuned


def fit_mamdani(variables: dict, train: pd.DataFrame):
    model = MamdaniSystem(variables)
    records = train[list(FEATURE_BOUNDS)].to_dict("records")
    expected = train[TARGET].to_numpy(dtype=float)

    # Для каждого наблюдения сохраняем максимальную силу
    # правил, ведущих к каждому выходному терму.
    strengths = np.zeros((len(records), len(RISK_TERMS)))
    term_indices = {name: index for index, name in enumerate(RISK_TERMS)}

    for row_index, inputs in enumerate(records):
        for rule in model.explain(inputs):
            column = term_indices[rule["outcome"]]
            strengths[row_index, column] = max(
                strengths[row_index, column], rule["strength"]
            )

    grid = np.linspace(0, 100, 401)

    def objective(values: np.ndarray) -> float:
        tuned = apply_parameters(variables, values)
        terms = tuned["risk_score"]["terms"]
        aggregated = np.zeros((len(records), len(grid)))

        for column, term in enumerate(RISK_TERMS):
            curve = term_curve(grid, terms[term])
            clipped = np.minimum(strengths[:, column, None], curve)
            np.maximum(aggregated, clipped, out=aggregated)

        area = np.trapezoid(aggregated, grid, axis=1)
        if np.any(area <= 0):
            raise ValueError("Есть наблюдения без активного выхода Мамдани.")

        moment = np.trapezoid(aggregated * grid, grid, axis=1)
        predicted = moment / area
        return float(np.mean(np.abs(predicted - expected)))

    terms = variables["risk_score"]["terms"]
    initial = np.array([
        terms[term]["points"][index] for term, index, _, _ in PARAMETERS
    ])
    bounds = [(lower, upper) for _, _, lower, upper in PARAMETERS]

    initial_loss = objective(initial)
    result = minimize(
        objective,
        x0=initial,
        bounds=bounds,
        method="Powell",
        options={"maxiter": 20},
    )

    best = result.x if result.fun < initial_loss else initial
    return apply_parameters(variables, best), result


def compare_on_holdout(
    baseline: MamdaniSystem,
    tuned: MamdaniSystem,
    test: pd.DataFrame,
) -> pd.DataFrame:
    records = test[list(FEATURE_BOUNDS)].to_dict("records")
    expected = test[TARGET].to_numpy(dtype=float)
    rows = []

    for name, model in (("До настройки", baseline), ("После настройки", tuned)):
        predicted = np.array([model.predict(inputs) for inputs in records])
        errors = predicted - expected

        rows.append({
            "model": name,
            "mae": np.abs(errors).mean(),
            "rmse": np.sqrt(np.mean(errors ** 2)),
        })

    return pd.DataFrame(rows)