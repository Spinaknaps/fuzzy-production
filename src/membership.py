import json
from pathlib import Path

import numpy as np
import skfuzzy as fuzz


def load_variables(config_path: Path) -> dict:
    with config_path.open(encoding="utf-8-sig") as file:
        return json.load(file)["variables"]


def term_curve(x: np.ndarray, term: dict) -> np.ndarray:
    points = term["points"]

    if term["shape"] == "triangle":
        return fuzz.trimf(x, points)
    if term["shape"] == "trapezoid":
        return fuzz.trapmf(x, points)

    raise ValueError(f"Неизвестный тип функции: {term['shape']}")


def membership_degree(value: float, term: dict) -> float:
    return float(term_curve(np.array([value], dtype=float), term)[0])