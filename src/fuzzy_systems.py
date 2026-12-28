from abc import ABC, abstractmethod
from functools import reduce
from math import isfinite

import numpy as np
from skfuzzy import control as ctrl

from src.data_pipeline import FEATURE_BOUNDS
from src.membership import membership_degree, term_curve
from src.rules import RULES, rule_strength


RISK_LABELS = {
    "low": "низкий",
    "moderate": "умеренный",
    "high": "высокий",
    "critical": "критический",
}


class FuzzySystem(ABC):
    def __init__(self, variables: dict, rules=RULES):
        self.variables = variables
        self.rules = tuple(rules)

    @staticmethod
    def validate_inputs(inputs: dict[str, float]) -> dict[str, float]:
        values = {}

        for name, (lower, upper) in FEATURE_BOUNDS.items():
            if name not in inputs:
                raise ValueError(f"Отсутствует показатель {name}.")

            raw_value = inputs[name]
            if isinstance(raw_value, (bool, np.bool_)):
                raise ValueError(f"{name}: ожидалось число.")

            try:
                value = float(raw_value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{name}: ожидалось число.") from error

            if not isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"{name}: допустимый диапазон {lower}–{upper}.")

            if name == "overdue_orders" and not value.is_integer():
                raise ValueError("Количество просроченных заказов должно быть целым.")

            values[name] = value

        return values

    def _active_rules(self, values: dict[str, float]) -> list[dict]:
        degrees = {
            (name, term_name): membership_degree(value, term)
            for name, value in values.items()
            for term_name, term in self.variables[name]["terms"].items()
        }

        active = []
        for rule_id, operator, conditions, outcome in self.rules:
            strength = rule_strength(operator, conditions, degrees)
            if strength > 0:
                active.append({
                    "id": rule_id,
                    "operator": operator,
                    "conditions": conditions,
                    "outcome": outcome,
                    "strength": strength,
                })

        return active

    @abstractmethod
    def predict(self, inputs: dict[str, float]) -> float:
        """Рассчитать числовой индекс риска."""

    def classify(self, score: float) -> str:
        if not isfinite(score) or not 0 <= score <= 100:
            raise ValueError("Индекс риска должен быть в диапазоне 0–100.")

        terms = self.variables["risk_score"]["terms"]
        return max(
            terms,
            key=lambda name: membership_degree(score, terms[name]),
        )

    def explain(self, inputs: dict[str, float]) -> list[dict]:
        active = self._active_rules(self.validate_inputs(inputs))
        return sorted(active, key=lambda rule: rule["strength"], reverse=True)

class MamdaniSystem(FuzzySystem):
    def __init__(self, variables: dict, rules=RULES):
        super().__init__(variables, rules)

        antecedents = {}
        for name in FEATURE_BOUNDS:
            variable = variables[name]
            universe = self._build_universe(variable)
            antecedent = ctrl.Antecedent(universe, name)

            for term_name, term in variable["terms"].items():
                antecedent[term_name] = term_curve(universe, term)

            antecedents[name] = antecedent

        risk_variable = variables["risk_score"]
        risk_universe = self._build_universe(risk_variable)
        risk = ctrl.Consequent(
            risk_universe,
            "risk_score",
            defuzzify_method="centroid",
        )

        for term_name, term in risk_variable["terms"].items():
            risk[term_name] = term_curve(risk_universe, term)

        control_rules = []
        for rule_id, operator, conditions, outcome in self.rules:
            terms = [antecedents[name][term] for name, term in conditions]

            if operator == "AND":
                condition = reduce(lambda left, right: left & right, terms)
            elif operator == "OR":
                condition = reduce(lambda left, right: left | right, terms)
            else:
                raise ValueError(f"Неизвестная операция: {operator}")

            control_rules.append(
                ctrl.Rule(
                    condition,
                    risk[outcome],
                    label=rule_id,
                    and_func=np.fmin,
                    or_func=np.fmax,
                )
            )

        self.control_system = ctrl.ControlSystem(control_rules)

    @staticmethod
    def _build_universe(variable: dict) -> np.ndarray:
        grid = np.linspace(*variable["range"], 301)
        points = [
            point
            for term in variable["terms"].values()
            for point in term["points"]
        ]
        return np.union1d(grid, points)

    def predict(self, inputs: dict[str, float]) -> float:
        values = self.validate_inputs(inputs)
        simulation = ctrl.ControlSystemSimulation(self.control_system)

        for name, value in values.items():
            simulation.input[name] = value

        simulation.compute()
        if "risk_score" not in simulation.output:
            raise ValueError("Мамдани не получил выход. Проверь покрытие правил.")

        return float(simulation.output["risk_score"])

class SugenoSystem(FuzzySystem):
    CONSEQUENTS = {
        "low": 15.0,
        "moderate": 40.0,
        "high": 65.0,
        "critical": 90.0,
    }

    def predict(self, inputs: dict[str, float]) -> float:
        values = self.validate_inputs(inputs)
        active = self._active_rules(values)
        total_strength = sum(rule["strength"] for rule in active)

        if total_strength == 0:
            raise ValueError("Сугено не получил выход. Проверь покрытие правил.")

        weighted_sum = sum(
            rule["strength"] * self.CONSEQUENTS[rule["outcome"]]
            for rule in active
        )
        return weighted_sum / total_strength