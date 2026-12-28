from math import isfinite
from pathlib import Path

import pytest

from src.data_pipeline import FEATURE_BOUNDS
from src.fuzzy_systems import MamdaniSystem, SugenoSystem
from src.membership import load_variables, membership_degree
from src.rules import RULES


ROOT = Path(__file__).resolve().parents[1]

NORMAL = {
    "utilization": 92,
    "defect_rate": 2,
    "downtime_pct": 4,
    "overdue_orders": 3,
    "staff_availability": 98,
    "energy_overrun": 0,
}

TENSE = {
    "utilization": 105,
    "defect_rate": 9,
    "downtime_pct": 18,
    "overdue_orders": 25,
    "staff_availability": 72,
    "energy_overrun": 17,
}

CRITICAL = {
    "utilization": 115,
    "defect_rate": 13,
    "downtime_pct": 27,
    "overdue_orders": 38,
    "staff_availability": 63,
    "energy_overrun": 26,
}


@pytest.fixture(scope="module")
def variables():
    return load_variables(ROOT / "config" / "model.json")


@pytest.fixture(scope="module", params=[MamdaniSystem, SugenoSystem])
def model(request, variables):
    return request.param(variables)


def test_membership_overlap_at_18_percent(variables):
    terms = variables["downtime_pct"]["terms"]

    assert membership_degree(18, terms["low"]) == pytest.approx(0)
    assert membership_degree(18, terms["medium"]) == pytest.approx(0.50)
    assert membership_degree(18, terms["high"]) == pytest.approx(2 / 7)


@pytest.mark.parametrize(
    "left, right, value, expected",
    [
        ("low", "medium", 9.5, 0.25),
        ("medium", "high", 18.8, 0.40),
    ],
)
def test_neighboring_downtime_terms_intersect(
    variables, left, right, value, expected
):
    terms = variables["downtime_pct"]["terms"]

    assert membership_degree(value, terms[left]) == pytest.approx(expected)
    assert membership_degree(value, terms[right]) == pytest.approx(expected)


@pytest.mark.parametrize("name", list(FEATURE_BOUNDS))
@pytest.mark.parametrize("bound", [0, 1])
def test_each_input_accepts_both_limits(model, name, bound):
    inputs = {**NORMAL, name: FEATURE_BOUNDS[name][bound]}
    score = model.predict(inputs)

    assert isfinite(score)
    assert 0 <= score <= 100


@pytest.mark.parametrize(
    "name, value",
    [
        ("downtime_pct", 31),
        ("staff_availability", 59),
        ("overdue_orders", 25.5),
        ("defect_rate", "текст"),
        ("utilization", float("nan")),
        ("energy_overrun", float("inf")),
    ],
)
def test_invalid_input_is_rejected(model, name, value):
    with pytest.raises(ValueError):
        model.predict({**NORMAL, name: value})


def test_three_scenarios_have_expected_risk_order(model):
    normal, tense, critical = [
        model.predict(scenario) for scenario in (NORMAL, TENSE, CRITICAL)
    ]

    assert all(isfinite(score) and 0 <= score <= 100
               for score in (normal, tense, critical))
    assert normal < tense < critical
    assert critical - normal >= 20


def test_explanation_contains_expected_rule_strength(model):
    active = {rule["id"]: rule["strength"] for rule in model.explain(TENSE)}

    assert active["R05"] == pytest.approx(8 / 11)


def test_sugeno_weighted_average(variables):
    selected_rules = [rule for rule in RULES if rule[0] in {"R06", "R18"}]
    model = SugenoSystem(variables, rules=selected_rules)

    # R06: min(0.75, 2/7) -> 90 баллов.
    # R18: 0.50 -> 40 баллов.
    expected = ((2 / 7) * 90 + 0.50 * 40) / ((2 / 7) + 0.50)

    assert model.predict(TENSE) == pytest.approx(expected)