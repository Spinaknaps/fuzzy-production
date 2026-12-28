import pandas as pd
import pytest

from src.data_pipeline import (
    generate_production_data,
    split_by_period,
    validate_production_data,
)


def test_same_seed_produces_same_data():
    first = generate_production_data(seed=42)
    second = generate_production_data(seed=42)

    pd.testing.assert_frame_equal(first, second)
    validate_production_data(first)


def test_split_keeps_later_months_for_holdout():
    data = generate_production_data(seed=42)
    train, test = split_by_period(data)

    assert len(data) == 1500
    assert len(train) == 1200
    assert len(test) == 300
    assert train["period"].max() < test["period"].min()


def test_validation_rejects_downtime_above_limit():
    data = generate_production_data(seed=42)
    data.loc[0, "downtime_pct"] = 31.0

    with pytest.raises(ValueError, match="downtime_pct"):
        validate_production_data(data)