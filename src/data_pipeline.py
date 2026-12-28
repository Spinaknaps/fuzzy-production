import numpy as np
import pandas as pd


FEATURE_BOUNDS = {
    "utilization": (40, 120),
    "defect_rate": (0, 15),
    "downtime_pct": (0, 30),
    "overdue_orders": (0, 40),
    "staff_availability": (60, 100),
    "energy_overrun": (-10, 30),
}
TARGET = "expert_risk"


def generate_production_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []

    for period in pd.period_range("2020-01", periods=60, freq="M"):
        for workshop_id in range(1, 26):
            pressure = rng.beta(2, 2)

            # Недогрузка встречается примерно в 15% наблюдений.
            if rng.random() < 0.15:
                utilization = rng.normal(59, 8)
            else:
                utilization = rng.normal(77 + 36 * pressure, 5)

            samples = {
                "utilization": utilization,
                "defect_rate": rng.normal(1 + 12 * pressure, 1.0),
                "downtime_pct": rng.normal(1 + 26 * pressure, 2.0),
                "overdue_orders": rng.normal(1 + 36 * pressure, 3.0),
                "staff_availability": rng.normal(100 - 36 * pressure, 3.0),
                "energy_overrun": rng.normal(-7 + 34 * pressure, 3.0),
            }

            features = {
                name: round(float(np.clip(value, *FEATURE_BOUNDS[name])), 2)
                for name, value in samples.items()
            }
            features["overdue_orders"] = int(round(features["overdue_orders"]))

            utilization = features["utilization"]
            overload = max(utilization - 95, 0) / 25
            underload = max(70 - utilization, 0) / 30
            staff_shortage = (100 - features["staff_availability"]) / 40

            risk = (
                3
                + 14 * overload
                + 12 * underload
                + 20 * features["defect_rate"] / 15
                + 22 * features["downtime_pct"] / 30
                + 14 * features["overdue_orders"] / 40
                + 12 * staff_shortage
                + 8 * max(features["energy_overrun"], 0) / 30
                + 12 * overload * staff_shortage
                + rng.normal(0, 3)
            )

            records.append({
                "period": str(period),
                "workshop": f"W{workshop_id:02d}",
                **features,
                TARGET: round(float(np.clip(risk, 0, 100)), 2),
            })

    return pd.DataFrame.from_records(records)

def validate_production_data(data: pd.DataFrame) -> None:
    bounds = {**FEATURE_BOUNDS, TARGET: (0, 100)}
    required = {"period", "workshop", *bounds}
    missing = required.difference(data.columns)

    if missing:
        raise ValueError(f"Отсутствуют столбцы: {sorted(missing)}")
    if len(data) < 1500:
        raise ValueError("Нужно минимум 1500 наблюдений.")
    if data[list(required)].isna().any().any():
        raise ValueError("В обязательных столбцах есть пропуски.")

    periods = data["period"].astype(str)
    if not periods.str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").all():
        raise ValueError("Периоды должны быть в формате ГГГГ-ММ.")
    if data.duplicated(subset=["period", "workshop"]).any():
        raise ValueError("Обнаружены повторные строки для цеха и месяца.")

    for column, (lower, upper) in bounds.items():
        values = data[column]
        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
        ):
            raise ValueError(f"{column}: ожидаются числа.")
        if not values.between(lower, upper).all():
            raise ValueError(f"{column}: допустимый диапазон {lower}–{upper}.")

    if (data["overdue_orders"] % 1 != 0).any():
        raise ValueError("Количество просроченных заказов должно быть целым.")


def split_by_period(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    periods = sorted(data["period"].unique())
    cutoff = int(len(periods) * 0.8)

    if cutoff == 0:
        raise ValueError("Для разделения нужно минимум два месяца данных.")

    train_periods = periods[:cutoff]
    train_mask = data["period"].isin(train_periods)
    return data.loc[train_mask].copy(), data.loc[~train_mask].copy()