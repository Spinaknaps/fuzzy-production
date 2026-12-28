import json
import sys
from pathlib import Path

import pandas as pd

from src.clustering import analyze_clusters, summarize_clusters
from src.data_pipeline import generate_production_data, split_by_period, validate_production_data
from src.fuzzy_systems import MamdaniSystem, RISK_LABELS, SugenoSystem
from src.membership import load_variables
from src.optimization import compare_on_holdout, fit_mamdani
from src.rules import RULES
from src.visualization import (
    save_data_analysis,
    save_membership_plots,
    save_method_comparison,
    save_rule_graph,
)


SCENARIOS = {
    "Нормальный": dict(
        utilization=92, defect_rate=2, downtime_pct=4,
        overdue_orders=3, staff_availability=98, energy_overrun=0,
    ),
    "Напряжённый": dict(
        utilization=105, defect_rate=9, downtime_pct=18,
        overdue_orders=25, staff_availability=72, energy_overrun=17,
    ),
    "Критический": dict(
        utilization=115, defect_rate=13, downtime_pct=27,
        overdue_orders=38, staff_availability=63, energy_overrun=26,
    ),
}


def compare_scenarios(
    mamdani: MamdaniSystem, sugeno: SugenoSystem, output_dir: Path
) -> None:
    rows = []
    for name, inputs in SCENARIOS.items():
        mamdani_score = mamdani.predict(inputs)
        sugeno_score = sugeno.predict(inputs)
        rows.append({
            "scenario": name,
            "Мамдани": mamdani_score,
            "Сугено": sugeno_score,
            "Расхождение": abs(mamdani_score - sugeno_score),
        })

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "method_comparison.csv", index=False)
    save_method_comparison(comparison, output_dir / "method_comparison.png")
    print("\nСравнение сценариев")
    print(comparison.round(2).to_string(index=False))

    example = SCENARIOS["Напряжённый"]
    score = rows[1]["Мамдани"]
    category = RISK_LABELS[mamdani.classify(score)]
    print(f"Категория напряжённого сценария по Мамдани: {category} риск.")
    print("Самые активные правила")
    for rule in mamdani.explain(example)[:3]:
        operator = " И " if rule["operator"] == "AND" else " ИЛИ "
        conditions = operator.join(
            f"{name} = {term}" for name, term in rule["conditions"]
        )
        outcome = RISK_LABELS[rule["outcome"]]
        print(f"  {rule['id']}: {conditions} → {outcome} риск ({rule['strength']:.2f})")


def run_clustering(train: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, results = analyze_clusters(train)
    selected_k, centers, memberships = summarize_clusters(train, metrics, results)

    metrics.to_csv(output_dir / "cluster_metrics.csv", index=False)
    centers.to_csv(output_dir / "cluster_centers.csv", index_label="cluster")
    memberships.to_csv(output_dir / "cluster_memberships.csv", index=False)

    print("\nСравнение вариантов Fuzzy C-Means")
    print(metrics.round(3).to_string(index=False))
    print(f"Выбрано кластеров: {selected_k}")
    print("\nЦентры кластеров")
    print(centers.round(2).to_string())
    print("\nНаблюдения с наименее выраженной принадлежностью")
    print(memberships.head(3).round(3).to_string(index=False))


def run_optimization(
    baseline: MamdaniSystem, train: pd.DataFrame, test: pd.DataFrame, config_path: Path
) -> None:
    output_dir = config_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nНастройка Мамдани на обучающей выборке")
    variables, result = fit_mamdani(baseline.variables, train)
    quality = compare_on_holdout(baseline, MamdaniSystem(variables), test)
    quality.to_csv(output_dir / "quality.csv", index=False)

    with config_path.open("w", encoding="utf-8") as file:
        json.dump({"variables": variables}, file, ensure_ascii=False, indent=2)

    print(f"Завершение оптимизации: {result.message}")
    print(f"Отложенная выборка: {len(test)} наблюдений")
    print(quality.round(3).to_string(index=False))


def main() -> None:
    root = Path(__file__).resolve().parent
    outputs = root / "outputs"
    config_path = root / "config" / "model.json"
    tuned_path = outputs / "optimization" / "model_tuned.json"

    if "--gui" in sys.argv[1:]:
        from src.gui import run_gui

        run_gui(tuned_path if tuned_path.is_file() else config_path)
        return

    data = generate_production_data()
    validate_production_data(data)
    csv_path = root / "data" / "production.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(csv_path, index=False)

    train, test = split_by_period(data)
    print(f"Всего наблюдений: {len(data)}")
    print(f"Для настройки: {len(train)}, до {train['period'].max()} включительно")
    print(f"Для проверки: {len(test)}, начиная с {test['period'].min()}")

    save_data_analysis(train, outputs / "data_analysis")
    variables = load_variables(config_path)
    fuzzy_dir = outputs / "fuzzy_model"
    save_membership_plots(variables, fuzzy_dir / "membership")
    save_rule_graph(RULES, fuzzy_dir / "rules.png")

    mamdani = MamdaniSystem(variables)
    compare_scenarios(mamdani, SugenoSystem(variables), fuzzy_dir)
    run_clustering(train, outputs / "clustering")
    run_optimization(mamdani, train, test, tuned_path)


if __name__ == "__main__":
    main()

