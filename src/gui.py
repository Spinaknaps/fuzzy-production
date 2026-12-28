import tkinter as tk
from pathlib import Path
from tkinter import ttk

from src.data_pipeline import FEATURE_BOUNDS
from src.fuzzy_systems import MamdaniSystem, RISK_LABELS, SugenoSystem
from src.membership import load_variables


FIELD_LABELS = {
    "utilization": "Загрузка мощности, %",
    "defect_rate": "Доля брака, %",
    "downtime_pct": "Доля простоев, %",
    "overdue_orders": "Просроченные заказы, шт.",
    "staff_availability": "Доступность персонала, %",
    "energy_overrun": "Отклонение энергопотребления, %",
}

TERM_LABELS = {
    "low": "низкий уровень",
    "medium": "средний уровень",
    "normal": "нормальный уровень",
    "high": "высокий уровень",
}


def run_gui(config_path: Path) -> None:
    variables = load_variables(config_path)
    mamdani = MamdaniSystem(variables)
    sugeno = SugenoSystem(variables)

    window = tk.Tk()
    window.title("Оценка производственного риска")
    window.minsize(610, 520)

    panel = ttk.Frame(window, padding=16)
    panel.pack(fill="both", expand=True)
    panel.columnconfigure(1, weight=1)

    ttk.Label(panel, text="Показатели цеха за месяц").grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
    )

    entries = {}
    for row, (name, (lower, upper)) in enumerate(FEATURE_BOUNDS.items(), start=1):
        ttk.Label(panel, text=FIELD_LABELS[name]).grid(
            row=row, column=0, sticky="w", pady=4
        )

        entry = ttk.Entry(panel, width=14)
        entry.grid(row=row, column=1, sticky="ew", padx=12, pady=4)
        entries[name] = entry

        hint = f"{lower}–{upper}"
        if name == "overdue_orders":
            hint += " (целое)"
        ttk.Label(panel, text=hint).grid(row=row, column=2, sticky="w")

    error = tk.StringVar()
    result = tk.StringVar(value="Введите показатели и нажмите «Рассчитать риск».")

    button_row = len(entries) + 1
    ttk.Label(panel, textvariable=error, foreground="#a52020", wraplength=560).grid(
        row=button_row + 1, column=0, columnspan=3, sticky="w", pady=(6, 0)
    )
    ttk.Label(panel, textvariable=result, wraplength=560, justify="left").grid(
        row=button_row + 2, column=0, columnspan=3, sticky="w", pady=(10, 0)
    )

    def calculate() -> None:
        error.set("")
        result.set("")
        inputs = {}

        for name, entry in entries.items():
            raw_value = entry.get().strip().replace(",", ".")
            try:
                inputs[name] = float(raw_value)
            except ValueError:
                error.set(f"{FIELD_LABELS[name]}: введите число.")
                entry.focus_set()
                return

        try:
            mamdani_score = mamdani.predict(inputs)
            sugeno_score = sugeno.predict(inputs)
            category = RISK_LABELS[mamdani.classify(mamdani_score)]
            active_rules = mamdani.explain(inputs)[:3]
        except ValueError as exc:
            message = str(exc)
            for name, label in FIELD_LABELS.items():
                message = message.replace(name, label)
            error.set(message)
            return

        lines = [
            f"Мамдани: {mamdani_score:.2f} балла ({category} риск)",
            f"Сугено: {sugeno_score:.2f} балла",
            f"Расхождение: {abs(mamdani_score - sugeno_score):.2f} балла",
            "",
            "Самые активные правила",
        ]
        for rule in active_rules:
            operator = " И " if rule["operator"] == "AND" else " ИЛИ "
            conditions = operator.join(
                f"{FIELD_LABELS[name]} — {TERM_LABELS[term]}"
                for name, term in rule["conditions"]
            )
            outcome = RISK_LABELS[rule["outcome"]]
            lines.append(
                f"{rule['id']}: {conditions} → {outcome} риск "
                f"(сила {rule['strength']:.2f})"
            )

        result.set("\n".join(lines))

    ttk.Button(panel, text="Рассчитать риск", command=calculate).grid(
        row=button_row, column=0, columnspan=3, sticky="w", pady=(12, 0)
    )

    entries["utilization"].focus_set()
    window.mainloop()