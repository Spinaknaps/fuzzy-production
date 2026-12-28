RULES = [
    # Нормальная работа.
    ("R01", "AND", (("utilization", "normal"), ("defect_rate", "low"),
                    ("downtime_pct", "low")), "low"),
    ("R02", "AND", (("staff_availability", "high"), ("overdue_orders", "low"),
                    ("downtime_pct", "low")), "low"),
    ("R03", "AND", (("utilization", "normal"), ("defect_rate", "low"),
                    ("energy_overrun", "low")), "low"),

    # Перегрузка.
    ("R04", "AND", (("utilization", "high"), ("staff_availability", "high"),
                    ("downtime_pct", "low")), "moderate"),
    ("R05", "AND", (("utilization", "high"), ("staff_availability", "low")),
     "high"),
    ("R06", "AND", (("utilization", "high"), ("downtime_pct", "high")),
     "critical"),
    ("R07", "AND", (("utilization", "high"), ("overdue_orders", "high")),
     "high"),

    # Недогрузка и её возможные причины.
    ("R08", "AND", (("utilization", "low"), ("downtime_pct", "low")),
     "moderate"),
    ("R09", "AND", (("utilization", "low"), ("downtime_pct", "high")),
     "high"),
    ("R10", "AND", (("utilization", "low"), ("overdue_orders", "high")),
     "high"),
    ("R11", "AND", (("utilization", "low"), ("staff_availability", "low")),
     "high"),

    # Ухудшение производственных показателей.
    ("R12", "OR", (("defect_rate", "high"), ("downtime_pct", "high")),
     "high"),
    ("R13", "AND", (("defect_rate", "high"), ("downtime_pct", "high")),
     "critical"),
    ("R14", "AND", (("staff_availability", "low"), ("overdue_orders", "high")),
     "critical"),
    ("R15", "AND", (("energy_overrun", "high"), ("downtime_pct", "medium")),
     "high"),
    ("R16", "AND", (("defect_rate", "medium"), ("downtime_pct", "medium")),
     "moderate"),

    # Базовая оценка по простоям для остальных сочетаний.
    ("R17", "AND", (("downtime_pct", "low"),), "low"),
    ("R18", "AND", (("downtime_pct", "medium"),), "moderate"),
]


def rule_strength(
    operator: str,
    conditions: tuple,
    degrees: dict[tuple[str, str], float],
) -> float:
    values = [degrees[condition] for condition in conditions]

    if operator == "AND":
        return min(values)
    if operator == "OR":
        return max(values)

    raise ValueError(f"Неизвестная операция: {operator}")