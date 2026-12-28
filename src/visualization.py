from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import networkx as nx
import numpy as np

from src.data_pipeline import FEATURE_BOUNDS
from src.membership import term_curve

def save_data_analysis(train: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    features = train[list(FEATURE_BOUNDS)]
    correlations = features.corr()

    features.describe().to_csv(output_dir / "statistics.csv")
    correlations.to_csv(output_dir / "correlations.csv")

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(train["utilization"], bins=25, ax=ax)
    ax.set(title="Распределение загрузки цехов", xlabel="Загрузка, %")
    fig.savefig(output_dir / "utilization.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=train, x="downtime_pct", ax=ax)
    ax.set(title="Разброс длительности простоев", xlabel="Простои, %")
    fig.savefig(output_dir / "downtime.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=train, x="downtime_pct", y="defect_rate", alpha=0.4, ax=ax
    )
    ax.set(title="Брак и простои", xlabel="Простои, %", ylabel="Брак, %")
    fig.savefig(output_dir / "defects_vs_downtime.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        correlations, annot=True, fmt=".2f",
        cmap="vlag", vmin=-1, vmax=1, ax=ax,
    )
    ax.set_title("Корреляции производственных показателей")
    fig.savefig(output_dir / "correlations.png", bbox_inches="tight")
    plt.close(fig)

def save_membership_plots(variables: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, variable in variables.items():
        x = np.linspace(*variable["range"], 301)
        fig, ax = plt.subplots(figsize=(8, 4))

        for label, term in variable["terms"].items():
            ax.plot(x, term_curve(x, term), label=label)

        ax.set(
            title=f"Функции принадлежности · {name}",
            xlabel="Значение показателя",
            ylabel="Степень принадлежности",
            ylim=(-0.03, 1.05),
        )
        ax.legend()
        fig.savefig(output_dir / f"{name}.png", bbox_inches="tight")
        plt.close(fig)


def save_rule_graph(rules: list, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    graph = nx.DiGraph()
    labels = {}

    for rule_id, operator, conditions, outcome in rules:
        graph.add_node(rule_id, layer=1)
        labels[rule_id] = f"{rule_id} · {operator}"

        for variable, term in conditions:
            input_node = (variable, term)
            graph.add_node(input_node, layer=0)
            labels[input_node] = f"{variable} · {term}"
            graph.add_edge(input_node, rule_id)

        output_node = ("risk_score", outcome)
        graph.add_node(output_node, layer=2)
        labels[output_node] = f"risk · {outcome}"
        graph.add_edge(rule_id, output_node)

    positions = nx.multipartite_layout(graph, subset_key="layer")
    fig, ax = plt.subplots(figsize=(18, 12))
    nx.draw_networkx(
        graph, positions, labels=labels, ax=ax,
        node_size=1400, font_size=8, arrowsize=12,
        node_color="#dcecf7", edge_color="#8899a6",
    )
    ax.margins(0.18)
    ax.set_axis_off()
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)

def save_method_comparison(results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ax = results.set_index("scenario")[["Мамдани", "Сугено"]].plot.bar(
        figsize=(9, 5),
        rot=0,
        color=["#376da5", "#e79b49"],
    )
    ax.set(
        title="Сравнение методов оценки риска",
        xlabel="Сценарий",
        ylabel="Индекс риска",
        ylim=(0, 100),
    )
    ax.figure.savefig(output_path, bbox_inches="tight")
    plt.close(ax.figure)    