import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from skfuzzy.cluster import cmeans

from src.data_pipeline import FEATURE_BOUNDS


def analyze_clusters(
    data: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    feature_names = list(FEATURE_BOUNDS)
    features = data[feature_names]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    rows = []
    results = {}

    for k in range(2, 7):
        centers, memberships, _, _, _, _, fpc = cmeans(
            data=scaled.T,
            c=k,
            m=2.0,
            error=0.005,
            maxiter=1000,
            seed=seed,
        )

        labels = memberships.argmax(axis=0)
        label_count = np.unique(labels).size

        silhouette = np.nan
        if 2 <= label_count < len(features):
            silhouette = silhouette_score(scaled, labels)

        rows.append({
            "k": k,
            "fpc": fpc,
            "silhouette": silhouette,
            "clusters_with_assigned_rows": label_count,
        })

        cluster_names = [f"cluster_{index + 1}" for index in range(k)]
        results[k] = {
            "centers": pd.DataFrame(
                scaler.inverse_transform(centers),
                columns=feature_names,
                index=cluster_names,
            ),
            "memberships": pd.DataFrame(
                memberships.T,
                columns=cluster_names,
                index=data.index,
            ),
        }

    return pd.DataFrame(rows), results

def summarize_clusters(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    results: dict,
) -> tuple[int, pd.DataFrame, pd.DataFrame]:
    valid = metrics.loc[
        metrics["silhouette"].notna()
        & (metrics["clusters_with_assigned_rows"] == metrics["k"])
    ]

    if valid.empty:
        raise ValueError("Нет варианта с определённым Silhouette и всеми кластерами.")

    ranked = valid.sort_values(
        ["silhouette", "fpc", "k"],
        ascending=[False, False, True],
    )
    selected_k = int(ranked.iloc[0]["k"])

    centers = results[selected_k]["centers"]
    memberships = results[selected_k]["memberships"]

    examples = data[["period", "workshop"]].join(memberships)
    examples["main_cluster"] = memberships.idxmax(axis=1)
    examples["max_membership"] = memberships.max(axis=1)

    return selected_k, centers, examples.sort_values("max_membership")