
"""Evalúa el ranking de alertas frente al ranking por probabilidad."""

from __future__ import annotations

import json

import pandas as pd

from src.config import TEST_CSV, METRICS_DIR
from src.inference import predict


def evaluate_ranking(
    y_true: pd.Series,
    ranking: pd.Series,
    k_values: list[int],
) -> list[dict]:
    """Calcula Precision@K, Recall@K y falsos positivos entre las primeras K."""
    ordered = pd.DataFrame({
        "real": y_true.to_numpy(),
        "score": ranking.to_numpy(),
    }).sort_values("score", ascending=False, kind="stable")

    total_attacks = int((y_true == 1).sum())
    results = []

    for k in k_values:
        selected = ordered.head(k)
        true_positives = int((selected["real"] == 1).sum())
        false_positives = len(selected) - true_positives

        results.append({
            "k": k,
            "precision_at_k": true_positives / len(selected),
            "recall_at_k": (
                true_positives / total_attacks if total_attacks else 0.0
            ),
            "true_positives": true_positives,
            "false_positives": false_positives,
        })

    return results


def main() -> None:
    if not TEST_CSV.is_file():
        raise FileNotFoundError(f"No se encontró el conjunto de test: {TEST_CSV}")

    df = pd.read_csv(TEST_CSV)

    if "label" not in df.columns:
        raise ValueError("El conjunto de test no contiene la columna label.")

    y_true = df["label"].reset_index(drop=True)

    # Las etiquetas reales se reservan exclusivamente para la evaluación.
    # No participan en la predicción ni en el cálculo de prioridades.
    predictions = predict(
        df=df,
        task="binary",
        model="xgb",
    ).reset_index(drop=True)

    alerts = predictions["prediccion"] == 1

    if not alerts.any():
        raise ValueError("El modelo no generó alertas para evaluar.")

    # Evaluamos únicamente los flujos que el detector identificó como ataques.
    alert_truth = y_true[alerts].reset_index(drop=True)
    probability_ranking = predictions.loc[
        alerts, "prob_ataque"
    ].reset_index(drop=True)
    priority_ranking = predictions.loc[
        alerts, "prioridad_score"
    ].reset_index(drop=True)

    k_values = [
    k for k in [10, 50, 100, 500, 1000, 2500, 5000, 10000, 20000, 40000]
    if k <= len(alert_truth)
]

    if not k_values:
        raise ValueError("No hay suficientes alertas para evaluar.")

    baseline = evaluate_ranking(
        alert_truth, probability_ranking, k_values
    )
    proposed = evaluate_ranking(
        alert_truth, priority_ranking, k_values
    )

    comparison = []

    for old, new in zip(baseline, proposed):
        comparison.append({
            "k": old["k"],
            "precision_probabilidad": old["precision_at_k"],
            "precision_priorizacion": new["precision_at_k"],
            "recall_probabilidad": old["recall_at_k"],
            "recall_priorizacion": new["recall_at_k"],
            "fp_probabilidad": old["false_positives"],
            "fp_priorizacion": new["false_positives"],
        })

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    output = METRICS_DIR / "prioritization_evaluation.json"
    with output.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "evaluated_alerts": int(alerts.sum()),
                "actual_attacks_in_alerts": int(alert_truth.sum()),
                "ranking_comparison": comparison,
                "interpretation": (
                    "Evaluación offline sobre el conjunto oficial de test. "
                    "Las etiquetas reales se utilizan solo para medir "
                    "los resultados, nunca para generar las prioridades."
                ),
            },
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"Alertas evaluadas: {int(alerts.sum())}")
    print(f"Ataques reales entre las alertas: {int(alert_truth.sum())}")
    print("\nComparación de rankings:")
    print(pd.DataFrame(comparison).to_string(index=False))
    print(f"\nResultados guardados en: {output}")


if __name__ == "__main__":
    main()
