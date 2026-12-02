
"""Priorización operativa y contextualización de alertas del NIDS.

La prioridad conserva el orden determinado por la confianza del modelo.
Los indicadores de actividad se muestran como contexto adicional y no
modifican el puntaje ni el orden de las alertas.

El puntaje no representa una probabilidad calibrada de riesgo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


ACTIVITY_FEATURES = (
    "ct_srv_src",
    "ct_srv_dst",
    "ct_dst_src_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_ltm",
    "ct_src_ltm",
)


def _priority_level(score: float) -> str:
    """Asigna un nivel operativo según la confianza del detector."""
    if score >= 85:
        return "Crítica"
    if score >= 70:
        return "Alta"
    if score >= 50:
        return "Media"
    return "Baja"


def prioritize_alerts(
    flows: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Agrega prioridad y contexto a las predicciones binarias.

    La prioridad se calcula exclusivamente a partir de prob_ataque.
    Los indicadores de actividad se utilizan únicamente para generar
    información contextual.

    Args:
        flows: CSV original con las características de los flujos.
        predictions: Resultado de predict(..., task="binary", ...).

    Returns:
        Copia de predictions con prioridad_score, prioridad y
        motivo_prioridad.
    """
    required = {"prob_ataque", "prediccion"}
    missing = required.difference(predictions.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas en predictions para priorizar: {sorted(missing)}"
        )

    if len(flows) != len(predictions):
        raise ValueError(
            "flows y predictions deben tener la misma cantidad de filas."
        )

    probabilities = pd.to_numeric(
        predictions["prob_ataque"], errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "prob_ataque contiene valores no numéricos o no finitos."
        )

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("prob_ataque debe estar entre 0 y 1.")

    predicted_attacks = predictions["prediccion"].to_numpy() == 1

    result = predictions.copy()
    result["prioridad_score"] = 0.0
    result["prioridad"] = "No aplica"
    result["motivo_prioridad"] = "Flujo clasificado como normal"

    attack_positions = np.flatnonzero(predicted_attacks)

    if len(attack_positions) == 0:
        return result

    # Se usa la misma probabilidad publicada en las predicciones.
    # Así, el ranking de prioridad conserva exactamente el ranking original.
    confidence = probabilities[attack_positions]
    scores = confidence * 100

    available_features = [
        feature for feature in ACTIVITY_FEATURES
        if feature in flows.columns
    ]

    if available_features:
        activity_data = flows.iloc[
            attack_positions
        ][available_features].copy()

        for column in available_features:
            activity_data[column] = pd.to_numeric(
                activity_data[column], errors="coerce"
            )
            activity_data[column] = activity_data[column].replace(
                [np.inf, -np.inf], np.nan
            )

        percentiles = activity_data.rank(
            pct=True,
            method="average",
        )

    levels = []
    reasons = []

    for local_index, score in enumerate(scores):
        if available_features:
            row_percentiles = percentiles.iloc[local_index]

            strongest = row_percentiles[
                row_percentiles >= 0.75
            ].sort_values(ascending=False)

            if not strongest.empty:
                indicators = ", ".join(
                    strongest.index[:3].tolist()
                )
                activity_reason = (
                    "actividad relativamente elevada en: "
                    f"{indicators}"
                )
            else:
                activity_reason = (
                    "sin indicadores de frecuencia especialmente "
                    "elevados en este lote"
                )
        else:
            activity_reason = (
                "no se encontraron indicadores de frecuencia compatibles"
            )

        levels.append(_priority_level(float(score)))
        reasons.append(
            f"Confianza de ataque: {confidence[local_index]:.1%}; "
            f"{activity_reason}"
        )

    result.iloc[
        attack_positions,
        result.columns.get_loc("prioridad_score"),
    ] = np.round(scores, 2)

    result.iloc[
        attack_positions,
        result.columns.get_loc("prioridad"),
    ] = levels

    result.iloc[
        attack_positions,
        result.columns.get_loc("motivo_prioridad"),
    ] = reasons

    return result
