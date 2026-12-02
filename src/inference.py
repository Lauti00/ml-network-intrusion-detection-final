
"""Predicción sobre un CSV de flujos usando un modelo ya entrenado."""
import argparse

import joblib
import pandas as pd

from src.config import CATEGORICAL_COLS, ID_COL, MODELS_DIR
from src.prioritization import prioritize_alerts


def load_bundle(task: str, model: str) -> dict:
    """Carga el modelo guardado por train.py (pipeline + umbral + encoder)."""
    path = MODELS_DIR / f"{task}_{model}.joblib"
    if not path.is_file():
        raise FileNotFoundError(
            f"No existe {path}. Entrená el modelo primero: "
            f"python -m src.train --task {task} --model {model}"
        )
    return joblib.load(path)


def validate_input(df: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
    """
    Valida las columnas de entrada y devuelve los datos en el orden esperado.

    - Rechaza columnas faltantes.
    - Ignora columnas adicionales e ID.
    - Convierte valores numéricos representados como texto.
    - Rechaza texto no numérico en variables numéricas.
    - Rechaza valores infinitos.
    - Conserva valores faltantes (NaN).
    """
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el CSV de entrada: {missing}")

    extra = [c for c in df.columns if c not in expected and c != ID_COL]
    if extra:
        print(f"Aviso: se ignoran columnas que el modelo no usa: {extra}")

    X = df[expected].copy()

    numeric_cols = [
        col for col in expected
        if col not in CATEGORICAL_COLS
    ]

    for col in numeric_cols:
        original = X[col]
        converted = pd.to_numeric(original, errors="coerce")

        invalid = original.notna() & converted.isna()
        if invalid.any():
            examples = original[invalid].head(5).tolist()
            raise ValueError(
                f"La columna numérica '{col}' contiene valores no numéricos. "
                f"Ejemplos: {examples}"
            )

        infinite = converted.isin([float("inf"), float("-inf")])
        if infinite.any():
            rows = X.index[infinite].tolist()[:5]
            raise ValueError(
                f"La columna numérica '{col}' contiene valores infinitos. "
                f"Filas de ejemplo: {rows}"
            )

        X[col] = converted

    return X


def predict(df: pd.DataFrame, task: str, model: str) -> pd.DataFrame:
    """Devuelve predicciones y, en binario, su priorización operativa."""
    bundle = load_bundle(task, model)
    pipeline = bundle["pipeline"]
    expected = list(pipeline.feature_names_in_)
    X = validate_input(df, expected)

    out = pd.DataFrame(index=df.index)
    if ID_COL in df.columns:
        out[ID_COL] = df[ID_COL]

    if task == "binary":
        proba = pipeline.predict_proba(X)[:, 1]
        threshold = bundle["threshold"]

        if threshold is None:
            pred = pipeline.predict(X)
        else:
            pred = (proba >= threshold).astype(int)

        out["prob_ataque"] = proba.round(4)
        out["prediccion"] = pred
        out["etiqueta"] = pd.Series(pred, index=df.index).map(
            {0: "normal", 1: "ataque"}
        )

        # Capa adicional: no modifica ni la probabilidad ni la clasificación.
        out = prioritize_alerts(df, out)

    else:
        proba = pipeline.predict_proba(X)
        pred_idx = proba.argmax(axis=1)

        out["categoria"] = bundle["label_encoder"].inverse_transform(pred_idx)
        out["prob_categoria"] = proba.max(axis=1).round(4)

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predicción de flujos de red con un modelo entrenado"
    )
    parser.add_argument(
        "--input", required=True, help="CSV con los flujos a clasificar"
    )
    parser.add_argument(
        "--task", choices=["binary", "multiclass"], default="binary"
    )
    parser.add_argument(
        "--model", choices=["heuristic", "lr", "xgb"], default="xgb"
    )
    parser.add_argument("--output", default="predicciones.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    result = predict(df, args.task, args.model)
    result.to_csv(args.output, index=False)

    print(f"{len(result)} flujos clasificados -> {args.output}")
    column = "etiqueta" if args.task == "binary" else "categoria"
    print(result[column].value_counts().to_string())

    if args.task == "binary":
        print("\nAlertas por prioridad:")
        print(
            result.loc[result["prediccion"] == 1, "prioridad"]
            .value_counts()
            .to_string()
        )
