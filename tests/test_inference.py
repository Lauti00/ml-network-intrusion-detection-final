
import pandas as pd
import pytest

from src.inference import validate_input


def test_validate_input_correct_columns():
    """Devuelve las columnas esperadas."""
    df = pd.DataFrame({
        "proto": ["tcp", "udp"],
        "service": ["http", "ftp"],
        "state": ["FIN", "CON"],
    })

    expected = ["proto", "service", "state"]

    result = validate_input(df, expected)

    assert list(result.columns) == expected
    pd.testing.assert_frame_equal(result, df)


def test_validate_input_reorders_columns():
    """Devuelve las columnas en el orden que espera el modelo."""
    df = pd.DataFrame({
        "state": ["FIN", "CON"],
        "proto": ["tcp", "udp"],
        "service": ["http", "ftp"],
    })

    expected = ["proto", "service", "state"]

    result = validate_input(df, expected)

    assert list(result.columns) == expected


def test_validate_input_missing_columns():
    """Genera ValueError cuando faltan columnas necesarias."""
    df = pd.DataFrame({
        "proto": ["tcp", "udp"],
    })

    expected = ["proto", "service", "state"]

    with pytest.raises(ValueError, match="Faltan columnas"):
        validate_input(df, expected)


def test_validate_input_ignores_extra_columns(capsys):
    """Ignora columnas adicionales y muestra un aviso."""
    df = pd.DataFrame({
        "proto": ["tcp"],
        "service": ["http"],
        "state": ["FIN"],
        "extra_column": [123],
    })

    expected = ["proto", "service", "state"]

    result = validate_input(df, expected)
    captured = capsys.readouterr()

    assert list(result.columns) == expected
    assert "extra_column" in captured.out


def test_validate_input_ignores_id_without_warning(capsys):
    """Permite recibir id sin incluirlo en las variables del modelo."""
    df = pd.DataFrame({
        "id": [101, 102],
        "proto": ["tcp", "udp"],
        "service": ["http", "ftp"],
        "state": ["FIN", "CON"],
    })

    expected = ["proto", "service", "state"]

    result = validate_input(df, expected)
    captured = capsys.readouterr()

    assert list(result.columns) == expected
    assert "id" not in result.columns
    assert captured.out == ""


def test_validate_input_converts_numeric_strings():
    """Convierte valores numéricos representados como texto."""
    df = pd.DataFrame({
        "proto": ["tcp"],
        "dur": ["12.5"],
    })

    result = validate_input(df, ["proto", "dur"])

    assert result.loc[0, "dur"] == 12.5
    assert pd.api.types.is_numeric_dtype(result["dur"])


def test_validate_input_rejects_text_in_numeric_column():
    """Rechaza texto que no puede convertirse a número."""
    df = pd.DataFrame({
        "proto": ["tcp"],
        "dur": ["texto"],
    })

    with pytest.raises(ValueError, match="contiene valores no numéricos"):
        validate_input(df, ["proto", "dur"])


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_validate_input_rejects_infinite_values(value):
    """Rechaza valores infinitos en variables numéricas."""
    df = pd.DataFrame({
        "proto": ["tcp"],
        "dur": [value],
    })

    with pytest.raises(ValueError, match="contiene valores infinitos"):
        validate_input(df, ["proto", "dur"])


def test_validate_input_allows_missing_numeric_values():
    """Conserva los valores faltantes porque el modelo puede procesarlos."""
    df = pd.DataFrame({
        "proto": ["tcp"],
        "dur": [float("nan")],
    })

    result = validate_input(df, ["proto", "dur"])

    assert pd.isna(result.loc[0, "dur"])
