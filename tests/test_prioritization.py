
import pandas as pd
import pytest

from src.prioritization import prioritize_alerts


def test_normal_flows_do_not_receive_priority():
    flows = pd.DataFrame({"ct_srv_src": [10, 20]})
    predictions = pd.DataFrame({
        "prob_ataque": [0.01, 0.02],
        "prediccion": [0, 0],
    })

    result = prioritize_alerts(flows, predictions)

    assert result["prioridad_score"].tolist() == [0.0, 0.0]
    assert result["prioridad"].tolist() == ["No aplica", "No aplica"]


def test_attack_flows_receive_priority():
    flows = pd.DataFrame({"ct_srv_src": [10, 20, 30]})
    predictions = pd.DataFrame({
        "prob_ataque": [0.80, 0.60, 0.10],
        "prediccion": [1, 1, 0],
    })

    result = prioritize_alerts(flows, predictions)

    assert result.loc[0, "prioridad_score"] > 0
    assert result.loc[1, "prioridad_score"] > 0
    assert result.loc[2, "prioridad"] == "No aplica"
    assert result.loc[0, "prioridad_score"] <= 100


def test_priority_preserves_original_predictions():
    flows = pd.DataFrame({"ct_srv_src": [10, 20]})
    predictions = pd.DataFrame({
        "prob_ataque": [0.90, 0.01],
        "prediccion": [1, 0],
        "etiqueta": ["ataque", "normal"],
    })

    result = prioritize_alerts(flows, predictions)

    pd.testing.assert_series_equal(
        result["prediccion"],
        predictions["prediccion"],
    )
    pd.testing.assert_series_equal(
        result["prob_ataque"],
        predictions["prob_ataque"],
    )


def test_invalid_probabilities_are_rejected():
    flows = pd.DataFrame({"ct_srv_src": [10]})
    predictions = pd.DataFrame({
        "prob_ataque": [1.5],
        "prediccion": [1],
    })

    with pytest.raises(ValueError):
        prioritize_alerts(flows, predictions)


def test_different_lengths_are_rejected():
    flows = pd.DataFrame({"ct_srv_src": [10, 20]})
    predictions = pd.DataFrame({
        "prob_ataque": [0.9],
        "prediccion": [1],
    })

    with pytest.raises(ValueError):
        prioritize_alerts(flows, predictions)
    

def test_activity_does_not_change_priority_score_or_order():
    predictions = pd.DataFrame({
        "prob_ataque": [0.90, 0.80, 0.70],
        "prediccion": [1, 1, 1],
    })

    low_activity = pd.DataFrame({
        "ct_srv_src": [1, 2, 3],
    })

    high_activity = pd.DataFrame({
        "ct_srv_src": [1000, 500, 10],
    })

    result_low = prioritize_alerts(low_activity, predictions)
    result_high = prioritize_alerts(high_activity, predictions)

    assert result_low["prioridad_score"].tolist() == (
        result_high["prioridad_score"].tolist()
    )

    assert result_low["prioridad"].tolist() == (
        result_high["prioridad"].tolist()
    )

    assert result_low["prioridad_score"].is_monotonic_decreasing

