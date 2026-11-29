import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

from capsulevision.evaluation import decide, fit_temperature, nll, selective_metrics


@pytest.mark.parametrize("confidence,expected", [(0.699999, -1), (0.70, 0), (0.700001, 0)])
def test_acceptance_boundary(confidence, expected):
    probabilities = [confidence] + [(1 - confidence) / 9] * 9
    assert decide(probabilities, 0.70)[0] == expected


def test_no_acceptance_and_invalid_scores():
    result = selective_metrics(np.full((2, 10), 0.1), np.array([0, 6]), 0.70)
    assert result["coverage"] == 0
    assert result["accepted_set"] is None
    assert result["full_set_recall"] == [0] * 10
    with pytest.raises(ValueError, match="Invalid"):
        decide([float("nan")] * 10, 0.70)


def test_temperature_is_positive_and_improves_nll():
    logits = np.array([[6, 0], [6, 0], [0, 6]], dtype=np.float64)
    labels = np.array([0, 1, 1])
    temperature = fit_temperature(logits, labels)
    assert temperature > 0
    assert nll(logits / temperature, labels) < nll(logits, labels)
