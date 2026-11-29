import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from capsulevision.training import (
    class_metrics, inverse_frequency_weights, loss_denominator, smoke_validation_rows,
)


def test_class_metrics_include_absent_classes():
    confusion = np.zeros((10, 10), dtype=int)
    confusion[0, 0] = 2
    confusion[0, 1] = 1
    confusion[1, 1] = 1
    metrics = class_metrics(confusion)
    assert metrics["accuracy"] == 0.75
    assert metrics["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 10)
    assert metrics["balanced_accuracy"] == pytest.approx((2 / 3 + 1) / 10)
    assert metrics["support"] == [3, 1] + [0] * 8


def test_smoke_validation_covers_all_ten_classes():
    rows = [{"label_id": str(label), "index": index}
            for label in range(10) for index in range(4)]
    result = smoke_validation_rows(rows)
    assert len(result) == 20
    assert {row["label_id"] for row in result} == {str(label) for label in range(10)}


def test_inverse_frequency_weights_follow_training_class_counts():
    rows = [{"label_id": str(label)} for label in range(10) for _ in range(label + 1)]
    counts, weights = inverse_frequency_weights(rows)
    assert counts == list(range(1, 11))
    assert weights == pytest.approx([55 / (10 * count) for count in counts])
    with pytest.raises(ValueError, match="all ten"):
        inverse_frequency_weights(rows[:-10])


@pytest.mark.parametrize("weighted", [False, True])
def test_accumulated_cross_entropy_matches_full_batch(weighted):
    weights = torch.arange(1, 11, dtype=torch.float64) if weighted else None
    labels = torch.tensor([0, 9, 9, 2, 2])
    logits = torch.randn(5, 10, dtype=torch.float64, requires_grad=True)
    batches = list(zip(logits.split(2), labels.split(2)))
    denom = loss_denominator(batches, weights)
    loss = sum(torch.nn.functional.cross_entropy(x, y, weight=weights, reduction="sum")
               for x, y in batches) / denom
    expected = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, logits)[0],
                               torch.autograd.grad(expected, logits)[0])
