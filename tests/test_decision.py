import pytest
import torch

from src.patchcore_backend import decide

CONFIG = {"image_threshold": 10.0, "pixel_threshold": 5.0}


def _map(value, size=4):
    return torch.full((1, 1, size, size), float(value))


def test_normal_image_has_no_mask():
    scores, labels, masks = decide(_map(6.0), CONFIG)   # au-dessus du seuil pixel, sous le seuil image
    assert labels.item() == 0
    assert masks.sum().item() == 0


def test_anomalous_image_keeps_mask():
    anomaly = _map(1.0)
    anomaly[0, 0, 0, 0] = 12.0
    scores, labels, masks = decide(anomaly, CONFIG)
    assert labels.item() == 1
    assert masks[0, 0, 0, 0].item() == 1
    assert masks.sum().item() == 1


def test_threshold_is_inclusive():
    _, labels, _ = decide(_map(10.0), CONFIG)
    assert labels.item() == 1


def test_missing_threshold_raises():
    with pytest.raises(ValueError):
        decide(_map(1.0), {"image_threshold": None, "pixel_threshold": 5.0})