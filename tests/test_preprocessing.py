import io

import pytest
import torch
from PIL import Image

from src.preprocessing import preprocess

CONFIG = {
    "input_size": [224, 224],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def _png(size=(900, 900), color=(255, 255, 255)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_shape_and_dtype():
    tensor = preprocess(_png(), CONFIG)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32


def test_normalization_is_per_channel():
    # Une image blanche vaut 1.0 partout avant normalisation
    tensor = preprocess(_png(color=(255, 255, 255)), CONFIG)
    expected = (1.0 - torch.tensor(CONFIG["mean"])) / torch.tensor(CONFIG["std"])
    assert torch.allclose(tensor[0, :, 0, 0], expected, atol=1e-5)


def test_invalid_file_raises_value_error():
    with pytest.raises(ValueError):
        preprocess(b"ceci n'est pas une image", CONFIG)