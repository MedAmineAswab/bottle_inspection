import numpy as np
import pytest
import torch
from PIL import Image

from src.preprocessing import build_transform
from src.visualization import denormalize, make_mask_images, restored_image

CONFIG = {
    "input_size": [224, 224],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def _random_photo(seed=0) -> Image.Image:
    # 224 x 224 : le redimensionnement ne change rien, seule la normalisation est testée
    pixels = np.random.default_rng(seed).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def _normalized(photo) -> torch.Tensor:
    return build_transform(CONFIG)(photo).unsqueeze(0)          # (1, 3, 224, 224)


def test_round_trip_restores_the_photo():
    photo = _random_photo()
    restored = restored_image(_normalized(photo), CONFIG)
    difference = np.abs(np.asarray(restored).astype(int) - np.asarray(photo).astype(int))
    assert difference.max() <= 1                                 # au plus 1 niveau d'écart (arrondi)


def test_denormalize_stays_in_range():
    wild = torch.full((1, 3, 224, 224), 50.0)                    # valeur aberrante
    result = denormalize(wild, CONFIG)
    assert result.min() >= 0.0 and result.max() <= 1.0


def test_denormalize_accepts_both_shapes():
    tensor = _normalized(_random_photo())
    assert torch.equal(denormalize(tensor, CONFIG), denormalize(tensor[0], CONFIG))


def test_denormalize_rejects_wrong_channels():
    with pytest.raises(ValueError):
        denormalize(torch.zeros(1, 1, 224, 224), CONFIG)


def test_empty_mask_leaves_photo_unchanged():
    photo = _random_photo()
    mask_image, overlay = make_mask_images(_normalized(photo), torch.zeros(1, 1, 224, 224), CONFIG)
    assert np.asarray(mask_image).max() == 0                     # masque entièrement noir
    difference = np.abs(np.asarray(overlay).astype(int) - np.asarray(photo).astype(int))
    assert difference.max() <= 1                                 # l'image superposée est la photo


def test_full_mask_turns_overlay_red():
    gray = Image.new("RGB", (224, 224), (128, 128, 128))
    mask_image, overlay = make_mask_images(_normalized(gray), torch.ones(1, 1, 224, 224), CONFIG)
    assert np.asarray(mask_image).min() == 255                   # masque entièrement blanc
    pixels = np.asarray(overlay).astype(int)
    assert pixels[..., 0].mean() > pixels[..., 2].mean()         # plus de rouge que de bleu


def test_mask_shapes_accepted():
    tensor = _normalized(_random_photo())
    for shape in [(1, 1, 224, 224), (1, 224, 224), (224, 224)]:
        mask_image, _ = make_mask_images(tensor, torch.zeros(*shape), CONFIG)
        assert mask_image.size == (224, 224)