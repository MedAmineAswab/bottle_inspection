import torch

from src.patchcore_backend import compute_patch_scores, generate_anomaly_maps

CONFIG = {"patch_grid": [28, 28], "input_size": [224, 224]}


def test_scores_are_zero_when_patches_are_in_the_bank():
    bank = torch.randn(10, 1536)
    embeddings = bank[:1].repeat(784, 1).unsqueeze(0)     # (1, 784, 1536)
    scores = compute_patch_scores(embeddings, bank)
    assert scores.shape == (1, 784)
    assert torch.allclose(scores, torch.zeros_like(scores), atol=1e-3)


def test_minimum_distance_is_selected():
    bank = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    embeddings = torch.tensor([[[3.0, 0.0]]])             # distances : 3 et 7
    assert compute_patch_scores(embeddings, bank).item() == 3.0


def test_anomaly_map_shape():
    scores = torch.rand(2, 784)
    maps = generate_anomaly_maps(scores, CONFIG)
    assert maps.shape == (2, 1, 224, 224)