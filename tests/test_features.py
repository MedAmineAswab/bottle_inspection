import torch

from src.patchcore_backend import extract_patch_embeddings, load_backbone

CONFIG = {
    "backbone": "resnet50",
    "weights": "IMAGENET1K_V2",
    "layers": ["layer2", "layer3"],
    "feature_dim": 1536,
}


def test_embeddings_shape():
    extractor = load_backbone(CONFIG, pretrained=False)
    images = torch.randn(2, 3, 224, 224)
    embeddings = extract_patch_embeddings(images, extractor, CONFIG)
    assert embeddings.shape == (2, 784, 1536)


def test_backbone_is_frozen_and_in_eval_mode():
    extractor = load_backbone(CONFIG, pretrained=False)
    assert not extractor.training
    assert all(not p.requires_grad for p in extractor.parameters())