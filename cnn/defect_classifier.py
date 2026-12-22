from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn.functional as F

DEFECT_CLASSES: list[str] = ["broken_large", "broken_small", "contamination"]
DEFAULT_CLASSIFIER_PATH: Path = (
    Path(__file__).resolve().parent / "checkpoints" / "defect_classifier.joblib"
)


def extract_defect_embedding(
    embeddings: torch.Tensor,
    anomaly_maps: torch.Tensor,
    pixel_threshold: float,
    patch_grid: tuple[int, int] = (28, 28),
) -> np.ndarray:
    """Pool PatchCore ResNet50 patch embeddings over the detected anomaly region.

    Args:
        embeddings: (1, H*W, D) or (H*W, D) tensor from extract_patch_embeddings.
        anomaly_maps: (1, 1, H_img, W_img) or (H_img, W_img) tensor from generate_anomaly_maps.
        pixel_threshold: PatchCore pixel anomaly threshold from config.json.
        patch_grid: (height, width) of the patch grid (default 28x28).

    Returns:
        L2-normalized 1D float32 numpy array of shape (D,).
    """
    emb = embeddings.detach().cpu().float()
    if emb.ndim == 3:
        emb = emb[0]

    amap = anomaly_maps.detach().cpu().float()
    while amap.ndim < 4:
        amap = amap.unsqueeze(0)

    amap_grid = F.interpolate(
        amap, size=tuple(patch_grid), mode="bilinear", align_corners=False
    ).reshape(-1)

    mask = amap_grid >= pixel_threshold
    if int(mask.sum().item()) == 0:
        mask = amap_grid >= amap_grid.max()

    vec = emb[mask].mean(dim=0).numpy().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return vec


def load_defect_classifier(
    classifier_path: str | Path = DEFAULT_CLASSIFIER_PATH,
) -> dict[str, Any]:
    """Load the serialized defect-type classifier bundle."""
    bundle = joblib.load(classifier_path)
    if "model" not in bundle or "classes" not in bundle:
        raise ValueError(f"Invalid defect classifier bundle: {classifier_path}")
    return bundle


def predict_defect_type(
    embeddings: torch.Tensor,
    anomaly_maps: torch.Tensor,
    pixel_threshold: float,
    patch_grid: tuple[int, int] = (28, 28),
    classifier_path: str | Path = DEFAULT_CLASSIFIER_PATH,
    classifier_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict defect type (broken_large, broken_small, contamination) from PatchCore features."""
    bundle = (
        classifier_bundle
        if classifier_bundle is not None
        else load_defect_classifier(classifier_path)
    )
    model = bundle["model"]
    classes: list[str] = list(bundle["classes"])

    vec = extract_defect_embedding(
        embeddings=embeddings,
        anomaly_maps=anomaly_maps,
        pixel_threshold=pixel_threshold,
        patch_grid=patch_grid,
    ).reshape(1, -1)

    probs = model.predict_proba(vec)[0]
    pred_idx = int(np.argmax(probs))
    return {
        "categorie": str(classes[pred_idx]),
        "confidence": float(probs[pred_idx]),
        "probabilities": {cls_name: float(p) for cls_name, p in zip(classes, probs)},
    }
