
import os

import torch

from api.image_utils import encode_image
from cnn.predict import DEFAULT_CHECKPOINT_PATH, load_model, predict_mask
from src.patchcore_backend import run_pipeline


directory = "models/patchcore_bottle"
cnn_checkpoint_path = os.getenv("CNN_MODEL_PATH", str(DEFAULT_CHECKPOINT_PATH))

_cnn_bundle = None


def _get_cnn_bundle():
    global _cnn_bundle
    if _cnn_bundle is None:
        _cnn_bundle = load_model(cnn_checkpoint_path)
    return _cnn_bundle


def predict(image_bytes):

    image_label, image_score, mask_image, overlay_image = run_pipeline(
        image_bytes,
        directory,
        True
    )

    # Convertir le tenseur en entier Python
    if isinstance(image_label, torch.Tensor):
        image_label = image_label.item()

    # Convertir la classe numérique en statut textuel et classifier le type de défaut
    if image_label == 1:
        status = "defective"
        cnn_result = predict_mask(mask_image, model_bundle=_get_cnn_bundle())
        defect_type = cnn_result["categorie"]
    else:
        status = "not_defective"
        defect_type = "good"

    result = {
        "status": status,
        "anomaly_score": float(image_score),
        "defect_type": defect_type,
        "mask": encode_image(mask_image),
        "image": encode_image(overlay_image)
    }

    return result
