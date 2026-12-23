
import os
from pathlib import Path

import torch

from api.image_utils import encode_image
from cnn.defect_classifier import (
    DEFAULT_CLASSIFIER_PATH,
    load_defect_classifier,
    predict_defect_type,
)
from cnn.predict import DEFAULT_CHECKPOINT_PATH, load_model, predict_mask
from src.patchcore_backend import run_pipeline_with_features


directory = "models/patchcore_bottle"
cnn_checkpoint_path = os.getenv("CNN_MODEL_PATH", str(DEFAULT_CHECKPOINT_PATH))
defect_classifier_path = os.getenv("DEFECT_CLASSIFIER_PATH", str(DEFAULT_CLASSIFIER_PATH))

_cnn_bundle = None
_defect_classifier_bundle = None


def _get_cnn_bundle():
    global _cnn_bundle
    if _cnn_bundle is None:
        _cnn_bundle = load_model(cnn_checkpoint_path)
    return _cnn_bundle


def _get_defect_classifier_bundle():
    global _defect_classifier_bundle
    if _defect_classifier_bundle is None and Path(defect_classifier_path).exists():
        _defect_classifier_bundle = load_defect_classifier(defect_classifier_path)
    return _defect_classifier_bundle


def predict(image_bytes):

    (
        image_label,
        image_score,
        mask_image,
        overlay_image,
        embeddings,
        anomaly_maps,
        config,
    ) = run_pipeline_with_features(image_bytes, directory, True)

    # Convertir le tenseur en entier Python
    if isinstance(image_label, torch.Tensor):
        image_label = image_label.item()

    # Convertir la classe numérique en statut textuel et classifier le type de défaut
    if image_label == 1:
        status = "defective"
        clf_bundle = _get_defect_classifier_bundle()
        if clf_bundle is not None:
            clf_result = predict_defect_type(
                embeddings=embeddings,
                anomaly_maps=anomaly_maps,
                pixel_threshold=float(config["pixel_threshold"]),
                patch_grid=tuple(config["patch_grid"]),
                classifier_bundle=clf_bundle,
            )
            defect_type = clf_result["categorie"]
        else:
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

def predict_test(image_bytes) : 
    
    image_label, image_score, mask_image, overlay_image, _, _, _ = run_pipeline_with_features(image_bytes, directory, True)
        
    # Convertir le tenseur en entier Python
    if isinstance(image_label, torch.Tensor):
        image_label = image_label.item()
    
    if image_label == 1 : 
        status = "defective"
        defect_type = "broken_small"
    else : 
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