
import torch

from src.patchcore_backend import run_pipeline
from api.image_utils import encode_image

def predict(image_bytes):

    directory = "models/patchcore_bottle"

    image_label, image_score, mask_image, overlay_image = run_pipeline(
        image_bytes,
        directory,
        True
    )

    # Convertir le tenseur en entier Python
    if isinstance(image_label, torch.Tensor):
        image_label = image_label.item()

    # Convertir la classe numérique en statut textuel
    if image_label == 1:
        status = "defective"
    else:
        status = "not_defective"

    result = {
        "status": status,
        "anomaly_score": float(image_score),
        "defect_type": None,
        "mask": encode_image(mask_image),
        "image": encode_image(overlay_image)
    }

    return result
