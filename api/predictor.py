from src.patchcore_backend import run_pipeline
from api.image_utils import encode_image




def predict(image):
    """
    Prédiction temporaire pour tester l'API.
    À remplacer par le vrai modèle plus tard.
    """
    image_label , image_score , mask_image, overlay_image = run_pipeline
    result = {
    "status": image_label,
    "anomaly_score": float(image_score),
    "defect_type": None,
    "mask": encode_image(mask_image),
    "image": encode_image(overlay_image)
    }
    return result
