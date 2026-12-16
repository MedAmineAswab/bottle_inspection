
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


class ImageValidationError(Exception):
    """Erreur lorsqu'une image envoyée est invalide."""
    pass


def process_image(image_bytes: bytes):
    """
    Valide et prépare une image pour le modèle.

    Retourne :
    - image_array : tableau NumPy de forme (3, 224, 224)
    - width : largeur originale
    - height : hauteur originale
    """

    if not image_bytes:
        raise ImageValidationError("Aucune image n'a été envoyée.")

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            if img.format not in ("PNG", "JPEG"):
                raise ImageValidationError(
                    "Format non accepté. Utilisez PNG ou JPEG."
                )

            img.verify()

        with Image.open(BytesIO(image_bytes)) as img:
            width, height = img.size

            if width <= 0 or height <= 0:
                raise ImageValidationError(
                    "Dimensions d'image invalides."
                )

            # Conversion en RGB
            img = img.convert("RGB")

            # Redimensionnement en 224 x 224
            img = img.resize((224, 224))

            # Conversion en tableau NumPy
            image_array = np.asarray(img, dtype=np.float32)

            # Normalisation entre 0 et 1
            image_array = image_array / 255.0

            # Transformation de (224, 224, 3) en (3, 224, 224)
            image_array = np.transpose(image_array, (2, 0, 1))

        return image_array, width, height

    except ImageValidationError:
        raise

    except (UnidentifiedImageError, OSError, ValueError):
        raise ImageValidationError(
            "Le fichier envoyé n'est pas une image valide."
        )
