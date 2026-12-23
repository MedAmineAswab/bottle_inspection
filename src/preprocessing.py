"""Prétraitement d'une image : identique à celui du notebook 02 (cellule 26)."""
import io
import json
import os
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image, UnidentifiedImageError
import torch.nn.functional as F

DEFAULT_MODEL_DIR = "models/patchcore_bottle"

def load_config(directory=None) -> dict:
    """Lit config.json dans MODEL_PATH (ou dans le dossier donné)."""
    directory = Path(directory or os.getenv("MODEL_PATH", DEFAULT_MODEL_DIR))
    return json.loads((directory / "config.json").read_text(encoding="utf-8"))

def build_transform(config: dict) -> transforms.Compose:
    """Redimensionnement, conversion en tenseur (division par 255), normalisation par canal."""
    return transforms.Compose([
        transforms.Resize(tuple(config["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=config["mean"], std=config["std"]),
    ])


def preprocess(image_bytes: bytes, config: dict):
    """Octets de l'image -> tenseur (1, 3, 224, 224), prêt pour le réseau."""
    try:
        image = Image.open(io.BytesIO(image_bytes))

        if image.format not in ("PNG", "JPEG"):
            raise ValueError("Format d'image non supporté")

        image = image.convert("RGB")

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            "Fichier invalide : une image est attendue"
        ) from error
        
    return build_transform(config)(image).unsqueeze(0)



