import json
import io
import torch

from PIL import Image
from src.patchcore_backend import run_pipeline

CONFIG_PATH = "models/patchcore_bottle/config.json"


def test_run_pipeline_returns_unbatched_tensors(tmp_path):
    # Charger la configuration existante
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Créer une Memory Bank fictive
    memory_bank = torch.randn(50, 1536)

    torch.save(memory_bank, tmp_path / "memory_bank.pt")

    # Adapter le chemin de la Memory Bank
    config["memory_bank"]["file"] = "memory_bank.pt"
    config["memory_bank"]["shape"] = [50, 1536]
    config["memory_bank"]["sha256"] = None

    # Créer une configuration temporaire
    config_path = tmp_path / "config.json"

    config_path.write_text(
        json.dumps(config),
        encoding="utf-8"
    )
    
    # Créer une image PNG de test
    image = Image.new("RGB", (224, 224), color=(120, 120, 120))

    # Encoder l'image en bytes
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    # Exécuter le pipeline
    label, score, mask_image, overlay_image = run_pipeline(
        image_bytes,
        tmp_path,
        pretrained=False
    )

    # Vérifier les sorties
    assert isinstance(label, torch.Tensor)
    assert label.shape == ()
    
    # Vérifier le masque
    assert isinstance(mask_image, Image.Image)
    assert mask_image.size == (224, 224)
    assert mask_image.mode in ("L", "1")

    # Vérifier que le masque contient uniquement 0 et 1
    mask_values = set(mask_image.convert("L").getdata())
    assert mask_values <= {0, 255}

    assert isinstance(score, torch.Tensor)
    assert score.shape == ()
    
    # Vérifier l'overlay
    assert isinstance(overlay_image, Image.Image)
    assert overlay_image.size == (224, 224)
    assert overlay_image.mode == "RGB"