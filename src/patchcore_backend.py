"""Extraction des caractéristiques de patches : cellules 36 à 38 et 59 du notebook 02."""
import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor
from pathlib import Path
import os 

from src.preprocessing import DEFAULT_MODEL_DIR, load_config, preprocess
from src.visualization import make_mask_images

def load_backbone(config: dict, pretrained: bool = True):
    """ResNet50 figé en mode évaluation, qui renvoie seulement les couches choisies.

    pretrained=False construit le même réseau avec des poids aléatoires, sans
    téléchargement : utile pour les tests."""
    if config["backbone"] != "resnet50":
        raise ValueError(f"backbone non pris en charge : {config['backbone']}")

    weights = models.ResNet50_Weights[config["weights"]] if pretrained else None
    resnet = models.resnet50(weights=weights)

    extractor = create_feature_extractor(
        resnet, return_nodes={name: name for name in config["layers"]}
    )
    extractor.eval()
    for parameter in extractor.parameters():
        parameter.requires_grad = False
    return extractor


def extract_patch_embeddings(images: torch.Tensor, extractor, config: dict) -> torch.Tensor:
    """(B, 3, 224, 224) -> (B, 784, 1536) : un vecteur par position de la grille 28 x 28."""
    with torch.no_grad():
        features = extractor(images)

    # La première couche (layer2) donne la résolution de référence : 28 x 28
    reference = features[config["layers"][0]]
    maps = [reference]
    for name in config["layers"][1:]:
        maps.append(F.interpolate(
            features[name],
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ))

    combined = torch.cat(maps, dim=1)              # (B, 1536, 28, 28)
    if combined.shape[1] != config["feature_dim"]:
        raise ValueError(
            f"dimension {combined.shape[1]} différente de feature_dim={config['feature_dim']}"
        )

    embeddings = combined.permute(0, 2, 3, 1)      # (B, 28, 28, 1536)
    return embeddings.reshape(images.shape[0], -1, combined.shape[1])  # (B, 784, 1536)

def compute_patch_scores(embeddings: torch.Tensor, memory_bank: torch.Tensor) -> torch.Tensor:
    """(B, 784, 1536) et (4096, 1536) -> (B, 784).

    Pour chaque patch : distance L2 à chaque vecteur du coreset, puis minimum."""
    batch, n_patches, dim = embeddings.shape
    if memory_bank.shape[1] != dim:
        raise ValueError(
            f"dimension des patches ({dim}) différente de celle de la banque ({memory_bank.shape[1]})"
        )
    with torch.no_grad():
        patches = embeddings.reshape(-1, dim)                    # (B*784, 1536)
        distances = torch.cdist(patches, memory_bank, p=2)       # (B*784, 4096)
        scores = distances.min(dim=1).values                     # (B*784,)
    return scores.reshape(batch, n_patches)


def generate_anomaly_maps(scores: torch.Tensor, config: dict) -> torch.Tensor:
    """(B, 784) -> (B, 1, 224, 224) : grille 28 x 28 agrandie à la taille d'entrée."""
    height, width = config["patch_grid"]
    batch, n_patches = scores.shape
    if n_patches != height * width:
        raise ValueError(f"{n_patches} patches, mais patch_grid={config['patch_grid']}")
    maps = scores.reshape(batch, height, width).unsqueeze(1)     # (B, 1, 28, 28)
    return F.interpolate( #(B, 1, 224, 224)
        maps,
        size=tuple(config["input_size"]),
        mode="bilinear",
        align_corners=False,
    )

def decide(anomaly_maps: torch.Tensor, config: dict):
    """Compare les cartes aux seuils.

    (B, 1, 224, 224) -> scores image (B,), labels image 0/1 (B,), masques 0/1 (B, 1, 224, 224)."""
    for key in ("image_threshold", "pixel_threshold"):
        if config.get(key) is None:
            raise ValueError(f"{key} absent de config.json")
        
    # (B, 1) : un score par image
    # flatten(start_dim=1) donne (B, 50176), puis max(dim=1) supprime la dimension 1
    image_scores = anomaly_maps.flatten(start_dim=1).max(dim=1).values

    # (B, 1 ) : 0 ou 1 par image
    image_labels = (image_scores >= config["image_threshold"]).int()

    # (B, 1, 224, 224) : 0 ou 1 par pixel
    pixel_masks = (anomaly_maps >= config["pixel_threshold"]).int()
    

    # Une image jugée normale n'a pas de masque : on évite d'afficher du bruit
    # (B, 1, 224, 224) * (B, 1, 1, 1) -> (B, 1, 224, 224)
    pixel_masks = pixel_masks * image_labels.view(-1, 1, 1, 1)
    
    return image_scores, image_labels, pixel_masks

def run_pipeline_with_features(image_bytes: bytes, directory=None, pretrained: bool = True):
    """Exécute PatchCore et renvoie aussi les embeddings et la carte d'anomalie."""
    directory = Path(directory or os.getenv("MODEL_PATH", DEFAULT_MODEL_DIR))
    config = load_config(directory)

    # 1. Prétraitement : (1, 3, 224, 224)
    batch = preprocess(image_bytes, config)

    # 2. Réseau et banque de référence
    extractor = load_backbone(config, pretrained=pretrained)
    memory_bank = torch.load(
        directory / config["memory_bank"]["file"], map_location="cpu", weights_only=True
    )

    # 3. Du patch à la décision
    embeddings = extract_patch_embeddings(batch, extractor, config)   # (1, 784, 1536)
    patch_scores = compute_patch_scores(embeddings, memory_bank)      # (1, 784)
    anomaly_maps = generate_anomaly_maps(patch_scores, config)        # (1, 1, 224, 224)
    image_scores, image_labels, pixel_masks = decide(anomaly_maps, config)

    # 4. Images de sortie : batch (1, 3, 224, 224, normalisé) est dé-normalisé dans make_mask_images
    mask_image, overlay_image = make_mask_images(batch, pixel_masks, config)

    # 5. Du lot (B = 1) à une seule image
    return image_labels[0], image_scores[0], mask_image, overlay_image, embeddings, anomaly_maps, config


def run_pipeline(image_bytes: bytes, directory=None, pretrained: bool = True):
    """Octets d'une image -> (label de l'image, score, masque PIL, superposition PIL)."""
    image_label, image_score, mask_image, overlay_image, _, _, _ = run_pipeline_with_features(
        image_bytes, directory=directory, pretrained=pretrained
    )
    return image_label, image_score, mask_image, overlay_image
    # label : tenseur 0-dim (0 ou 1) | masque : (1, 1, 224, 224) de 0 et 1 | score : tenseur 0-dim
    # mask_image, overlay_image : images PIL 224 x 224