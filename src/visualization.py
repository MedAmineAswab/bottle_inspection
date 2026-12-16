"""Images de sortie : image restaurée, masque seul et superposition (matplotlib)."""
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def denormalize(image: torch.Tensor, config: dict) -> torch.Tensor:
    """Inverse de Normalize : (1, 3, H, W) ou (3, H, W) normalisé -> (3, H, W), valeurs entre 0 et 1."""
    image = image.detach().cpu().float()
    if image.dim() == 4:
        if image.shape[0] != 1:
            raise ValueError(f"un seul exemplaire attendu, reçu {image.shape[0]}")
        image = image[0]
    if image.dim() != 3 or image.shape[0] != 3:
        raise ValueError(f"image de forme {tuple(image.shape)} : (1, 3, H, W) ou (3, H, W) attendu")

    mean = torch.tensor(config["mean"], dtype=image.dtype).view(3, 1, 1)
    std = torch.tensor(config["std"], dtype=image.dtype).view(3, 1, 1)
    return (image * std + mean).clamp(0.0, 1.0)         # x = x_normalisé * std + mean


def restored_image(image: torch.Tensor, config: dict) -> Image.Image:
    """Image normalisée -> image PIL RGB, dans la taille d'entrée du modèle (224 x 224)."""
    rgb = denormalize(image, config).permute(1, 2, 0).numpy()          # (H, W, 3)
    return Image.fromarray((rgb * 255).round().astype("uint8"))        # inverse de la division par 255


def _render(draw, size) -> Image.Image:
    """Dessine dans une figure sans marge ni axes et la renvoie en image de taille exacte."""
    height, width = size
    figure = plt.figure(figsize=(width, height), dpi=1)    # dpi=1 : (largeur x hauteur) pixels exactement
    try:
        axes = figure.add_axes([0, 0, 1, 1])
        axes.axis("off")
        draw(axes)
        figure.canvas.draw()
        rgba = np.asarray(figure.canvas.buffer_rgba())
        return Image.fromarray(rgba[..., :3].copy())
    finally:
        plt.close(figure)                                   # libère la mémoire : indispensable dans une API


def make_mask_images(image: torch.Tensor, mask: torch.Tensor, config: dict):
    """Image normalisée + masque -> (image du masque, image superposée), en PIL.

    image : (1, 3, H, W) ou (3, H, W), telle que la renvoie preprocess
    mask  : (1, 1, H, W), (1, H, W) ou (H, W), valeurs 0 ou 1"""
    height, width = config["input_size"]

    rgb = denormalize(image, config).permute(1, 2, 0).numpy()          # (H, W, 3) entre 0 et 1
    if rgb.shape[:2] != (height, width):
        raise ValueError(f"image de {rgb.shape[:2]} au lieu de {(height, width)}")

    mask = mask.detach().cpu().float()
    if mask.numel() != height * width:
        raise ValueError(f"masque de forme {tuple(mask.shape)} : {height} x {width} attendu")
    mask_np = mask.reshape(height, width).numpy()

    def draw_mask(axes):
        axes.imshow(mask_np, cmap="gray", vmin=0, vmax=1)

    def draw_overlay(axes):
        axes.imshow(rgb)
        # Les pixels à 0 sont masqués : sinon toute l'image serait teintée (cellule 86)
        defect = np.ma.masked_where(mask_np == 0, mask_np)
        axes.imshow(defect, cmap="Reds", vmin=0, vmax=1, alpha=0.5)

    size = (height, width)
    return _render(draw_mask, size), _render(draw_overlay, size)