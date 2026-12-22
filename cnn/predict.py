import argparse
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch

try:
    from .dataset import CLASSES, mask_to_tensor
    from .model import DefectMaskCNN
except ImportError:
    from dataset import CLASSES, mask_to_tensor
    from model import DefectMaskCNN


DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent / "checkpoints" / "best_cnn.pt"


def load_model(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    device: torch.device | None = None,
) -> tuple[DefectMaskCNN, list[str], torch.device]:
    """Load the trained DefectMaskCNN and its class labels from a checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    classes: list[str] = ckpt.get("classes", CLASSES)

    model = DefectMaskCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, classes, device


def predict_mask(
    mask_input: str | Path | Image.Image | np.ndarray | torch.Tensor,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    model_bundle: tuple[DefectMaskCNN, list[str], torch.device] | None = None,
) -> dict[str, Any]:
    """Predict defect category from a PatchCore binary mask (file, ndarray, PIL, or tensor)."""
    if model_bundle is None:
        model, classes, device = load_model(checkpoint_path)
    else:
        model, classes, device = model_bundle

    if isinstance(mask_input, torch.Tensor):
        if mask_input.shape == (1, 244, 244):
            tensor = (mask_input > 0).float()
        elif mask_input.ndim == 2:
            tensor = mask_to_tensor(mask_input.detach().cpu().numpy())
        elif mask_input.ndim == 3 and mask_input.shape[0] in (1, 3):
            tensor = mask_to_tensor(mask_input[0].detach().cpu().numpy())
        else:
            raise ValueError(f"Unsupported tensor shape: {tuple(mask_input.shape)}")
    else:
        tensor = mask_to_tensor(mask_input)

    batch = tensor.unsqueeze(0).to(device)  # (1, 1, 244, 244)
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    pred_idx = int(np.argmax(probs))
    return {
        "categorie": classes[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {cls_name: float(p) for cls_name, p in zip(classes, probs)},
        "tensor_shape": tuple(tensor.shape),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict bottle defect category from a binary mask")
    parser.add_argument("mask", type=Path, help="Path to binary mask image (e.g. from PatchCore)")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    args = parser.parse_args()

    result = predict_mask(args.mask, checkpoint_path=args.checkpoint)
    print(f"Predicted categorie: {result['categorie']} (confidence={result['confidence']:.4f})")
    for cls_name, prob in result["probabilities"].items():
        print(f"  - {cls_name}: {prob:.4f}")


if __name__ == "__main__":
    main()
