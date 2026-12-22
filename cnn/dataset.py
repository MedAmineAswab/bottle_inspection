from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


CLASSES: list[str] = ["broken_large", "broken_small", "contamination", "good"]
CLASS_TO_IDX: dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: cls_name for cls_name, idx in CLASS_TO_IDX.items()}

TARGET_SIZE: tuple[int, int] = (244, 244)


def mask_to_tensor(
    mask_source: str | Path | Image.Image | np.ndarray,
    size: tuple[int, int] = TARGET_SIZE,
) -> torch.Tensor:
    """Load a binary mask and return a float32 tensor of shape (1, 244, 244) with values 0 or 1."""
    if isinstance(mask_source, (str, Path)):
        with Image.open(mask_source) as img:
            gray = img.convert("L")
            resized = gray.resize(size, Image.Resampling.NEAREST)
            arr = np.array(resized, dtype=np.uint8)
    elif isinstance(mask_source, Image.Image):
        gray = mask_source.convert("L")
        resized = gray.resize(size, Image.Resampling.NEAREST)
        arr = np.array(resized, dtype=np.uint8)
    elif isinstance(mask_source, np.ndarray):
        arr_in = mask_source
        if arr_in.ndim == 3:
            # Collapse multi-channel array to 2D mask if needed
            arr_in = arr_in[..., 0] if arr_in.shape[2] <= 4 else arr_in[0]
        arr_uint8 = (arr_in > 0).astype(np.uint8) * 255
        resized = Image.fromarray(arr_uint8, mode="L").resize(size, Image.Resampling.NEAREST)
        arr = np.array(resized, dtype=np.uint8)
    else:
        raise TypeError(f"Unsupported mask_source type: {type(mask_source)}")

    binary = (arr > 0).astype(np.float32)
    tensor_1ch = torch.from_numpy(binary).unsqueeze(0)  # (1, H, W)
    return tensor_1ch


def augment_binary_mask(tensor: torch.Tensor) -> torch.Tensor:
    """Apply label-preserving geometric augmentations that keep values strictly in {0, 1}."""
    if torch.rand(1).item() < 0.5:
        tensor = torch.flip(tensor, dims=[2])  # horizontal flip
    if torch.rand(1).item() < 0.5:
        tensor = torch.flip(tensor, dims=[1])  # vertical flip
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        tensor = torch.rot90(tensor, k=k, dims=[1, 2])
    return tensor


class MaskDataset(Dataset):
    """PyTorch Dataset reading mask paths and categories from a 2-column CSV."""

    def __init__(
        self,
        df: pd.DataFrame,
        augment: bool = False,
        classes: Sequence[str] = CLASSES,
        cache_in_memory: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.augment = augment
        self.class_to_idx = {name: i for i, name in enumerate(classes)}
        self.cache_in_memory = cache_in_memory
        self._cache: list[tuple[torch.Tensor, int]] | None = None
        if cache_in_memory:
            self._cache = [
                (mask_to_tensor(row["mask"]), self.class_to_idx[row["categorie"]])
                for _, row in self.df.iterrows()
            ]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._cache is not None:
            x, y = self._cache[idx]
            x = x.clone()
        else:
            row = self.df.iloc[idx]
            x = mask_to_tensor(row["mask"])
            y = self.class_to_idx[row["categorie"]]
        if self.augment:
            x = augment_binary_mask(x)
        return x, y
