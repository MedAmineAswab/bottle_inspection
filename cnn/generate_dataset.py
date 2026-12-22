import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


RAW_BOTTLE_DIR = Path("raw/mvtec_ad/bottle")
GROUND_TRUTH_DIR = RAW_BOTTLE_DIR / "ground_truth"
TEST_GOOD_DIR = RAW_BOTTLE_DIR / "test" / "good"
TRAIN_GOOD_DIR = RAW_BOTTLE_DIR / "train" / "good"

DEFECT_CLASSES = ["broken_large", "broken_small", "contamination"]
GENERATED_GOOD_DIR = Path("data/generated_masks/good")
OUTPUT_CSV = Path("data/dataset.csv")


def get_reference_mask_size() -> tuple[int, int]:
    """Return (width, height) from an existing ground_truth mask (default 900x900)."""
    for cls in DEFECT_CLASSES:
        cls_dir = GROUND_TRUTH_DIR / cls
        if cls_dir.exists():
            masks = sorted(cls_dir.glob("*.png"))
            if masks:
                with Image.open(masks[0]) as img:
                    return img.size
    return (900, 900)


def generate_good_masks(include_train_good: bool = False) -> list[Path]:
    """Generate all-zero binary masks (mode 'L') for 'good' bottles."""
    GENERATED_GOOD_DIR.mkdir(parents=True, exist_ok=True)
    # Remove previously generated masks so counts stay consistent with flags
    for old_file in GENERATED_GOOD_DIR.glob("*.png"):
        old_file.unlink()

    width, height = get_reference_mask_size()
    zero_mask = Image.fromarray(np.zeros((height, width), dtype=np.uint8), mode="L")

    good_sources = [("test", p) for p in sorted(TEST_GOOD_DIR.glob("*.png"))]
    if include_train_good:
        good_sources.extend(("train", p) for p in sorted(TRAIN_GOOD_DIR.glob("*.png")))

    generated_paths: list[Path] = []
    for split, src_path in good_sources:
        out_name = f"{split}_{src_path.stem}_mask.png" if include_train_good else f"{src_path.stem}_mask.png"
        out_path = GENERATED_GOOD_DIR / out_name
        zero_mask.save(out_path)
        generated_paths.append(out_path)

    return generated_paths


def build_dataset_csv(include_train_good: bool = False) -> Path:
    """Create data/dataset.csv with 2 columns: mask and categorie."""
    rows: list[tuple[str, str]] = []

    for cls in DEFECT_CLASSES:
        cls_dir = GROUND_TRUTH_DIR / cls
        for mask_path in sorted(cls_dir.glob("*.png")):
            rows.append((mask_path.as_posix(), cls))

    good_masks = generate_good_masks(include_train_good=include_train_good)
    for mask_path in good_masks:
        rows.append((mask_path.as_posix(), "good"))

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["mask", "categorie"])
        writer.writerows(rows)

    counts: dict[str, int] = {}
    for _, cat in rows:
        counts[cat] = counts.get(cat, 0) + 1

    print(f"Dataset CSV generated at: {OUTPUT_CSV} ({len(rows)} samples)")
    for cat, count in counts.items():
        print(f"  - {cat}: {count}")

    return OUTPUT_CSV


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate good masks and build dataset.csv")
    parser.add_argument(
        "--include-train-good",
        action="store_true",
        help="Also generate zero masks for train/good (209 extra samples, imbalanced).",
    )
    args = parser.parse_args()
    build_dataset_csv(include_train_good=args.include_train_good)


if __name__ == "__main__":
    main()
