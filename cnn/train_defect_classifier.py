"""Train a defect-type classifier on PatchCore ResNet50 embeddings of the anomaly region.

Reuses the exact ResNet50 backbone and anomaly maps produced by PatchCore to separate
`broken_large`, `broken_small`, and `contamination` without suffering from the binary
mask domain shift between MVTec AD ground-truth masks and PatchCore's dilated masks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC

from cnn.defect_classifier import (
    DEFECT_CLASSES,
    DEFAULT_CLASSIFIER_PATH,
    extract_defect_embedding,
)
from src.patchcore_backend import (
    compute_patch_scores,
    extract_patch_embeddings,
    generate_anomaly_maps,
    load_backbone,
)
from src.preprocessing import DEFAULT_MODEL_DIR, load_config, preprocess


def build_feature_matrix(
    test_dir: Path,
    model_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict]:
    config = load_config(model_dir)
    extractor = load_backbone(config, pretrained=True)
    memory_bank = torch.load(
        model_dir / config["memory_bank"]["file"],
        map_location="cpu",
        weights_only=True,
    )

    features: list[np.ndarray] = []
    labels: list[str] = []

    for cls_name in DEFECT_CLASSES:
        cls_dir = test_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        for img_path in sorted(cls_dir.glob("*.png")):
            batch = preprocess(img_path.read_bytes(), config)
            embeddings = extract_patch_embeddings(batch, extractor, config)
            patch_scores = compute_patch_scores(embeddings, memory_bank)
            anomaly_maps = generate_anomaly_maps(patch_scores, config)
            vec = extract_defect_embedding(
                embeddings=embeddings,
                anomaly_maps=anomaly_maps,
                pixel_threshold=float(config["pixel_threshold"]),
                patch_grid=tuple(config["patch_grid"]),
            )
            features.append(vec)
            labels.append(cls_name)

    return np.stack(features, axis=0), np.array(labels), config


def train(
    test_dir: Path,
    model_dir: Path,
    output_path: Path,
    c_value: float = 5.0,
) -> None:
    print(f"Extracting PatchCore embeddings from {test_dir} ...", flush=True)
    X, y, config = build_feature_matrix(test_dir=test_dir, model_dir=model_dir)
    print(f"Feature matrix: {X.shape}, classes: {DEFECT_CLASSES}", flush=True)

    base_clf = SVC(C=c_value, kernel="rbf", gamma="scale", probability=True, random_state=42)

    # 5-fold stratified CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_5 = cross_val_predict(base_clf, X, y, cv=skf)
    acc_5 = float((oof_5 == y).mean())
    print(f"\n5-fold Stratified CV accuracy: {acc_5:.3f} ({int((oof_5 == y).sum())}/{len(y)})")
    print(confusion_matrix(y, oof_5, labels=DEFECT_CLASSES))

    # Leave-one-out CV (reliable with small dataset n=63)
    oof_loo = cross_val_predict(base_clf, X, y, cv=LeaveOneOut())
    acc_loo = float((oof_loo == y).mean())
    print(f"\nLOOCV accuracy: {acc_loo:.3f} ({int((oof_loo == y).sum())}/{len(y)})")
    print(confusion_matrix(y, oof_loo, labels=DEFECT_CLASSES))
    print(classification_report(y, oof_loo, labels=DEFECT_CLASSES, zero_division=0))

    # Fit final model on all defect samples
    final_clf = SVC(C=c_value, kernel="rbf", gamma="scale", probability=True, random_state=42)
    final_clf.fit(X, y)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_clf,
        "classes": DEFECT_CLASSES,
        "feature_type": "resnet50_masked_mean_l2",
        "pixel_threshold": float(config["pixel_threshold"]),
        "patch_grid": list(config["patch_grid"]),
        "cv5_accuracy": acc_5,
        "loocv_accuracy": acc_loo,
        "c_value": c_value,
        "n_samples": int(len(y)),
    }
    joblib.dump(bundle, output_path)
    print(f"\nSaved defect classifier to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train defect-type classifier on PatchCore anomaly-region embeddings"
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "raw" / "mvtec_ad" / "bottle" / "test",
    )
    parser.add_argument("--model-dir", type=Path, default=Path(DEFAULT_MODEL_DIR))
    parser.add_argument("--output", type=Path, default=DEFAULT_CLASSIFIER_PATH)
    parser.add_argument("--C", type=float, default=5.0)
    args = parser.parse_args()

    train(
        test_dir=args.test_dir,
        model_dir=args.model_dir,
        output_path=args.output,
        c_value=args.C,
    )


if __name__ == "__main__":
    main()
