"""
Model Evaluation and Metrics Reporting for WasteML.

Evaluates the trained EfficientNetV2-B0 classifier on the untouched test split:
  - Standard single-view inference
  - 4x Test-Time Augmentation (TTA) inference (matching upload app behavior)
  - Precision, Recall, F1-Score, and Confusion Matrix saved to results/
"""

import os
import sys
import json
from typing import Dict, Any
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.preprocessing import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    build_tta_batch,
    load_and_preprocess_image,
)

SPLITS_FILE = os.path.join(PROJECT_ROOT, "dataset", "dataset_splits.json")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "waste_classifier.h5")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_DIR, "confusion_matrix.png")
METRICS_JSON_PATH = os.path.join(RESULTS_DIR, "evaluation_metrics.json")


def load_test_data():
    """Loads file paths and true labels for the test partition."""
    if not os.path.isfile(SPLITS_FILE):
        raise FileNotFoundError(f"Splits file not found: {SPLITS_FILE}")

    with open(SPLITS_FILE, "r", encoding="utf-8") as f:
        splits = json.load(f)

    test_items = splits["test"]
    paths = [item["path"] for item in test_items]
    labels = [CLASS_TO_INDEX[item["label"]] for item in test_items]
    return paths, labels


def predict_with_tta(model: tf.keras.Model, paths) -> np.ndarray:
    """Runs batched 2x Horizontal-Flip TTA inference over a list of image file paths."""
    all_probs = []
    batch_views = []
    batch_size_imgs = 32  # 32 images * 2 views = 64 tensors per forward pass

    for p in paths:
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            raise ValueError(f"Failed to read test image: {p}")
        batch_views.append(build_tta_batch(img_bgr))
        if len(batch_views) == batch_size_imgs:
            stacked = np.concatenate(batch_views, axis=0)
            preds = model.predict(stacked, batch_size=64, verbose=0)
            preds = preds.reshape(len(batch_views), 2, -1).mean(axis=1)
            all_probs.append(preds)
            batch_views.clear()

    if batch_views:
        stacked = np.concatenate(batch_views, axis=0)
        preds = model.predict(stacked, batch_size=64, verbose=0)
        preds = preds.reshape(len(batch_views), 2, -1).mean(axis=1)
        all_probs.append(preds)

    return np.concatenate(all_probs, axis=0)


def evaluate_model() -> Dict[str, Any]:
    """Runs test inference (single-view + 4x TTA), computes metrics, and plots confusion matrix."""
    print("=" * 60)
    print("WasteML: Independent Test Set Evaluation")
    print("=" * 60)

    if not os.path.isfile(MODEL_PATH):
        keras_path = os.path.splitext(MODEL_PATH)[0] + ".keras"
        if os.path.isfile(keras_path):
            model_target = keras_path
        else:
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. Run 'training/train.py' first."
            )
    else:
        model_target = MODEL_PATH

    print(f"Loading model from: {model_target}")
    model = tf.keras.models.load_model(model_target, compile=False)

    test_paths, y_true = load_test_data()
    print(f"Evaluating across {len(test_paths)} test images...")

    # 1. Standard Single-View Evaluation
    test_ds = tf.data.Dataset.from_tensor_slices((test_paths, y_true))
    test_ds = test_ds.map(
        lambda p, l: (load_and_preprocess_image(p), l),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    test_ds = test_ds.batch(32).prefetch(tf.data.AUTOTUNE)

    y_pred_probs_single = model.predict(test_ds, verbose=1)
    y_pred_single = np.argmax(y_pred_probs_single, axis=1)
    single_report = classification_report(
        y_true, y_pred_single, target_names=CLASS_NAMES, output_dict=True, digits=4
    )

    print("\n--- Single-View Test Accuracy: {:.2f}% ---".format(single_report["accuracy"] * 100))

    # 2. 2x TTA Evaluation (matches upload app inference)
    print("Running 2x Test-Time Augmentation (TTA) evaluation...")
    y_pred_probs_tta = predict_with_tta(model, test_paths)
    y_pred_tta = np.argmax(y_pred_probs_tta, axis=1)

    report_dict = classification_report(
        y_true, y_pred_tta, target_names=CLASS_NAMES, output_dict=True, digits=4
    )
    report_text = classification_report(
        y_true, y_pred_tta, target_names=CLASS_NAMES, digits=4
    )

    print("\n" + "=" * 60)
    print("Classification Report (2x TTA on Unseen Test Set):")
    print("=" * 60)
    print(report_text)

    # 3. Confusion Matrix (2x TTA)
    cm = confusion_matrix(y_true, y_pred_tta)
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cbar=True,
        linewidths=1,
        linecolor="#EEEEEE",
    )
    plt.title("Confusion Matrix on Test Dataset (2x TTA)", fontsize=13, fontweight="bold", pad=15)
    plt.xlabel("Predicted Category", fontsize=11, labelpad=10)
    plt.ylabel("Ground Truth Category", fontsize=11, labelpad=10)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=200)
    plt.close()
    print(f"Saved confusion matrix plot to: {CONFUSION_MATRIX_PATH}")

    metrics_summary = {
        "total_test_samples": len(test_paths),
        "overall_accuracy": float(single_report["accuracy"]),
        "macro_avg_f1": float(single_report["macro avg"]["f1-score"]),
        "weighted_avg_f1": float(single_report["weighted avg"]["f1-score"]),
        "tta_accuracy": float(report_dict["accuracy"]),
        "tta_macro_f1": float(report_dict["macro avg"]["f1-score"]),
        "tta_weighted_f1": float(report_dict["weighted avg"]["f1-score"]),
        "per_class": {
            cls: {
                "precision": float(report_dict[cls]["precision"]),
                "recall": float(report_dict[cls]["recall"]),
                "f1-score": float(report_dict[cls]["f1-score"]),
                "support": int(report_dict[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
    }

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Saved numerical metrics to: {METRICS_JSON_PATH}")

    return metrics_summary


if __name__ == "__main__":
    evaluate_model()
