"""
Model Training Pipeline for WasteML.

Implements two-phase transfer learning with EfficientNetV2-B0:
  Phase 1: Feature Extraction (Frozen base, warm up classification head).
  Phase 2: Deep Fine-Tuning (Unfreeze top convolutional blocks with BatchNorm
           layers kept frozen and Cosine/Plateau LR decay).

Uses:
  - Deduplicated stratified splits (zero leakage)
  - Mild smoothed class weights (exponent 0.35) to handle class imbalance without over-biasing
  - Label smoothing (0.05) for better generalization on real-world photos
  - In-memory uint8 dataset caching + fast vectorized TF augmentations
"""

import os
import sys
import json
from typing import List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.preprocessing import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    INPUT_SHAPE,
    NUM_CLASSES,
    load_image_uint8,
    augment_image,
)

SPLITS_FILE = os.path.join(PROJECT_ROOT, "dataset", "dataset_splits.json")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "models", "waste_classifier.h5")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
HISTORY_PLOT_PATH = os.path.join(RESULTS_DIR, "training_history.png")


def load_split_paths() -> Tuple[List[str], List[int], List[str], List[int], List[str], List[int]]:
    """Loads file paths and numerical labels from the stratified split JSON."""
    if not os.path.isfile(SPLITS_FILE):
        raise FileNotFoundError(
            f"Splits file not found at {SPLITS_FILE}. Run 'training/dataset_analysis.py' first."
        )

    with open(SPLITS_FILE, "r", encoding="utf-8") as f:
        splits = json.load(f)

    train_paths = [item["path"] for item in splits["train"]]
    train_labels = [CLASS_TO_INDEX[item["label"]] for item in splits["train"]]

    val_paths = [item["path"] for item in splits["val"]]
    val_labels = [CLASS_TO_INDEX[item["label"]] for item in splits["val"]]

    test_paths = [item["path"] for item in splits["test"]]
    test_labels = [CLASS_TO_INDEX[item["label"]] for item in splits["test"]]

    return train_paths, train_labels, val_paths, val_labels, test_paths, test_labels


def create_tf_dataset(
    paths: List[str],
    labels: List[int],
    batch_size: int = 32,
    is_training: bool = False,
    one_hot: bool = True,
) -> tf.data.Dataset:
    """Builds a high-throughput cached tf.data pipeline."""
    path_ds = tf.data.Dataset.from_tensor_slices(paths)
    if one_hot:
        y_encoded = tf.one_hot(labels, depth=NUM_CLASSES, dtype=tf.float32)
        label_ds = tf.data.Dataset.from_tensor_slices(y_encoded)
    else:
        label_ds = tf.data.Dataset.from_tensor_slices(labels)

    ds = tf.data.Dataset.zip((path_ds, label_ds))
    ds = ds.map(
        lambda p, l: (load_image_uint8(p), l),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # Cache resized uint8 tensors in RAM (~1.4 GB) to avoid JPEG decode overhead every epoch
    ds = ds.cache()

    if is_training:
        ds = ds.shuffle(buffer_size=min(len(paths), 2000), seed=42, reshuffle_each_iteration=True)
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds


def compute_smoothed_class_weights(labels: List[int], power: float = 0.35) -> dict:
    """
    Computes gentle smoothed class weights: (max_count / count_c) ** power,
    normalized to mean 1.0. Avoids extreme precision/recall distortions.
    """
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    raw = (counts.max() / np.maximum(counts, 1.0)) ** power
    raw /= raw.mean()
    return {i: float(w) for i, w in enumerate(raw)}


def build_transfer_model() -> Tuple[tf.keras.Model, tf.keras.Model]:
    """
    Builds the EfficientNetV2-B0 transfer learning architecture.
    Input expects RGB float32 in [0.0, 255.0].
    """
    base_model = tf.keras.applications.EfficientNetV2B0(
        input_shape=INPUT_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.30, name="dropout_top")(x)
    x = layers.Dense(
        256,
        activation="swish",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
        name="dense_features",
    )(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dropout(0.30, name="dropout_head")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="waste_probabilities")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="WasteClassifier_EfficientNetV2B0")
    return model, base_model


def plot_combined_history(history1: dict, history2: dict, save_path: str) -> None:
    """Combines Phase 1 and Phase 2 metrics into an informative training graph."""
    acc = history1.get("accuracy", []) + history2.get("accuracy", [])
    val_acc = history1.get("val_accuracy", []) + history2.get("val_accuracy", [])
    loss = history1.get("loss", []) + history2.get("loss", [])
    val_loss = history1.get("val_loss", []) + history2.get("val_loss", [])
    phase1_epochs = len(history1.get("accuracy", []))

    epochs_range = range(1, len(acc) + 1)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Training Accuracy", color="#2E86C1", linewidth=2)
    plt.plot(epochs_range, val_acc, label="Validation Accuracy", color="#E67E22", linewidth=2)
    if history2.get("accuracy"):
        plt.axvline(x=phase1_epochs, color="grey", linestyle="--", label="Fine-Tuning Start")
    plt.title("Model Accuracy Across Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=":", alpha=0.6)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Training Loss", color="#2E86C1", linewidth=2)
    plt.plot(epochs_range, val_loss, label="Validation Loss", color="#E67E22", linewidth=2)
    if history2.get("accuracy"):
        plt.axvline(x=phase1_epochs, color="grey", linestyle="--", label="Fine-Tuning Start")
    plt.title("Model Loss Across Epochs", fontsize=12, fontweight="bold")
    plt.xlabel("Epoch")
    plt.ylabel("Categorical Cross-Entropy Loss")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved training history curves to: {save_path}")


def train_model(
    phase1_epochs: int = 6,
    phase2_epochs: int = 12,
    batch_size: int = 32,
) -> None:
    """Executes the complete transfer learning and deep fine-tuning pipeline."""
    print("=" * 60)
    print("WasteML: EfficientNetV2-B0 Transfer Learning Pipeline")
    print("=" * 60)

    train_paths, train_labels, val_paths, val_labels, _, _ = load_split_paths()
    print(f"Loaded dataset: {len(train_paths)} train samples, {len(val_paths)} validation samples.")

    class_weights = compute_smoothed_class_weights(train_labels, power=0.35)
    print("\nSmoothed Class Weights:")
    for cls_idx, w in class_weights.items():
        print(f"  - [{CLASS_NAMES[cls_idx]:<10}]: weight = {w:.3f}")

    train_ds = create_tf_dataset(train_paths, train_labels, batch_size=batch_size, is_training=True, one_hot=True)
    val_ds = create_tf_dataset(val_paths, val_labels, batch_size=batch_size, is_training=False, one_hot=True)

    model, base_model = build_transfer_model()
    model.summary()

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    cb_early_stop_p1 = callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    )
    cb_checkpoint = callbacks.ModelCheckpoint(
        filepath=MODEL_SAVE_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    # Phase 1: Head Warmup
    print("\n" + "=" * 60)
    print(f"PHASE 1: Training Classification Head ({phase1_epochs} Epochs)")
    print("Base EfficientNetV2-B0 weights are FROZEN.")
    print("=" * 60)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=phase1_epochs,
        class_weight=class_weights,
        callbacks=[cb_early_stop_p1, cb_checkpoint],
    )

    # Phase 2: Deep Fine-Tuning
    print("\n" + "=" * 60)
    print(f"PHASE 2: Fine-Tuning Top Layers of EfficientNetV2-B0 ({phase2_epochs} Epochs)")
    print("=" * 60)

    base_model.trainable = True
    fine_tune_at = 140  # Total 270 layers; unfreeze top ~130 non-BN layers
    trainable_count = 0
    for idx, layer in enumerate(base_model.layers):
        if idx < fine_tune_at or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            trainable_count += 1

    print(f"Total layers in EfficientNetV2-B0: {len(base_model.layers)}")
    print(f"Unfrozen trainable conv/dense layers: {trainable_count} (BatchNorm layers kept frozen)")

    cb_early_stop_p2 = callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    )
    cb_reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1.5e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=phase2_epochs,
        class_weight=class_weights,
        callbacks=[cb_early_stop_p2, cb_reduce_lr, cb_checkpoint],
    )

    # Reload best checkpoint to guarantee .h5 and .keras match the peak validation weights
    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    print(f"\n[SUCCESS] Best model checkpoint verified at: {MODEL_SAVE_PATH}")

    keras_save_path = os.path.splitext(MODEL_SAVE_PATH)[0] + ".keras"
    try:
        best_model.save(keras_save_path)
        print(f"[SUCCESS] Best model also saved in native Keras format: {keras_save_path}")
    except Exception as e:
        print(f"[NOTE] Native .keras format save skipped: {e}")

    plot_combined_history(history1.history, history2.history, HISTORY_PLOT_PATH)


if __name__ == "__main__":
    train_model(phase1_epochs=6, phase2_epochs=12, batch_size=32)
