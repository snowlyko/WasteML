"""
Preprocessing Utilities for WasteML.

Provides unified image preprocessing for EfficientNetV2-B0 across training,
evaluation, and upload-based inference to prevent training-serving skew.

Note: EfficientNetV2 models in Keras include built-in Rescaling(1./255) and
Normalization layers, so inputs are kept in RGB float32 [0.0, 255.0].
"""

from typing import List, Tuple
import numpy as np
import tensorflow as tf

# Standard input dimensions for EfficientNetV2-B0
IMAGE_SIZE: Tuple[int, int] = (224, 224)
INPUT_SHAPE: Tuple[int, int, int] = (224, 224, 3)

# Canonical 6 waste categories in alphabetical order
CLASS_NAMES: List[str] = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_TO_INDEX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}


def extract_center_square(image_rgb: np.ndarray, crop_ratio: float = 0.85) -> np.ndarray:
    """Extracts a centered square region from an RGB image."""
    h, w = image_rgb.shape[:2]
    box_size = max(1, int(min(h, w) * crop_ratio))
    cy, cx = h // 2, w // 2
    y1 = max(0, cy - box_size // 2)
    y2 = min(h, y1 + box_size)
    x1 = max(0, cx - box_size // 2)
    x2 = min(w, x1 + box_size)
    return image_rgb[y1:y2, x1:x2]


def preprocess_numpy_image(image_bgr: np.ndarray) -> np.ndarray:
    """
    Preprocesses an OpenCV BGR image for single-image inference.

    Args:
        image_bgr: Image array in BGR format (H, W, 3)

    Returns:
        np.ndarray of shape (1, 224, 224, 3) in RGB float32 [0.0, 255.0]
    """
    import cv2

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    return np.expand_dims(resized.astype(np.float32), axis=0)


def build_tta_batch(image_bgr: np.ndarray) -> np.ndarray:
    """
    Builds a 2-view Test-Time Augmentation (TTA) batch from a single BGR image:
      1. Full image resized to 224x224
      2. Horizontally flipped full image

    Returns:
        np.ndarray of shape (2, 224, 224, 3) in RGB float32 [0.0, 255.0]
    """
    import cv2

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    full_resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    full_flipped = np.fliplr(full_resized)

    return np.stack([full_resized, full_flipped], axis=0)


def load_image_uint8(file_path: tf.Tensor) -> tf.Tensor:
    """
    Loads and resizes a JPEG image from disk to (224, 224, 3) uint8.
    Compact uint8 representation allows fast in-memory tf.data.Dataset.cache().
    """
    img_raw = tf.io.read_file(file_path)
    img = tf.io.decode_jpeg(img_raw, channels=3)
    img = tf.image.resize(img, IMAGE_SIZE, method="bilinear")
    return tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)


def load_and_preprocess_image(file_path: tf.Tensor) -> tf.Tensor:
    """Loads and preprocesses an image to float32 [0.0, 255.0] for evaluation."""
    return tf.cast(load_image_uint8(file_path), tf.float32)


def augment_image(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Fast, vectorized TensorFlow data augmentation for training on [0, 255] float32 images.
    Avoids Keras while_loop bottlenecks on CPU while providing strong geometric
    and photometric diversity.
    """
    img = tf.cast(image, tf.float32)

    # Random scale-crop zoom (resize slightly larger, then random crop back to 224x224)
    img = tf.image.resize(img, (248, 248), method="bilinear")
    img = tf.image.random_crop(img, size=[IMAGE_SIZE[0], IMAGE_SIZE[1], 3])

    # Geometric flips
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)

    # Photometric lighting variations
    img = tf.image.random_brightness(img, max_delta=18.0)
    img = tf.image.random_contrast(img, lower=0.85, upper=1.15)
    img = tf.image.random_saturation(img, lower=0.85, upper=1.15)

    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label
