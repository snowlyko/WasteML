"""
Inference and Waste Categorization Utilities for WasteML.

Provides model loading, Test-Time Augmentation (TTA) image classification,
confidence thresholding, and waste segregation recommendations.
"""

import os
import sys
from typing import Dict, Any, Optional
import numpy as np
import tensorflow as tf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.preprocessing import (
    CLASS_NAMES,
    build_tta_batch,
    preprocess_numpy_image,
)

DEFAULT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "waste_classifier.h5")

# Domain knowledge for segregation and disposal recommendations
WASTE_METADATA: Dict[str, Dict[str, str]] = {
    "cardboard": {
        "bin_color": "Blue / Dry Recyclables",
        "action": "Flatten boxes to save space. Keep dry and free of greasy food residue.",
        "recyclable": "Yes (Recyclable)",
        "badge_color": "#2E86C1",
    },
    "glass": {
        "bin_color": "Teal / Glass Recyclables",
        "action": "Rinse glass bottles/jars and remove caps. Handle with care to prevent breakage.",
        "recyclable": "Yes (100% Infinitely Recyclable)",
        "badge_color": "#16A085",
    },
    "metal": {
        "bin_color": "Yellow / Metal Recyclables",
        "action": "Empty beverage cans and food tins. Rinse out organic liquids.",
        "recyclable": "Yes (Recyclable)",
        "badge_color": "#D4AC0D",
    },
    "paper": {
        "bin_color": "Blue / Paper Recyclables",
        "action": "Keep clean and dry. Do not recycle paper soiled with oil, wax, or glue.",
        "recyclable": "Yes (Recyclable)",
        "badge_color": "#8E44AD",
    },
    "plastic": {
        "bin_color": "Orange / Plastic Recyclables",
        "action": "Rinse bottles and food containers. Check plastic resin code (PETE/HDPE).",
        "recyclable": "Yes (Conditionally Recyclable)",
        "badge_color": "#27AE60",
    },
    "trash": {
        "bin_color": "Black / General Waste Bin",
        "action": "Non-recyclable composite or heavily soiled waste. Dispose into general landfill.",
        "recyclable": "No (Landfill / General Waste)",
        "badge_color": "#C0392B",
    },
}


class WastePredictor:
    """Encapsulates model loading, TTA inference, and confidence evaluation."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = model_path or DEFAULT_MODEL_PATH
        if not os.path.isfile(self.model_path):
            alt_path = os.path.splitext(self.model_path)[0] + ".keras"
            if os.path.isfile(alt_path):
                self.model_path = alt_path

        self.model: Optional[tf.keras.Model] = None
        self._load_model()

    def _load_model(self) -> None:
        """Loads and warms up the trained classification model."""
        if not os.path.isfile(self.model_path):
            print(f"[WARNING] Model file not found at {self.model_path}. Inference disabled until trained.")
            return

        print(f"Loading waste classification model: {self.model_path}...")
        self.model = tf.keras.models.load_model(self.model_path, compile=False)

        # Warm-up inference with dummy image to compile graph
        dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
        _ = self.model.predict(dummy, verbose=0)
        print("Model loaded and warmed up successfully.")

    def is_ready(self) -> bool:
        return self.model is not None

    def predict(
        self,
        image_bgr: np.ndarray,
        confidence_threshold: float = 0.50,
        use_tta: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs classification inference on an uploaded BGR image.

        Args:
            image_bgr: OpenCV image array in BGR format (H, W, 3)
            confidence_threshold: Minimum probability required to declare a confident waste label
            use_tta: Whether to average predictions over 2 Test-Time Augmentation views (original + flipped)

        Returns:
            Dictionary containing prediction metrics, class labels, and disposal recommendations.
        """
        if self.model is None:
            return {
                "class_name": "Model Not Loaded",
                "raw_class": "none",
                "confidence": 0.0,
                "confidence_pct": "0.0%",
                "is_confident": False,
                "recommendation": "Please train the model using 'python training/train.py' first.",
                "all_probabilities": {cls_name: 0.0 for cls_name in CLASS_NAMES},
                "badge_color": "#7F8C8D",
                "recyclable": "Unknown",
                "bin_color": "N/A",
            }

        if use_tta:
            batch = build_tta_batch(image_bgr)
            preds = self.model.predict(batch, verbose=0)
            probs = np.mean(preds, axis=0)
        else:
            preprocessed = preprocess_numpy_image(image_bgr)
            probs = self.model.predict(preprocessed, verbose=0)[0]

        top_idx = int(np.argmax(probs))
        top_class = CLASS_NAMES[top_idx]
        confidence = float(probs[top_idx])
        confidence_pct = f"{confidence * 100:.1f}%"

        all_probs = {cls_name: float(probs[i]) for i, cls_name in enumerate(CLASS_NAMES)}
        meta = WASTE_METADATA.get(top_class, {})

        is_confident = confidence >= confidence_threshold

        if not is_confident:
            display_label = f"Uncertain (Best guess: {top_class.capitalize()})"
            recommendation = (
                f"Confidence ({confidence_pct}) is below threshold ({confidence_threshold * 100:.0f}%). "
                "Try uploading a clearer, well-lit photo showing the waste item clearly."
            )
            badge_color = "#64748B"
            recyclable = f"Uncertain — Likely {meta.get('recyclable', 'N/A')}"
            bin_color = f"Verify manually (Likely {meta.get('bin_color', 'N/A')})"
        else:
            display_label = top_class.capitalize()
            recommendation = meta.get("action", "")
            badge_color = meta.get("badge_color", "#2E86C1")
            recyclable = meta.get("recyclable", "N/A")
            bin_color = meta.get("bin_color", "N/A")

        return {
            "class_name": display_label,
            "raw_class": top_class,
            "confidence": confidence,
            "confidence_pct": confidence_pct,
            "is_confident": is_confident,
            "recommendation": recommendation,
            "all_probabilities": all_probs,
            "badge_color": badge_color,
            "recyclable": recyclable,
            "bin_color": bin_color,
        }
