# AI-Based Waste Classification System

An end-to-end undergraduate AI/ML mini-project that classifies uploaded waste images into six recycling and disposal categories using deep transfer learning (**EfficientNetV2-B0**) and a clean **Streamlit** web interface.

---

## 1. Project Overview

Municipal and institutional waste management relies on accurate source segregation. This locally deployable system:
- Accepts uploaded waste item photos (`JPG`, `JPEG`, `PNG`, `WEBP`) via a browser-based Streamlit UI.
- Normalizes and runs inference using a fine-tuned **EfficientNetV2-B0** convolutional neural network with optional **2x Test-Time Augmentation (TTA)**.
- Predicts one of six waste categories with probability breakdowns across all classes.
- Applies a **configurable confidence threshold** to flag uncertain or ambiguous images instead of presenting unreliable predictions.
- Recommends the target disposal bin color and preparation steps (e.g., rinse bottle, flatten cardboard).

---

## 2. Waste Categories & Segregation Mapping

| Category | Description / Typical Items | Target Bin Color | Segregation Recommendation |
|---|---|---|---|
| **Cardboard** | Corrugated boxes, packaging cartons | **Blue** (Dry Recyclables) | Flatten boxes to save volume; keep dry. |
| **Glass** | Jars, glass beverage bottles | **Teal** (Glass Bin) | Rinse containers; remove caps; handle carefully. |
| **Metal** | Soda cans, food tins, foil trays | **Yellow** (Metal Bin) | Empty contents and rinse food residue. |
| **Paper** | Office paper, newspapers, paper towels | **Blue** (Paper Bin) | Keep clean and dry; discard wax/oil-stained paper. |
| **Plastic** | Water bottles, rigid containers, soft plastics | **Orange** (Plastics) | Rinse containers; check resin identification codes. |
| **Trash** | Polystyrene, soiled/composite items, organics | **Black** (General Waste) | Non-recyclable items routed to municipal landfill. |

---

## 3. Dataset Composition (9,563 Unique Images)

Multiple public waste datasets were merged and **strictly MD5-deduplicated** across all sources prior to stratified splitting, eliminating **2,474 exact duplicate images** and preventing train/validation/test leakage:

| Source Dataset | Unique Contribution |
|---|---|
| **Garbage Classification (12-class)** | 7,250 images |
| **Viola77 Recycling Dataset** (`viola77data/recycling-dataset`) | 2,144 images |
| **TrashNet** (`garythung/trashnet`, non-overlapping remainder) | 169 images |
| **Total Deduplicated Dataset** | **9,563 images** |

### Stratified Split (70% Train / 15% Val / 15% Test)
- **Cardboard:** 1,156 (`809` train / `173` val / `174` test)
- **Glass:** 2,310 (`1,617` train / `346` val / `347` test)
- **Metal:** 1,030 (`721` train / `154` val / `155` test)
- **Paper:** 1,561 (`1,092` train / `234` val / `235` test)
- **Plastic:** 1,406 (`984` train / `210` val / `212` test)
- **Trash:** 2,100 (`1,470` train / `315` val / `315` test)
- **Total:** `6,693` train / `1,432` validation / `1,438` unseen test images.

---

## 4. Technology Stack

| Technology | Role |
|---|---|
| **Python 3.10** | Core programming language |
| **TensorFlow / Keras 2.10** | Deep learning framework, EfficientNetV2-B0 transfer learning & fine-tuning |
| **Streamlit** | Interactive upload-and-predict web application |
| **OpenCV & Pillow** | Image decoding, EXIF orientation normalization, resizing |
| **Scikit-learn** | Classification metrics and confusion matrix evaluation |
| **Matplotlib & Seaborn** | Dataset distribution, training curves, and confusion matrix plots |
| **NumPy** | Numerical array operations |

---

## 5. Project Directory Structure

```
WasteML/
├── dataset/
│   ├── combined_dataset/           # Deduplicated 9,563-image dataset (6 class folders)
│   └── dataset_splits.json         # Stratified 70/15/15 train/val/test splits (zero leakage)
├── models/
│   ├── waste_classifier.h5         # Best trained EfficientNetV2-B0 weights (HDF5)
│   └── waste_classifier.keras      # Native Keras format
├── training/
│   ├── download_dataset.py         # TrashNet downloader
│   ├── download_extended_dataset.py# Multi-source downloader + MD5 deduplicator
│   ├── dataset_analysis.py         # Integrity verification & stratified splitting
│   ├── train.py                    # Two-phase EfficientNetV2-B0 transfer learning pipeline
│   └── evaluate.py                 # Independent test set evaluation (Single-View & 2x TTA)
├── application/
│   └── app.py                      # Interactive Streamlit upload-and-predict web app
├── utils/
│   ├── preprocessing.py            # Unified RGB [0, 255] preprocessing, 2x TTA & augmentations
│   └── prediction.py               # Inference engine, thresholding & segregation guidance
├── results/
│   ├── class_distribution.png      # Class frequency histogram
│   ├── training_history.png        # Training vs. validation loss & accuracy curves
│   ├── confusion_matrix.png        # Test set confusion matrix heatmap
│   └── evaluation_metrics.json     # Quantitative test metrics summary
├── requirements.txt                # Mutually compatible package dependencies
├── run_app.bat                     # Windows batch launcher
├── run_app.ps1                     # PowerShell launcher
└── README.md
```

---

## 6. Setup & Execution

### Install Dependencies (Python 3.10)
```bash
pip install -r requirements.txt
```

### Reproduce Training & Evaluation
```bash
python training/download_dataset.py
python training/download_extended_dataset.py
python training/dataset_analysis.py
python training/train.py
python training/evaluate.py
```

### Launch the Web Application
**Option A: One-click launcher**
```powershell
.\run_app.ps1
# or double-click run_app.bat
```

**Option B: Direct Python module execution**
```powershell
& "C:\Users\surya\anaconda3\envs\tf210\python.exe" -m streamlit run application/app.py
```
Open `http://localhost:8501` in your browser and upload a waste image to classify it.

---

## 7. Model Evaluation Results (EfficientNetV2-B0)

Evaluated on **1,438 strictly unseen, deduplicated test images**:

### Test Set Summary
* **Single-View Test Accuracy:** `91.72%` (`91.06%` Macro F1)
* **2x TTA Test Accuracy:** `91.59%` (`91.39%` Macro Precision, `90.44%` Macro Recall, `90.77%` Macro F1)

### Per-Class Performance (2x TTA)
| Class | Precision | Recall | F1-Score | Support | Target Bin |
|---|---|---|---|---|---|
| **Cardboard** | **96.75%** | 85.63% | **90.85%** | 174 | **Blue** (Dry Recyclables) |
| **Glass** | **97.00%** | **93.08%** | **95.00%** | 347 | **Teal** (Glass Bin) |
| **Metal** | **90.14%** | 82.58% | **86.20%** | 155 | **Yellow** (Metal Bin) |
| **Paper** | 88.14% | **94.89%** | **91.39%** | 235 | **Blue** (Paper Bin) |
| **Plastic** | 84.21% | **90.57%** | **87.27%** | 212 | **Orange** (Plastics Bin) |
| **Trash** | **92.07%** | **95.87%** | **93.93%** | 315 | **Black** (General Waste) |

*(Visualizations saved in `results/confusion_matrix.png` and `results/training_history.png`)*
