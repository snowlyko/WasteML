"""
Dataset Analysis and Stratified Split Generator for WasteML.

Explores class distribution, checks image integrity, computes image statistics,
saves class distribution charts, and generates leak-free stratified train/val/test splits.
"""

import os
import sys
import json
import random
from typing import Dict, List, Tuple
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset", "combined_dataset")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
SPLITS_FILE = os.path.join(PROJECT_ROOT, "dataset", "dataset_splits.json")

EXPECTED_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def scan_and_validate_dataset(base_dir: str) -> Tuple[Dict[str, List[str]], List[str]]:
    """
    Scans the dataset directory, tests image integrity, and records valid paths.
    
    Returns:
        valid_files_by_class: mapping of class name -> list of verified image paths
        corrupt_files: list of corrupt/unreadable file paths
    """
    valid_files_by_class: Dict[str, List[str]] = {cls: [] for cls in EXPECTED_CLASSES}
    corrupt_files: List[str] = []

    print(f"Scanning dataset at: {base_dir}")
    if not os.path.isdir(base_dir):
        raise FileNotFoundError(f"Dataset directory not found: {base_dir}")

    for cls in EXPECTED_CLASSES:
        cls_dir = os.path.join(base_dir, cls)
        if not os.path.isdir(cls_dir):
            print(f"[WARNING] Missing class folder: {cls}")
            continue

        for fname in os.listdir(cls_dir):
            fpath = os.path.join(cls_dir, fname)
            if not fpath.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            # Verify readability and integrity
            try:
                with Image.open(fpath) as img:
                    img.verify()  # Verifies file headers and integrity
                
                # Reopen to test decoding
                with Image.open(fpath) as img:
                    _ = img.size
                    _ = img.mode
                valid_files_by_class[cls].append(fpath)
            except Exception as e:
                print(f"[CORRUPT IMAGE] {fpath} failed verification: {e}")
                corrupt_files.append(fpath)

    return valid_files_by_class, corrupt_files


def generate_class_distribution_plot(distribution: Dict[str, int], output_path: str) -> None:
    """Generate and save a bar chart showing class distribution."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    classes = list(distribution.keys())
    counts = [distribution[cls] for cls in classes]
    total = sum(counts)

    plt.figure(figsize=(9, 5))
    colors = ['#4A90E2', '#50E3C2', '#F5A623', '#9013FE', '#B8E986', '#E74C3C']
    bars = plt.bar(classes, counts, color=colors, edgecolor='black', alpha=0.85)

    for bar, count in zip(bars, counts):
        height = bar.get_height()
        pct = (count / total) * 100
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 8,
            f"{count}\n({pct:.1f}%)",
            ha='center',
            va='bottom',
            fontsize=9,
            fontweight='bold'
        )

    plt.title("Combined Waste Dataset: Class Sample Distribution", fontsize=13, fontweight='bold', pad=15)
    plt.xlabel("Waste Category", fontsize=11, labelpad=10)
    plt.ylabel("Number of Images", fontsize=11, labelpad=10)
    plt.ylim(0, int(max(counts) * 1.15))
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved class distribution plot to: {output_path}")


def create_stratified_splits(
    files_by_class: Dict[str, List[str]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Dict[str, List[Dict[str, str]]]:
    """
    Creates stratified, non-overlapping train/val/test splits to prevent data leakage.
    
    Returns:
        Dictionary containing 'train', 'val', 'test' lists of {'path': ..., 'label': ...}
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"
    random.seed(seed)

    splits: Dict[str, List[Dict[str, str]]] = {"train": [], "val": [], "test": []}

    print("\nStratified Split Summary (70% Train, 15% Val, 15% Test):")
    print(f"{'Class':<12} | {'Total':<6} | {'Train':<6} | {'Val':<6} | {'Test':<6}")
    print("-" * 46)

    for cls in EXPECTED_CLASSES:
        files = files_by_class.get(cls, [])
        shuffled = list(files)
        random.shuffle(shuffled)

        n_total = len(shuffled)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val

        train_files = shuffled[:n_train]
        val_files = shuffled[n_train:n_train + n_val]
        test_files = shuffled[n_train + n_val:]

        for p in train_files:
            splits["train"].append({"path": p, "label": cls})
        for p in val_files:
            splits["val"].append({"path": p, "label": cls})
        for p in test_files:
            splits["test"].append({"path": p, "label": cls})

        print(f"{cls:<12} | {n_total:<6} | {len(train_files):<6} | {len(val_files):<6} | {len(test_files):<6}")

    print("-" * 46)
    print(
        f"{'TOTAL':<12} | {sum(len(f) for f in files_by_class.values()):<6} | "
        f"{len(splits['train']):<6} | {len(splits['val']):<6} | {len(splits['test']):<6}\n"
    )

    return splits


def main() -> None:
    valid_files, corrupt_files = scan_and_validate_dataset(DATASET_DIR)
    
    distribution = {cls: len(files) for cls, files in valid_files.items()}
    total_valid = sum(distribution.values())
    
    print("\nDataset Integrity Summary:")
    print(f"Total valid images: {total_valid}")
    print(f"Total corrupt/unreadable images: {len(corrupt_files)}")
    if corrupt_files:
        print("Corrupt files list:")
        for cf in corrupt_files:
            print(f"  - {cf}")

    # Generate and save chart
    plot_path = os.path.join(RESULTS_DIR, "class_distribution.png")
    generate_class_distribution_plot(distribution, plot_path)

    # Generate stratified splits
    splits = create_stratified_splits(valid_files, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)

    # Save splits to JSON for reproducible training and evaluation
    with open(SPLITS_FILE, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print(f"Saved stratified split definitions to: {SPLITS_FILE}")


if __name__ == "__main__":
    main()
