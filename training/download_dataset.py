"""
Dataset Downloader for TrashNet.

Downloads and extracts the official 6-class TrashNet dataset
(glass, paper, cardboard, plastic, metal, trash) from Hugging Face into
the local project dataset directory.
"""

import os
import sys
import zipfile
import requests
from tqdm import tqdm

DATASET_URL = "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
ZIP_DESTINATION = os.path.join(DATASET_DIR, "dataset-resized.zip")
EXTRACTED_DIR = os.path.join(DATASET_DIR, "dataset-resized")


def download_file(url: str, destination: str) -> None:
    """Download a file with a live progress bar."""
    print(f"Connecting to: {url}")
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024 * 1024  # 1 MB chunk

    print(f"Downloading to: {destination} ({total_size / (1024 * 1024):.2f} MB)")
    with open(destination, "wb") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc="TrashNet"
    ) as pbar:
        for chunk in response.iter_content(chunk_size=block_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))
    print("Download completed successfully.")


def extract_zip(zip_path: str, extract_to: str) -> None:
    """Extract a ZIP archive to the target directory."""
    print(f"Extracting {zip_path} into {extract_to}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
    print("Extraction completed successfully.")


def verify_dataset(base_dir: str) -> bool:
    """Check that all 6 expected class folders exist and contain images."""
    expected_classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
    target_dir = os.path.join(base_dir, "dataset-resized")
    if not os.path.isdir(target_dir):
        # Check if subfolders extracted directly
        target_dir = base_dir

    all_present = True
    print("\nVerifying extracted dataset:")
    for cls in expected_classes:
        cls_path = os.path.join(target_dir, cls)
        if os.path.isdir(cls_path):
            count = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"  - [{cls}]: {count} images found")
            if count == 0:
                all_present = False
        else:
            print(f"  - [{cls}]: MISSING")
            all_present = False

    return all_present


def main() -> None:
    os.makedirs(DATASET_DIR, exist_ok=True)

    if os.path.exists(EXTRACTED_DIR) and verify_dataset(DATASET_DIR):
        print("\nDataset is already downloaded and verified. Skipping download.")
        return

    if not os.path.exists(ZIP_DESTINATION):
        download_file(DATASET_URL, ZIP_DESTINATION)
    else:
        print(f"Found existing archive at {ZIP_DESTINATION}, skipping download.")

    extract_zip(ZIP_DESTINATION, DATASET_DIR)
    
    if verify_dataset(DATASET_DIR):
        print("\n[SUCCESS] Dataset setup complete and verified.")
    else:
        print("\n[WARNING] Dataset extraction completed, but some classes or files were missing.")


if __name__ == "__main__":
    main()
