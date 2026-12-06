"""
Extended Dataset Downloader, Deduplicator, and Merger for WasteML.

Combines multiple real-world waste datasets into 6 canonical classes:
  - cardboard
  - glass
  - metal
  - paper
  - plastic
  - trash

Sources:
  1. Kaggle/HF Garbage Classification 12-class dataset (garbage_classification_raw)
  2. TrashNet (dataset-resized)
  3. Viola77 Recycling Dataset (viola77data/recycling-dataset) — real-world photos

Performs strict MD5 hash deduplication across ALL sources before building
the final clean dataset so there is zero train/val/test leakage from overlapping images.
"""

import os
import hashlib
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Set, Tuple
import requests
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")

G12_ZIP_URL = "https://huggingface.co/datasets/UdaraChamidu/Garbage-Classification-with-12-classes/resolve/main/garbage_classification.zip"
G12_ZIP_PATH = os.path.join(DATASET_DIR, "garbage_classification_12.zip")
G12_EXTRACT_DIR = os.path.join(DATASET_DIR, "garbage_classification_raw")

TRASHNET_DIR = os.path.join(DATASET_DIR, "dataset-resized")
VIOLA_DIR = os.path.join(DATASET_DIR, "viola77_raw")
COMBINED_DIR = os.path.join(DATASET_DIR, "combined_dataset")

CANONICAL_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

G12_MAPPING = {
    "cardboard": "cardboard",
    "brown-glass": "glass",
    "green-glass": "glass",
    "white-glass": "glass",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "trash": "trash",
    "biological": "trash",
}

VIOLA_MAPPING = {
    "cardboard": "cardboard",
    "glass": "glass",
    "aluminium": "metal",
    "paper": "paper",
    "paper towel": "paper",
    "hard plastic": "plastic",
    "soft plastics": "plastic",
    "polystyrene": "trash",
}


def ensure_g12_extracted() -> None:
    """Downloads and extracts Garbage-12 if missing."""
    if os.path.isdir(G12_EXTRACT_DIR) and len(os.listdir(G12_EXTRACT_DIR)) > 0:
        return
    if not os.path.exists(G12_ZIP_PATH):
        print(f"Downloading Garbage-12 from {G12_ZIP_URL}...")
        resp = requests.get(G12_ZIP_URL, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(G12_ZIP_PATH, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="Garbage-12") as pbar:
            for chunk in resp.iter_content(chunk_size=2 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    os.makedirs(G12_EXTRACT_DIR, exist_ok=True)
    with zipfile.ZipFile(G12_ZIP_PATH, "r") as z:
        z.extractall(G12_EXTRACT_DIR)


def download_viola77_dataset() -> None:
    """Downloads selected categories from viola77data/recycling-dataset on Hugging Face."""
    os.makedirs(VIOLA_DIR, exist_ok=True)
    api_url = "https://huggingface.co/api/datasets/viola77data/recycling-dataset"
    print(f"Fetching file list from {api_url}...")
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    siblings = resp.json().get("siblings", [])

    tasks: List[Tuple[str, str]] = []
    for item in siblings:
        rfilename = item.get("rfilename", "")
        if "/" not in rfilename:
            continue
        folder = rfilename.split("/")[0].lower()
        if folder not in VIOLA_MAPPING:
            continue
        if not rfilename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        dest_path = os.path.join(VIOLA_DIR, rfilename)
        if not os.path.exists(dest_path):
            url = f"https://huggingface.co/datasets/viola77data/recycling-dataset/resolve/main/{requests.utils.quote(rfilename)}"
            tasks.append((url, dest_path))

    if not tasks:
        print("Viola77 recycling dataset already downloaded.")
        return

    print(f"Downloading {len(tasks)} real-world images from viola77data/recycling-dataset...")

    session = requests.Session()

    def _fetch(url_dest: Tuple[str, str]) -> bool:
        url, dest = url_dest
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            r = session.get(url, timeout=20)
            r.raise_for_status()
            with open(dest, "wb") as f:
                f.write(r.content)
            return True
        except Exception:
            return False

    ok = 0
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(_fetch, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Viola77"):
            if fut.result():
                ok += 1
    print(f"Downloaded {ok}/{len(tasks)} images from Viola77.")


def locate_garbage_folder(base_dir: str) -> str:
    """Find the root folder containing the class directories."""
    for root, dirs, _ in os.walk(base_dir):
        if any(d in dirs for d in ["cardboard", "brown-glass", "metal", "plastic"]):
            return root
    return base_dir


def file_md5(path: str) -> str:
    """Computes MD5 hash of file contents for exact deduplication."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: str) -> bool:
    """Verifies that an image file decodes cleanly as RGB/non-corrupt."""
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.convert("RGB")
        return True
    except Exception:
        return False


def build_clean_combined_dataset() -> None:
    """Merges G12, TrashNet, and Viola77 with strict MD5 deduplication and RGB validation."""
    print("\n" + "=" * 60)
    print("Building Clean, Deduplicated Multi-Source Dataset...")
    print("=" * 60)

    if os.path.isdir(COMBINED_DIR):
        shutil.rmtree(COMBINED_DIR)
    for cls in CANONICAL_CLASSES:
        os.makedirs(os.path.join(COMBINED_DIR, cls), exist_ok=True)

    seen_hashes: Set[str] = set()
    counts: Dict[str, int] = {cls: 0 for cls in CANONICAL_CLASSES}
    skipped_dups = 0
    skipped_corrupt = 0

    def _add_folder(src_dir: str, target_cls: str, prefix: str) -> None:
        nonlocal skipped_dups, skipped_corrupt
        if not os.path.isdir(src_dir):
            return
        for fname in sorted(os.listdir(src_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            src = os.path.join(src_dir, fname)
            md5 = file_md5(src)
            if md5 in seen_hashes:
                skipped_dups += 1
                continue
            if not is_valid_image(src):
                skipped_corrupt += 1
                continue
            seen_hashes.add(md5)
            out_name = f"{prefix}_{counts[target_cls]:05d}.jpg"
            dst = os.path.join(COMBINED_DIR, target_cls, out_name)
            with Image.open(src) as img:
                rgb = img.convert("RGB")
                rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
                rgb.save(dst, "JPEG", quality=92)
            counts[target_cls] += 1

    # 1. Garbage-12
    g12_root = locate_garbage_folder(G12_EXTRACT_DIR)
    print(f"Processing Garbage-12 from {g12_root}...")
    for raw_cls, target_cls in G12_MAPPING.items():
        _add_folder(os.path.join(g12_root, raw_cls), target_cls, f"g12_{raw_cls}")

    # 2. TrashNet (add only non-duplicate images)
    print(f"Processing TrashNet from {TRASHNET_DIR}...")
    for cls in CANONICAL_CLASSES:
        _add_folder(os.path.join(TRASHNET_DIR, cls), cls, f"tn_{cls}")

    # 3. Viola77 real-world recycling images
    print(f"Processing Viola77 from {VIOLA_DIR}...")
    for raw_cls, target_cls in VIOLA_MAPPING.items():
        _add_folder(os.path.join(VIOLA_DIR, raw_cls), target_cls, f"v77_{raw_cls.replace(' ', '_')}")

    print("\nClean Deduplicated Dataset Summary:")
    print("-" * 40)
    total = 0
    for cls in CANONICAL_CLASSES:
        print(f"  - {cls:<12}: {counts[cls]:>5} unique images")
        total += counts[cls]
    print("-" * 40)
    print(f"  TOTAL UNIQUE : {total:>5} images")
    print(f"  Duplicates removed : {skipped_dups}")
    print(f"  Corrupt skipped    : {skipped_corrupt}")


def main() -> None:
    os.makedirs(DATASET_DIR, exist_ok=True)
    ensure_g12_extracted()
    download_viola77_dataset()
    build_clean_combined_dataset()


if __name__ == "__main__":
    main()
