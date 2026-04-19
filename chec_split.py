import os
from pathlib import Path
from collections import Counter

# Path dataset

DATASET_DIR = Path("final_dataset")  # sesuaikan dengan folder datasetmu

# Cek isi folder
splits = ["train", "val", "test"]
for split in splits:
    img_dir = DATASET_DIR / split / "images"
    lbl_dir = DATASET_DIR / split / "labels"

    num_images = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
    num_labels = len(list(lbl_dir.glob("*.txt")))

    print(f"[{split.upper()}] Images: {num_images}, Labels: {num_labels}")
