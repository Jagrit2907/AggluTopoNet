"""01_data_preprocessing.py: Load, clean, normalize, deduplicate, and prepare slide images."""
import hashlib
from pathlib import Path
from PIL import Image
import numpy as np

def load_data(dataset_dir, classes):
    """Scan raw directory structure and load paths and class labels (checking train and test splits)."""
    records = []
    dataset_path = Path(dataset_dir)
    # Search both directly under dataset_dir and under subfolders (train, test)
    search_dirs = [dataset_path] + [d for d in dataset_path.iterdir() if d.is_dir()]
    for s_dir in search_dirs:
        for class_idx, class_name in enumerate(classes):
            class_folder = s_dir / class_name
            if not class_folder.exists() or not class_folder.is_dir():
                continue
            for img_path in sorted(class_folder.glob("*.*")):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    records.append({
                        "path": img_path,
                        "class_name": class_name,
                        "class_idx": class_idx
                    })
    print(f"[Preprocessing] Loaded {len(records)} raw images across {len(classes)} classes.")
    return records

def clean_text(raw_name):
    """Standardize string formatting and remove extraneous whitespace/characters."""
    return str(raw_name).strip().replace("\\", "/").lower()

def filter_pairs(records):
    """Exact MD5 deduplication to retain only unique visual presentations."""
    unique_hashes = set()
    cleaned_records = []
    for item in records:
        with open(item["path"], "rb") as f:
            h = hashlib.md5(f.read()).hexdigest()
        if h not in unique_hashes:
            unique_hashes.add(h)
            cleaned_records.append(item)
    print(f"[Preprocessing] Deduplication complete: {len(records)} -> {len(cleaned_records)} unique slide images.")
    return cleaned_records

def save_clean_data(records, output_manifest_path):
    """Save cleaned image manifest to disk."""
    out_path = Path(output_manifest_path)
    out_path.parent.mkdir(exist_ok=True, parents=True)
    with open(out_path, "w") as f:
        for r in records:
            f.write(f"{r['path']}\t{r['class_name']}\t{r['class_idx']}\n")
    print(f"[Preprocessing] Saved cleaned manifest with {len(records)} records to {out_path}")
