"""03_tokenization.py: Extract spatial reaction-well ROIs and tokenize into cropped sub-images."""
from PIL import Image
import numpy as np

def build_vocabulary(roi_boxes):
    """Define the spatial vocabulary of reaction wells (Anti-A, Anti-B, Anti-AB, Anti-D)."""
    vocab = {i: box["name"] for i, box in enumerate(roi_boxes)}
    print(f"[Tokenization] Built reaction-well spatial vocabulary: {vocab}")
    return vocab

def encode_sentence(image_path, roi_boxes):
    """Tokenize a full slide image into 4 calibrated reaction-well crops."""
    with Image.open(image_path).convert("RGB") as img:
        W, H = img.size
        tokens = []
        for box in roi_boxes:
            x1, y1, x2, y2 = box["norm_box"]
            crop_box = (int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H))
            cropped_roi = img.crop(crop_box)
            tokens.append({
                "name": box["name"],
                "image": cropped_roi,
                "box_pixels": crop_box
            })
    return tokens

def pad_sequences(token_images, target_size=(128, 128)):
    """Pad and standardize all reaction-well sub-images to a uniform grid resolution."""
    standardized = []
    for tok in token_images:
        resized = tok["image"].resize(target_size, Image.Resampling.BILINEAR)
        standardized.append({
            "name": tok["name"],
            "image": resized,
            "array": np.asarray(resized, dtype=np.float32) / 255.0
        })
    return standardized
