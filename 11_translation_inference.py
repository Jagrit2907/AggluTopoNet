"""11_translation_inference.py: Perform end-to-end blood group inference on input slide images."""
from PIL import Image
import numpy as np
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torchvision import transforms

def translate(image_path, model, scaler_c, scaler_t, roi_boxes, classes, weight=3.0):
    """Predict blood group for an input slide image (analogous to sentence translation)."""
    from PIL import Image
    import gudhi
    
    # 1. CNN Feature Extraction
    im = Image.open(image_path).convert("RGB")
    W, H = im.size
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    net.eval()
    with torch.no_grad():
        t_img = preprocess(im).unsqueeze(0)
        fmap = net.features(t_img)
        z_cnn = torch.nn.functional.adaptive_avg_pool2d(fmap, (1, 1)).flatten(1).numpy()
    
    # 2. Extract Topo Features per ROI
    topo_descriptors = []
    for box in roi_boxes:
        x1, y1, x2, y2 = box["norm_box"]
        crop = im.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H))).convert("L")
        arr = np.asarray(crop, dtype=np.float64)
        norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        filt = 1.0 - norm
        
        cc = gudhi.CubicalComplex(top_dimensional_cells=filt.ravel(), dimensions=filt.shape)
        cc.persistence(homology_coeff_field=2, min_persistence=0.0)
        
        h0 = np.asarray(cc.persistence_intervals_in_dimension(0), dtype=float).reshape(-1, 2)
        h1 = np.asarray(cc.persistence_intervals_in_dimension(1), dtype=float).reshape(-1, 2)
        
        def process_dgm(dgm):
            if len(dgm) == 0:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            births = np.clip(dgm[:, 0], 0, 1)
            deaths = np.clip(np.where(np.isfinite(dgm[:, 1]), dgm[:, 1], 1.0), 0, 1)
            pers = np.maximum(deaths - births, 0)
            valid = pers[pers > 0]
            cnt = float(len(dgm))
            tot = float(pers.sum())
            mx = float(valid.max()) if len(valid) else 0.0
            mean_p = float(valid.mean()) if len(valid) else 0.0
            entropy = 0.0
            if tot > 0 and len(valid):
                p = valid / tot
                entropy = float(-np.sum(p * np.log(p + 1e-12)))
            return cnt, tot, mx, mean_p, entropy

        h0_cnt, h0_sum, h0_max, h0_mean, e0 = process_dgm(h0)
        h1_cnt, h1_sum, h1_max, h1_mean, e1 = process_dgm(h1)
        ratio = float(h1_sum / (h0_sum + 1e-6))
        
        topo_descriptors.extend([h0_cnt, h0_sum, h0_max, h0_mean, e0, h1_cnt, h1_sum, h1_max, h1_mean, e1, ratio])
        
    z_topo = np.nan_to_num(np.array(topo_descriptors, dtype=np.float64).reshape(1, -1), nan=0.0, posinf=1.0, neginf=0.0)
    
    # 3. Scale and Fuse
    z_c_scaled = scaler_c.transform(z_cnn)
    z_t_scaled = scaler_t.transform(z_topo)
    z_fused = np.hstack([z_c_scaled, weight * z_t_scaled])
    
    # 4. Predict
    pred_idx = int(model.predict(z_fused)[0])
    return classes[pred_idx]

def beam_search(decision_scores, classes, top_k=3):
    """Rank top-K most likely blood group candidates based on classification margins."""
    ranked_indices = np.argsort(decision_scores)[::-1][:top_k]
    return [(classes[idx], float(decision_scores[idx])) for idx in ranked_indices]
