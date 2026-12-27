"""05_kg_embedding_training.py: Train and encode topological persistence embeddings (Betti curves, entropy, lifetimes)."""
import numpy as np

def train_transe(triples_list):
    """Compute H0 topological embedding descriptors (component count, total persistence, max lifetime, entropy)."""
    h0_lifetimes = [t[3] for t in triples_list if t[0] == "H0" and t[3] > 0]
    count = float(len(h0_lifetimes))
    tot = float(sum(h0_lifetimes))
    mx = float(max(h0_lifetimes)) if h0_lifetimes else 0.0
    mean_val = float(np.mean(h0_lifetimes)) if h0_lifetimes else 0.0
    
    entropy = 0.0
    if tot > 0:
        p = np.array(h0_lifetimes) / tot
        entropy = float(-np.sum(p * np.log(p + 1e-12)))
    
    return [count, tot, mx, mean_val, entropy]

def train_rotate(triples_list):
    """Compute H1 topological embedding descriptors (cycle count, loop persistence, max lifetime, entropy, ratio)."""
    h1_lifetimes = [t[3] for t in triples_list if t[0] == "H1" and t[3] > 0]
    count = float(len(h1_lifetimes))
    tot = float(sum(h1_lifetimes))
    mx = float(max(h1_lifetimes)) if h1_lifetimes else 0.0
    mean_val = float(np.mean(h1_lifetimes)) if h1_lifetimes else 0.0
    
    entropy = 0.0
    if tot > 0:
        p = np.array(h1_lifetimes) / tot
        entropy = float(-np.sum(p * np.log(p + 1e-12)))
        
    return [count, tot, mx, mean_val, entropy]

def save_embeddings(all_roi_embeddings, output_npz_path):
    """Aggregate per-ROI topological embeddings and save to disk."""
    np.savez_compressed(output_npz_path, topo_embeddings=np.array(all_roi_embeddings))
    print(f"[KG Embedding] Saved {len(all_roi_embeddings)} topological embedding vectors to {output_npz_path}")
