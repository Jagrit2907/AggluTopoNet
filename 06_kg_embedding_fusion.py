"""06_kg_embedding_fusion.py: Project and integrate topological persistence features with deep CNN features."""
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_kg_embeddings(topo_npz_path):
    """Load topological persistence feature matrix."""
    data = np.load(topo_npz_path)
    return data["topo_embeddings"]

def project_embeddings(feature_matrix, scaler=None):
    """Project features onto standard normal distribution (zero mean, unit variance)."""
    if scaler is None:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(feature_matrix)
    else:
        scaled = scaler.transform(feature_matrix)
    return scaled, scaler

def fuse_embeddings(cnn_features, topo_features, weight=3.0):
    """Fuse deep CNN representations with weighted topological persistence features."""
    scaled_cnn, scaler_c = project_embeddings(cnn_features)
    scaled_topo, scaler_t = project_embeddings(topo_features)
    fused = np.hstack([scaled_cnn, weight * scaled_topo])
    return fused, scaler_c, scaler_t
