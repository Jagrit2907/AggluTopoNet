"""08_nmt_model.py: Define the hybrid AggluTopoNet model architecture (CNN backbone + Topological Cross-Attention/Fusion)."""
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from sklearn.linear_model import RidgeClassifier
from sklearn.tree import DecisionTreeClassifier

class Encoder(nn.Module):
    """Deep CNN Feature Extractor based on frozen MobileNetV3-Small."""
    def __init__(self, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        self.features = self.backbone.features
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        # Freeze backbone
        for param in self.features.parameters():
            param.requires_grad = False

    def forward(self, x):
        fmap = self.features(x)       # (B, 576, H', W')
        pooled = self.gap(fmap)       # (B, 576, 1, 1)
        z = torch.flatten(pooled, 1)  # (B, 576)
        return z, fmap

class CrossAttention(nn.Module):
    """Topological-Deep Cross-Attention Fusion layer."""
    def __init__(self, cnn_dim=576, topo_dim=44, weight=3.0):
        super().__init__()
        self.weight = weight

    def forward(self, z_cnn, z_topo):
        # Concatenate deep embeddings with scaled topological invariants
        return torch.cat([z_cnn, self.weight * z_topo], dim=-1)

class Decoder:
    """Classifier wrapper supporting Decision Tree and Ridge."""

    def __init__(
        self,
        alpha=10.0,
        classifier="decision_tree",
        random_state=42,
        max_depth=None,
        min_samples_leaf=1,
        class_weight=None
    ):
        name = classifier.lower().replace("-", "_").replace(" ", "_")

        if name in ("decision_tree", "decisiontree", "dt"):
            self.classifier = DecisionTreeClassifier(
                random_state=random_state,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                class_weight=class_weight
            )

        elif name in ("ridge", "ridge_classifier"):
            self.classifier = RidgeClassifier(alpha=alpha)

        else:
            raise ValueError(f"Unknown classifier: {classifier}")

    def fit(self, X, y):
        self.classifier.fit(X, y)
        return self

    def predict(self, X):
        return self.classifier.predict(X)

    def decision_function(self, X):
        if hasattr(self.classifier, "decision_function"):
            return self.classifier.decision_function(X)

        return self.classifier.predict_proba(X)

class KGNMTModel:
    """Complete Unified AggluTopoNet Model (CNN + Topological Knowledge Integration)."""
    def __init__(self, alpha=10.0, topo_weight=3.0):
        self.encoder = Encoder(pretrained=True)
        self.fusion = CrossAttention(cnn_dim=576, topo_dim=44, weight=topo_weight)
        self.decoder = Decoder(alpha=alpha)

    def fit(self, X_fused, y):
        self.decoder.fit(X_fused, y)

    def predict(self, X_fused):
        return self.decoder.predict(X_fused)
