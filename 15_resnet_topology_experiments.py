"""Additional controlled ResNet18 experiment pair for AggluTopoNet.

Experiments:
  A. ResNet18 frozen pretrained embedding + RBF-SVM
  B. Same ResNet18 embedding concatenated with PH descriptors from an
     intermediate ResNet18 feature map + RBF-SVM

The same packaged train/test image folders are used. Scaling is fit on train
only. C is fixed at 1.0; the held-out test set is not used for model selection.
This script does not overwrite the existing MobileNet/precomputed-feature runs.
"""
from pathlib import Path
import json, csv, random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix,
    classification_report)
import gudhi

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset"
OUT = BASE / "outputs" / "resnet18_experiments"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
BATCH = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["A negative", "A positive", "AB negative", "AB positive",
           "B negative", "B positive", "O negative", "O positive"]


def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def persistence_features(feature_map, bins=12):
    """Return Betti-curve samples and persistence entropy for H0/H1.

    The channel-mean intermediate feature map is min-max normalized and
    converted to a cubical sublevel filtration. Finite intervals only are
    used for entropy; infinite H0 death is omitted from curve endpoints.
    """
    arr = feature_map.detach().float().cpu().numpy().mean(axis=0).astype(np.float64)
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo + 1e-12)
    cc = gudhi.CubicalComplex(top_dimensional_cells=(1.0-arr).ravel(), dimensions=arr.shape)
    cc.persistence(homology_coeff_field=2, min_persistence=0.0)
    grid = np.linspace(0.0, 1.0, bins)
    feats = []
    for dim in (0, 1):
        intervals = cc.persistence_intervals_in_dimension(dim)
        finite = [(float(b), float(d)) for b, d in intervals if np.isfinite(d) and d > b]
        # Betti curve: number of intervals alive at each filtration threshold.
        feats.extend([float(sum(b <= t < d for b, d in finite)) for t in grid])
        lifetimes = np.asarray([d-b for b, d in finite], dtype=np.float64)
        if len(lifetimes) and lifetimes.sum() > 0:
            p = lifetimes / lifetimes.sum()
            entropy = float(-(p * np.log(p + 1e-12)).sum())
            total = float(lifetimes.sum()); maximum = float(lifetimes.max())
        else:
            entropy = total = maximum = 0.0
        feats.extend([entropy, total, maximum, float(len(finite))])
    return np.asarray(feats, dtype=np.float32)


class ResNetFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT
        net = models.resnet18(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1, net.layer2)
        self.intermediate = net.layer3
        self.final = net.layer4
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        for p in self.parameters(): p.requires_grad = False
        self.eval()

    @torch.inference_mode()
    def forward(self, x):
        x = self.stem(x)
        mid = self.intermediate(x)  # ResNet18 layer3: 256 x 14 x 14
        topo = [persistence_features(mid[i]) for i in range(mid.shape[0])]
        final = self.final(mid)
        cnn = self.pool(final).flatten(1)  # 512-D
        return cnn.cpu().numpy(), np.stack(topo)


def collect_features(loader, model):
    c_all, t_all, y_all, paths = [], [], [], []
    with torch.inference_mode():
        for x, y in loader:
            c, t = model(x.to(DEVICE))
            c_all.append(c); t_all.append(t); y_all.extend(y.numpy().tolist())
    return np.concatenate(c_all), np.concatenate(t_all), np.asarray(y_all)


def metrics(y, pred, labels):
    cm = confusion_matrix(y, pred, labels=np.arange(len(labels)))
    return {
        "accuracy_percent": round(100*accuracy_score(y, pred), 2),
        "balanced_accuracy_percent": round(100*balanced_accuracy_score(y, pred), 2),
        "macro_precision_percent": round(100*precision_score(y, pred, average="macro", zero_division=0), 2),
        "macro_recall_percent": round(100*recall_score(y, pred, average="macro", zero_division=0), 2),
        "macro_f1_percent": round(100*f1_score(y, pred, average="macro", zero_division=0), 2),
        "weighted_f1_percent": round(100*f1_score(y, pred, average="weighted", zero_division=0), 2),
        "correct_samples": f"{int((y==pred).sum())}/{len(y)}",
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y, pred, labels=np.arange(len(labels)), target_names=labels, zero_division=0, output_dict=True)
    }


def run_one(name, x_train, x_test, y_train, y_test):
    clf = Pipeline([("scale", StandardScaler()),
                    ("svm", SVC(kernel="rbf", C=1.0, class_weight="balanced"))])
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    result = metrics(y_test, pred, CLASSES)
    result.update({"experiment": name, "classifier": "RBF-SVM", "C": 1.0,
                   "feature_dimensions": int(x_train.shape[1]),
                   "train_samples": int(len(y_train)), "test_samples": int(len(y_test)),
                   "seed": SEED, "backbone": "ResNet18 pretrained, frozen"})
    with open(OUT / f"{name.lower().replace(' ', '_').replace('+','plus')}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    np.savetxt(OUT / f"{name.lower().replace(' ', '_').replace('+','plus')}_predictions.csv",
               np.column_stack([y_test, pred]), delimiter=",", header="true_label_id,predicted_label_id", comments="", fmt="%d")
    return result


def main():
    seed_everything()
    tfm = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    train_ds = datasets.ImageFolder(DATA / "train", transform=tfm)
    test_ds = datasets.ImageFolder(DATA / "test", transform=tfm)
    if train_ds.classes != test_ds.classes:
        raise ValueError("Train/test class folder names differ")
    if train_ds.classes != CLASSES:
        raise ValueError(f"Unexpected class order: {train_ds.classes}")
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    model = ResNetFeatureExtractor().to(DEVICE).eval()
    print(f"Extracting ResNet18 features on {DEVICE}; train={len(train_ds)}, test={len(test_ds)}")
    c_tr, t_tr, y_tr = collect_features(train_loader, model)
    c_te, t_te, y_te = collect_features(test_loader, model)
    np.savez_compressed(OUT / "resnet18_features.npz", cnn_train=c_tr, topo_train=t_tr,
                        y_train=y_tr, cnn_test=c_te, topo_test=t_te, y_test=y_te,
                        class_names=np.asarray(CLASSES))
    results = [run_one("ResNet18 CNN Baseline", c_tr, c_te, y_tr, y_te),
               run_one("ResNet18 CNN + Intermediate PH", np.hstack([c_tr,t_tr]),
                       np.hstack([c_te,t_te]), y_tr, y_te)]
    with open(OUT / "resnet18_comparison.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["experiment", "feature_dimensions", "accuracy_percent", "balanced_accuracy_percent",
                  "macro_precision_percent", "macro_recall_percent", "macro_f1_percent",
                  "weighted_f1_percent", "correct_samples"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in results: w.writerow({k:r.get(k) for k in fields})
    print("\nResNet18 experiment pair complete")
    for r in results:
        print(f"{r['experiment']}: Accuracy={r['accuracy_percent']}%, Macro-F1={r['macro_f1_percent']}% ({r['correct_samples']})")
    print(f"Results saved to: {OUT}")

if __name__ == "__main__":
    main()
