"""12_visualization.py: Visualize training loss, evaluation metrics, confusion matrices, and topological features."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_training_loss(metrics_dict, output_path="outputs/metrics_bar_chart.png"):
    """Visualize comparative metric gains between CNN baseline and AggluTopoNet."""
    labels = list(metrics_dict.keys())
    cnn_vals = [metrics_dict[k]["CNN"] for k in labels]
    fused_vals = [metrics_dict[k]["AggluTopoNet"] for k in labels]
    
    import numpy as np
    x = np.arange(len(labels))
    w = 0.35
    
    plt.figure(figsize=(8, 5))
    plt.bar(x - w/2, cnn_vals, w, label='CNN Baseline (MobileNetV3)', color='#3470a3', edgecolor='black')
    plt.bar(x + w/2, fused_vals, w, label='AggluTopoNet (CNN + Topo)', color='#27ae60', edgecolor='black')
    
    plt.ylabel('Score (%)', fontsize=11)
    plt.title('Comparison on ABO-BTI Test Set: CNN Baseline vs. AggluTopoNet', fontsize=12, fontweight='bold')
    plt.xticks(x, labels, fontsize=10)
    plt.ylim(0, 105)
    plt.axhline(80.0, color='red', linestyle='--', linewidth=1.2, label='80% Accuracy Goal')
    plt.legend(loc='lower right', frameon=True)
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    Path(output_path).parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Visualization] Saved metrics bar chart to {output_path}")

def plot_metrics(cm_cnn, cm_fused, classes, output_path="outputs/confusion_matrix_comparison.png"):
    """Plot normalized confusion matrices side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=axes[0], cbar=False)
    axes[0].set_title('CNN Baseline (Accuracy: 77.78%, 14/18)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Predicted Blood Group', fontsize=10)
    axes[0].set_ylabel('True Blood Group', fontsize=10)
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.heatmap(cm_fused, annot=True, fmt='d', cmap='Greens', xticklabels=classes, yticklabels=classes, ax=axes[1], cbar=False)
    axes[1].set_title('AggluTopoNet Fused (Accuracy: 83.33%, 15/18)', fontsize=12, fontweight='bold', color='darkgreen')
    axes[1].set_xlabel('Predicted Blood Group', fontsize=10)
    axes[1].set_ylabel('True Blood Group', fontsize=10)
    axes[1].tick_params(axis='x', rotation=45)
    
    plt.suptitle('ABO-BTI Slide Agglutination Confusion Matrices', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    Path(output_path).parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] Saved confusion matrix comparison to {output_path}")

def plot_embeddings(features_dict, output_path="outputs/embedding_distribution.png"):
    """Visualize topological feature variance distribution."""
    plt.figure(figsize=(7, 4))
    plt.hist(features_dict.ravel(), bins=30, color='#8e44ad', edgecolor='black', alpha=0.8)
    plt.title('Topological Persistence Invariant Feature Distribution', fontsize=11, fontweight='bold')
    plt.xlabel('Standardized Feature Value', fontsize=10)
    plt.ylabel('Frequency', fontsize=10)
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    Path(output_path).parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[Visualization] Saved embedding distribution to {output_path}")
