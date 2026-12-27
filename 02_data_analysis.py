"""02_data_analysis.py: Analyze corpus statistics, image dimensions, class distributions, and data variance."""
from collections import Counter
from PIL import Image
import numpy as np

def sentence_statistics(records):
    """Analyze image dimensions, channels, and file sizes (analogous to sentence length statistics)."""
    dimensions = []
    for r in records:
        with Image.open(r["path"]) as img:
            dimensions.append(img.size) # (width, height)
    widths, heights = zip(*dimensions)
    stats = {
        "count": len(records),
        "mean_width": float(np.mean(widths)),
        "mean_height": float(np.mean(heights)),
        "min_width": int(np.min(widths)),
        "max_width": int(np.max(widths))
    }
    print(f"[Data Analysis] Image Resolution Stats: {stats}")
    return stats

def vocabulary_analysis(records):
    """Analyze class frequency distribution and label balance (analogous to vocabulary distribution)."""
    counts = Counter(r["class_name"] for r in records)
    total = len(records)
    distribution = {k: {"count": v, "percentage": round(v / total * 100, 2)} for k, v in counts.items()}
    print("[Data Analysis] Class Distribution:")
    for k, v in distribution.items():
        print(f"  {k:<15}: {v['count']} samples ({v['percentage']}%)")
    return distribution

def plot_length_distribution(records, output_plot_path="outputs/class_distribution.png"):
    """Plot distribution of images per blood group class."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    
    counts = Counter(r["class_name"] for r in records)
    classes = sorted(counts.keys())
    vals = [counts[c] for c in classes]
    
    plt.figure(figsize=(9, 4.5))
    bars = plt.bar(classes, vals, color='#3470a3', edgecolor='black')
    plt.title('ABO-BTI Cleaned Dataset: Class Sample Distribution', fontsize=12, fontweight='bold')
    plt.xlabel('Blood Group Class', fontsize=10)
    plt.ylabel('Number of Unique Images', fontsize=10)
    plt.xticks(rotation=30, ha='right')
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    
    for b in bars:
        h = b.get_height()
        plt.annotate(f'{h}', xy=(b.get_x() + b.get_width()/2, h), xytext=(0, 2),
                     textcoords='offset points', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    Path(output_plot_path).parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(output_plot_path, dpi=300)
    plt.close()
    print(f"[Data Analysis] Saved distribution plot to {output_plot_path}")
