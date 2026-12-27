# AggluTopoNet: Persistent Homology of Intermediate Deep Features for Agglutination-Based Blood Group Detection

## About the Project

AggluTopoNet is an experimental machine learning project for blood group classification using blood typing slide images.

It combines **Deep Learning** and **Persistent Homology** to extract visual and topological features from blood typing images and classify them into eight blood group categories.

## How It Works

The project follows five main steps:

1. **Image Preprocessing:** Extracts four reaction wells (Anti-A, Anti-B, Anti-AB and Anti-D) from blood typing images.
2. **CNN Feature Extraction:** Uses pretrained MobileNetV3-Small to extract 576 visual features.
3. **Persistent Homology:** Extracts 44 topological features from the reaction wells.
4. **Feature Fusion:** Combines both feature sets into a 620-dimensional representation.
5. **Classification:** Uses a Decision Tree classifier to predict the blood group.

*Note: The primary implementation applies Persistent Homology to grayscale reaction-well images. Experiments involving CNN feature-map topology are maintained separately.*

## Dataset

The project uses a subset of the **ABO-BTI Blood Typing Image Dataset**.

| Detail | Value |
|---|---|
| Total images used | 104 |
| Training images | 86 |
| Testing images | 18 |
| Number of classes | 8 |
| Classification | A+, A−, B+, B−, AB+, AB−, O+, O− |

Dataset source: [ABO-BTI Dataset](https://doi.org/10.5281/zenodo.16971046)

License: CC BY 4.0. Please credit the original dataset creators when using the data.

## Results

Comparison between CNN-only and CNN + Persistent Homology features:

| Metric | CNN Only | AggluTopoNet |
|---|---:|---:|
| Accuracy | 88.89% | **94.44%** |
| Macro F1-Score | 82.97% | **97.25%** |
| Correct Predictions | 16/18 | **17/18** |

The fused model achieved better results on the selected test set.

*Note: These are preliminary results from a small test set and require further validation.*

## Technologies Used

- Python
- PyTorch
- Torchvision
- Scikit-learn
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Persistent Homology
- Joblib

## Project Structure

```text
AggluTopoNet/
│
├── checkpoints/       # Trained models and extracted features
├── dataset/           # Training and testing images
├── outputs/           # Experiment outputs and metrics
├── results/           # Evaluation results
├── visualizations/    # Graphs and figures
│
├── main.py            # Main execution script
├── requirements.txt   # Project dependencies
├── README.md
│
└── 01_data_preprocessing.py
    ...
    18_classifier_comparison.py
```

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/Jagrit2907/AggluTopoNet.git
cd AggluTopoNet
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the project**

```bash
python main.py
```

*Note: The current primary pipeline uses precomputed features stored in `checkpoints/extracted_features.npz`.*

## Future Improvements

- Apply Persistent Homology directly to intermediate CNN feature maps.
- Test on larger and independent datasets.
- Improve model generalization.
- Explore additional feature extraction and fusion techniques.

## Disclaimer

This is an experimental academic research project. It is not intended for clinical diagnosis or as a replacement for standard laboratory blood typing procedures.

## Author

**Jagrit Mittal**

Thapar Institute of Engineering & Technology

GitHub: [@Jagrit2907](https://github.com/Jagrit2907)

