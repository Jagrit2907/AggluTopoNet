# AggluTopoNet: Persistent Homology of Intermediate Deep Features for Agglutination-Based Blood Group Detection

**Author**: Jagrit Mittal 
**Institution**: Department of Electronics and Computer Engineering, Thapar Institute of Engineering and Technology  

---

## 1. Project Overview
AggluTopoNet is an automated computer-vision framework that integrates deep convolutional neural network (CNN) representations with multi-scale **Topological Data Analysis (Persistent Homology)** for eight-class ABO and Rhesus (Rh) blood group classification from slide hemagglutination images.

Conventional deep networks rely on Global Average Pooling (GAP), which often smooths away fine red blood cell clumping in the presence of liquid glare. AggluTopoNet solves this by extracting cubical persistent homology invariants ($H_0$ connected components and $H_1$ loops) across localized reaction wells (Anti-A, Anti-B, Anti-AB, Anti-D), with a reported accuracy increase on the packaged 18-image test split:

$$\text{CNN Baseline (MobileNetV3-Small)}: \mathbf{77.78\%} \quad \longrightarrow \quad \text{AggluTopoNet (CNN + Topo)}: \mathbf{83.33\%} \quad (+5.56\%)$$

---

## 2. Directory Structure

```
├── dataset/                                # 104 verified slide images across 8 blood groups
│   ├── train/                             # 86 training slide images (grouped split)
│   └── test/                              # 18 held-out test slide images
│
├── checkpoints/                            # Trained model weights and feature arrays
│   ├── agglutoponet_fused_model.joblib    # Trained regularized classifier checkpoint
│   └── extracted_features.npz             # Precomputed CNN and Topo feature arrays
│
├── results/                                # Benchmark tables and predictions
│   ├── abobti_final_model_comparison.csv  # Summary metrics table
│   └── abobti_test_predictions_detailed.csv# Per-sample predictions and audit
│
├── visualizations/                         # Generated comparison plots and diagrams
│   ├── fig1_expressive_architecture.png   # Full system architecture diagram
│   ├── fig6_controlled_comparison.png     # Performance comparison bar chart
│   ├── fig7_classwise_correction.png      # Class-wise sample rescue breakdown
│   ├── fig8_ablation_topological_weight.png # Ablation study on topological weight (w)
│   ├── confusion_matrix_comparison.png    # Side-by-side normalized confusion matrices
│   └── roi_inspection_5_images.png        # Slide reaction-well ROI calibration
│
├── 01_data_preprocessing.py               # Slide loading, cleaning, and MD5 deduplication
├── 02_data_analysis.py                    # Dataset statistics, image resolutions, class balance
├── 03_tokenization.py                     # 4 Reaction-well spatial ROI cropping and resizing
├── 04_knowledge_graph_construction.py     # 2D cubical complex sublevel filtration surface
├── 05_kg_embedding_training.py            # H0 and H1 persistent homology invariant descriptors
├── 06_kg_embedding_fusion.py              # Dual-manifold feature standardization and fusion
├── 07_dataset_preparation.py              # Group-aware train/test partition batch loaders
├── 08_nmt_model.py                        # Encoder, Decoder, and CrossAttention architecture
├── 09_model_training.py                   # Classification manifold fitting and checkpointing
├── 10_model_evaluation.py                 # Diagnostic metrics (Accuracy, Balanced Acc, F1)
├── 11_translation_inference.py            # End-to-end inference on a single input slide
├── 12_visualization.py                    # Bar charts, confusion matrices, and distribution plots
├── 13_config.py                           # Centralized configuration, hyperparams, and paths
├── 14_experiment_tracking.py              # Local JSON/CSV logging (with optional W&B hook)
├── main.py                                # Existing MobileNet/precomputed-feature orchestrator
├── 15_resnet_topology_experiments.py      # New ResNet18 baseline vs intermediate-PH pair
└── results/experiment_registry.csv       # Five-experiment status and provenance
└── requirements.txt                       # Python dependencies
```

---

## 3. How to Run

### Step 1: Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### Step 2: Reproduce the packaged Ridge pipeline
```bash
python main.py
```

The packaged `main.py` run performs the following operations:
1. Loads and exact-hash deduplicates the 104 images in the supplied train/test folders.
2. Computes image-resolution and class-distribution summaries.
3. Extracts the four reaction-well crops for a sample slide.
4. Loads the already-computed 576-D CNN and 44-D topological features from `checkpoints/extracted_features.npz`.
5. Fits the CNN-only and fused Ridge classifiers, using training-only scaling, and evaluates them on the packaged 18-image test set.
6. Saves the model checkpoint, metrics, class-distribution plot, metric plot, confusion-matrix plot, embedding plot, and experiment-tracking summary.

**Reproducibility note:** `main.py` loads precomputed feature arrays. It does not regenerate the CNN or persistent-homology features from raw images. The optional raw-image sample-inference step requires GUDHI and locally available pretrained MobileNetV3 weights. To run the classifier reproduction and skip that optional inference step, use:

```bash
python main.py --skip-sample-inference
```

To run the main pipeline and then all ten classifiers:

```bash
python main.py --skip-sample-inference --compare-classifiers
```

---

## 4. Experimental Results Summary

| Model Configuration | Feature Dimensions | Accuracy (%) | Balanced Acc (%) | Macro-F1 (%) | Correct Samples |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Majority Baseline** | — | 33.33% | 12.50% | 6.25% | 6 / 18 |
| **Topology-Only (4 ROIs)** | 44 | 44.44% | 36.46% | 34.17% | 8 / 18 |
| **CNN Baseline (MobileNetV3)** | 576 | 77.78% | 87.50% | 84.38% | 14 / 18 |
| **AggluTopoNet (CNN + Topo)** | **620** | **83.33%** | **90.62%** | **90.00%** | **15 / 18** |
| **Performance Gain** | **+44** | **+5.56%** | **+3.12%** | **+5.62%** | **+1 sample** |


---

## 5. Additional comparative experiments (ResNet18 pair)

The project now includes `15_resnet_topology_experiments.py`, which adds a second CNN-backbone comparison without overwriting the existing MobileNet/precomputed-feature pipeline:

1. **ResNet18 CNN baseline:** frozen pretrained ResNet18 pooled embedding (512-D) + StandardScaler + RBF-SVM.
2. **ResNet18 CNN + intermediate topology:** the same 512-D embedding concatenated with Betti-curve samples and persistence entropy/statistics computed from the channel-averaged ResNet18 `layer3` feature map, then StandardScaler + RBF-SVM.

Both new runs use the packaged `dataset/train` and `dataset/test` folders, fixed `C=1.0`, class-weighted SVM, and seed 42. The test set is used only for final evaluation. The script saves feature arrays, per-experiment JSON metrics, predictions, and a comparison CSV under `outputs/resnet18_experiments/`. The pretrained ResNet18 weights may need to download on the first run.

Run it separately:

```bash
python 15_resnet_topology_experiments.py
```

### Five-experiment comparison plan and provenance

`results/experiment_registry.csv` tracks the requested five configurations. The classical baseline and the MobileNet CNN / MobileNet CNN+Betti+entropy results are transcribed as separate report experiments; they are not rerun by the new script. The two ResNet18 rows are implementation-added and remain **pending** until the user runs the script. Do not treat blank metrics as zero or report unexecuted results as findings. These experiments use different backbones and/or model-selection procedures, so comparisons should be described with their provenance rather than presented as one perfectly controlled ablation.

---


## 6. Runnable experiment scripts

The following scripts independently extract features from the packaged 86/18 train/test image split, fit their classifiers on the training set, and save predictions plus metrics under `outputs/`. They do not fine-tune CNN weights and do not use epochs. Pretrained weights are downloaded by torchvision on first use if not cached.

| Script | Experiments | Classifier |
|---|---|---|
| `16_classical_hog_hsv.py` | HOG + HSV classical baseline | StandardScaler + class-weighted RBF-SVM (`C=1`) |
| `17_mobilenetv3_betti_experiments.py` | MobileNetV3-Small CNN-only; CNN + Betti curves + persistence entropy | StandardScaler + class-weighted RBF-SVM (`C=10`) |
| `15_resnet_topology_experiments.py` | ResNet18 CNN-only; CNN + intermediate PH | StandardScaler + class-weighted RBF-SVM (`C=1`) |

Run each separately from the project directory:

```powershell
python 16_classical_hog_hsv.py
python 17_mobilenetv3_betti_experiments.py
python 15_resnet_topology_experiments.py
```


## 7. Reproducibility and audit notes (updated)

- The packaged dataset contains 86 training and 18 test images (104 total). An exact-byte MD5 audit of the packaged image files found no duplicate hashes and no exact duplicate crossing the train/test boundary. This does **not** rule out near-duplicates or repeated donors.
- `13_config.py` now points to the dataset included in this project (`dataset/`).
- `main.py` now loads the included feature artifact at `checkpoints/extracted_features.npz`; the previous path referenced a directory/file not present in this ZIP.
- The run saves `outputs/test_predictions_reproduced.csv` and `outputs/reproduced_metrics.json`.
- The packaged features are precomputed. Running `main.py` reproduces classifier fitting and evaluation from those arrays; it does **not** regenerate the CNN and topological features from raw images. The original feature-generation provenance therefore remains a limitation.
- The saved 18-image predictions reproduce the reported 14/18 CNN and 15/18 fused correct classifications when the packaged arrays are standardized on the training partition and fitted with RidgeClassifier(alpha=10).
- The topology weight is configured as 3.0. The ZIP does not include a validation record proving that this value was selected without consulting the test set. Treat it as a reported configuration, not as a verified validation-selected hyperparameter.
- No donor-level identifiers are supplied in the packaged split. The split should be described as an image split; donor-level independence has not been established.
- The project retains the existing image-level grayscale persistent-homology implementation as requested. It has not been changed to compute PH on intermediate CNN feature maps.

### Run

From this directory:

```bash
python -m pip install -r requirements.txt
python main.py
```

The pretrained MobileNetV3 inference step may require internet access if its weights are not already cached. The classifier reproduction from the included `.npz` feature artifact does not require re-extracting those features.

## 10. Ten-classifier comparison (new)

The project includes `18_classifier_comparison.py` to compare the following classifiers on the same saved 86/18 feature split:

1. Decision Tree
2. Ridge Classifier (`alpha=10`)
3. Linear Discriminant Analysis (LDA)
4. Logistic Regression
5. RBF SVM
6. K-Nearest Neighbours (KNN)
7. Extra Trees
8. Linear SVM
9. Random Forest
10. Gaussian Naive Bayes

### Run the comparison

From the `AggluTopoNet_Project` folder:

```bash
python 18_classifier_comparison.py
```

To display the charts after saving them:

```bash
python 18_classifier_comparison.py --show-plots
```

You can also run the normal project pipeline first and then the classifier comparison:

```bash
python main.py --compare-classifiers
```

### Outputs

The script creates `outputs/classifier_comparison/` and writes:

- `classifier_comparison_summary.csv` — one row per classifier with training-only CV and held-out test metrics.
- `cv_fold_metrics.csv` — individual fold scores for each classifier.
- `test_predictions_all_classifiers.csv` — per-image predictions for all ten classifiers.
- `per_class_test_metrics.csv` — class-wise precision, recall, F1 and support.
- `classifier_test_metrics_comparison.png` — code-generated grouped comparison of test accuracy, balanced accuracy and Macro-F1.
- `classifier_cv_macro_f1_comparison.png` — code-generated comparison of mean training-only CV Macro-F1 with fold standard-deviation error bars.
- `run_metadata.json` — split sizes, feature dimensions, settings and methodological notes.

### Evaluation procedure and interpretation

The script uses the supplied precomputed CNN (576-D) and topological (44-D) feature blocks. It fits a separate `StandardScaler` to each feature block **inside each training fold**, applies the configured topological weight (default `3.0`), and concatenates the two blocks. The same preprocessing is refitted on the full training partition before each final test evaluation. This prevents the validation folds or held-out test set from influencing scaler fitting.

The default is 3-fold stratified cross-validation on the 86 training samples, followed by evaluation on the existing 18-sample test set. The script does not create a new validation partition and does not regenerate CNN or PH features. The test scores are descriptive: all ten classifiers are evaluated on the same small test set, so use training-only CV as the primary signal for model selection and avoid claiming that a small test-set difference proves general superiority. With 18 test images, one changed prediction moves accuracy by 5.56 percentage points; class-wise scores for classes represented by a single test image are especially unstable.

