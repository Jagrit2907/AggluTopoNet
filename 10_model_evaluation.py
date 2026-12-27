"""10_model_evaluation.py: Evaluate classification performance using standard diagnostic metrics."""
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix
import pandas as pd
import numpy as np

def calculate_bleu(y_true, y_pred):
    """Compute overall accuracy (analogous to primary translation score BLEU)."""
    return float(accuracy_score(y_true, y_pred))

def calculate_chrf(y_true, y_pred):
    """Compute balanced accuracy (analogous to character-level coverage chrF)."""
    return float(balanced_accuracy_score(y_true, y_pred))

def calculate_meteor(y_true, y_pred):
    """Compute Macro-F1 score (analogous to semantic alignment METEOR)."""
    return float(precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)[2])

def calculate_wer(y_true, y_pred):
    """Compute error rate = 1.0 - Accuracy (analogous to Word Error Rate WER)."""
    return float(1.0 - accuracy_score(y_true, y_pred))

def evaluate_all_metrics(y_true, y_pred, classes):
    """Compile comprehensive classification evaluation report."""
    acc = calculate_bleu(y_true, y_pred)
    bal = calculate_chrf(y_true, y_pred)
    f1 = calculate_meteor(y_true, y_pred)
    err = calculate_wer(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    
    return {
        "Accuracy (%)": round(acc * 100, 2),
        "Balanced_Accuracy (%)": round(bal * 100, 2),
        "Macro_F1 (%)": round(f1 * 100, 2),
        "Error_Rate (%)": round(err * 100, 2),
        "Correct_Samples": f"{int(round(acc * len(y_true)))}/{len(y_true)}",
        "Confusion_Matrix": cm
    }
