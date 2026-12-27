"""09_model_training.py: Train models, optimize hyperparameters, validate, and checkpoint representations."""
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

def train_epoch(model, X_train, y_train):
    """Fit the classification manifold on training partition."""
    model.fit(X_train, y_train)
    preds = model.predict(X_train)
    acc = accuracy_score(y_train, preds)
    return acc

def validate_epoch(model, X_val, y_val):
    """Evaluate performance on validation/test partition."""
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    bal_acc = balanced_accuracy_score(y_val, preds)
    p, r, f1, _ = precision_recall_fscore_support(y_val, preds, average='macro', zero_division=0)
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f1,
        "predictions": preds
    }

def save_checkpoint(model, filepath):
    """Save model checkpoint to disk."""
    import joblib
    joblib.dump(model, filepath)
    print(f"[Training] Model checkpoint saved to {filepath}")
