"""07_dataset_preparation.py: Prepare training, validation, and testing partitions and data arrays."""
import numpy as np

def create_splits(features_dict, test_indices, train_indices):
    """Split feature dictionaries into isolated train and test partitions."""
    train_split = {}
    test_split = {}
    for key, arr in features_dict.items():
        train_split[key] = arr[train_indices]
        test_split[key] = arr[test_indices]
    return train_split, test_split

def build_dataloader(X, y, batch_size=16, shuffle=True):
    """Simple batch generator mimicking PyTorch DataLoader for feature matrices."""
    num_samples = len(X)
    indices = np.arange(num_samples)
    if shuffle:
        np.random.shuffle(indices)
    for start_idx in range(0, num_samples, batch_size):
        batch_idx = indices[start_idx:start_idx + batch_size]
        yield X[batch_idx], y[batch_idx]
