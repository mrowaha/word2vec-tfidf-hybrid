import numpy as np

def normalize_rows(X: np.ndarray) -> np.ndarray:
    """
    Normalize each row vector in a 2D array to unit length.
    Useful for batch cosine similarity: each row becomes x / ||x||.
    """
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0  # avoid divide-by-zero
    return X / norms


def normalize_vec(v: np.ndarray) -> np.ndarray:
    """
    Normalize a single vector to unit length.
    """
    n = np.linalg.norm(v)
    return v / (n if n != 0.0 else 1.0)

def z_normalize(X: np.ndarray) -> np.ndarray:
    mean, std = np.mean(X), np.std(X)
    if std == 0:
        return np.ones_like(X)
    z = (X - mean) / std
    return 1 / (1 + np.exp(-z))
