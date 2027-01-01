"""Classification metrics from a confusion matrix (NumPy only)."""
import numpy as np


def confusion_matrix(y_true, y_pred, n_classes):
    """Rows: the true class. Columns: the predicted class."""
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def scores(matrix):
    """Accuracy, and precision, recall and F1 averaged over classes (macro)."""
    hits = np.diag(matrix).astype(float)
    precision = hits / np.maximum(matrix.sum(0), 1)
    recall = hits / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"accuracy": float(hits.sum() / matrix.sum()),
            "precision": float(precision.mean()), "recall": float(recall.mean()),
            "macro-F1": float(f1.mean())}
