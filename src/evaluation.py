"""Classification metrics; fixed labels ensure comparable confusion matrices."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def calculate_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(6), average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision_macro": float(precision), "recall_macro": float(recall), "f1_macro": float(f1), "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(6)).tolist()}
