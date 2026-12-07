"""
Evaluation metrics for EEG classification.

Provides accuracy, F1, balanced accuracy, and confusion matrix utilities.
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple, Union, List
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix as sklearn_confusion_matrix,
    precision_recall_fscore_support,
)


def to_numpy(tensor: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    """Convert tensor to numpy array."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor


def _prepare_preds(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    preds = to_numpy(predictions)
    targs = to_numpy(targets)
    if preds.ndim > 1:
        preds = preds.argmax(axis=-1)
    return preds, targs


def compute_accuracy(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray]
) -> float:
    """Compute classification accuracy."""
    preds, targs = _prepare_preds(predictions, targets)
    return accuracy_score(targs, preds)


def compute_f1(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    average: str = 'macro',
    zero_division: int = 0
) -> float:
    """Compute F1 score."""
    preds, targs = _prepare_preds(predictions, targets)
    return f1_score(targs, preds, average=average, zero_division=zero_division)


def compute_balanced_accuracy(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray]
) -> float:
    """Compute balanced accuracy (average recall per class)."""
    preds, targs = _prepare_preds(predictions, targets)
    return balanced_accuracy_score(targs, preds)


def compute_confusion_matrix(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    num_classes: Optional[int] = None,
    normalize: Optional[str] = None
) -> np.ndarray:
    """Compute confusion matrix."""
    preds, targs = _prepare_preds(predictions, targets)
    labels = list(range(num_classes)) if num_classes else None
    return sklearn_confusion_matrix(targs, preds, labels=labels, normalize=normalize)


def compute_per_class_metrics(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    class_names: Optional[List[str]] = None
) -> Dict[str, Dict[str, float]]:
    """Compute precision, recall, F1, and support per class."""
    preds, targs = _prepare_preds(predictions, targets)
    precision, recall, f1, support = precision_recall_fscore_support(
        targs, preds, zero_division=0
    )
    num_classes = len(precision)
    if class_names is None:
        class_names = [f"Class_{i}" for i in range(num_classes)]

    return {
        name: {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(support[i]),
        }
        for i, name in enumerate(class_names[:num_classes])
    }


def compute_all_metrics(
    predictions: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    class_names: Optional[List[str]] = None
) -> Dict[str, Union[float, np.ndarray, Dict]]:
    """Compute comprehensive evaluation metrics."""
    preds, targs = _prepare_preds(predictions, targets)
    return {
        'accuracy': compute_accuracy(preds, targs),
        'balanced_accuracy': compute_balanced_accuracy(preds, targs),
        'f1_macro': compute_f1(preds, targs, average='macro'),
        'f1_weighted': compute_f1(preds, targs, average='weighted'),
        'confusion_matrix': compute_confusion_matrix(preds, targs),
        'per_class': compute_per_class_metrics(preds, targs, class_names),
    }


class MetricTracker:
    """Track and aggregate metrics during training."""

    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names
        self.reset()

    def reset(self):
        """Reset all tracked predictions and targets."""
        self.predictions = []
        self.targets = []
        self.losses = []

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        loss: Optional[float] = None
    ):
        """Add batch predictions and targets."""
        self.predictions.append(to_numpy(predictions))
        self.targets.append(to_numpy(targets))
        if loss is not None:
            self.losses.append(loss)

    def compute(self) -> Dict[str, Union[float, np.ndarray, Dict]]:
        """Compute all metrics from accumulated predictions."""
        if not self.predictions:
            return {}

        predictions = np.concatenate(self.predictions, axis=0)
        targets = np.concatenate(self.targets, axis=0)
        metrics = compute_all_metrics(predictions, targets, self.class_names)
        if self.losses:
            metrics['loss'] = np.mean(self.losses)
        return metrics
