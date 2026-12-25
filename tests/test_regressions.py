"""
Regression tests for sampler, cross-validation, tuning and ensemble fixes.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from neuroformer.data.samplers import BalancedBatchSampler
from neuroformer.inference.predictor import Predictor
from neuroformer.models.ensemble import SnapshotEnsemble, WeightedEnsemble
from neuroformer.training.cross_validation import StratifiedSubjectKFold
from neuroformer.training.tuning import GridSearch


def test_stratified_subject_kfold_has_no_empty_folds():
    n_classes, per_class = 7, 3
    subject_ids = np.repeat(np.arange(n_classes * per_class), 2)
    labels = np.repeat(np.repeat(np.arange(n_classes), per_class), 2)
    sizes = [len(np.unique(subject_ids[test])) for _, test in StratifiedSubjectKFold(5).split(subject_ids, labels)]
    assert min(sizes) >= 4 and max(sizes) <= 5


def test_grid_search_cap_varies_leading_parameters(tmp_path):
    seen = []

    def train_fn(params):
        seen.append(params)
        return {'val_accuracy': 0.5}

    space = {'d_model': [64, 128, 256], 'n_heads': [1, 2, 4], 'lr': [1e-3, 1e-4, 1e-5]}
    GridSearch(space, train_fn).run(max_trials=9)
    assert len(seen) == 9
    assert len({p['d_model'] for p in seen}) > 1


def test_balanced_sampler_rejects_batch_smaller_than_classes():
    with pytest.raises(ValueError):
        BalancedBatchSampler(np.arange(7).repeat(3), batch_size=4)


def test_weighted_ensemble_rejects_unknown_strategy():
    with pytest.raises(ValueError):
        WeightedEnsemble([nn.Linear(2, 2)], strategy='stacking')


def test_snapshot_lr_schedule_with_fewer_epochs_than_cycles(tmp_path):
    ens = SnapshotEnsemble(nn.Linear(2, 2), n_cycles=5, save_dir=str(tmp_path))
    assert len(ens.get_lr_schedule(0.1, 3)) == 3


def test_fp16_predictor_on_cpu_keeps_input_float32():
    model = nn.Linear(19, 7)
    predictor = Predictor(model, device='cpu', precision='fp16')
    assert predictor._prepare_input(np.zeros((5, 19), dtype=np.float32)).dtype == torch.float32
