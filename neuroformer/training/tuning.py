"""
Hyperparameter tuning utilities for NeuroFormer.

Provides grid search, random search, and Bayesian optimization
for finding optimal model configurations.
"""

import json
import itertools
import random
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field, asdict

import numpy as np

from neuroformer.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TrialResult:
    """Result from a single hyperparameter trial."""
    params: Dict[str, Any]
    metrics: Dict[str, float]
    duration_seconds: float
    trial_id: int

    @property
    def score(self) -> float:
        return self.metrics.get('val_accuracy', self.metrics.get('val_loss', 0))


@dataclass
class SearchSpace:
    """Define hyperparameter search space."""

    d_model: List[int] = field(default_factory=lambda: [128, 256, 512])
    n_heads: List[int] = field(default_factory=lambda: [4, 8])
    n_transformer_layers: List[int] = field(default_factory=lambda: [2, 4, 6])
    n_gnn_layers: List[int] = field(default_factory=lambda: [2, 3, 4])
    dropout: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3])

    learning_rate: List[float] = field(default_factory=lambda: [1e-4, 3e-4, 1e-3])
    batch_size: List[int] = field(default_factory=lambda: [16, 32, 64])
    weight_decay: List[float] = field(default_factory=lambda: [1e-5, 1e-4, 1e-3])
    warmup_epochs: List[int] = field(default_factory=lambda: [5, 10])

    def to_dict(self) -> Dict[str, List]:
        """Convert to dictionary."""
        return asdict(self)

    def total_combinations(self) -> int:
        """Total number of hyperparameter combinations."""
        total = 1
        for vals in self.to_dict().values():
            total *= len(vals)
        return total


class _BaseSearcher:
    """Shared trial execution, best-tracking, validation, and persistence."""

    _results_filename = 'search_results.json'

    def __init__(
        self,
        search_space: Dict[str, List],
        train_fn: Callable,
        monitor: str = 'val_accuracy',
        mode: str = 'max',
        save_dir: Optional[str] = None
    ):
        self.search_space = search_space
        self.train_fn = train_fn
        self.monitor = monitor
        self.mode = mode
        self.save_dir = Path(save_dir) if save_dir else None
        self.results: List[TrialResult] = []
        self.best_result: Optional[TrialResult] = None

    @staticmethod
    def _validate_params(params: Dict) -> bool:
        d_model = params.get('d_model', 256)
        n_heads = params.get('n_heads', 8)
        return n_heads > 0 and d_model % n_heads == 0

    def _run_trial(self, trial_id: int, total: int, params: Dict[str, Any]) -> Optional[TrialResult]:
        logger.info(f"Trial {trial_id + 1}/{total}: {params}")
        start = time.time()
        try:
            metrics = self.train_fn(params)
        except Exception as e:
            logger.warning(f"Trial {trial_id + 1} failed: {e}")
            return None

        result = TrialResult(
            params=params,
            metrics=metrics,
            duration_seconds=time.time() - start,
            trial_id=trial_id
        )
        self.results.append(result)

        score = metrics.get(self.monitor, 0)
        if self.best_result is None or (
            (self.mode == 'max' and score > self.best_result.metrics.get(self.monitor, 0)) or
            (self.mode == 'min' and score < self.best_result.metrics.get(self.monitor, float('inf')))
        ):
            self.best_result = result
            logger.info(f"New best! {self.monitor}={score:.4f}")
        return result

    def _save_results(self):
        self.save_dir.mkdir(parents=True, exist_ok=True)
        results_data = [
            {
                'trial_id': r.trial_id,
                'params': r.params,
                'metrics': r.metrics,
                'duration': r.duration_seconds
            }
            for r in self.results
        ]
        with open(self.save_dir / self._results_filename, 'w') as f:
            json.dump(results_data, f, indent=2)


class GridSearch(_BaseSearcher):
    """Exhaustive grid search over hyperparameter space."""

    _results_filename = 'grid_search_results.json'

    def run(self, max_trials: Optional[int] = None) -> Optional[TrialResult]:
        """Run grid search."""
        keys = list(self.search_space.keys())
        combinations = list(itertools.product(*self.search_space.values()))
        if max_trials and max_trials < len(combinations):
            # a prefix of the product only varies the trailing parameters
            picked = sorted(random.Random(0).sample(range(len(combinations)), max_trials))
            combinations = [combinations[i] for i in picked]

        total = len(combinations)
        logger.info(f"Grid Search: {total} combinations")

        for trial_id, combo in enumerate(combinations):
            params = dict(zip(keys, combo))
            if self._validate_params(params):
                self._run_trial(trial_id, total, params)

        if self.save_dir:
            self._save_results()
        return self.best_result


class RandomSearch(_BaseSearcher):
    """Random search over hyperparameter space."""

    _results_filename = 'random_search_results.json'

    def __init__(
        self,
        search_space: Dict[str, List],
        train_fn: Callable,
        n_trials: int = 20,
        monitor: str = 'val_accuracy',
        mode: str = 'max',
        seed: int = 42,
        save_dir: Optional[str] = None
    ):
        super().__init__(search_space, train_fn, monitor=monitor, mode=mode, save_dir=save_dir)
        self.n_trials = n_trials
        self.rng = random.Random(seed)

    def _sample_params(self) -> Dict[str, Any]:
        return {key: self.rng.choice(values) for key, values in self.search_space.items()}

    def run(self) -> Optional[TrialResult]:
        """Run random search."""
        logger.info(f"Random Search: {self.n_trials} trials")
        for trial_id in range(self.n_trials):
            params = self._sample_params()
            for _ in range(100):
                if self._validate_params(params):
                    break
                params = self._sample_params()
            self._run_trial(trial_id, self.n_trials, params)

        if self.save_dir:
            self._save_results()
        return self.best_result


class BayesianOptimizer(_BaseSearcher):
    """Simple Bayesian-inspired optimization using surrogate scoring."""

    _results_filename = 'bayesian_results.json'

    def __init__(
        self,
        search_space: Dict[str, List],
        train_fn: Callable,
        n_trials: int = 30,
        n_initial: int = 5,
        monitor: str = 'val_accuracy',
        mode: str = 'max',
        exploration_rate: float = 0.3,
        seed: int = 42,
        save_dir: Optional[str] = None
    ):
        super().__init__(search_space, train_fn, monitor=monitor, mode=mode, save_dir=save_dir)
        self.n_trials = n_trials
        self.n_initial = n_initial
        self.exploration_rate = exploration_rate
        self.rng = random.Random(seed)
        self._param_scores: Dict[str, Dict[Any, List[float]]] = {
            key: {v: [] for v in values}
            for key, values in search_space.items()
        }

    def _sample_initial(self) -> Dict[str, Any]:
        return {key: self.rng.choice(values) for key, values in self.search_space.items()}

    def _sample_informed(self) -> Dict[str, Any]:
        params = {}
        default_unseen = float('inf') if self.mode == 'max' else float('-inf')
        for key, values in self.search_space.items():
            if self.rng.random() < self.exploration_rate:
                params[key] = self.rng.choice(values)
            else:
                scores = self._param_scores[key]
                avg_scores = {
                    v: (np.mean(scores[v]) if scores[v] else default_unseen)
                    for v in values
                }
                params[key] = (
                    max(avg_scores, key=avg_scores.get)
                    if self.mode == 'max'
                    else min(avg_scores, key=avg_scores.get)
                )
        return params

    def _update_scores(self, params: Dict, score: float):
        for key, value in params.items():
            if key in self._param_scores:
                self._param_scores[key][value].append(score)

    def run(self) -> Optional[TrialResult]:
        """Run Bayesian optimization."""
        logger.info(f"Bayesian Optimization: {self.n_trials} trials ({self.n_initial} initial)")

        for trial_id in range(self.n_trials):
            params = self._sample_initial() if trial_id < self.n_initial else self._sample_informed()
            if not self._validate_params(params):
                d_model = params.get('d_model', 256)
                valid_heads = [h for h in self.search_space.get('n_heads', [8]) if h > 0 and d_model % h == 0]
                if not valid_heads:
                    continue
                params['n_heads'] = self.rng.choice(valid_heads)

            result = self._run_trial(trial_id, self.n_trials, params)
            if result is not None:
                self._update_scores(params, result.metrics.get(self.monitor, 0))

        if self.save_dir:
            self._save_results()
        return self.best_result

    def get_param_importance(self) -> Dict[str, float]:
        """Estimate parameter importance based on score variance."""
        importance = {}
        for key in self.search_space:
            value_means = [
                np.mean(scores) for scores in self._param_scores[key].values() if scores
            ]
            importance[key] = float(np.std(value_means)) if len(value_means) >= 2 else 0.0

        total = sum(importance.values()) or 1
        importance = {k: v / total for k, v in importance.items()}
        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))


def quick_tune(
    train_fn: Callable,
    search_space: Optional[Dict[str, List]] = None,
    method: str = 'random',
    n_trials: int = 20,
    monitor: str = 'val_accuracy',
    save_dir: Optional[str] = None
) -> Optional[TrialResult]:
    """Quick hyperparameter tuning wrapper."""
    if search_space is None:
        search_space = SearchSpace().to_dict()

    if method == 'grid':
        return GridSearch(search_space, train_fn, monitor=monitor, save_dir=save_dir).run(max_trials=n_trials)
    elif method == 'random':
        return RandomSearch(search_space, train_fn, n_trials=n_trials, monitor=monitor, save_dir=save_dir).run()
    elif method == 'bayesian':
        return BayesianOptimizer(search_space, train_fn, n_trials=n_trials, monitor=monitor, save_dir=save_dir).run()
    raise ValueError(f"Unknown method: {method}. Use 'grid', 'random', or 'bayesian'")
