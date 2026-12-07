"""
Signal filtering utilities for EEG preprocessing.

Includes bandpass filtering, notch filtering, and ICA-based artifact removal.
"""

import numpy as np
from scipy import signal
from typing import Tuple, Optional


def bandpass_filter(
    data: np.ndarray,
    low_freq: float,
    high_freq: float,
    sampling_rate: int = 256,
    order: int = 4
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filter along the last axis."""
    nyquist = sampling_rate / 2
    low = max(low_freq / nyquist, 0.001)
    high = min(high_freq / nyquist, 0.999)
    if low >= high:
        raise ValueError(
            f"Invalid bandpass cutoffs after Nyquist normalization: low={low:.4f} >= high={high:.4f}"
        )

    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, data, axis=-1)


def notch_filter(
    data: np.ndarray,
    notch_freq: float = 60.0,
    sampling_rate: int = 256,
    quality_factor: float = 30.0
) -> np.ndarray:
    """Apply zero-phase notch filter to remove power line interference."""
    nyquist = sampling_rate / 2
    w0 = notch_freq / nyquist

    if w0 >= 1.0 or w0 <= 0.0:
        return data

    b, a = signal.iirnotch(w0, quality_factor)
    return signal.filtfilt(b, a, data, axis=-1)


def highpass_filter(
    data: np.ndarray,
    cutoff: float = 0.5,
    sampling_rate: int = 256,
    order: int = 4
) -> np.ndarray:
    """Apply zero-phase Butterworth highpass filter to remove DC offset and slow drifts."""
    nyquist = sampling_rate / 2
    normalized_cutoff = cutoff / nyquist
    if not (0.0 < normalized_cutoff < 1.0):
        raise ValueError(
            f"Highpass cutoff {cutoff} Hz must satisfy 0 < cutoff < {nyquist} Hz"
        )

    b, a = signal.butter(order, normalized_cutoff, btype='high')
    return signal.filtfilt(b, a, data, axis=-1)


def _fit_fastica(
    data: np.ndarray,
    n_components: Optional[int] = None,
    max_iter: int = 200,
    random_state: int = 42
):
    from sklearn.decomposition import FastICA

    if n_components is None:
        n_components = data.shape[0]
    ica = FastICA(
        n_components=n_components,
        max_iter=max_iter,
        random_state=random_state,
        whiten='unit-variance'
    )
    sources = ica.fit_transform(data.T)
    return ica, sources


def apply_ica(
    data: np.ndarray,
    n_components: Optional[int] = None,
    max_iter: int = 200,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply FastICA to decompose multi-channel EEG into independent components."""
    ica, sources = _fit_fastica(data, n_components=n_components, max_iter=max_iter, random_state=random_state)
    return sources.T, ica.mixing_


def remove_artifacts_ica(
    data: np.ndarray,
    artifact_components: list,
    n_components: Optional[int] = None,
    random_state: int = 42
) -> np.ndarray:
    """Remove artifacts by zeroing out specific ICA components and reconstructing."""
    ica, sources = _fit_fastica(data, n_components=n_components, random_state=random_state)
    for idx in artifact_components:
        if 0 <= idx < sources.shape[1]:
            sources[:, idx] = 0
    return ica.inverse_transform(sources).T


def zscore_normalize(data: np.ndarray, axis: int = -1) -> np.ndarray:
    """Z-score normalize EEG data along the given axis."""
    mean = np.mean(data, axis=axis, keepdims=True)
    std = np.std(data, axis=axis, keepdims=True)
    std = np.where(std == 0, 1, std)
    return (data - mean) / std


def resample(
    data: np.ndarray,
    original_rate: int,
    target_rate: int
) -> np.ndarray:
    """Resample EEG data to a different sampling rate along the last axis."""
    if original_rate == target_rate:
        return data

    new_n_samples = int(data.shape[-1] / original_rate * target_rate)
    return signal.resample(data, new_n_samples, axis=-1)
