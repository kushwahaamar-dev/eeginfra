"""
Feature extraction utilities for EEG data.

Implements spectral features (PSD, coherence), band powers, and asymmetry metrics.
"""

import numpy as np
from scipy import signal
from typing import Dict, Tuple, Optional, List

from neuroformer.preprocessing.filters import bandpass_filter

# NumPy 2.0 renamed trapz to trapezoid, and later releases dropped the old name.
_trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


# Standard frequency bands for EEG analysis
FREQ_BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 100)
}


def compute_psd(
    data: np.ndarray,
    sampling_rate: int = 256,
    nperseg: Optional[int] = None,
    noverlap: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Power Spectral Density using Welch's method.
    
    Args:
        data: EEG data of shape (n_channels, n_samples) or (n_samples,)
        sampling_rate: Sampling rate in Hz
        nperseg: Length of each segment for Welch's method
        noverlap: Number of overlapping samples
        
    Returns:
        Tuple of (frequencies, psd) where:
            - frequencies: Array of frequency bins
            - psd: Power spectral density values
    """
    if nperseg is None:
        nperseg = max(1, min(256, data.shape[-1] // 4 or data.shape[-1]))
    if noverlap is None:
        noverlap = nperseg // 2

    return signal.welch(
        data, fs=sampling_rate, nperseg=nperseg, noverlap=noverlap, axis=-1
    )


def compute_band_powers(
    data: np.ndarray,
    sampling_rate: int = 256,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    relative: bool = False
) -> Dict[str, np.ndarray]:
    """
    Compute power in standard frequency bands.
    
    Args:
        data: EEG data of shape (n_channels, n_samples)
        sampling_rate: Sampling rate in Hz
        bands: Dictionary of band_name -> (low_freq, high_freq)
        relative: If True, compute relative (normalized) band powers
        
    Returns:
        Dictionary mapping band names to power values per channel
    """
    if bands is None:
        bands = FREQ_BANDS
    
    freqs, psd = compute_psd(data, sampling_rate)
    freq_resolution = freqs[1] - freqs[0]
    
    band_powers = {}
    total_power = _trapezoid(psd, dx=freq_resolution, axis=-1) if relative else None
    
    for band_name, (low, high) in bands.items():
        idx = np.where((freqs >= low) & (freqs <= high))[0]
        if len(idx) == 0:
            band_powers[band_name] = np.zeros(psd.shape[:-1])
        else:
            power = _trapezoid(psd[..., idx], dx=freq_resolution, axis=-1)
            if relative and total_power is not None:
                power = power / (total_power + 1e-10)
            band_powers[band_name] = power
    
    return band_powers


def compute_coherence(
    data: np.ndarray,
    sampling_rate: int = 256,
    nperseg: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute coherence between all electrode pairs.
    
    Coherence measures the linear relationship between two signals
    at each frequency. Values range from 0 to 1.
    
    Args:
        data: EEG data of shape (n_channels, n_samples)
        sampling_rate: Sampling rate in Hz
        nperseg: Segment length for spectral estimation
        
    Returns:
        Tuple of (frequencies, coherence_matrix) where:
            - frequencies: Array of frequency bins
            - coherence_matrix: Shape (n_channels, n_channels, n_freqs)
    """
    n_channels, n_samples = data.shape

    if nperseg is None:
        nperseg = max(1, min(256, n_samples // 4 or n_samples))
    else:
        nperseg = max(1, min(int(nperseg), n_samples))

    noverlap = nperseg // 2 if nperseg > 1 else 0
    step = max(1, nperseg - noverlap)

    freqs = np.fft.rfftfreq(nperseg, d=1.0 / sampling_rate)

    # Vectorized Welch cross-spectral density matching scipy.signal.coherence defaults
    # (Hann window, constant detrend, 50% overlap)
    segs = np.lib.stride_tricks.sliding_window_view(data, nperseg, axis=-1)[:, ::step, :]
    segs = segs - segs.mean(axis=-1, keepdims=True)
    window = signal.get_window("hann", nperseg, fftbins=True)
    # rfft over segment samples -> (C, K, F), then move F to axis 0 -> (F, C, K)
    X = np.fft.rfft(segs * window, axis=-1).transpose(2, 0, 1)

    # Batched Hermitian cross-spectral matrix: (F, C, C) via single BLAS zgemm
    Pxy = np.matmul(X, X.conj().transpose(0, 2, 1))
    Pxx = np.real(np.diagonal(Pxy, axis1=1, axis2=2))  # (F, C)
    denom = Pxx[:, :, None] * Pxx[:, None, :]

    coh_fcc = np.zeros_like(denom, dtype=np.float64)
    np.divide(np.abs(Pxy) ** 2, denom, out=coh_fcc, where=denom > 0)
    np.clip(coh_fcc, 0.0, 1.0, out=coh_fcc)

    # Ensure exact symmetry and unit self-coherence
    coherence_matrix = np.ascontiguousarray(coh_fcc.transpose(1, 2, 0))
    coherence_matrix = 0.5 * (coherence_matrix + coherence_matrix.transpose(1, 0, 2))
    diag_idx = np.arange(n_channels)
    coherence_matrix[diag_idx, diag_idx, :] = 1.0

    return freqs, coherence_matrix


def compute_band_coherence(
    data: np.ndarray,
    sampling_rate: int = 256,
    bands: Optional[Dict[str, Tuple[float, float]]] = None
) -> Dict[str, np.ndarray]:
    """
    Compute average coherence in each frequency band.
    
    Args:
        data: EEG data of shape (n_channels, n_samples)
        sampling_rate: Sampling rate in Hz
        bands: Dictionary of band_name -> (low_freq, high_freq)
        
    Returns:
        Dictionary mapping band names to coherence matrices (n_channels, n_channels)
    """
    if bands is None:
        bands = FREQ_BANDS
    
    freqs, coherence_matrix = compute_coherence(data, sampling_rate)
    
    band_coherence = {}
    for band_name, (low, high) in bands.items():
        idx = np.where((freqs >= low) & (freqs <= high))[0]
        if len(idx) == 0:
            band_coherence[band_name] = np.zeros(coherence_matrix.shape[:2])
        else:
            band_coherence[band_name] = np.mean(coherence_matrix[:, :, idx], axis=-1)
    
    return band_coherence


def _asymmetry_from_band_powers(
    band_powers: Dict[str, np.ndarray],
    electrode_pairs: List[Tuple[int, int]]
) -> Dict[str, np.ndarray]:
    asymmetry = {}
    for band_name, powers in band_powers.items():
        asym_values = [
            np.log(max(powers[right_idx], 1e-10)) - np.log(max(powers[left_idx], 1e-10))
            for left_idx, right_idx in electrode_pairs
            if left_idx < len(powers) and right_idx < len(powers)
        ]
        asymmetry[band_name] = np.array(asym_values) if asym_values else np.array([0.0])
    return asymmetry


def compute_asymmetry(
    data: np.ndarray,
    sampling_rate: int = 256,
    electrode_pairs: Optional[List[Tuple[int, int]]] = None
) -> Dict[str, np.ndarray]:
    """
    Compute hemispheric asymmetry metrics.

    Frontal alpha asymmetry is a biomarker associated with depression
    and other mood disorders.
    """
    if electrode_pairs is None:
        electrode_pairs = [(0, 1), (3, 5), (2, 6)]

    band_powers = compute_band_powers(data, sampling_rate)
    return _asymmetry_from_band_powers(band_powers, electrode_pairs)


def compute_differential_entropy(
    data: np.ndarray,
    sampling_rate: int = 256,
    bands: Optional[Dict[str, Tuple[float, float]]] = None
) -> Dict[str, np.ndarray]:
    """
    Compute Differential Entropy (DE) features for each band.
    
    DE is commonly used in EEG emotion recognition and is defined as:
    DE = 0.5 * log(2 * pi * e * variance)
    
    For band-limited signals, this approximates to:
    DE ≈ 0.5 * log(2 * pi * e * band_power)
    
    Args:
        data: EEG data of shape (n_channels, n_samples)
        sampling_rate: Sampling rate in Hz
        bands: Dictionary of band_name -> (low_freq, high_freq)
        
    Returns:
        Dictionary mapping band names to DE values per channel
    """
    if bands is None:
        bands = FREQ_BANDS
    
    de_features = {}
    
    for band_name, (low, high) in bands.items():
        # Filter to get band-limited signal
        filtered = bandpass_filter(data, low, high, sampling_rate)
        
        # Compute variance of filtered signal
        variance = np.var(filtered, axis=-1)
        variance = np.maximum(variance, 1e-10)  # Avoid log(0)
        
        # Differential entropy
        de = 0.5 * np.log(2 * np.pi * np.e * variance)
        de_features[band_name] = de
    
    return de_features


def extract_all_features(
    data: np.ndarray,
    sampling_rate: int = 256,
    bands: Optional[Dict[str, Tuple[float, float]]] = None
) -> np.ndarray:
    """
    Extract comprehensive feature vector from EEG data.
    
    Combines band powers, DE features, and asymmetry into single vector.
    
    Args:
        data: EEG data of shape (n_channels, n_samples)
        sampling_rate: Sampling rate in Hz
        bands: Frequency bands to extract
        
    Returns:
        Feature vector of shape (n_features,)
    """
    if bands is None:
        bands = FREQ_BANDS
    
    features = []
    
    # Compute PSD once and derive both relative band powers and raw alpha asymmetry
    freqs, psd = compute_psd(data, sampling_rate)
    freq_resolution = freqs[1] - freqs[0]
    total_power = _trapezoid(psd, dx=freq_resolution, axis=-1)

    raw_band_powers = {}
    for band_name, (low, high) in bands.items():
        idx = np.where((freqs >= low) & (freqs <= high))[0]
        if len(idx) == 0:
            raw_band_powers[band_name] = np.zeros(psd.shape[:-1])
        else:
            raw_band_powers[band_name] = _trapezoid(psd[..., idx], dx=freq_resolution, axis=-1)

    for band_name in sorted(bands.keys()):
        rel_power = raw_band_powers[band_name] / (total_power + 1e-10)
        features.extend(rel_power.flatten())

    # Differential entropy
    de_features = compute_differential_entropy(data, sampling_rate, bands)
    for band_name in sorted(bands.keys()):
        features.extend(de_features[band_name].flatten())

    # Alpha asymmetry (frontal) — reuse raw alpha power when present
    if "alpha" in raw_band_powers:
        asymmetry = _asymmetry_from_band_powers(
            {"alpha": raw_band_powers["alpha"]}, [(0, 1), (3, 5), (2, 6)]
        )
    else:
        asymmetry = compute_asymmetry(data, sampling_rate)
    features.extend(asymmetry.get("alpha", [0.0]))

    return np.array(features)
