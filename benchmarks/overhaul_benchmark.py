#!/usr/bin/env python3
"""Repeatable micro-benchmark suite for NeuroFormer hot paths.

Measures median, IQR, min, max over repeated runs with warmup.
"""

import statistics
import time
import numpy as np
import torch

from neuroformer.preprocessing.features import (
    compute_psd,
    compute_coherence,
    compute_band_coherence,
    extract_all_features,
)
from neuroformer.preprocessing.filters import bandpass_filter, resample
from neuroformer.models.gnn_layers import build_distance_adjacency
from neuroformer.models.neuroformer import NeuroFormer


def bench(name, fn, n_warmup=3, n_runs=15):
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    med = statistics.median(times_ms)
    q1 = times_ms[len(times_ms) // 4]
    q3 = times_ms[(3 * len(times_ms)) // 4]
    iqr = q3 - q1
    print(
        f"{name:<42} | runs={n_runs:2d} | median={med:8.3f} ms "
        f"| IQR={iqr:7.3f} ms | min={times_ms[0]:8.3f} ms"
    )
    return {"name": name, "runs": n_runs, "median_ms": med, "iqr_ms": iqr, "min_ms": times_ms[0]}


def main():
    rng = np.random.default_rng(42)
    eeg_19 = rng.standard_normal((19, 1024))
    eeg_32 = rng.standard_normal((32, 1024))
    eeg_long = rng.standard_normal((19, 2048))

    torch.manual_seed(42)
    torch.set_num_threads(4)
    bp = torch.randn(16, 5, 19)
    coh = torch.rand(16, 5, 19, 19)
    coh = 0.5 * (coh + coh.transpose(-2, -1))
    pos_64 = torch.randn(64, 3)

    model_band = NeuroFormer(
        num_electrodes=19,
        num_classes=7,
        num_bands=5,
        d_model=128,
        n_heads=4,
        n_transformer_layers=2,
        n_gnn_layers=2,
        d_ff=256,
        gnn_hidden=32,
        use_band_specific_gnn=True,
    ).eval()

    model_shared = NeuroFormer(
        num_electrodes=19,
        num_classes=7,
        num_bands=5,
        d_model=128,
        n_heads=4,
        n_transformer_layers=2,
        n_gnn_layers=2,
        d_ff=256,
        gnn_hidden=32,
        use_band_specific_gnn=False,
    ).eval()

    print("=" * 96)
    print("NeuroFormer Overhaul Benchmark (CPU, deterministic seed=42)")
    print("=" * 96)

    bench("compute_coherence (19ch x 1024)", lambda: compute_coherence(eeg_19, 256), n_warmup=2, n_runs=15)
    bench("compute_coherence (32ch x 1024)", lambda: compute_coherence(eeg_32, 256), n_warmup=2, n_runs=10)
    bench("compute_band_coherence (19ch x 1024)", lambda: compute_band_coherence(eeg_19, 256), n_warmup=2, n_runs=15)
    bench("compute_psd (19ch x 1024)", lambda: compute_psd(eeg_19, 256), n_warmup=3, n_runs=30)
    bench("extract_all_features (19ch x 1024)", lambda: extract_all_features(eeg_19, 256), n_warmup=3, n_runs=20)
    bench("bandpass_filter (19ch x 2048)", lambda: bandpass_filter(eeg_long, 8.0, 13.0, 256), n_warmup=3, n_runs=30)
    bench("resample (19ch x 2048 -> 1024)", lambda: resample(eeg_long, 256, 128), n_warmup=3, n_runs=30)
    bench("build_distance_adjacency (64 elec, k=5)", lambda: build_distance_adjacency(pos_64, k=5), n_warmup=5, n_runs=50)
    with torch.no_grad():
        bench("NeuroFormer.forward (band_gnn, B=16)", lambda: model_band(bp, coh), n_warmup=3, n_runs=15)
        bench("NeuroFormer.forward (shared_gnn, B=16)", lambda: model_shared(bp, coh), n_warmup=3, n_runs=15)


if __name__ == "__main__":
    main()
