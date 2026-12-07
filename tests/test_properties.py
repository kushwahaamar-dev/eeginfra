"""
Property-based tests (Hypothesis) covering git bug/robustness history and
core NeuroFormer, GNN, attention, CV, epoching, and EEG preprocessing invariants.

Git history covered:
- 11fed64: Preprocessing (filters, PSD, coherence, band powers, augmentation)
- 506566a: Hybrid Transformer-GNN (NeuroFormer, GAT, SpatialGNN, Attention, Embeddings)
- 143b71a: Robustness & input validation (data, labels, config, sampling rate)
- 3f71765: MNE epoching window/stride termination & vectorized feature extraction
- 11a8a29: Subject-aware cross-validation (SubjectKFold, StratifiedSubjectKFold, LOSO)
"""

from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scipy import signal
from hypothesis import given, settings, strategies as st

from neuroformer.preprocessing.features import (
    compute_psd,
    compute_band_powers,
    compute_coherence,
)
from neuroformer.preprocessing.filters import (
    bandpass_filter,
    notch_filter,
    highpass_filter,
    zscore_normalize,
    resample,
)
from neuroformer.preprocessing.augmentation import mixup, cutmix_temporal
from neuroformer.models.gnn_layers import (
    GraphAttentionLayer,
    SpatialGNN,
    build_adjacency_from_coherence,
    build_distance_adjacency,
)
from neuroformer.models.attention import MultiHeadSelfAttention, CrossAttention
from neuroformer.models.embeddings import BandEmbedding, ElectrodeEmbedding
from neuroformer.models.neuroformer import NeuroFormer
from neuroformer.training.cross_validation import (
    SubjectKFold,
    StratifiedSubjectKFold,
    LeaveOneSubjectOut,
)
from neuroformer.data.mne_loader import MNELoader
from neuroformer.utils.validation import (
    validate_eeg_data,
    validate_labels,
    validate_config,
    validate_sampling_rate,
)
from neuroformer.utils.exceptions import DataValidationError, ModelConfigError


# ---------------------------------------------------------------------------
# 1. Preprocessing & Spectral Invariants (commit 11fed64 + fixes)
# ---------------------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(
    n_channels=st.integers(min_value=1, max_value=8),
    n_samples=st.integers(min_value=128, max_value=512),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_coherence_symmetry_bounds_and_single_channel(n_channels, n_samples, seed):
    """Coherence is symmetric, in [0, 1], diagonal == 1, finite, and works for 1 channel."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_channels, n_samples))
    freqs, coh = compute_coherence(data, sampling_rate=256)

    assert coh.shape == (n_channels, n_channels, len(freqs))
    assert np.all(np.isfinite(coh))
    assert np.all(coh >= 0.0) and np.all(coh <= 1.0)
    assert np.allclose(coh, coh.transpose(1, 0, 2), atol=1e-12)
    for i in range(n_channels):
        assert np.allclose(coh[i, i, :], 1.0)


@settings(max_examples=15, deadline=None)
@given(
    n_channels=st.integers(min_value=2, max_value=6),
    n_samples=st.integers(min_value=256, max_value=512),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_coherence_matches_scipy_reference(n_channels, n_samples, seed):
    """Vectorized compute_coherence matches scipy.signal.coherence to machine precision."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_channels, n_samples))
    nperseg = min(256, n_samples // 4)
    freqs, coh = compute_coherence(data, sampling_rate=256, nperseg=nperseg)

    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            f_ref, c_ref = signal.coherence(data[i], data[j], fs=256, nperseg=nperseg)
            assert np.allclose(freqs, f_ref)
            assert np.allclose(coh[i, j], c_ref, atol=1e-10)


@settings(max_examples=15, deadline=None)
@given(
    n_channels=st.integers(min_value=2, max_value=6),
    n_samples=st.integers(min_value=128, max_value=256),
)
def test_coherence_constant_signal_no_nan(n_channels, n_samples):
    """Constant/zero channels must never produce NaN coherence."""
    data = np.zeros((n_channels, n_samples))
    _, coh = compute_coherence(data, sampling_rate=256)
    assert np.all(np.isfinite(coh))
    assert np.all(coh >= 0.0) and np.all(coh <= 1.0)
    for i in range(n_channels):
        assert np.allclose(coh[i, i, :], 1.0)


@settings(max_examples=20, deadline=None)
@given(
    n_channels=st.integers(min_value=1, max_value=8),
    n_samples=st.integers(min_value=256, max_value=512),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_psd_and_relative_band_powers_bounds(n_channels, n_samples, seed):
    """PSD is non-negative and relative band powers lie in [0, 1]."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_channels, n_samples))
    freqs, psd = compute_psd(data, sampling_rate=256)
    assert psd.shape == (n_channels, len(freqs))
    assert np.all(psd >= 0.0)

    rel_bp = compute_band_powers(data, sampling_rate=256, relative=True)
    for power in rel_bp.values():
        assert power.shape == (n_channels,)
        assert np.all(np.isfinite(power))
        assert np.all(power >= 0.0) and np.all(power <= 1.0 + 1e-6)


@settings(max_examples=20, deadline=None)
@given(
    n_channels=st.integers(min_value=1, max_value=8),
    n_samples=st.integers(min_value=64, max_value=256),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_zscore_normalize_invariants(n_channels, n_samples, seed):
    """Z-score normalization preserves shape, yields ~0 mean and ~1 std (or 0 for constant)."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_channels, n_samples)) * 5.0 + 3.0
    normed = zscore_normalize(data, axis=-1)
    assert normed.shape == data.shape
    assert np.allclose(normed.mean(axis=-1), 0.0, atol=1e-6)
    assert np.allclose(normed.std(axis=-1), 1.0, atol=1e-6)

    const = np.full((n_channels, n_samples), 7.0)
    normed_const = zscore_normalize(const, axis=-1)
    assert np.all(normed_const == 0.0)


@settings(max_examples=15, deadline=None)
@given(
    low=st.floats(min_value=1.0, max_value=20.0),
    width=st.floats(min_value=2.0, max_value=30.0),
    n_channels=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_filters_and_resample_shape_and_finiteness(low, width, n_channels, seed):
    """Bandpass, notch, highpass, and resample preserve channel dim and produce finite output."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n_channels, 256))
    high = low + width

    bp = bandpass_filter(data, low, high, sampling_rate=256)
    assert bp.shape == data.shape and np.all(np.isfinite(bp))

    nt = notch_filter(data, notch_freq=60.0, sampling_rate=256)
    assert nt.shape == data.shape and np.all(np.isfinite(nt))

    hp = highpass_filter(data, cutoff=0.5, sampling_rate=256)
    assert hp.shape == data.shape and np.all(np.isfinite(hp))

    rs = resample(data, 256, 128)
    assert rs.shape == (n_channels, 128) and np.all(np.isfinite(rs))


def test_filter_invalid_cutoffs_raise():
    """Invalid bandpass/highpass cutoffs raise ValueError."""
    data = np.random.default_rng(0).standard_normal((2, 256))
    with pytest.raises(ValueError):
        bandpass_filter(data, 40.0, 20.0, sampling_rate=256)
    with pytest.raises(ValueError):
        highpass_filter(data, cutoff=200.0, sampling_rate=256)


@settings(max_examples=25, deadline=None)
@given(
    n_classes=st.integers(min_value=2, max_value=10),
    c1=st.integers(min_value=0, max_value=9),
    c2=st.integers(min_value=0, max_value=9),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_mixup_and_cutmix_label_simplex(n_classes, c1, c2, seed):
    """Mixup and CutMix preserve label simplex (non-negative, sum to 1)."""
    c1 %= n_classes
    c2 %= n_classes
    d1 = np.ones((4, 64))
    d2 = np.zeros((4, 64))
    y1 = np.eye(n_classes)[c1]
    y2 = np.eye(n_classes)[c2]

    for fn in (mixup, cutmix_temporal):
        m_data, m_label = fn(d1, d2, y1, y2, random_state=seed)
        assert m_data.shape == d1.shape
        assert np.all(m_label >= -1e-12) and np.all(m_label <= 1.0 + 1e-12)
        assert np.isclose(m_label.sum(), 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. GNN, Attention, Embeddings & NeuroFormer Invariants (commit 506566a + fixes)
# ---------------------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=4),
    n_elec=st.integers(min_value=2, max_value=12),
    threshold=st.floats(min_value=0.0, max_value=1.0),
    top_k=st.one_of(st.none(), st.integers(min_value=1, max_value=15)),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_adjacency_from_coherence_2d_and_3d_invariants(batch, n_elec, threshold, top_k, seed):
    """Adjacency from coherence is symmetric, binary, has self-loops, and works batched."""
    g = torch.Generator().manual_seed(seed)
    coh_2d = torch.rand((n_elec, n_elec), generator=g)
    adj_2d = build_adjacency_from_coherence(coh_2d, threshold=threshold, top_k=top_k, self_loops=True)

    assert adj_2d.shape == (n_elec, n_elec)
    assert torch.equal(adj_2d, adj_2d.T)
    assert torch.all((adj_2d == 0.0) | (adj_2d == 1.0))
    assert torch.all(torch.diag(adj_2d) == 1.0)

    coh_3d = torch.rand((batch, n_elec, n_elec), generator=g)
    adj_3d = build_adjacency_from_coherence(coh_3d, threshold=threshold, top_k=top_k, self_loops=True)
    assert adj_3d.shape == (batch, n_elec, n_elec)
    assert torch.equal(adj_3d, adj_3d.transpose(-2, -1))
    assert torch.all((adj_3d == 0.0) | (adj_3d == 1.0))
    for b in range(batch):
        assert torch.all(torch.diag(adj_3d[b]) == 1.0)
        # Per-sample independence: matches individual 2D call
        expected_b = build_adjacency_from_coherence(coh_3d[b], threshold=threshold, top_k=top_k, self_loops=True)
        assert torch.equal(adj_3d[b], expected_b)


@settings(max_examples=20, deadline=None)
@given(
    n_elec=st.integers(min_value=2, max_value=16),
    k=st.integers(min_value=0, max_value=24),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_distance_adjacency_invariants_including_large_k(n_elec, k, seed):
    """Distance adjacency is symmetric, binary, has self-loops, and handles k >= n_elec."""
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn((n_elec, 3), generator=g)
    adj = build_distance_adjacency(pos, k=k)
    assert adj.shape == (n_elec, n_elec)
    assert torch.equal(adj, adj.T)
    assert torch.all((adj == 0.0) | (adj == 1.0))
    assert torch.all(torch.diag(adj) == 1.0)


@settings(max_examples=15, deadline=None)
@given(
    n_nodes=st.integers(min_value=3, max_value=8),
    n_layers=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_gat_and_spatial_gnn_isolated_node_finite_grads(n_nodes, n_layers, seed):
    """GAT and SpatialGNN (including n_layers=1) produce finite outputs & gradients with isolated nodes."""
    torch.manual_seed(seed)
    x = torch.randn(2, n_nodes, 16, requires_grad=True)
    adj = torch.eye(n_nodes)
    adj[0, 0] = 0.0  # Node 0 is completely isolated (degree 0)

    gnn = SpatialGNN(in_features=16, hidden_dim=8, out_features=12, n_layers=n_layers, n_heads=2, dropout=0.0)
    out = gnn(x, adj)
    assert out.shape == (2, n_nodes, 12)
    assert torch.all(torch.isfinite(out))

    out.sum().backward()
    assert torch.all(torch.isfinite(x.grad))


@settings(max_examples=15, deadline=None)
@given(
    batch=st.integers(min_value=1, max_value=3),
    seq_len=st.integers(min_value=2, max_value=16),
    n_heads=st.sampled_from([1, 2, 4]),
    d_k=st.sampled_from([4, 8]),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_mhsa_sdpa_matches_explicit_and_simplex(batch, seq_len, n_heads, d_k, seed):
    """SDPA fast path matches explicit attention path and attention weights form a simplex."""
    torch.manual_seed(seed)
    d_model = n_heads * d_k
    attn = MultiHeadSelfAttention(d_model=d_model, n_heads=n_heads, dropout=0.0).eval()
    x = torch.randn(batch, seq_len, d_model)

    with torch.no_grad():
        out_sdpa, w_none = attn(x, return_attention=False)
        out_exp, weights = attn(x, return_attention=True)

    assert w_none is None
    assert out_sdpa.shape == (batch, seq_len, d_model)
    assert torch.allclose(out_sdpa, out_exp, atol=1e-5)
    assert weights.shape == (batch, n_heads, seq_len, seq_len)
    assert torch.all(weights >= 0.0) and torch.all(weights <= 1.0)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch, n_heads, seq_len), atol=1e-5)


@settings(max_examples=10, deadline=None)
@given(
    batch=st.integers(min_value=2, max_value=4),
    num_bands=st.integers(min_value=2, max_value=6),
    num_elec=st.integers(min_value=4, max_value=8),
    num_classes=st.integers(min_value=2, max_value=7),
    use_band_gnn=st.booleans(),
)
def test_neuroformer_shapes_proba_and_per_sample_coherence(
    batch, num_bands, num_elec, num_classes, use_band_gnn
):
    """NeuroFormer conserves shapes, outputs valid probabilities, and respects per-sample coherence."""
    torch.manual_seed(0)
    model = NeuroFormer(
        num_electrodes=num_elec,
        num_classes=num_classes,
        num_bands=num_bands,
        d_model=16,
        n_heads=2,
        n_transformer_layers=1,
        n_gnn_layers=1,
        d_ff=32,
        gnn_hidden=8,
        dropout=0.0,
        use_band_specific_gnn=use_band_gnn,
    ).eval()

    bp = torch.randn(batch, num_bands, num_elec)
    coh = torch.rand(batch, num_bands, num_elec, num_elec)
    with torch.no_grad():
        probs = model.predict_proba(bp, coherence_matrices=coh)
        preds = model.predict(bp, coherence_matrices=coh)

    assert probs.shape == (batch, num_classes)
    assert preds.shape == (batch,)
    assert torch.all(torch.isfinite(probs))
    assert torch.all(probs >= 0.0) and torch.all(probs <= 1.0)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(batch), atol=1e-5)
    assert torch.all((preds >= 0) & (preds < num_classes))


def test_embeddings_extra_bands_and_batched_electrodes():
    """BandEmbedding handles num_bands > 5 and ElectrodeEmbedding indexes batched indices."""
    be = BandEmbedding(d_model=16, num_bands=7)
    assert be().shape == (7, 16)

    ee = ElectrodeEmbedding(num_electrodes=10, d_model=16, use_positions=True)
    idx = torch.tensor([[0, 2, 4], [1, 3, 5]])
    out = ee(idx)
    assert out.shape == (2, 3, 16)


# ---------------------------------------------------------------------------
# 3. Validation Invariants (commit 143b71a + fixes)
# ---------------------------------------------------------------------------

@settings(max_examples=20, deadline=None)
@given(
    n_bands=st.integers(min_value=1, max_value=6),
    n_elec=st.integers(min_value=2, max_value=12),
)
def test_validate_eeg_data_promotion_and_nan_rejection(n_bands, n_elec):
    """validate_eeg_data promotes 2D -> 3D and rejects NaN/Inf."""
    arr = np.ones((n_bands, n_elec), dtype=np.float32)
    t = validate_eeg_data(arr, expected_electrodes=n_elec, expected_bands=n_bands)
    assert t.shape == (1, n_bands, n_elec)

    arr_nan = arr.copy()
    arr_nan[0, 0] = np.nan
    with pytest.raises(DataValidationError):
        validate_eeg_data(arr_nan, expected_electrodes=n_elec, expected_bands=n_bands)


def test_validation_edge_case_fixes():
    """Empty labels, n_heads <= 0, and bool sampling rate are handled cleanly."""
    empty = validate_labels([], num_classes=5)
    assert empty.numel() == 0

    bad_cfg = SimpleNamespace(
        num_electrodes=19, num_classes=7, d_model=64, n_heads=0, n_layers=2, dropout=0.1
    )
    with pytest.raises(ModelConfigError):
        validate_config(bad_cfg)

    with pytest.raises(DataValidationError):
        validate_sampling_rate(True)


# ---------------------------------------------------------------------------
# 4. Subject-Aware Cross-Validation Invariants (commit 11a8a29 + fixes)
# ---------------------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(
    n_subjects=st.integers(min_value=3, max_value=12),
    n_folds=st.integers(min_value=2, max_value=5),
    samples_per_subj=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_subject_cv_zero_leakage_and_exact_partition(n_subjects, n_folds, samples_per_subj, seed):
    """SubjectKFold, StratifiedSubjectKFold, and LOSO have zero subject leakage and exact coverage."""
    subject_ids = np.repeat(np.arange(n_subjects), samples_per_subj)
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 3, size=len(subject_ids))
    n_total = len(subject_ids)

    for splitter_cls in (SubjectKFold, StratifiedSubjectKFold):
        splitter = splitter_cls(n_folds=n_folds, random_state=seed)
        if n_subjects < n_folds:
            with pytest.raises(ValueError):
                list(splitter.split(subject_ids, labels))
            continue

        seen_test = []
        for train_idx, test_idx in splitter.split(subject_ids, labels):
            assert len(np.intersect1d(train_idx, test_idx)) == 0
            assert len(train_idx) + len(test_idx) == n_total
            # Zero subject leakage
            assert len(np.intersect1d(subject_ids[train_idx], subject_ids[test_idx])) == 0
            seen_test.append(test_idx)

        all_test = np.sort(np.concatenate(seen_test))
        assert np.array_equal(all_test, np.arange(n_total))

    # LOSO
    loso_seen = []
    for train_idx, test_idx in LeaveOneSubjectOut().split(subject_ids):
        assert len(np.intersect1d(subject_ids[train_idx], subject_ids[test_idx])) == 0
        loso_seen.append(test_idx)
    assert np.array_equal(np.sort(np.concatenate(loso_seen)), np.arange(n_total))


# ---------------------------------------------------------------------------
# 5. MNE Epoching Window/Stride Bounds & Feature Extraction (commit 3f71765 + fix)
# ---------------------------------------------------------------------------

class _MockRaw:
    def __init__(self, data: np.ndarray, sfreq: float):
        self._data = data
        self.info = {"sfreq": sfreq}

    def get_data(self):
        return self._data


@settings(max_examples=25, deadline=None)
@given(
    n_samples=st.integers(min_value=64, max_value=512),
    epoch_duration=st.floats(min_value=0.1, max_value=2.0),
    overlap=st.floats(min_value=0.0, max_value=0.999),
)
def test_mne_extract_epochs_termination_and_bounds(n_samples, epoch_duration, overlap):
    """extract_epochs always terminates, respects bounds, and returns exact slices."""
    sfreq = 128
    data = np.arange(2 * n_samples, dtype=np.float64).reshape(2, n_samples)
    raw = _MockRaw(data, sfreq)
    loader = MNELoader(sampling_rate=sfreq)

    epoch_samples = int(epoch_duration * sfreq)
    epochs = loader.extract_epochs(raw, epoch_duration=epoch_duration, overlap=overlap)

    if epoch_samples > n_samples:
        assert len(epochs) == 0
    else:
        step = max(1, int(epoch_samples * (1.0 - overlap)))
        expected_count = (n_samples - epoch_samples) // step + 1
        assert epochs.shape == (expected_count, 2, epoch_samples)
        for i in range(expected_count):
            start = i * step
            assert np.array_equal(epochs[i], data[:, start:start + epoch_samples])


@pytest.mark.parametrize("bad_duration,bad_overlap", [(0.0, 0.5), (-1.0, 0.5), (1.0, 1.0), (1.0, 1.5), (1.0, -0.1)])
def test_mne_extract_epochs_rejects_invalid_params(bad_duration, bad_overlap):
    """Invalid epoch_duration or overlap >= 1 raises ValueError instead of infinite looping."""
    raw = _MockRaw(np.zeros((2, 256)), sfreq=128)
    loader = MNELoader(sampling_rate=128)
    with pytest.raises(ValueError):
        loader.extract_epochs(raw, epoch_duration=bad_duration, overlap=bad_overlap)


def test_mne_extract_features_vectorized_invariants():
    """MNELoader.extract_features produces non-negative band powers and symmetric [0,1] coherence."""
    rng = np.random.default_rng(7)
    epochs = rng.standard_normal((3, 5, 256))
    loader = MNELoader(sampling_rate=256)
    feats = loader.extract_features(epochs)

    bp = feats["band_powers"]
    coh = feats["coherence"]
    assert bp.shape == (3, 5, 5)
    assert coh.shape == (3, 5, 5, 5)
    assert np.all(bp >= 0.0) and np.all(np.isfinite(bp))
    assert np.all(coh >= 0.0) and np.all(coh <= 1.0)
    assert np.allclose(coh, coh.transpose(0, 1, 3, 2), atol=1e-12)
