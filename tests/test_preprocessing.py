"""Tests unitaires dde SpectralPreprocessor."""

import numpy as np
import pytest

from src.preprocessing import SpectralPreprocessor

@pytest.fixture
def spectra():
    """Spectres synthétiques : pic gaussien + baseline linéaire + bruit"""
    rng = np.random.default_rng(0)
    wn = np.linspace(600,1800,300)
    peak = np.exp(-0.5 * ((wn -1200) / 20) ** 2)
    baseline = 0.001 * (wn -600)
    X = np.array([peak * (1 + 0.1 * i) + baseline + rng.normal(0, 0.005, wn.size) for i in range(10)])
    return X, wn

def test_snv_zero_mean_unit_std(spectra):
    X, wn = spectra
    out = SpectralPreprocessor(wn).snv(X)
    assert out.shape == X.shape
    assert np.allclose(out.mean(axis=1), 0, atol=1e-10)
    assert np.allclose(out.std(axis=1), 1, atol=1e-10)
    
def test_snv_constant_spectrum_no_nan():
    X = np.ones((2,50))
    out = SpectralPreprocessor().snv(X)
    assert np.all(np.isfinite(out))
    
def test_msc_shape_and_finite(spectra):
    X, wn = spectra
    out = SpectralPreprocessor(wn).msc(X)
    assert out.shape == X.shape
    assert np.all(np.isfinite(out))
    
def test_minmax_range(spectra):
    X, wn = spectra
    out = SpectralPreprocessor(wn).minmax(X)
    assert np.allclose(out.min(axis=1), 0)
    assert np.allclose(out.max(axis=1), 1)
    
def test_baseline_polynomial_removes_linear_baseline(spectra):
    X, wn = spectra
    pre = SpectralPreprocessor(wn)
    out = pre.baseline_polynomial(X, order=2)
    assert out.shape == X.shape
    # La baseline linéaire (0 -> 1.2) est très réduite là où elle est la plus forte
    # (en début de spectre elle vaut ~0 : rien à retirer)
    assert np.abs(out[:, -20:]).mean() < 0.1 * np.abs(X[:, -20:]).mean()
    
def test_baseline_als_shape_and_reduction(spectra):
    X, wn = spectra
    out = SpectralPreprocessor(wn).baseline_als(X, lam=1e5, p=0.01)
    assert out.shape == X.shape
    assert np.abs(out[:, -20:]).mean() < np.abs(X[:, -20:]).mean()

def test_baseline_invalid_params(spectra):
    X, wn = spectra
    pre = SpectralPreprocessor(wn)
    with pytest.raises(ValueError):
        pre.baseline_als(X, lam=-1)
    with pytest.raises(ValueError):
        pre.baseline_polynomial(X, order=-1)
    
def test_smooth_reduces_noise(spectra):
    X, wn = spectra
    out = SpectralPreprocessor(wn).smooth(X, window=11, polyorder=3)
    assert out.shape == X.shape
    assert np.diff(out, axis=1).std() < np.diff(X, axis=1).std()
    
def test_smooth_even_window_is_corrected(spectra):
    X, wn = spectra
    out = SpectralPreprocessor(wn).smooth(X, window=10, polyorder=3)
    assert out.shape == X.shape
    
def test_derivative_orders(spectra):
    X, wn = spectra
    pre = SpectralPreprocessor(wn)
    assert np.allclose(pre.derivative(X, order=0), X)
    d1 = pre.derivative(X, order=1)
    d2 = pre.derivative(X, order=2)
    assert d1.shape == d2.shape == X.shape
    with pytest.raises(ValueError):
        pre.derivative(X, order=3)
    
def test_select_region(spectra):
    X, wn = spectra
    Xr, wr = SpectralPreprocessor(wn).select_region(X, wn, 1000, 1400)
    assert wr.min() >= 1000 and wr.max() <= 1400 
    assert Xr.shape == (X.shape[0], wr.size)
    with pytest.raises(ValueError):
        SpectralPreprocessor(wn).select_region(X, wn, 1400, 1000)
    
def test_normalize_unknomn_method(spectra):
    X, wn = spectra
    with pytest.raises(ValueError):
        SpectralPreprocessor(wn).normalize(X, "inconnue")
    
def test_pipeline_full(spectra):
    X, wn = spectra
    params = {"baseline_method": "als","smoothing": True, "sg_window": 11, "sg_polyorder": 3, "derivative_order": 1, "normalization":"snv"}
    out = SpectralPreprocessor(wn).apply_pipeline(X, params)
    assert out.shape == X.shape
    assert np.all(np.isfinite(out))
    
def test_input_not_modified(spectra):
    X, wn = spectra
    X_copy = X.copy()
    SpectralPreprocessor(wn).apply_pipeline(
        X, {"baseline_method": "polynomial","normalization":"snv"}
    )
    assert np.array_equal(X, X_copy)
    
@pytest.fixture
def preprocessor():
    return SpectralPreprocessor()

@pytest.fixture
def sample_data():
    wavenumbers = np.linspace(600, 1800, 1200)
    X = np.random.RandomState(42).randn(10, 1200)
    return X, wavenumbers

class TestRangeSelection:
    
    def test_single_range(self, preprocessor, sample_data):
        X, wn = sample_data
        X_sel, wn_sel, mask = preprocessor.select_ranges(X, wn, [(1000,1200)])
        assert wn_sel.min() >= 1000 
        assert wn_sel.max() <= 1200
        assert X_sel.shape[0] == X.shape[0]
        
    def test_multiple_non_contiguous_ranges(self, preprocessor, sample_data):
        """Les points entre les ranges doivent être exclus."""
        X, wn = sample_data
        X_sel, wn_sel, mask = preprocessor.select_ranges(
            X, wn, [(900, 1200), (1550, 1750)]
        )
        excluded_zone = (wn_sel > 1200) & (wn_sel < 1550)
        assert not excluded_zone.any()
        
    def test_overlapping_ranges_no_duplicates(self, preprocessor, sample_data):
        """Des ranges qui se chevauchent ne doivênt pas dupliquer de colonnes."""
        X, wn = sample_data
        x_sel, wn_sel, mask = preprocessor.select_ranges(
            X, wn, [(1000, 1100), (1050, 1200)]
        )
        assert len(np.unique(wn_sel)) == len(wn_sel)

    def test_empty_ranges_keeps_everything(self, preprocessor, sample_data):
        X, wn = sample_data
        X_sel, wn_sel, mask = preprocessor.select_ranges(X, wn, [])
        assert X_sel.shape[1] == X.shape[1]


    def test_invalid_range_raises(self, preprocessor, sample_data):
        X, wn = sample_data
        with pytest.raises (ValueError, match="invalide"):
            preprocessor.select_ranges(X, wn, [(1200, 1000)])
    
    def test_range_outside_data_raises(self, preprocessor, sample_data):
        X, wn = sample_data
        with pytest.raises (ValueError, match="Aucun point"): 
            preprocessor.select_ranges(X, wn, [(5000, 6000)])
        
    def test_output_shapes_consistent(self, preprocessor, sample_data):
        X, wn = sample_data
        X_sel, wn_sel, mask = preprocessor.select_ranges(X, wn, [(900,1400)])
        assert X_sel.shape[1] == len(wn_sel) == mask.sum()