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
    out = SpectralPreprocessor(wn).snv(X)
    assert out.shape == X.shape
    assert np.all(np.isfinite(out))
    
def test_minmax_range(spectra):
    X, wn = spectra
    out = SpectralPreprocessor(wn).snv(X)
    assert np.allclose(out.min(axis=1), 0)
    assert np.allclose(out.max(axis=1), 1)
    
def test_baseline_polynomial_removes_linear_baseline(spectra):
    X, wn = spectra
    pre = SpectralPreprocessor(wn)
    out = pre.baseline_polynomial(X, order=2)
    assert out.shape == X.shape
    # La baseline linéaire (0 -> 1.2) est très réduite
    assert np.abs(out[:, :20]).mean() < np.abs(X[:, :20]).mean()
    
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