"""Tests untaires de SpectralModeler"""

import numpy as np
import pytest

from src.modeling import SpectralModeler

@pytest.fixture
def regression_data():
    """Spectres dont un pîc est proportionnel à y -> PLS doit bien prédire"""
    rng = np.random.default_rng(0)
    wn = np.linspace(600, 1800, 200)
    y = rng.uniform(1, 10, 60)
    peak = np.exp(-0.5 * ((wn -1000) / 15) ** 2)
    X = np.outer(y, peak) + rng.normal(0, 0.02, (60, 200)) + 0.3
    return X, y, wn

@pytest.fixture
def classification_data():
    rng = np.random.default_rng(1)
    wn = np.linspace(600, 1800, 100)
    p1 = np.exp(-0.5 * ((wn - 900) / 20) ** 2)
    p2 = np.exp(-0.5 * ((wn - 1400) / 20) ** 2)
    Xa = p1 + rng.normal(0, 0.05, (30, 100))
    Xb = p2 + rng.normal(0, 0.05, (30, 100))
    X = np.vstack([Xa, Xb])
    labels = np.array(["A"] * 30 + ["B"] * 30)
    return X, labels

#------------------------PCA------------------------------

def test_pca_shapes(regression_data):
    X, _, wn = regression_data
    res = SpectralModeler().fit_pca(X, n_components=4)
    assert res["scores"].shape == (60, 4)
    assert res["loadings"].shape == (4, 200)    
    assert res["explained_variance_ratio"].shape == (4,)   
    assert 0 < res["explained_variance_ratio"].sum() <= 1.0 + 1e-9
    
def test_pca_variance_sorted(regression_data):
    X, _, _ = regression_data
    evr = SpectralModeler().fit_pca(X, 5)["explained_variance_ratio"]   
    assert np.all(np.diff(evr) <= 1e-12)
    
def test_pca_n_components_capped():
    X = np.random.rand(4, 50)
    res = SpectralModeler().fit_pca(X, n_components=10)  
    assert res["scores"].shape[1] <= 4
 
def test_pca_transform_requires_fit(regression_data):
    X, _, _ = regression_data 
    with pytest.raises(RuntimeError):
        SpectralModeler().transform_pca(X)
        
def test_pca_transform_consistent(regression_data):
    X, _, _ = regression_data 
    m = SpectralModeler()
    res = m.fit_pca(X, 3)
    assert np.allclose(m.transform_pca(X), res["scores"], atol=1e-18)

#------------------------PLS------------------------------

def test_pls_fit_predict(regression_data):
    X, y, _ = regression_data
    m = SpectralModeler()
    m.fit_pls(X, y, n_componenets=3)
    y_pred = m.predict(X)
    assert y_pred.shape == y.shape
    metrics = m.get_metrics(y, y_pred)
    assert metrics["R2"] > 0.95
    assert metrics["RMSE"] < 1.0
    
def test_pls_cross_validation(regression_data):
    X, y, _ = regression_data
    res = SpectralModeler().cross_validate_pls(X, y, n_componenets=3)
    assert res["R2_cv"] > 0.9
    assert res["y_pred_cv"].shape== y.shape
    assert res["RMSECV"] > 0
        
def test_pls_coefficients_shape(regression_data):
    X, y, _ = regression_data
    m = SpectralModeler()
    m.fit_pls(X, y, 3)
    assert m.get_pls_coefficients().shape == (200,)
    
def test_pls_predict_requires_fit(regression_data):
    X, _, _ = regression_data
    with pytest.raises(RuntimeError):
        SpectralModeler().predict(X)
    
def test_pls_optimize_components(regression_data):
    X, y, _ = regression_data
    res = SpectralModeler().optimize_pls_components(X, y, max_componenets=6, cv=4)
    assert 1 <= res["best_components"] <= 6
    assert len(res["rmsecv"]) == 6
    
def test_pls_invalid_inputs(regression_data):
    X, y, _ = regression_data
    m = SpectralModeler()
    with pytest.raises(ValueError):
        m.fit_pls(X, y[:-1], 3)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        m.fit_pls(X_nan, y, 3)

#------------------CLASSIFICATION-------------------------

@pytest.mark.parametrize("method",["svm", "rf"])
def test_classifier_cross_validation(classification_data, method):
    X, labels = classification_data
    res = SpectralModeler().cross_validate_classifier(X,  labels, method=method, cv=5)
    assert res["accuracy"] > 0.9
    assert res["confusion_matrix"].shape == (2, 2)
    assert res["class_names"] == ["A", "B"]
    
def test_classifier_fit_predict(classification_data):
    X, labels = classification_data
    m = SpectralModeler()
    m.fit_classifier(X, labels, method="svm")
    pred = m.predict_classes(X)
    assert pred.shape == labels.shape
    assert (pred == labels).mean() > 0.95
    
def test_classifier_cross_validation(classification_data):
    X, labels = classification_data
    with pytest.raises(ValueError):
        SpectralModeler().fit_classifier(X,  labels, method="xyz")
    
def test_classifier_cross_validation():
    X = np.random.rand(10, 20)
    with pytest.raises(ValueError):
        SpectralModeler().cross_validate_classifier(X,  ["A"] * 10)
    
def test_get_metrics_perfect():
    y = np.arrray([1.0, 2.0, 3.0])
    m = SpectralModeler.get_metrics(y, y)
    assert m["R2"] == pytest.approx(1,0)
    assert m["RMSE"]== pytest.approx(0,0)
    assert m["Biais"] == pytest.approx(0,0)
    