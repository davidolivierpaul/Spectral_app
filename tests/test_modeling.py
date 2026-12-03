"""Tests untaires de SpectralModeler"""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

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
    with pytest.raises(ValueError):
        SpectralModeler().predict(X)
        
def test_pca_transform_consistent(regression_data):
    X, _, _ = regression_data 
    m = SpectralModeler()
    res = m.fit_pca(X, 3)
    assert np.allclose(m.predict(X), res["scores"], atol=1e-8)

#------------------------PLS------------------------------

def test_pls_fit_predict(regression_data):
    X, y, _ = regression_data
    m = SpectralModeler()
    m.fit_pls(X, y, n_components=3)
    y_pred = m.predict(X)
    assert y_pred.shape == y.shape
    metrics = m.get_metrics(y, y_pred)
    assert metrics["R2"] > 0.95
    assert metrics["RMSE"] < 1.0
    
def test_pls_cross_validation(regression_data):
    X, y, _ = regression_data
    res = SpectralModeler().cross_validate_pls(X, y, n_components=3)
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
    with pytest.raises(ValueError):
        SpectralModeler().predict(X)
    
def test_pls_optimize_components(regression_data):
    X, y, _ = regression_data
    comps, rmsecv, best = SpectralModeler().optimize_pls_components(
        X, y, max_components=6, cv_folds=4
    )
    assert 1 <= best <= 6
    assert len(comps) == len(rmsecv) == 6
    
def test_pls_invalid_inputs(regression_data):
    X, y, _ = regression_data
    m = SpectralModeler()
    with pytest.raises(ValueError):
        m.fit_pls(X, y[:-1], 3)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        m.fit_pls(X_nan, y, 3)
        
        
#-----------------LWPLS REGRESSION------------------------


@pytest.fixture
def modeler():
    return SpectralModeler(random_state=42)

@pytest.fixture
def linear_data():
    """Données linéaires simples : y - X @ coef + bruit faible."""
    rng = np.random.RandomState(42)
    X = rng.randn(60, 10)
    coef = rng.randn(10)
    y = X @ coef + rng.rand(60) * 0.1
    return X, y

@pytest.fixture
def nonlinear_data():
    """Données non-linéaires: y dépend du carré d'une combinaison de X."""
    rng = np.random.RandomState(42)
    X = rng.randn(100, 20)
    coef = rng.randn(20)
    y = (X @ coef) ** 2 * 0.1 + X[:, 0] * 2 + rng.randn(100) * 0.1
    return X, y

class TestPredictLWPLS:
    """Tests de SpectralModeler.predict_lwpls."""
    
    def test_output_shape_multi_query(self, modeler, linear_data):
        X, y = linear_data
        X_query = X[:5]
        preds = modeler.predict_lwpls(X, y, X_query, n_components=3, sigma=2.0)
        assert preds.shape == (5,)
        
    def test_output_shape_single_query_1d(self, modeler, linear_data):
        """Un spectre unique passé en 1D doit être accepté et retourner un scalaire-array. """
        X, y = linear_data
        pred = modeler.predict_lwpls(X, y, X[0], n_components=3, sigma=2.0)
        assert pred.shape == (1,)
        
    def test_weights_sum_to_one_and_nonnegative(self, modeler, linear_data):
        X, y = linear_data
        weights = modeler._gaussian_weights(X, X[0], sigma=1.5)
        assert np.isclose(weights.sum(), 1.0)
        assert np.all(weights >= 0)
        
    def test_converges_to_global_pls_when_sigma_large(self, modeler, linear_data):
        """
        Propriété théorique clé : quand sigma -> infini, les poids gaussiens deviennent uniformes et la LWPLS doit converger 
        vers la PLS globale classique (même coefficients, mêmes prédictions).
        """
        X, y = linear_data
        X_query = X[:5]
        
        pred_lwpls = modeler.predict_lwpls(
            X, y, X_query, n_components=3, sigma=1000.0
        )  # sigma >> distance typique entre échantillons (~4.5) : poids quasi uniformes
        
        pls_global = PLSRegression(n_components=3, scale=False)
        pls_global.fit(X - X.mean(0), y - y.mean())
        pred_global = pls_global.predict(X_query - X.mean(0)).ravel() + y.mean()
        
        np.testing.assert_allclose(pred_lwpls, pred_global, atol=1e-3)
        
    def test_raises_on_dimension_mismatch(self, modeler, linear_data):
        X, y = linear_data
        bad_query = np.random.randn(5, 999) # mauvais nombre de variables
        with pytest.raises(ValueError):
            modeler.predict_lwpls(X, y, bad_query, n_components=3, sigma=1.0)
        
    def test_raises_on_non_positive_sigma(self, modeler, linear_data):
        X, y = linear_data
        with pytest.raises(ValueError):
            modeler.predict_lwpls(X, y, X[:3], n_components=3, sigma=0.0)
        
    def test_return_weights_matrix_shape(self, modeler, linear_data):
        X, y = linear_data
        X_query = X[:4]
        preds, weights_matrix = modeler.predict_lwpls(
            X, y, X_query, n_components=3, sigma=2.0, return_weights=True
        )
        assert preds.shape == (4,)
        assert weights_matrix.shape == (4, X.shape[0])
        # Chaque ligne de poids doit sommer à 1
        np.testing.assert_allclose(weights_matrix.sum(axis=1), np.ones(4), atol=1e-8)
    
    def test_correlation_metric_runs(self, modeler, linear_data):
        """La métrique 'correlation" doit s'exécuter sans erreur et renvoyer un shape correct."""
        X, y = linear_data
        preds = modeler.predict_lwpls(
            X, y, X[:3], n_components=3, sigma=0.5, metric="correlation")
        assert preds. shape == (3,)
        assert np.all(np.isfinite(preds))
        
    def test_outperforms_global_pls_on_nonlinear_data(self, modeler, nonlinear_data):
        """
        Sur des données non-linéaires, la LPLS bien réglée (sigma modéré) doit obtenir un R2 au moins aussi bon que la PLS globale.
        """
        X, y = nonlinear_data
        X_train, X_test = X[:80], X[80:]
        y_train, y_test = y[:80], y[80:]
        pred_lwpls = modeler.predict_lwpls(
            X_train, y_train, X_test, n_components=5, sigma=3.0
        )
        r2_lwpls = modeler.get_metrics(y_test, pred_lwpls)["R2"]
        
        pls_global = PLSRegression(n_components=5, scale=False)
        pls_global.fit(X_train - X_train.mean(0), y_train - y_train.mean())
        pred_global = (
            pls_global.predict(X_test - X_train.mean(0)).ravel() + y_train.mean()
        )
        r2_global = modeler.get_metrics(y_test, pred_global)["R2"]
        
        assert r2_lwpls >= r2_global

class TestCrossValidateLWPLS:
    """Tests de SpectralModeler.cross_validate_lwpls."""
    
    def test_returns_expected_keys (self, modeler, linear_data):
        X, y = linear_data
        result = modeler.cross_validate_lwpls(
            X,y, n_components=3, sigma=3.0, cv=5
        )
        for key in ("R2_cv", "RMSECV", "y_pred_cv", "n_components", "sigma", "metric"):
            assert key in result
    
    def test_good_r2_on_linear_data(self, modeler, linear_data):

        """Sur des données quasi-linéaires avec sigma large, le R2 cv doit être élevé."""
        X, y = linear_data
        result = modeler.cross_validate_lwpls(
            X, y, n_components=3, sigma=5.0, cv=5
        )
        assert result["R2_cv"] > 0.7
        
    def test_y_pred_cv_shape_matches_y(self, modeler, linear_data):
        X, y = linear_data
        result = modeler.cross_validate_lwpls(
            X, y, n_components=3, sigma=3.0, cv=5)
        assert result["y_pred_cv"].shape == y.shape
        
    def test_raises_with_too_few_samples(self, modeler):
        X = np.random.randn(1, 5)
        y = np.random.randn(1)
        with pytest.raises(ValueError):
            modeler.cross_validate_lwpls(X, y, cv=5)

class TestOptimizeLWPLSSigma:
    """Tests de SpectralModeler.optimize_lwpls_sigma."""
    
    def test_returns_expected_keys(self, modeler, linear_data):
        X, y = linear_data
        result = modeler.optimize_lwpls_sigma(
            X, y, sigma_grid=[0.5, 1.0, 2.0, 5.0], n_components=3, cv=3
        )
        for key in ("best_sigma", "best_rmsecv", "sigma_grid","rmsecv_values"):
            assert key in result
            
    def test_best_sigma_is_in_grid(self, modeler, linear_data):
        X, y = linear_data
        grid = [0.5, 1.0, 2.0, 5.0]
        result = modeler.optimize_lwpls_sigma(
            X, y, sigma_grid=grid, n_components=3, cv=3
        )
        assert result["best_sigma"] in grid
        
    def test_automatic_grid_heuristic(self, modeler, linear_data):
        """Sans sigma_grid fourni, une grille automatique doit être générée."""
        
        X, y = linear_data
        result = modeler.optimize_lwpls_sigma(X, y, n_components=3, cv=3)
        assert len(result["sigma_grid"]) == 8
        assert np.all(result["sigma_grid"] > 0)

#------------------CLASSIFICATION-------------------------

@pytest.mark.parametrize("method",["svm", "rf"])
def test_classifier_cross_validation(classification_data, method):
    X, labels = classification_data
    res = SpectralModeler().cross_validate_classifier(X, labels, method=method, cv_folds=5)
    assert res["accuracy"] > 0.9
    assert res["confusion_matrix"].shape == (2, 2)
    assert res["class_names"] == ["A", "B"]
    
def test_classifier_fit_predict(classification_data):
    X, labels = classification_data
    m = SpectralModeler()
    m.cross_validate_classifier(X, labels, method="svm")
    pred = m.predict(X)
    assert pred.shape == labels.shape
    assert (pred == labels).mean() > 0.95
    
def test_classifier_unknown_method(classification_data):
    X, labels = classification_data
    with pytest.raises(ValueError):
        SpectralModeler().cross_validate_classifier(X, labels, method="xyz")

def test_classifier_single_class_raises():
    X = np.random.rand(10, 20)
    with pytest.raises(ValueError):
        SpectralModeler().cross_validate_classifier(X,  ["A"] * 10)
    
def test_get_metrics_perfect():
    y = np.array([1.0, 2.0, 3.0])
    m = SpectralModeler.get_metrics(y, y)
    assert m["R2"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(0.0)
    assert m["MAE"] == pytest.approx(0.0)