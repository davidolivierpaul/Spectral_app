"""
modeling.py
-----------
Machine learning models for spectral data analysis

Available models:
    - PCA   : Principal Component Analysis (exploratory)
    - PLS   : Partial Least Squares regression
    - SVM   : Support Vector Machine (classification / regression)
    - RF    : Random Forest (classification / regression)

All models include:
    - Cross-validation (optionally grouped, e.g. by batch)
    - Performance metrics
    - Feature importance / loadings

Inputs `X` / `spectra` can be a numpy array or a DataFrame
(one row per spectrum, one column per wavenumber).

API used by app.py:
    m = SpectralModeler(random_state)
    m.fit_pca(X, n_components, scale=False)      -> scores, loadings, explained_variance_ratio
    m.fit_pls(X, y, n_lv, cross_validate=False)
    m.predict(X); m.get_metrics(y, y_pred)       -> {"R2", "RMSE", "MAE"}
    m.cross_validate_pls(X, y, n_lv, folds)      -> R2_cv, RMSECV, y_pred_cv
    m.get_pls_coefficients()
    m.cross_validate_classifier(X, labels, "svm" | "rf", folds, **kwargs)
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC, SVR

import config
from src.utils import get_logger

logger = get_logger("modeling")


def _cfg(key: str, default: Any) -> Any:
    """Read config.DEFAULT_MODELING[key], with a default fallback."""
    return getattr(config, "DEFAULT_MODELING", {}).get(key, default)


class SpectralModeler:
    """
    Trains and evaluates machine learning models on spectral data.

    Attributes:
        model          : Fitted model object
        scaler         : StandardScaler instance (used by PCA)
        results        : Dictionary of performance metrics
        model_type     : String identifier of the current model
        label_encoder  : LabelEncoder used for classification targets
        feature_names  : Names of the spectral variables
        random_state   : Seed for CV shuffling and Random Forest
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.results: Dict[str, Any] = {}
        self.model_type: Optional[str] = None
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: Optional[list] = None
        self._pca_scaled = False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _to_array(self, X, set_names: bool = False) -> np.ndarray:
        """Convert a DataFrame / array to a 2D float array."""
        if isinstance(X, pd.DataFrame):
            names = list(X.columns)
            arr = X.to_numpy(dtype=float)
        else:
            arr = np.asarray(X, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            names = list(range(arr.shape[1]))
        if set_names:
            self.feature_names = names
        return arr

    def _make_cv(self, folds: int, groups=None, y=None, classification: bool = False):
        """
        Build the cross-validation splitter.

        With `groups` (e.g. batch ids) a GroupKFold is used, so that spectra
        from the same batch never end up in both train and test sets.
        Without groups, spectra from one batch are autocorrelated and random
        folds give over-optimistic scores.
        """
        if groups is not None:
            n_groups = len(np.unique(groups))
            if n_groups < 2:
                raise ValueError("At least 2 distinct groups are needed for grouped CV")
            return GroupKFold(n_splits=min(folds, n_groups))
        if classification:
            min_class = int(np.bincount(y).min())
            n_splits = min(folds, min_class)
            if n_splits < 2:
                raise ValueError("Each class needs at least 2 samples for cross-validation")
            return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        return KFold(n_splits=folds, shuffle=True, random_state=self.random_state)

    @staticmethod
    def _limit_components(n_comp: int, n_samples: int, n_features: int, cv=None) -> int:
        """Cap the number of PLS components to what the data / CV folds allow."""
        n_train = n_samples
        if cv is not None:
            n_train = n_samples - int(np.ceil(n_samples / cv.get_n_splits()))
        return int(max(1, min(n_comp, n_train - 1, n_features)))

    @staticmethod
    def get_metrics(y_true, y_pred) -> Dict[str, float]:
        """Regression metrics: R2, RMSE and MAE."""
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        return {
            "R2": float(r2_score(y_true, y_pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
        }

    def _regression_results(self, y, y_pred_cv, y_pred_cal) -> Dict[str, Any]:
        cv_m = self.get_metrics(y, y_pred_cv)
        cal_m = self.get_metrics(y, y_pred_cal)
        return {
            "r2_cv": cv_m["R2"],
            "rmse_cv": cv_m["RMSE"],
            "r2_cal": cal_m["R2"],
            "rmse_cal": cal_m["RMSE"],
            "y_true": y,
            "y_pred_cv": y_pred_cv,
            "y_pred_cal": y_pred_cal,
        }

    def _encode_labels(self, y) -> np.ndarray:
        self.label_encoder = LabelEncoder()
        return self.label_encoder.fit_transform(np.asarray(y).astype(str))

    def _classification_results(self, y_enc, y_pred_cv, y_pred_cal) -> Dict[str, Any]:
        classes = [str(c) for c in self.label_encoder.classes_]
        idx = np.arange(len(classes))
        cm = confusion_matrix(y_enc, y_pred_cv, labels=idx)
        return {
            "accuracy_cv": accuracy_score(y_enc, y_pred_cv),
            "accuracy_cal": accuracy_score(y_enc, y_pred_cal),
            "f1_macro_cv": f1_score(y_enc, y_pred_cv, average="macro", zero_division=0),
            "confusion_matrix_cv": cm,
            "classification_report_cv": classification_report(
                y_enc,
                y_pred_cv,
                labels=idx,
                target_names=classes,
                output_dict=True,
                zero_division=0,
            ),
            "classes": classes,
            "y_true": self.label_encoder.inverse_transform(y_enc),
            "y_pred_cv": self.label_encoder.inverse_transform(y_pred_cv),
            "y_pred_cal": self.label_encoder.inverse_transform(y_pred_cal),
        }

    def _build_classifier(self, method: str, **kw):
        """Build an SVM (scaled) or Random Forest classifier."""
        if method == "svm":
            C = kw.get("C")
            return make_pipeline(
                StandardScaler(),
                SVC(
                    kernel=kw.get("kernel") or _cfg("svm_kernel", "rbf"),
                    C=C if C is not None else _cfg("svm_C", 1.0),
                    gamma=kw.get("gamma", "scale"),
                ),
            )
        if method == "rf":
            return RandomForestClassifier(
                n_estimators=kw.get("n_estimators") or _cfg("rf_n_estimators", 100),
                max_depth=kw.get("max_depth"),
                random_state=self.random_state,
                n_jobs=-1,
            )
        raise ValueError(f"Unknown classification method '{method}' (use 'svm' or 'rf')")

    # ------------------------------------------------------------------
    # --- PCA
    # ------------------------------------------------------------------
    def fit_pca(
        self,
        spectra,
        n_components: Optional[int] = None,
        scale: bool = True,
    ) -> Dict[str, Any]:
        """
        Fit PCA model to spectral data.

        Args:
            spectra      : Input spectra (array or DataFrame)
            n_components : Number of principal components
            scale        : Whether to standardize before PCA

        Returns:
            Dictionary with keys: scores, loadings, explained_variance_ratio
            (alias: explained_variance), cumulative_variance, model
        """
        X = self._to_array(spectra, set_names=True)
        n_comp = n_components or _cfg("pca_n_components", 5)
        n_comp = int(min(n_comp, min(X.shape)))

        self._pca_scaled = scale
        if scale:
            X = self.scaler.fit_transform(X)

        pca = PCA(n_components=n_comp, random_state=self.random_state)
        scores = pca.fit_transform(X)

        self.model = pca
        self.model_type = "pca"

        evr = pca.explained_variance_ratio_
        self.results = {
            "scores": scores,
            "loadings": pca.components_,
            "explained_variance_ratio": evr,
            "explained_variance": evr,
            "cumulative_variance": np.cumsum(evr),
            "n_components": n_comp,
            "model": pca,
        }

        logger.info(
            "PCA fitted: %d components, %.1f%% variance explained",
            n_comp,
            self.results["cumulative_variance"][-1] * 100,
        )
        return self.results

    # ------------------------------------------------------------------
    # --- PLS Regression
    # ------------------------------------------------------------------
    @staticmethod
    def _pls_vip(pls: PLSRegression) -> np.ndarray:
        """Variable Importance in Projection (single-target PLS)."""
        t = pls.x_scores_
        w = pls.x_weights_
        q = pls.y_loadings_[0]
        p = w.shape[0]
        ss = (q**2) * np.sum(t**2, axis=0)
        w_norm = w / np.linalg.norm(w, axis=0)
        return np.sqrt(p * (w_norm**2 @ ss) / ss.sum())

    def fit_pls(
        self,
        spectra,
        y,
        n_components: Optional[int] = None,
        cv_folds: Optional[int] = None,
        groups: Optional[np.ndarray] = None,
        cross_validate: bool = True,
    ) -> Dict[str, Any]:
        """
        Fit a PLS regression model (optionally with cross-validation).

        Args:
            spectra        : Input spectra (array or DataFrame)
            y              : Target variable array
            n_components   : Number of PLS components (latent variables)
            cv_folds       : Number of cross-validation folds
            groups         : Optional group labels (e.g. batch ids) for grouped CV
            cross_validate : If False, only the calibration fit is done

        Returns:
            Dictionary with r2_cal, rmse_cal (+ r2_cv, rmse_cv, y_pred_cv if
            cross_validate), loadings, VIP scores and the model.
        """
        X = self._to_array(spectra, set_names=True)
        y = np.asarray(y, dtype=float).ravel()
        n_comp = n_components or _cfg("pls_n_components", 5)
        folds = cv_folds or _cfg("cv_folds", 5)

        cv = self._make_cv(folds, groups) if cross_validate else None
        n_comp = self._limit_components(n_comp, len(y), X.shape[1], cv)

        pls = PLSRegression(n_components=n_comp)
        pls.fit(X, y)
        y_pred_cal = pls.predict(X).ravel()

        self.model = pls
        self.model_type = "pls"

        if cross_validate:
            y_pred_cv = cross_val_predict(
                PLSRegression(n_components=n_comp), X, y, cv=cv, groups=groups
            ).ravel()
            results = self._regression_results(y, y_pred_cv, y_pred_cal)
            results["cv_folds"] = cv.get_n_splits()
        else:
            cal = self.get_metrics(y, y_pred_cal)
            results = {
                "r2_cal": cal["R2"],
                "rmse_cal": cal["RMSE"],
                "y_true": y,
                "y_pred_cal": y_pred_cal,
            }

        results.update(
            {
                "n_components": n_comp,
                "x_loadings": pls.x_loadings_,
                "y_loadings": pls.y_loadings_,
                "vip": self._pls_vip(pls),
                "model": pls,
            }
        )
        self.results = results

        logger.info("PLS fitted: %d components | R2(cal) = %.4f", n_comp, results["r2_cal"])
        return self.results

    def cross_validate_pls(
        self,
        spectra,
        y,
        n_components: Optional[int] = None,
        cv_folds: Optional[int] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Cross-validate a PLS model.

        Returns:
            {"R2_cv" (Q²), "RMSECV", "MAE_cv", "y_pred_cv", "n_components", "cv_folds"}
        """
        X = self._to_array(spectra)
        y = np.asarray(y, dtype=float).ravel()
        n_comp = n_components or _cfg("pls_n_components", 5)
        folds = cv_folds or _cfg("cv_folds", 5)

        cv = self._make_cv(folds, groups)
        n_comp = self._limit_components(n_comp, len(y), X.shape[1], cv)
        y_pred_cv = cross_val_predict(
            PLSRegression(n_components=n_comp), X, y, cv=cv, groups=groups
        ).ravel()
        m = self.get_metrics(y, y_pred_cv)
        return {
            "R2_cv": m["R2"],
            "RMSECV": m["RMSE"],
            "MAE_cv": m["MAE"],
            "y_pred_cv": y_pred_cv,
            "n_components": n_comp,
            "cv_folds": cv.get_n_splits(),
        }

    def get_pls_coefficients(self) -> np.ndarray:
        """Regression coefficients of the fitted PLS model (1D, one per variable)."""
        if self.model_type != "pls":
            raise ValueError("Fit a PLS model first (fit_pls)")
        return np.ravel(self.model.coef_)

    def optimize_pls_components(
        self,
        spectra,
        y,
        max_components: int = 15,
        cv_folds: int = 5,
        groups: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Find optimal number of PLS components by minimizing RMSECV.

        Returns:
            Tuple of (components_range, rmsecv_values, optimal_n_components)
        """
        X = self._to_array(spectra)
        y = np.asarray(y, dtype=float).ravel()

        cv = self._make_cv(cv_folds, groups)
        max_comp = self._limit_components(max_components, len(y), X.shape[1], cv)

        rmsecv_values = []
        components_range = np.arange(1, max_comp + 1)

        for n in components_range:
            pls = PLSRegression(n_components=int(n))
            y_pred = cross_val_predict(pls, X, y, cv=cv, groups=groups).ravel()
            rmsecv_values.append(np.sqrt(mean_squared_error(y, y_pred)))

        rmsecv_values = np.array(rmsecv_values)
        optimal = int(components_range[np.argmin(rmsecv_values)])

        logger.info("Optimal PLS components: %d (RMSECV = %.4f)", optimal, rmsecv_values.min())
        return components_range, rmsecv_values, optimal

    # ------------------------------------------------------------------
    # --- Classification (used by the app)
    # ------------------------------------------------------------------
    def cross_validate_classifier(
        self,
        spectra,
        labels,
        method: str = "svm",
        cv_folds: Optional[int] = None,
        groups: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Cross-validate an SVM ('svm') or Random Forest ('rf') classifier, then
        fit it on all data.

        kwargs: kernel, C, gamma (svm) | n_estimators, max_depth (rf)

        Returns:
            Dict with accuracy, f1_macro, confusion_matrix, class_names,
            y_pred_cv, classification report, model.
        """
        X = self._to_array(spectra, set_names=True)
        y_enc = self._encode_labels(labels)
        folds = cv_folds or _cfg("cv_folds", 5)

        cv = self._make_cv(folds, groups, y_enc, classification=True)
        model = self._build_classifier(method, **kwargs)

        y_pred_cv = cross_val_predict(model, X, y_enc, cv=cv, groups=groups)
        model.fit(X, y_enc)
        y_pred_cal = model.predict(X)

        res = self._classification_results(y_enc, y_pred_cv, y_pred_cal)
        results = {
            **res,
            "accuracy": res["accuracy_cv"],
            "f1_macro": res["f1_macro_cv"],
            "confusion_matrix": res["confusion_matrix_cv"],
            "class_names": res["classes"],
            "method": method,
            "cv_folds": cv.get_n_splits(),
            "model": model,
        }
        if method == "rf":
            results["feature_importance"] = pd.Series(
                model.feature_importances_, index=self.feature_names
            )

        self.results = results
        self.model = model
        self.model_type = f"{method}_classification"
        logger.info(
            "%s classifier: accuracy(CV) = %.4f | F1 macro = %.4f",
            method.upper(),
            results["accuracy"],
            results["f1_macro"],
        )
        return results

    # ------------------------------------------------------------------
    # --- SVM (classification / regression)
    # ------------------------------------------------------------------
    def fit_svm(
        self,
        spectra,
        y,
        task: str = "classification",
        kernel: Optional[str] = None,
        C: Optional[float] = None,
        gamma: Any = "scale",
        cv_folds: Optional[int] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Fit a Support Vector Machine with cross-validation.

        The scaler is part of a pipeline, so it is re-fitted inside each
        cross-validation fold (no information leaks from the test fold).

        Args:
            task : "classification" or "regression"
        """
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")

        kernel = kernel or _cfg("svm_kernel", "rbf")
        C = C if C is not None else _cfg("svm_C", 1.0)
        folds = cv_folds or _cfg("cv_folds", 5)
        X = self._to_array(spectra, set_names=True)

        if task == "classification":
            y_enc = self._encode_labels(y)
            cv = self._make_cv(folds, groups, y_enc, classification=True)
            model = self._build_classifier("svm", kernel=kernel, C=C, gamma=gamma)

            y_pred_cv = cross_val_predict(model, X, y_enc, cv=cv, groups=groups)
            model.fit(X, y_enc)
            y_pred_cal = model.predict(X)

            self.results = self._classification_results(y_enc, y_pred_cv, y_pred_cal)
            msg = f"accuracy(CV) = {self.results['accuracy_cv']:.4f}"
        else:
            y = np.asarray(y, dtype=float).ravel()
            cv = self._make_cv(folds, groups)
            model = TransformedTargetRegressor(
                regressor=make_pipeline(StandardScaler(), SVR(kernel=kernel, C=C, gamma=gamma)),
                transformer=StandardScaler(),
            )

            y_pred_cv = cross_val_predict(model, X, y, cv=cv, groups=groups).ravel()
            model.fit(X, y)
            y_pred_cal = model.predict(X).ravel()

            self.results = self._regression_results(y, y_pred_cv, y_pred_cal)
            msg = f"R2(CV) = {self.results['r2_cv']:.4f}"

        self.results.update(
            {"task": task, "kernel": kernel, "C": C, "cv_folds": cv.get_n_splits(), "model": model}
        )
        self.model = model
        self.model_type = f"svm_{task}"

        logger.info("SVM (%s, %s) fitted: %s", task, kernel, msg)
        return self.results

    # ------------------------------------------------------------------
    # --- Random Forest (classification / regression)
    # ------------------------------------------------------------------
    def fit_random_forest(
        self,
        spectra,
        y,
        task: str = "classification",
        n_estimators: Optional[int] = None,
        max_depth: Optional[int] = None,
        cv_folds: Optional[int] = None,
        groups: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Fit a Random Forest with cross-validation and feature importance.

        Args:
            task : "classification" or "regression"
        """
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")

        n_estimators = n_estimators or _cfg("rf_n_estimators", 100)
        folds = cv_folds or _cfg("cv_folds", 5)
        X = self._to_array(spectra, set_names=True)

        if task == "classification":
            y_enc = self._encode_labels(y)
            cv = self._make_cv(folds, groups, y_enc, classification=True)
            model = self._build_classifier("rf", n_estimators=n_estimators, max_depth=max_depth)

            y_pred_cv = cross_val_predict(model, X, y_enc, cv=cv, groups=groups)
            model.fit(X, y_enc)
            y_pred_cal = model.predict(X)

            self.results = self._classification_results(y_enc, y_pred_cv, y_pred_cal)
            msg = f"accuracy(CV) = {self.results['accuracy_cv']:.4f}"
        else:
            y = np.asarray(y, dtype=float).ravel()
            cv = self._make_cv(folds, groups)
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=self.random_state,
                n_jobs=-1,
            )

            y_pred_cv = cross_val_predict(model, X, y, cv=cv, groups=groups).ravel()
            model.fit(X, y)
            y_pred_cal = model.predict(X).ravel()

            self.results = self._regression_results(y, y_pred_cv, y_pred_cal)
            msg = f"R2(CV) = {self.results['r2_cv']:.4f}"

        self.results.update(
            {
                "task": task,
                "n_estimators": n_estimators,
                "cv_folds": cv.get_n_splits(),
                "feature_importance": pd.Series(
                    model.feature_importances_, index=self.feature_names
                ),
                "model": model,
            }
        )
        self.model = model
        self.model_type = f"rf_{task}"

        logger.info("Random Forest (%s) fitted: %s", task, msg)
        return self.results

    # ------------------------------------------------------------------
    # --- Feature importance / loadings
    # ------------------------------------------------------------------
    def get_feature_importance(self, top_n: int = 20, component: int = 0) -> pd.DataFrame:
        """
        Most important spectral variables of the current model.

        - PCA : absolute loadings of the chosen component (0 = PC1)
        - PLS : VIP scores (VIP > 1 = important variable)
        - RF  : impurity-based feature importances

        Returns:
            DataFrame with columns [feature, importance], sorted descending.
        """
        if self.model is None:
            raise ValueError("Fit a model first")

        if self.model_type == "pca":
            values = np.abs(self.results["loadings"][component])
            label = f"|loading| PC{component + 1}"
        elif self.model_type == "pls":
            values = self.results["vip"]
            label = "VIP"
        elif self.model_type and self.model_type.startswith("rf_"):
            values = self.results["feature_importance"].values
            label = "RF importance"
        else:
            raise ValueError(f"Feature importance is not available for model '{self.model_type}'")

        df = pd.DataFrame({"feature": self.feature_names, "importance": values})
        df = df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
        df.attrs["metric"] = label
        return df

    # ------------------------------------------------------------------
    # --- Prediction
    # ------------------------------------------------------------------
    def predict(self, spectra) -> np.ndarray:
        """
        Apply the fitted model to new spectra.

        Returns PCA scores, predicted values (PLS / regression) or predicted
        class labels (classification).
        """
        if self.model is None:
            raise ValueError("Fit a model first")

        X = self._to_array(spectra)

        if self.model_type == "pca":
            if self._pca_scaled:
                X = self.scaler.transform(X)
            return self.model.transform(X)

        if self.model_type == "pls":
            return self.model.predict(X).ravel()

        pred = self.model.predict(X)
        if self.model_type.endswith("classification"):
            return self.label_encoder.inverse_transform(pred.astype(int))
        return np.asarray(pred).ravel()