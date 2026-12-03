"""
Prétraitement spectral.

Correction de baseline (polynomiale, ALS), normalisation (SNV, MSC, min-max),
lissage Savitzky-Golay, dérivées et sélection de régions.
"""

from typing import Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

from src.utils import get_logger

logger = get_logger("preprocessing")


class SpectralPreprocessor:
    """
    Ensemble d'opérations de prétraitement applicables à une matrice spectrale
    X de forme (n_samples, n_wavenumbers).

    Toutes les méthodes retournent une nouvelle matrice (pas de modification
    en place) et peuvent être chaînées via `apply_pipeline`.
    """

    def __init__(self, wavenumbers: Optional[np.ndarray] = None) -> None:
        """
        Args:
            wavenumbers: axe spectral (nécessaire pour la correction
                polynomiale pondérée par l'axe).
        """
        self.wavenumbers = None if wavenumbers is None else np.asarray(wavenumbers, float)
        self._msc_reference: Optional[np.ndarray] = None

    # --------------------------------------------------
    # Validation interne
    # --------------------------------------------------

    @staticmethod
    def _check(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError("X doit être une matrice 2D (échantillons x variables).")
        return X
    
    # --------------------------------------------------
    # Selection range spectrale
    # --------------------------------------------------  
    

    @staticmethod
    def build_range_mask(wavenumbers: np.ndarray, ranges: list) -> np.ndarray:
        """
        Construit un masque booléen incluant uniquement les points situés dans une ou plusieurs plages spectrales données.
        
        Permet de sélectionner des régions non-contigués, par exemple pour exclure la bande d'eau (1600-1700 cm-1) tout en gardant 
        les régions d'intérêt de part et d'autre.
        
        Args:
            wavenumbers: nombres d'onde, shape (n_wavenumbers,).
            ranges: liste de tuples (min, max), ex:[(900, 1200), (1550, 1750)]. Liste vide = tout conservé.
        
        Returns:
            Masque booléen, shape (n_wavenumbers,). True = point conservé.
        
        Raises:
            ValueError: si un range a min >= max, ou si aucun point des données ne tombe dans les ranges fournis
        """
        wavenumbers = np.asarray(wavenumbers, dtype=float)
        
        if not ranges:
            return np.ones(len(wavenumbers), dtype=bool)

        mask = np.zeros(len(wavenumbers), dtype=bool)
        for wn_min, wn_max in ranges:
            if wn_min >= wn_max:
                raise ValueError(
                    f"Range invalide : borne min ({wn_min}) doit être " 
                    f"strictement inférieure à la borne max ({wn_max})."
                )
            mask |= (wavenumbers >= wn_min) & (wavenumbers <= wn_max)
        if not mask.any():
            raise ValueError(
                "Aucun point spectral ne tombe dans les ranges sélectionnés."
                f"Plage disponible : [{wavenumbers.min():.1f},{wavenumbers.max(): .1f}] cm-1."
            )
        return mask
        
    def select_ranges(self, X: np.ndarray, wavenumbers: np.ndarray, ranges: list) -> tuple:
        """
        Applique une sélection de plage(s) spectrale(s) sur la matrice X.
        
        Args:
            x: matrice spectrale, shape (n_samples, n_wavenumbers).
            wavenumbers: nombres d'onde correspondants.
            ranges: liste de tuples (min, max) à conserver.
            
        Returns:
            Tuple (X_selected, wavenumbers_selected, mask).
        """
        X = np.asarray(X, dtype=float)
        mask = self.build_range_mask(wavenumbers, ranges)
        return X[:, mask], np.asarray(wavenumbers)[mask], mask
    

    # --------------------------------------------------
    # Correction de baseline
    # --------------------------------------------------

    def baseline_polynomial(self, X: np.ndarray, order: int = 3, n_iter: int = 20) -> np.ndarray:
        """
        Correction de baseline par ajustement polynomial itératif
        (modpoly : le polynôme est contraint sous le spectre).

        Args:
            X: matrice spectrale.
            order: degré du polynôme.
            n_iter: nombre d'itérations.
        """
        X = self._check(X)
        if order < 0:
            raise ValueError("L'ordre du polynôme doit être >= 0.")
        n_features = X.shape[1]
        if order >= n_features:
            raise ValueError("L'ordre du polynôme doit être < nombre de variables.")
        axis = (
            self.wavenumbers
            if self.wavenumbers is not None and len(self.wavenumbers) == n_features
            else np.arange(n_features, dtype=float)
        )
        # Normalisation de l'axe pour la stabilité numérique
        x_n = (axis - axis.mean()) / (axis.std() if axis.std() > 0 else 1.0)

        corrected = np.empty_like(X)
        for k, y in enumerate(X):
            y_fit = y.copy()
            for _ in range(n_iter):
                coefs = np.polyfit(x_n, y_fit, order)
                baseline = np.polyval(coefs, x_n)
                # Le signal ajusté ne dépasse jamais la baseline estimée
                y_fit = np.minimum(y_fit, baseline)
            corrected[k] = y - np.polyval(np.polyfit(x_n, y_fit, order), x_n)
        return corrected

    def baseline_als(
        self, X: np.ndarray, lam: float = 1e5, p: float = 0.01, n_iter: int = 10
    ) -> np.ndarray:
        """
        Correction de baseline par moindres carrés asymétriques
        (ALS, Eilers & Boelens 2005).

        Args:
            X: matrice spectrale.
            lam: paramètre de lissage (plus grand = baseline plus lisse).
            p: asymétrie (0.001-0.1 typiquement).
            n_iter: nombre d'itérations.
        """
        X = self._check(X)
        if lam <= 0 or not (0 < p < 1):
            raise ValueError("lam doit être > 0 et p dans ]0, 1[.")
        n = X.shape[1]
        # Matrice de différences secondes
        D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
        DDT = lam * D.dot(D.transpose())

        corrected = np.empty_like(X)
        for i, y in enumerate(X):
            w = np.ones(n)
            z = y
            for _ in range(n_iter):
                W = sparse.diags(w, 0, shape=(n, n))
                Z = sparse.csc_matrix(W + DDT)
                z = spsolve(Z, w * y)
                w = p * (y > z) + (1 - p) * (y < z)
            corrected[i] = y - z
        return corrected

    # --------------------------------------------------
    # Normalisation
    # --------------------------------------------------

    def snv(self, X: np.ndarray) -> np.ndarray:
        """Standard Normal Variate : centrage-réduction par spectre."""
        X = self._check(X)
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True)
        std[std == 0] = 1.0  # évite la division par zéro (spectre constant)
        return (X - mean) / std

    def msc(self, X: np.ndarray, reference: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Multiplicative Scatter Correction.

        Args:
            X: matrice spectrale.
            reference: spectre de référence (par défaut : spectre moyen,
                mémorisé pour réutilisation sur de nouvelles données).
        """
        X = self._check(X)
        if reference is None:
            if self._msc_reference is None or len(self._msc_reference) != X.shape[1]:
                self._msc_reference = X.mean(axis=0)
            reference = self._msc_reference
        reference = np.asarray(reference, float)

        corrected = np.empty_like(X)
        for i, spectrum in enumerate(X):
            # Régression spectre = a + b * référence
            b, a = np.polyfit(reference, spectrum, 1)
            if abs(b) < 1e-12:
                b = 1.0
            corrected[i] = (spectrum - a) / b
        return corrected

    def minmax(self, X: np.ndarray) -> np.ndarray:
        """Normalisation min-max par spectre dans [0, 1]."""
        X = self._check(X)
        mn = X.min(axis=1, keepdims=True)
        rng = X.max(axis=1, keepdims=True) - mn
        rng[rng == 0] = 1.0
        return (X - mn) / rng

    def normalize(self, X: np.ndarray, method: str = "snv") -> np.ndarray:
        """Dispatcher de normalisation : 'snv' | 'msc' | 'minmax' | 'none'."""
        method = method.lower()
        if method == "snv":
            return self.snv(X)
        if method == "msc":
            return self.msc(X)
        if method == "minmax":
            return self.minmax(X)
        if method == "none":
            return self._check(X)
        raise ValueError(f"Méthode de normalisation inconnue : {method}")

    # --------------------------------------------------
    # Lissage et dérivées
    # --------------------------------------------------

    def smooth(self, X: np.ndarray, window: int = 11, polyorder: int = 3) -> np.ndarray:
        """
        Lissage Savitzky-Golay.

        Args:
            window: taille de fenêtre (impaire, > polyorder).
            polyorder: ordre du polynôme local.
        """
        X = self._check(X)
        window = self._valid_window(window, polyorder, X.shape[1])
        return savgol_filter(X, window_length=window, polyorder=polyorder, axis=1)

    def derivative(
        self, X: np.ndarray, order: int = 1, window: int = 11, polyorder: int = 3
    ) -> np.ndarray:
        """
        Dérivée spectrale par Savitzky-Golay.

        Args:
            order: ordre de dérivation (0, 1 ou 2).
        """
        X = self._check(X)
        if order not in (0, 1, 2):
            raise ValueError("L'ordre de dérivation doit être 0, 1 ou 2.")

        if order == 0:
            return X.copy()
        polyorder = max(polyorder, order)
        window = self._valid_window(window, polyorder, X.shape[1])
        return savgol_filter(
            X, window_length=window, polyorder=polyorder, deriv=order, axis=1
        )

    @staticmethod
    def _valid_window(window: int, polyorder: int, n_features: int) -> int:
        """Ajuste la fenêtre SG : impaire, > polyorder, <= n_features."""
        window = int(window)
        if window % 2 == 0:
            window += 1
        window = max(window, polyorder + 1 + ((polyorder + 1) % 2 == 0))
        if window > n_features:
            window = n_features if n_features % 2 == 1 else n_features - 1
        if window <= polyorder:
            raise ValueError("Fenêtre trop petite pour l'ordre polynomial demandé.")
        return window

    # --------------------------------------------------
    # Sélection de région
    # --------------------------------------------------

    def select_region(
        self, X: np.ndarray, wavenumbers: np.ndarray, wn_min: float, wn_max: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Restreint les spectres à la région [wn_min, wn_max].

        Returns:
            (X_région, wavenumbers_région)
        """
        X = self._check(X)
        wavenumbers = np.asarray(wavenumbers, float)
        if wn_min >= wn_max:
            raise ValueError("wn_min doit être < wn_max.")
        mask = (wavenumbers >= wn_min) & (wavenumbers <= wn_max)
        if mask.sum() < 3:
            raise ValueError("La région sélectionnée contient moins de 3 points.")
        return X[:, mask], wavenumbers[mask]

    # --------------------------------------------------
    # Pipeline complet
    # --------------------------------------------------

    def apply_pipeline(self, X: np.ndarray, params: dict) -> np.ndarray:
        """
        Applique la chaîne : baseline -> lissage -> dérivée -> normalisation.

        params: dictionnaire de paramètres (cf. config.DEFAULT_PREPROCESSING).
        """
        Xp = self._check(X)

        baseline = params.get("baseline_method", "none")
        if baseline == "polynomial":
            Xp = self.baseline_polynomial(Xp, order=params.get("baseline_poly_order", 3))
        elif baseline == "als":
            Xp = self.baseline_als(
                Xp,
                lam=params.get("als_lambda", 1e5),
                p=params.get("als_p", 0.01),
                n_iter=params.get("als_n_iter", 10),
            )
        if params.get("smoothing", False):
            Xp = self.smooth(Xp, params.get("sg_window", 11), params.get("sg_polyorder", 3))
        deriv = params.get("derivative_order", 0)
        if deriv > 0:
            Xp = self.derivative(
                Xp, deriv, params.get("sg_window", 11), params.get("sg_polyorder", 3)
            )
        Xp = self.normalize(Xp, params.get("normalization", "none"))
        logger.debug("Pipeline appliqué : %s", params)
        return Xp