"""
Fonctions utilitaires : validation, export et configuration du logging.
"""

import io
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config

# -----------------------------------------------------
# Logging (monitoring et suivi des erreurs)
# -----------------------------------------------------


def setup_logging(level: Optional[str] = None) -> logging.Logger:
    """
    Configure le logging de l'application (console + fichier rotatif).

    Args:
        level: Niveau de log ("DEBUG", "INFO", ...). Par défaut, lit la
            variable d'environnement LOG_LEVEL, sinon "INFO".

    Returns:
        Le logger racine de l'application.
    """
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_level = getattr(logging, level_name, logging.INFO)

    logger = logging.getLogger("spectral_app")
    logger.setLevel(log_level)

    # Eviter les doublons de handlers (rechargements Streamlit)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(config.LOG_FORMAT)

    # Handler console
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    # Handler fichier avec rotation (5 Mo x 3 fichiers)
    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            config.LOG_DIR / config.LOG_FILE,
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        logger.warning("Impossible de créer le fichier de log : %s", exc)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Retourne un logger enfant du logger principal de l'application."""
    return logging.getLogger(f"spectral_app.{name}")


# -----------------------------------------------------
# Validation
# -----------------------------------------------------


def validate_spectral_array(X: np.ndarray, min_samples: int = 2, min_features: int = 3) -> None:
    """
    Valide une matrice spectrale (échantillons x variables).

    Raises:
        ValueError: Si la matrice est invalide (dimensions, NaN, inf, taille).
    """
    if not isinstance(X, np.ndarray):
        raise ValueError("Les données spectrales doivent être un np.ndarray.")
    if X.ndim != 2:
        raise ValueError(f"La matrice doit être 2D, reçu {X.ndim}D.")
    if X.shape[0] < min_samples:
        raise ValueError(f"Au moins {min_samples} échantillons requis (reçu {X.shape[0]}).")
    if X.shape[1] < min_features:
        raise ValueError(f"Au moins {min_features} variables requises (reçu {X.shape[1]}).")
    if not np.all(np.isfinite(X)):
        raise ValueError("La matrice contient des valeurs NaN ou infinies.")


def validate_wavenumbers(wavenumbers: np.ndarray, n_features: int) -> None:
    """Vérifie que l'axe spectral est cohérent avec la matrice."""
    if len(wavenumbers) != n_features:
        raise ValueError(
            f"L'axe spectral ({len(wavenumbers)}) ne correspond pas "
            f"au nombre de variables ({n_features})."
        )
    diffs = np.diff(wavenumbers)
    if not (np.all(diffs > 0) or np.all(diffs < 0)):
        raise ValueError("L'axe spectral doit être strictement monotone.")


# -----------------------------------------------------
# Valeurs manquantes
# -----------------------------------------------------


def valid_target_mask(values) -> np.ndarray:
    """
    Masque booléen des valeurs renseignées d'une cible.

    Numérique : valeur finie (ni NaN ni inf). Autre (classes) : ni NaN/None
    ni chaîne vide ou textuellement manquante ("nan", "none", "na", "n/a").
    """
    ser = pd.Series(np.asarray(values, dtype=object).ravel())
    num = pd.to_numeric(ser, errors="coerce")
    if num.notna().sum() == ser.notna().sum():  # cible numérique
        return np.isfinite(num.to_numpy(dtype=float))
    text = ser.astype(str).str.strip().str.lower()
    missing = text.isin(["", "nan", "none", "na", "n/a", "<na>"])
    return (ser.notna() & ~missing).to_numpy()


def expand_to_full(values, mask: np.ndarray) -> np.ndarray:
    """Replace `values` (lignes valides) à leur place dans un vecteur complet, NaN ailleurs."""
    out = np.full(len(mask), np.nan)
    out[np.asarray(mask, dtype=bool)] = np.asarray(values, dtype=float).ravel()
    return out


# -----------------------------------------------------
# Export
# -----------------------------------------------------


def dataframe_to_csv_bytes(df: pd.DataFrame, index: bool = True) -> bytes:
    """Convertit un DataFrame en bytes CSV (UTF-8) pour téléchargement."""
    return df.to_csv(index=index).encode("utf-8")


def dataframes_to_excel_bytes(sheets: dict, index: bool = True) -> bytes:
    """
    Convertit un dictionnaire {nom_feuille: DataFrame} en fichier Excel.

    Args:
        sheets: dictionnaire de DataFrames.
        index: inclure l'index dans les feuilles.

    Returns:
        Contenu binaire du fichier .xlsx.
    """
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            # Excel limite les noms de feuille à 31 caractères
            df.to_excel(writer, sheet_name=str(name)[:31], index=index)
    return buffer.getvalue()


def ensure_dir(path: Path) -> Path:
    """Crée un dossier s'il n'existe pas et le retourne."""
    path.mkdir(parents=True, exist_ok=True)
    return path