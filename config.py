"""
Configuration globale de l'application Spectral App.

Centralise les constantes : chemins, paramètres par défaut,
options d'interface et palettes de couleurs.
"""

from pathlib import Path
from typing import Dict, List

# -----------------------------------------------------------
# Chemins
# -----------------------------------------------------------

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
LOG_DIR: Path = BASE_DIR / "logs"

# -----------------------------------------------------------
# Application
# -----------------------------------------------------------

APP_TITLE: str = "Spectral App - Visualisation & Modélisation"
APP_ICON: str = "📊"
APP_VERSION: str = "1.0.0"

# Formats de fichiers acceptés à l'upload

ALLOWED_EXTENSIONS: List[str] = ["csv", "xlsx", "xls", "jdx", "dx"]
MAX_UPLOAD_SIZE_MB: int = 200

# -----------------------------------------------------------
# Paramètres de prétraitement par défaut
# -----------------------------------------------------------

DEFAULT_PREPROCESSING: Dict = {
    "baseline_method": "none",  # none | polynomial | als
    "baseline_poly_order": 3,
    "als_lambda": 1e5,
    "als_p": 0.01,
    "als_n_iter": 10,
    "normalization": "none",  # none | snv | msc | minmax
    "smoothing": False,
    "sg_window": 11,
    "sg_polyorder": 3,
    "derivative_order": 0,  # 0 | 1 | 2
}

# -----------------------------------------------------------
# Paramètres de modélisation par défaut
# -----------------------------------------------------------

DEFAULT_MODELING: Dict = {
    "pca_n_components": 5,
    "pls_n_components": 5,
    "cv_folds": 5,
    "svm_kernel": "rbf",
    "svm_C": 1.0,
    "rf_n_estimators": 100,
    "random_state": 42,
}

# -----------------------------------------------------------
# Visualisation
# -----------------------------------------------------------

PLOT_HEIGHT: int = 500
PLOT_TEMPLATE: str = "plotly_white"
COLORSCALE: str = "Viridis"
COLOR_PALETTE: List[str] = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]
MAX_SPECTRA_DISPLAY: int = 200  # limite d'affichage pour la performance

# -----------------------------------------------------------
# Logging
# -----------------------------------------------------------

LOG_FILE: str = "spectral_app.log"
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"