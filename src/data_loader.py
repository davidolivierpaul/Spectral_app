"""
Chargement, validation et gestion des métadonnées spectrales.

Formats supportés : CSV, Excel (.xlsx/.xls), JCAMP-DX (.jdx/.dx).
"""

import io
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.utils import get_logger, validate_spectral_array, validate_wavenumbers

logger = get_logger("data_loader")


@dataclass
class SpectralDataset:
    """Conteneur pour un jeu de données spectrales."""

    X: np.ndarray               # (n_samples, n_wavenumbers)
    wavenumbers: np.ndarray     # (n_wavenumbers,)
    sample_ids: List[str]       # identifiants des échantillons
    metadata: pd.DataFrame = field(default_factory=pd.DataFrame)
    source_name: str = ""
    # Rapport des valeurs manquantes (rempli au chargement) :
    #   spectral_nan, spectra_affected, dropped_columns, metadata_nan {col: n}
    nan_report: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def to_dataframe(self) -> pd.DataFrame:
        """Retourne les spectres sous forme de DataFrame."""
        return pd.DataFrame(self.X, index=self.sample_ids, columns=self.wavenumbers)


class SpectralDataLoader:
    """
    Chargeur de données spectrales multi-formats.

    Convention pour CSV/Excel : les colonnes dont le nom est numérique
    (ex. `600.5`) ou préfixé `wn_` (ex. `wn_1004.0`) sont interprétées comme
    les variables spectrales (nombres d'ondes); les autres colonnes sont
    traitées comme métadonnées (cibles, classes...).
    """

    SUPPORTED_EXTENSIONS = ("csv", "xlsx", "xls", "jdx", "dx")

    def __init__(
        self,
        metadata_columns: Optional[List[str]] = None,
        max_nan_fraction: float = 0.2,
    ) -> None:
        """
        Args:
            metadata_columns: colonnes à forcer comme métadonnées
                (même si leur nom est numérique).
            max_nan_fraction: part maximale de NaN tolérée par spectre
                (au-delà, le chargement échoue avec la liste des spectres).
        """
        self.metadata_columns = metadata_columns or []
        self.max_nan_fraction = max_nan_fraction

    # ----------------------------------------------------------------------------
    # Point d'entrée principal
    # ----------------------------------------------------------------------------

    def load(
        self,
        file: Union[str, io.BytesIO, Any],
        filename: Optional[str] = None,
    ) -> SpectralDataset:
        """
        Charge un fichier spectral selon son extension.

        Args:
            file: chemin ou objet fichier (ex. UploadedFile de Streamlit).
            filename: nom du fichier (requis si `file` est un buffer).

        Returns:
            SpectralDataset validé

        Raises:
            ValueError: format non supporté ou données invalides.
        """
        name = filename or getattr(file, "name", None) or str(file)
        ext = name.rsplit(".", 1)[1].lower() if "." in name else ""

        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Format '.{ext}' non supporté. "
                f"Formats acceptés : {self.SUPPORTED_EXTENSIONS}"
            )

        logger.info("Chargement du fichier : %s", name)
        try:
            if ext == "csv":
                dataset = self._load_csv(file, name)
            elif ext in ("xlsx", "xls"):
                dataset = self._load_excel(file, name)
            else:
                dataset = self._load_dx(file, name)
        except Exception as exc:
            logger.error("Échec du chargement de %s : %s", name, exc)
            raise

        self.validate(dataset)
        logger.info(
            "Fichier chargé : %d échantillons x %d variables",
            dataset.n_samples,
            dataset.n_features,
        )
        return dataset

    # ----------------------------------------------------------------------------
    # Chargeurs par format
    # ----------------------------------------------------------------------------

    def _load_csv(self, file: Any, name: str) -> SpectralDataset:
        """Charge un CSV (détection automatique du séparateur)."""
        if hasattr(file, "seek"):
            file.seek(0)
        df = self._read_csv(file)
        return self._dataframe_to_dataset(df, name)

    @staticmethod
    def _read_csv(file: Any) -> pd.DataFrame:
        """
        Lit un CSV. Le séparateur est détecté sur la 1re ligne (`,` `;` tabulation)
        pour utiliser le moteur C, beaucoup plus rapide que `sep=None` (moteur
        Python) sur de gros fichiers spectraux. Repli sur la détection automatique.
        """
        if hasattr(file, "seek") and hasattr(file, "readline"):
            file.seek(0)
            first = file.readline()
            file.seek(0)
            header = first.decode("utf-8", errors="ignore") if isinstance(first, bytes) else first
            counts = {sep: header.count(sep) for sep in (",", ";", "\t")}
            sep, n = max(counts.items(), key=lambda kv: kv[1])
            if n > 0:
                return pd.read_csv(file, sep=sep)
            file.seek(0)
        return pd.read_csv(file, sep=None, engine="python")

    def _load_excel(self, file: Any, name: str) -> SpectralDataset:
        """Charge la première feuille d'un fichier Excel."""
        if hasattr(file, "seek"):
            file.seek(0)
        engine = "xlrd" if name.lower().endswith(".xls") else "openpyxl"
        df = pd.read_excel(file, engine=engine)
        return self._dataframe_to_dataset(df, name)

    def _load_dx(self, file: Any, name: str) -> SpectralDataset:
        """
        Charge un fichier JCAMP-DX simple (un spectre, format XYDATA=(X++(Y..Y))).

        Implémentation légère : suffisante pour les fichiers courants.
        """
        if hasattr(file, "read"):
            if hasattr(file, "seek"):
                file.seek(0)
            raw = file.read()
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
        else:
            with open(file, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()

        meta: Dict[str, str] = {}
        x_vals: List[float] = []
        y_vals: List[float] = []
        in_data = False
        xfactor, yfactor = 1.0, 1.0

        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith("##"):
                key, _, value = line[2:].partition("=")
                key = key.strip().upper()
                value = value.strip()
                if key in ("XYDATA", "XYPOINTS", "PEAK TABLE"):
                    in_data = True
                    continue
                if key == "END":
                    in_data = False
                    continue
                if key == "XFACTOR":
                    xfactor = float(value)
                elif key == "YFACTOR":
                    yfactor = float(value)
                meta[key] = value
                continue
            if in_data:
                # Remplace les séparateurs par des espaces
                tokens = re.split(r"[\s,;]+", line)
                nums = []
                for tok in tokens:
                    try:
                        nums.append(float(tok))
                    except ValueError:
                        continue
                if len(nums) >= 2:
                    x0 = nums[0] * xfactor
                    ys = [v * yfactor for v in nums[1:]]
                    # Format X++(Y..Y) : un X de départ, plusieurs Y
                    if len(ys) == 1:
                        x_vals.append(x0)
                        y_vals.append(ys[0])
                    else:
                        step = float(meta.get("DELTAX", 1.0))
                        for i, y in enumerate(ys):
                            x_vals.append(x0 + i * step)
                            y_vals.append(y)

        if not x_vals:
            raise ValueError("Aucune donnée spectrale trouvée dans le fichier JCAMP-DX.")

        order = np.argsort(x_vals)
        wavenumbers = np.asarray(x_vals)[order]
        spectrum = np.asarray(y_vals)[order]

        metadata = pd.DataFrame(
            [{k: v for k, v in meta.items() if k in ("TITLE", "DATA TYPE", "ORIGIN", "OWNER")}]
        )
        return SpectralDataset(
            X=spectrum.reshape(1, -1),
            wavenumbers=wavenumbers,
            sample_ids=[meta.get("TITLE", name)],
            metadata=metadata,
            source_name=name,
        )

    # ----------------------------------------------------------------------------
    # Conversion DataFrame -> SpectralDataset
    # ----------------------------------------------------------------------------

    def _dataframe_to_dataset(self, df: pd.DataFrame, name: str) -> SpectralDataset:
        """Sépare un DataFrame en spectres (colonnes numériques) et métadonnées."""
        if df.empty:
            raise ValueError("Le fichier est vide.")
        spectral_cols: List[Any] = []
        meta_cols: List[Any] = []
        wn_values: List[float] = []

        for col in df.columns:
            if col in self.metadata_columns:
                meta_cols.append(col)
                continue
            parsed = self._parse_wavenumber(col)
            if parsed is None:
                meta_cols.append(col)
            else:
                spectral_cols.append(col)
                wn_values.append(parsed)

        if len(spectral_cols) < 3:
            raise ValueError(
                "Aucune colonne spectrale détectée. Les noms de colonnes "
                "doivent être numériques (ex: 600, 601.5 ou `wn_600.0`)."
            )

        X = df[spectral_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        wavenumbers = np.asarray(wn_values, dtype=float)

        # Tri par ordre croissant de nombre d'onde
        order = np.argsort(wavenumbers)
        wavenumbers = wavenumbers[order]
        X = X[:, order]

        # Colonnes spectrales entièrement vides : supprimées (les interpoler
        # inventerait des données à partir des voisines)
        empty_cols = np.isnan(X).all(axis=0)
        dropped_columns = wavenumbers[empty_cols].tolist()
        if empty_cols.any():
            logger.warning("%d colonnes spectrales entièrement vides supprimées.", empty_cols.sum())
            X = X[:, ~empty_cols]
            wavenumbers = wavenumbers[~empty_cols]
            if X.shape[1] < 3:
                raise ValueError("Moins de 3 colonnes spectrales renseignées.")
        metadata = (
            df[meta_cols].reset_index(drop=True)
            if meta_cols
            else pd.DataFrame(index=range(len(df)))
        )

        # Identifiants d'échantillons
        id_col = next(
            (c for c in meta_cols if str(c).lower() in ("sample_id", "id", "sample", "name")),
            None,
        )
        if id_col is not None:
            sample_ids = df[id_col].astype(str).tolist()
        else:
            sample_ids = [f"S{i + 1}" for i in range(len(df))]

        return SpectralDataset(
            X=X,
            wavenumbers=wavenumbers,
            sample_ids=sample_ids,
            metadata=metadata,
            source_name=name,
            nan_report={"dropped_columns": dropped_columns},
        )

    @staticmethod
    def _parse_wavenumber(col: Any) -> Optional[float]:
        """Extrait un nombre d'onde d'un nom de colonne (ou None)."""
        if isinstance(col, (int, float, np.integer, np.floating)):
            return float(col)
        match = re.fullmatch(
            r"(?:wn_)?(-?\d+(?:\.\d+)?)", str(col).strip(), flags=re.IGNORECASE
        )
        return float(match.group(1)) if match else None

    # ----------------------------------------------------------------------------
    # Validation
    # ----------------------------------------------------------------------------

    def validate(self, dataset: SpectralDataset, allow_single: bool = True) -> None:
        """
        Valide un SpectralDataset.

        Raises:
            ValueError: données incohérentes.
        """
        min_samples = 1 if allow_single else 2
        nan_mask = np.isnan(dataset.X)
        report = dataset.nan_report
        report["spectral_nan"] = int(nan_mask.sum())
        report["spectra_affected"] = int(nan_mask.any(axis=1).sum())
        report["metadata_nan"] = (
            {str(c): int(n) for c, n in dataset.metadata.isna().sum().items() if n > 0}
            if not dataset.metadata.empty
            else {}
        )
        # Tolérance aux NaN isolés : interpolés avant validation
        if nan_mask.any():
            frac = nan_mask.mean(axis=1)
            too_many = np.flatnonzero(frac > self.max_nan_fraction)
            if too_many.size:
                ids = [str(dataset.sample_ids[i]) for i in too_many[:5]]
                raise ValueError(
                    f"{too_many.size} spectre(s) ont plus de {self.max_nan_fraction:.0%} de "
                    f"valeurs manquantes (ex. : {', '.join(ids)}). Corrigez ou retirez-les."
                )
            logger.warning(
                "%d valeurs NaN détectées dans %d spectre(s) : interpolation linéaire.",
                report["spectral_nan"], report["spectra_affected"],
            )
            dataset.X = self._interpolate_nan(dataset.X, dataset.wavenumbers)

        validate_spectral_array(dataset.X, min_samples)
        validate_wavenumbers(dataset.wavenumbers, dataset.X.shape[1])
        if len(dataset.sample_ids) != dataset.X.shape[0]:
            raise ValueError("Nombre d'identifiants différent du nombre de spectres.")

    @staticmethod
    def _interpolate_nan(X: np.ndarray, x_axis: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Interpole linéairement les NaN le long de l'axe spectral (en nombre
        d'onde si fourni, sinon en indice). Aux extrémités, la valeur valide
        la plus proche est reconduite.
        """
        X = X.copy()
        idx = np.arange(X.shape[1]) if x_axis is None else np.asarray(x_axis, dtype=float)
        for i in range(X.shape[0]):
            mask = np.isnan(X[i])
            if mask.all():
                raise ValueError(f"Le spectre {i} ne contient que des NaN.")
            if mask.any():
                X[i, mask] = np.interp(idx[mask], idx[~mask], X[i, ~mask])
        return X

    # ----------------------------------------------------------------------------
    # Utilitaires
    # ----------------------------------------------------------------------------

    @staticmethod
    def get_numeric_metadata(dataset: SpectralDataset) -> List[str]:
        """Liste les colonnes de métadonnées numériques (cibles de régression)."""
        if dataset.metadata.empty:
            return []
        return dataset.metadata.select_dtypes(include=[np.number]).columns.tolist()

    @staticmethod
    def get_categorical_metadata(dataset: SpectralDataset) -> List[str]:
        """
        Liste les colonnes catégorielles (cibles de classification).

        Sont exclues les colonnes dont toutes les valeurs sont uniques
        (identifiants d'échantillons) : elles n'ont aucun sens comme classe.
        """
        if dataset.metadata.empty:
            return []
        cols = []
        for c in dataset.metadata.columns:
            series = dataset.metadata[c]
            n_unique = series.nunique()
            is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
            if is_numeric:
                if n_unique <= 10 and n_unique < len(series):
                    cols.append(c)
            elif n_unique < len(series) or len(series) == 1:
                cols.append(c)
        return cols