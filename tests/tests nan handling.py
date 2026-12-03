"""Tests de la gestion des valeurs manquantes."""

import io

import numpy as np
import pandas as pd
import pytest

from src.data_loader import SpectralDataLoader
from src.utils import expand_to_full, valid_target_mask


def _csv(df):
    return io.BytesIO(df.to_csv(index=False).encode("utf-8"))


@pytest.fixture
def df():
    wn = np.linspace(600, 1800, 40)
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.random((10, 40)), columns=[f"{w:.2f}" for w in wn])
    d.insert(0, "sample_id", [f"S{i}" for i in range(10)])
    d.insert(1, "cible", rng.uniform(1, 5, 10))
    return d


def test_valid_target_mask_numeric():
    m = valid_target_mask([1.0, np.nan, 3.0, np.inf])
    assert m.tolist() == [True, False, True, False]


def test_valid_target_mask_labels():
    m = valid_target_mask(["A", None, "nan", "", "B", np.nan])
    assert m.tolist() == [True, False, False, False, True, False]


def test_expand_to_full():
    out = expand_to_full([1.0, 2.0], np.array([True, False, True]))
    assert out[0] == 1.0 and np.isnan(out[1]) and out[2] == 2.0


def test_report_metadata_nan(df):
    df.loc[[1, 4], "cible"] = np.nan
    ds = SpectralDataLoader().load(_csv(df), filename="a.csv")
    assert ds.nan_report["metadata_nan"] == {"cible": 2}
    assert ds.nan_report["spectral_nan"] == 0


def test_report_spectral_nan_interpolated(df):
    col = df.columns[10]
    df.loc[2, col] = np.nan
    ds = SpectralDataLoader().load(_csv(df), filename="a.csv")
    assert ds.nan_report["spectral_nan"] == 1
    assert ds.nan_report["spectra_affected"] == 1
    assert np.all(np.isfinite(ds.X))


def test_empty_spectral_column_dropped(df):
    df[df.columns[10]] = np.nan
    ds = SpectralDataLoader().load(_csv(df), filename="a.csv")
    assert ds.X.shape[1] == 39
    assert len(ds.nan_report["dropped_columns"]) == 1


def test_too_many_nan_in_spectrum_raises(df):
    spec = df.columns[2:]
    df.loc[3, spec[:15]] = np.nan  # 15/40 > 20 %
    with pytest.raises(ValueError, match="valeurs manquantes"):
        SpectralDataLoader().load(_csv(df), filename="a.csv")