"""Tests unitaires de SpectralDataLoader"""

import io

import numpy as np
import pandas as pd
import pytest

from src.data_loader import SpectralDataLoader

@pytest.fixture
def sample_df():
    wn = np.linspace(600, 1800, 50)
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.random((8, 50)), columns=[f"{w:.2f}" for w in wn])
    df.insert(0, "sample_id", [f"S{i}" for i in range(8)])
    df.insert(1, "concentration", rng.uniform(1, 10, 8))
    df.insert(2, "classe", ["A","B"] * 4)
    return df

def _csv_buffer(df):
    return io.BytesIO(df.to_csv(index=False).encode("utf-8"))

def test_load_csv(sample_df):
    ds = SpectralDataLoader().load(_csv_buffer(sample_df), filename="test.csv")
    assert ds.X.shape == (8, 50)
    assert ds.wavenumbers.shape == (50,)
    assert ds.sample_ids == [f"S{i}" for i in range(8)]
    assert set(ds.metadata.columns) == {"sample_id","concentration","classe"}
    
def test_load_excel(sample_df):
    buf = io.BytesIO()
    sample_df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    ds = SpectralDataLoader().load(buf, filename="test.xlsx")
    assert ds.X.shape == (8, 50)
    
def test_wavenumbers_sorted(sample_df):
    # Inversion de l'ordre des colonnes spectrales
    spec_cols = [c for c in sample_df.columns if c not in ("sample_id","concentration","classe")]
    df = sample_df[["sample_id","concentration","classe"] + spec_cols[::-1]]
    ds = SpectralDataLoader().load(_csv_buffer(df), filename="rev.csv")
    assert np.all(np.diff(ds.wavenumbers) > 0)
    
def test_wn_prefix_columns(sample_df):
    df = pd.DataFrame(np.random.rand(3, 5), columns=[f"wn_{600 + i * 10}.0" for i in range(5)])
    ds = SpectralDataLoader().load(_csv_buffer(df), filename="p.csv")
    assert ds.X.shape == (3, 5)
    assert ds.wavenumbers[0] == 600.0
    
def test_unsupported_extension(sample_df):
    with pytest.raises(ValueError, match="non supporté"):
        SpectralDataLoader().load(io.BytesIO(b"abc"), filename="data.txt")

def test_no_spectral_columns(sample_df):
    df = pd.DataFrame({"a": [1,2], "b": ["x","y"]})
    with pytest.raises(ValueError, match="colonne spectrale"):
        SpectralDataLoader().load(_csv_buffer(df), filename="bad.csv")
    
def test_nan_interpolated(sample_df):
    spec_cols = [c for c in sample_df.columns if c not in ("sample_id","concentration","classe")]
    sample_df.loc[0, spec_cols[10]] = np.nan
    ds = SpectralDataLoader().load(_csv_buffer(sample_df), filename="nan.csv")
    assert np.all(np.isfinite(ds.X))
    
def test_fully_nan_spectrum_raises(sample_df):
    spec_cols = [c for c in sample_df.columns if c not in ("sample_id","concentration","classe")]
    sample_df.loc[0, spec_cols] = np.nan
    with pytest.raises(ValueError):
        SpectralDataLoader().load(_csv_buffer(sample_df), filename="allnan.csv")
    
def test_metadata_helpers(sample_df):
    ds = SpectralDataLoader().load(_csv_buffer(sample_df), filename="m.csv")
    assert "concentration" in SpectralDataLoader.get_numeric_metadata(ds)
    assert "classe" in SpectralDataLoader.get_categorical_metadata(ds)
    
def test_to_dataframe(sample_df):
    ds = SpectralDataLoader().load(_csv_buffer(sample_df), filename="df.csv")
    df = ds.to_dataframe()
    assert df.shape == (8,50)
    
def test_load_jdx(sample_df):
    jdx = ("##TITLE=Test spectre\n##JCAMP-DX=4.24\n##DATA TYPE=INFRARED SPECTRUM\n"
    "##XFACTOR=1\n##YFACTOR=1\n##XYDATA=(X++(Y..Y))\n"
    "600 1.0\n700 2.0\n800 3.0\n900 2.5\n1000 1.5\n##END=\n")
    ds = SpectralDataLoader().load(io.BytesIO(jdx.encode()), filename="s.jdx")
    assert ds.X.shape == (1,5)
    assert ds.wavenumbers[0] == 600
