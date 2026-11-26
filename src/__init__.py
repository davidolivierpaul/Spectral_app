"""Spectral Analysis App - core package"""

__version__ = "1.0.0"
__author__ = "David Olivier PAUL"

from src.data_loader import SpectralDataLoader
from src.modeling import SpectralModeler
from src.preprocessing import SpectralPreprocessor

__all__ = ["SpectralDataLoader", "SpectralPreprocessor", "SpectralModeler"]
