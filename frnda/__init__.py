"""FRNDA estimators, image data utilities, and feature-extraction helpers."""
from .choquet import AdditiveMeasure, FuzzyMeasure, TwoAdditiveMeasure, choquet_integral
from .data import ImageDataset, load_image_arrays, load_image_dataset
from .frnda import FRNDA
from .frnda2d import FRNDA2D
from .rnda import RNDA

__all__ = [
    "FRNDA",
    "FRNDA2D",
    "RNDA",
    "FuzzyMeasure",
    "AdditiveMeasure",
    "TwoAdditiveMeasure",
    "choquet_integral",
    "ImageDataset",
    "load_image_dataset",
    "load_image_arrays",
    "preprocess_image_folder",
]

__version__ = "0.2.0"


def __getattr__(name):
    if name == "preprocess_image_folder":
        from .image_preprocessing import preprocess_image_folder
        return preprocess_image_folder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
