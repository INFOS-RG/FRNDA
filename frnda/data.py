"""Load labeled image folders into arrays accepted by FRNDA estimators."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"
}
SPLIT_DIRECTORY_NAMES = {"train", "validation", "valid", "val", "test", "dev"}


@dataclass(frozen=True)
class ImageDataset:
    """An in-memory labeled image dataset.

    Attributes
    ----------
    images : ndarray, shape (n_samples, height, width)
        Grayscale images, stored as float32 values.
    labels : ndarray, shape (n_samples,)
        Integer labels in the range ``0 .. n_classes - 1``.
    class_names : tuple[str, ...]
        Class names in the same order used to encode ``labels``.
    paths : tuple[Path, ...]
        Source image paths in sample order.
    """

    images: np.ndarray
    labels: np.ndarray
    class_names: tuple[str, ...]
    paths: tuple[Path, ...]

    @property
    def X(self) -> np.ndarray:
        """Return flattened image features with shape ``(n_samples, height*width)``."""
        return self.images.reshape(len(self.images), -1)

    @property
    def y(self) -> np.ndarray:
        """Return integer class labels for scikit-learn-compatible estimators."""
        return self.labels

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    def as_arrays(self, flatten: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(X, y)`` for use with ``FRNDA`` or ``FRNDA2D``."""
        return (self.X if flatten else self.images), self.labels


def _find_images(class_dir: Path, extensions: set[str]) -> list[Path]:
    return sorted(
        path for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
        and not any(part.startswith(".") for part in path.relative_to(class_dir).parts)
    )


def load_image_dataset(
    root: str | Path,
    split: str | None = None,
    image_size: Sequence[int] | None = None,
    normalize: bool = True,
    extensions: Iterable[str] = IMAGE_EXTENSIONS,
) -> ImageDataset:
    """Load a labeled image folder for FRNDA or FRNDA2D.

    Directory layout::

        dataset/\n            class_a/image_001.jpg\n            class_b/image_002.jpg

    Optional split selection is supported with this layout::

        dataset/\n            train/class_a/...\n            validation/class_a/...\n            test/class_a/...

    Set ``split="train"`` (or another split folder name) when using the
    split layout. Class labels are assigned by sorting class-folder names.

    Parameters
    ----------
    root:
        Dataset directory, normally under ``datasets/preprocessed/``.
    split:
        Optional split subdirectory, such as ``train``, ``validation`` or ``test``.
    image_size:
        Optional target size as ``(width, height)``. When omitted, all source
        images must have the same dimensions.
    normalize:
        Divide grayscale pixel values by 255 when true.
    extensions:
        Allowed image filename extensions.

    Returns
    -------
    ImageDataset
        ``dataset.images`` is suitable for ``FRNDA2D.fit`` and
        ``dataset.X`` is suitable for ``FRNDA.fit``.
    """
    dataset_dir = Path(root).expanduser().resolve()
    if split is not None:
        if not split or Path(split).name != split:
            raise ValueError("split must be a single directory name")
        dataset_dir = dataset_dir / split
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    allowed = {str(ext).lower() if str(ext).startswith(".") else f".{str(ext).lower()}" for ext in extensions}
    class_dirs = sorted(
        path for path in dataset_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if split is None and class_dirs and all(path.name.lower() in SPLIT_DIRECTORY_NAMES for path in class_dirs):
        raise ValueError(
            f"Split folders were found in {dataset_dir}. Pass split='train', 'validation', or 'test'."
        )
    if not class_dirs:
        raise ValueError(
            f"No class folders found in {dataset_dir}. Expected one subfolder per class, each containing images."
        )

    if image_size is not None:
        if len(image_size) != 2 or any(int(value) <= 0 for value in image_size):
            raise ValueError("image_size must contain two positive integers: (width, height)")
        target_size = (int(image_size[0]), int(image_size[1]))
    else:
        target_size = None

    images: list[np.ndarray] = []
    labels: list[int] = []
    paths: list[Path] = []
    class_names = tuple(path.name for path in class_dirs)

    for class_id, class_dir in enumerate(class_dirs):
        class_images = _find_images(class_dir, allowed)
        for image_path in class_images:
            try:
                with Image.open(image_path) as image:
                    image = ImageOps.exif_transpose(image).convert("L")
                    if target_size is not None and image.size != target_size:
                        resampling = getattr(Image, "Resampling", Image).LANCZOS
                        image = image.resize(target_size, resampling)
                    array = np.asarray(image, dtype=np.float32)
            except Exception as exc:
                raise RuntimeError(f"Could not load image '{image_path}': {exc}") from exc

            if target_size is None and images and array.shape != images[0].shape:
                raise ValueError(
                    "Images have different dimensions. Pass image_size=(width, height) "
                    "to resize them to a common shape."
                )
            if normalize:
                array /= 255.0
            images.append(array)
            labels.append(class_id)
            paths.append(image_path)

    if not images:
        raise ValueError(f"No supported image files were found under {dataset_dir}")

    return ImageDataset(
        images=np.stack(images).astype(np.float32, copy=False),
        labels=np.asarray(labels, dtype=np.int64),
        class_names=class_names,
        paths=tuple(paths),
    )


def load_image_arrays(
    root: str | Path,
    split: str | None = None,
    flatten: bool = False,
    image_size: Sequence[int] | None = None,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience loader returning ``(X, y)`` arrays."""
    dataset = load_image_dataset(
        root=root, split=split, image_size=image_size, normalize=normalize
    )
    return dataset.as_arrays(flatten=flatten)
