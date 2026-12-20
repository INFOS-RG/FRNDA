from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from frnda.data import load_image_arrays, load_image_dataset
from frnda.image_preprocessing import preprocess_image_folder


def _write_image(path: Path, size=(9, 7), color=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(color, color // 2, min(255, color + 30))).save(path)


def test_preprocess_and_load_labeled_folder(tmp_path):
    raw = tmp_path / "raw" / "sample_dataset"
    processed = tmp_path / "preprocessed" / "sample_dataset"
    _write_image(raw / "class_b" / "b1.png", color=180)
    _write_image(raw / "class_b" / "nested" / "b2.bmp", color=190)
    _write_image(raw / "class_a" / "a1.jpeg", color=40)
    _write_image(raw / "class_a" / "a2.webp", color=60)

    output_paths = preprocess_image_folder(
        raw, processed, image_size=(12, 10), prefix="sample"
    )
    assert len(output_paths) == 4
    assert all(path.suffix == ".jpg" for path in output_paths)
    assert {path.parent.name for path in output_paths} == {"class_a", "class_b"}

    dataset = load_image_dataset(processed)
    assert dataset.images.shape == (4, 10, 12)
    assert dataset.images.dtype == np.float32
    assert dataset.labels.shape == (4,)
    assert dataset.class_names == ("class_a", "class_b")
    assert set(dataset.labels.tolist()) == {0, 1}
    assert float(dataset.images.min()) >= 0.0
    assert float(dataset.images.max()) <= 1.0
    assert dataset.X.shape == (4, 120)
    assert np.array_equal(dataset.y, dataset.labels)

    X_flat, y_flat = dataset.as_arrays(flatten=True)
    X_image, y_image = dataset.as_arrays(flatten=False)
    assert X_flat.shape == (4, 120)
    assert X_image.shape == (4, 10, 12)
    assert np.array_equal(y_flat, y_image)


def test_loader_supports_split_directory_and_array_helper(tmp_path):
    root = tmp_path / "dataset"
    _write_image(root / "train" / "cat" / "cat1.png", size=(8, 8), color=120)
    _write_image(root / "train" / "dog" / "dog1.png", size=(8, 8), color=200)

    dataset = load_image_dataset(root, split="train", normalize=False)
    assert dataset.images.shape == (2, 8, 8)
    assert dataset.images.max() > 1.0

    X, y = load_image_arrays(root, split="train", flatten=True)
    assert X.shape == (2, 64)
    assert y.shape == (2,)


def test_loader_resizes_images_to_requested_size(tmp_path):
    root = tmp_path / "dataset"
    _write_image(root / "class_a" / "a.png", size=(8, 6))
    _write_image(root / "class_b" / "b.png", size=(10, 7))

    with pytest.raises(ValueError, match="different dimensions"):
        load_image_dataset(root)

    dataset = load_image_dataset(root, image_size=(5, 4))
    assert dataset.images.shape == (2, 4, 5)


def test_preprocessing_requires_class_folders(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_image(raw / "image.png")
    with pytest.raises(ValueError, match="No class folders"):
        preprocess_image_folder(raw, tmp_path / "processed")


def test_loader_requires_class_folders(tmp_path):
    with pytest.raises(ValueError, match="No class folders"):
        load_image_dataset(tmp_path)


def test_preprocessing_preserves_train_validation_test_folders(tmp_path):
    raw = tmp_path / "raw" / "dataset"
    processed = tmp_path / "processed" / "dataset"
    for split in ("train", "validation", "test"):
        _write_image(raw / split / "class_a" / f"{split}.png", color=80)
        _write_image(raw / split / "class_b" / f"{split}.png", color=170)

    written = preprocess_image_folder(raw, processed, image_size=(8, 8))
    assert len(written) == 6
    for split in ("train", "validation", "test"):
        data = load_image_dataset(processed, split=split)
        assert data.images.shape == (2, 8, 8)
        assert data.class_names == ("class_a", "class_b")

    with pytest.raises(ValueError, match="Split folders were found"):
        load_image_dataset(processed)


def test_loaded_images_fit_both_frnda_estimators(tmp_path):
    from frnda import FRNDA, FRNDA2D

    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    for class_name, base_value in (("class_a", 35), ("class_b", 185)):
        for index in range(8):
            pixels = np.full((8, 8), base_value + index, dtype=np.uint8)
            pixels[2:6, 2:6] = min(255, base_value + 35 + index)
            path = raw / "train" / class_name / f"sample_{index}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(path)

    preprocess_image_folder(raw, processed, image_size=(8, 8))
    dataset = load_image_dataset(processed, split="train")

    vector_model = FRNDA(
        n_components=2, K_f=2, scales=(2, 3), max_iter=5, random_state=0
    )
    reduced_vectors = vector_model.fit_transform(dataset.X, dataset.y)
    assert reduced_vectors.shape == (16, 2)

    image_model = FRNDA2D(
        p1_components=2, p2_components=2, K_f=2, scales=(2, 3),
        max_iter=3, outer_max_iter=2, random_state=0,
    )
    image_model.fit(dataset.images, dataset.labels)
    assert image_model.transform(dataset.images).shape == (16, 2, 2)
