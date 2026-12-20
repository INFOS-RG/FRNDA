# FRNDA

FRNDA is a Python package for supervised feature extraction from vector data and grayscale image data. It includes the `FRNDA`, `FRNDA2D`, and `RNDA` estimators, image preprocessing utilities, a labeled-image data loader, and diagnostic helpers.

## Features

- `FRNDA`: learns a feature projection from a two-dimensional feature matrix.
- `FRNDA2D`: learns row and column projections directly from grayscale image arrays.
- `RNDA`: provides the crisp-neighborhood feature extraction estimator.
- Multi-scale neighborhood graph construction and fuzzy class membership utilities.
- Additive and two-additive fuzzy measures with discrete Choquet integration.
- Image preprocessing that converts labeled image folders into consistently sized grayscale JPEG files.
- Image data loading that returns arrays for use with `FRNDA` and `FRNDA2D`.

## Installation

Install the package and its runtime dependencies:

```bash
pip install -e .
```

Install the development dependencies to run the tests:

```bash
pip install -e ".[dev]"
```

## Project structure

```text
frnda_project/
├── frnda/
│   ├── __init__.py
│   ├── data.py                   # Labeled-image dataset loader
│   ├── image_preprocessing.py    # Image preprocessing API and CLI
│   ├── frnda.py                  # FRNDA estimator
│   ├── frnda2d.py                # FRNDA2D estimator
│   ├── rnda.py                   # RNDA estimator
│   ├── fuzzy_membership.py
│   ├── scatter.py
│   ├── graph.py
│   ├── choquet.py
│   ├── objective.py
│   ├── optimize.py
│   ├── diagnostics.py
│   ├── datasets.py
│   └── utils.py
├── datasets/
│   ├── raw/                      # Place original labeled images here
│   └── preprocessed/             # Preprocessed images are written here
├── examples/
├── tests/
├── README.md
└── pyproject.toml
```

Dataset contents are intentionally not included; the corresponding directories are committed as empty placeholders.
All benchmark datasets used in this study are publicly available and could be downloaded alongside the released code for reproducability
[ORL: https://cam-orl.co.uk/facedatabase.html; Yale: https://www.kaggle.com/datasets/olgabelitskaya/yale-face-database; COIL-20: https://www.cs.columbia.edu/CAVE/software/softlib/coil-20.php; USPS: https://www.kaggle.com/datasets/bistaumanga/usps-dataset; UMIST: https://opendatalab.com/OpenDataLab/UMIST/; Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist; CIFAR-10: https://www.cs.toronto.edu/~kriz/cifar.html; Caltech-101: https://data.caltech.edu/records/mzrjq-6wc02; Tiny ImageNet: http://cs231n.stanford.edu/tiny-imagenet-200.zip; Office-31: https://www.kaggle.com/datasets/xixuhu/office31; FER2013: https://www.kaggle.com/datasets/msambare/fer2013]. 

## Image dataset folder format

Store each class in its own directory. The directory name becomes the class label.

```text
datasets/
├── raw/
│   └── my_dataset/
│       ├── class_0/
│       │   ├── image_001.png
│       │   └── image_002.jpg
│       └── class_1/
│           ├── image_003.png
│           └── image_004.jpg
└── preprocessed/
    └── my_dataset/
        ├── class_0/
        └── class_1/
```

The preprocessing utility preserves the class-folder structure. It scans each class folder recursively and recognizes PNG, JPG/JPEG, BMP, GIF, TIFF, and WEBP images.

## Preprocess images

Run the module from the repository root:

```bash
python -m frnda.image_preprocessing \
  --input-dir datasets/raw/my_dataset \
  --output-dir datasets/preprocessed/my_dataset \
  --image-size 32 32 \
  --prefix img
```

After installing the package, the equivalent console command is
`frnda-preprocess-images` with the same options. For split folders, the input
may use `my_dataset/train/class_name/image`,
`my_dataset/validation/class_name/image`, and
`my_dataset/test/class_name/image`; these split and class directories are
preserved in the output.

Available options:

| Option | Description | Default |
|---|---|---|
| `--input-dir` | Source folder with one subfolder per class | Required |
| `--output-dir` | Destination folder for processed images | Required |
| `--image-size WIDTH HEIGHT` | Output dimensions in pixels | `32 32` |
| `--prefix` | Prefix for generated filenames | `OvSy` |
| `--start-index` | Starting filename index | `1` |
| `--quality` | JPEG quality from 1 to 100 | `95` |
| `--overwrite` | Replace existing destination files | Disabled |

Images are corrected for EXIF orientation, converted to grayscale, resized using a high-quality resampling filter, and saved as JPEG. Class folders are preserved in the output directory.

The same operation is available from Python:

```python
from frnda import preprocess_image_folder

written_files = preprocess_image_folder(
    input_dir="datasets/raw/my_dataset",
    output_dir="datasets/preprocessed/my_dataset",
    image_size=(32, 32),
    prefix="img",
)
print(f"Processed {len(written_files)} images")
```

## Load image datasets

Use `load_image_dataset` to load a preprocessed dataset. Images are loaded as grayscale `float32` arrays and normalized to the range `[0, 1]` by default. Class names are sorted alphabetically and encoded as integer labels.

```python
from frnda import load_image_dataset

dataset = load_image_dataset("datasets/preprocessed/my_dataset")
images = dataset.images       # shape: (n_samples, height, width)
labels = dataset.labels       # shape: (n_samples,)
class_names = dataset.class_names
```

For a train/validation/test directory layout, pass the requested split:

```text
datasets/preprocessed/my_dataset/
├── train/
│   ├── class_0/
│   └── class_1/
├── validation/
│   ├── class_0/
│   └── class_1/
└── test/
    ├── class_0/
    └── class_1/
```

```python
train_data = load_image_dataset(
    "datasets/preprocessed/my_dataset",
    split="train",
)
X_train, y_train = train_data.as_arrays(flatten=True)
```

When all images need a common size, pass `image_size=(width, height)` to the loader to resize during loading. Set `normalize=False` to return grayscale pixel values in the `[0, 255]` range.

## Train with FRNDA on flattened images

`FRNDA` expects a matrix with shape `(n_samples, n_features)`. The loader's `X` property returns flattened image vectors:

```python
from frnda import FRNDA, load_image_dataset

train_data = load_image_dataset("datasets/preprocessed/my_dataset", split="train")
model = FRNDA(n_components=20, random_state=0)
X_reduced = model.fit_transform(train_data.X, train_data.y)
```

## Train with FRNDA2D on image arrays

`FRNDA2D` accepts images with shape `(n_samples, height, width)`. Use the `images` and `labels` fields directly:

```python
from frnda import FRNDA2D, load_image_dataset

train_data = load_image_dataset("datasets/preprocessed/my_dataset", split="train")
model = FRNDA2D(p1_components=8, p2_components=8, random_state=0)
model.fit(train_data.images, train_data.labels)
reduced_images = model.transform(train_data.images)
```

## Train with vector features

For feature matrices prepared by another process, use the estimator directly:

```python
from frnda import FRNDA, RNDA

model = FRNDA(n_components=20, random_state=0)
X_reduced = model.fit_transform(X_train, y_train)
X_test_reduced = model.transform(X_test)

baseline = RNDA(n_components=20, random_state=0)
X_baseline = baseline.fit_transform(X_train, y_train)
```

## Image data API

### `ImageDataset`

`load_image_dataset` returns an `ImageDataset` object with these fields and methods:

| Field or method | Result |
|---|---|
| `images` | Grayscale array with shape `(n_samples, height, width)` |
| `labels` | Integer class-label array with shape `(n_samples,)` |
| `class_names` | Tuple mapping each integer label to its folder name |
| `paths` | Tuple containing the source image paths in sample order |
| `X` | Flattened image matrix with shape `(n_samples, height * width)` |
| `y` | Alias for `labels` |
| `n_classes` | Number of class folders |
| `as_arrays(flatten=False)` | Return `(images, labels)` or `(flattened_features, labels)` |

A convenience function is also available:

```python
from frnda import load_image_arrays

X, y = load_image_arrays(
    "datasets/preprocessed/my_dataset",
    split="train",
    flatten=True,
)
```

### Preprocessing function

`preprocess_image_folder(input_dir, output_dir, image_size=(32, 32), prefix="OvSy", start_index=1, quality=95, overwrite=False)` returns a list of generated image paths.

## Package modules

| Module | Functionality |
|---|---|
| `frnda.frnda` | Main FRNDA estimator |
| `frnda.frnda2d` | Image-shaped FRNDA2D estimator |
| `frnda.rnda` | RNDA estimator |
| `frnda.image_preprocessing` | Image conversion, resizing, and preprocessing command-line interface |
| `frnda.data` | Labeled image dataset loader and `ImageDataset` container |
| `frnda.fuzzy_membership` | Fuzzy nearest-neighbor class memberships |
| `frnda.scatter` | Within-class and between-class scatter matrices |
| `frnda.graph` | Multi-scale neighborhood graphs and graph matrices |
| `frnda.choquet` | Fuzzy measures and discrete Choquet integral |
| `frnda.objective` | Feature-extraction objective calculations |
| `frnda.optimize` | Projection optimization routines |
| `frnda.diagnostics` | Neighborhood and hubness diagnostics |
| `frnda.datasets` | Synthetic data generators and noise utilities |
| `frnda.utils` | Linear algebra and numerical helper functions |

## Run the example

```bash
python examples/demo.py
```

The example demonstrates estimator fitting, transformation, neighborhood diagnostics, synthetic data utilities, and image-shaped feature extraction using scikit-learn's bundled digits dataset.

## Run tests

```bash
pytest tests/ -v
```

The test suite covers estimator behavior, graph construction, fuzzy memberships, scatter matrices, Choquet calculations, image-shaped transformations, and the image preprocessing/data-loading workflow.
