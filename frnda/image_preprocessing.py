"""Image preprocessing utilities and command-line entry point.

The module converts labeled image folders into deterministic grayscale JPEG
files at a configurable size. Class subdirectories are preserved so that the
result can be loaded directly with :func:`frnda.data.load_image_dataset`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"
}
SPLIT_DIRECTORY_NAMES = {"train", "validation", "valid", "val", "test", "dev"}


def _image_paths(directory: Path, extensions: Iterable[str]) -> list[Path]:
    allowed = {ext.lower() for ext in extensions}
    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
        and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    )


def preprocess_image_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    image_size: Sequence[int] = (32, 32),
    prefix: str = "OvSy",
    start_index: int = 1,
    quality: int = 95,
    overwrite: bool = False,
    extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
) -> list[Path]:
    """Convert a labeled image folder into grayscale JPEG images.

    Expected input layout is either ``input_dir/class_name/image`` or
    ``input_dir/split_name/class_name/image``. Recognized split folder names
    include ``train``, ``validation``, ``valid``, ``val``, ``test`` and ``dev``.
    Output class and split folders are preserved. Images are EXIF-corrected, converted
    to grayscale, resized to ``(width, height)``, and saved as JPEG.

    Parameters
    ----------
    input_dir, output_dir:
        Source dataset directory and destination directory.
    image_size:
        Target size as ``(width, height)``. Defaults to 32 by 32 pixels.
    prefix:
        Prefix used for generated image filenames.
    start_index:
        Starting integer used in generated filenames.
    quality:
        JPEG quality in the inclusive range 1 to 100.
    overwrite:
        Whether existing destination files may be replaced.
    extensions:
        Input image extensions to include.

    Returns
    -------
    list[Path]
        Paths of successfully written images.
    """
    source = Path(input_dir).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {source}")
    if source == destination or source in destination.parents:
        raise ValueError("output_dir must not be the input directory or a child of it")
    if len(image_size) != 2 or any(int(value) <= 0 for value in image_size):
        raise ValueError("image_size must contain two positive integers: (width, height)")
    width, height = int(image_size[0]), int(image_size[1])
    if not prefix or Path(prefix).name != prefix:
        raise ValueError("prefix must be a non-empty filename prefix")
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")

    top_level_dirs = sorted(
        path for path in source.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not top_level_dirs:
        raise ValueError(
            f"No class folders found in {source}. Place each class of images in its own subfolder."
        )

    # Support either dataset/class/image or dataset/split/class/image layouts.
    uses_splits = all(path.name.lower() in SPLIT_DIRECTORY_NAMES for path in top_level_dirs)
    class_groups: list[tuple[Path, Path]] = []
    if uses_splits:
        for split_dir in top_level_dirs:
            for class_dir in sorted(
                path for path in split_dir.iterdir()
                if path.is_dir() and not path.name.startswith(".")
            ):
                class_groups.append((class_dir, Path(split_dir.name) / class_dir.name))
    else:
        class_groups = [(class_dir, Path(class_dir.name)) for class_dir in top_level_dirs]

    if not class_groups:
        raise ValueError(
            f"No class folders found in {source}. Use one directory per class, optionally under split folders."
        )

    written: list[Path] = []
    index = int(start_index)
    resampling = getattr(Image, "Resampling", Image).LANCZOS

    for class_dir, relative_output_dir in class_groups:
        paths = _image_paths(class_dir, extensions)
        for image_path in paths:
            output_class_dir = destination / relative_output_dir
            output_class_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_class_dir / f"{prefix}_{index:05d}.jpg"
            if output_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Output file already exists: {output_path}. Use overwrite=True or choose another output folder."
                )
            try:
                with Image.open(image_path) as image:
                    image = ImageOps.exif_transpose(image).convert("L")
                    image = image.resize((width, height), resampling)
                    image.save(output_path, format="JPEG", quality=quality, optimize=True)
            except Exception as exc:
                raise RuntimeError(f"Could not process image '{image_path}': {exc}") from exc
            written.append(output_path)
            index += 1

    if not written:
        raise ValueError(f"No supported image files were found under {source}")
    return written


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preprocess labeled image folders for FRNDA.")
    parser.add_argument("--input-dir", required=True, help="Folder containing one subfolder per class.")
    parser.add_argument("--output-dir", required=True, help="Destination folder for processed class folders.")
    parser.add_argument("--image-size", nargs=2, type=int, default=(32, 32), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--prefix", default="OvSy", help="Prefix for output filenames.")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    outputs = preprocess_image_folder(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        prefix=args.prefix,
        start_index=args.start_index,
        quality=args.quality,
        overwrite=args.overwrite,
    )
    print(f"Processed {len(outputs)} images into: {Path(args.output_dir).expanduser()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
