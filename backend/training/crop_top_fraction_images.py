from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Crop the top fraction from every image in a directory.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing source images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to store cropped images.",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.2,
        help="Top fraction to remove from each image. Default: 0.2 (top 1/5).",
    )
    return parser


def crop_image(src_path: Path, dst_path: Path, fraction: float) -> None:
    with Image.open(src_path) as image:
        image = image.convert("RGB")
        width, height = image.size
        crop_top = int(height * fraction)
        crop_top = min(max(crop_top, 0), max(height - 1, 0))
        cropped = image.crop((0, crop_top, width, height))
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        save_format = "PNG" if dst_path.suffix.lower() == ".png" else "JPEG"
        cropped.save(dst_path, format=save_format, quality=95)


def main() -> None:
    args = build_argparser().parse_args()
    if not args.input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")
    if not 0.0 < args.fraction < 1.0:
        raise ValueError("--fraction must be between 0 and 1.")

    candidates = sorted(
        path for path in args.input_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not candidates:
        raise ValueError(f"No supported images found in {args.input_dir}")

    processed = 0
    skipped_existing = 0
    skipped = 0
    for src_path in candidates:
        dst_path = args.output_dir / src_path.name
        if dst_path.exists():
            skipped_existing += 1
            continue
        try:
            crop_image(src_path, dst_path, args.fraction)
            processed += 1
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            skipped += 1
            print(f"[skip] {src_path.name}: {exc}")

    print(
        f"[done] processed={processed} skipped_existing={skipped_existing} "
        f"skipped_invalid={skipped} output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
