from __future__ import annotations

import argparse
import csv
from io import BytesIO
from pathlib import Path

from PIL import Image
from datasets import load_dataset


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download sampled face images from a Hugging Face dataset and save them locally."
    )
    parser.add_argument("--dataset", required=True, help="Hugging Face dataset id.")
    parser.add_argument("--split", default="train", help="Dataset split name. Default: train")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save sampled images.")
    parser.add_argument("--limit", type=int, default=3000, help="Number of images to save. Default: 3000")
    parser.add_argument("--seed", type=int, default=20260412, help="Shuffle seed for streaming sample order.")
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=10000,
        help="Shuffle buffer size for streaming datasets. Default: 10000",
    )
    parser.add_argument("--image-field", default="image", help="Image column name. Default: image")
    parser.add_argument(
        "--filename-prefix",
        default="face",
        help="Filename prefix for exported images. Default: face",
    )
    return parser


def save_image(value, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(value, Image.Image):
        image = value.convert("RGB")
    elif isinstance(value, dict):
        if value.get("bytes") is not None:
            image = Image.open(BytesIO(value["bytes"])).convert("RGB")
        elif value.get("path"):
            image = Image.open(value["path"]).convert("RGB")
        else:
            raise ValueError("Unsupported image dict format")
    else:
        raise ValueError(f"Unsupported image value type: {type(value)}")

    image.save(output_path, format="JPEG", quality=95)


def main() -> None:
    args = build_argparser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir.parent / "manifest.csv"

    dataset = load_dataset(args.dataset, split=args.split, streaming=True)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=args.buffer_size)

    saved = 0
    with manifest_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=["index", "filename", "source_dataset", "split", "output_dir"],
        )
        writer.writeheader()

        for row in dataset:
            if saved >= args.limit:
                break

            image_value = row.get(args.image_field)
            if image_value is None:
                continue

            filename = f"{args.filename_prefix}_{saved + 1:04d}.jpg"
            output_path = args.output_dir / filename

            try:
                save_image(image_value, output_path)
            except Exception as exc:
                print(f"[skip] {filename}: {exc}")
                continue

            writer.writerow(
                {
                    "index": saved + 1,
                    "filename": filename,
                    "source_dataset": args.dataset,
                    "split": args.split,
                    "output_dir": str(args.output_dir),
                }
            )
            saved += 1
            if saved % 100 == 0:
                print(f"[progress] saved={saved}")

    print(f"[done] saved={saved} output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
