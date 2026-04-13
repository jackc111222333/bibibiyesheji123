from __future__ import annotations

import argparse
import csv
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
from datasets import load_dataset


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download a sampled oil painting dataset from Hugging Face and save images locally."
    )
    parser.add_argument(
        "--dataset",
        default="asahi417/wikiart-all",
        help="Hugging Face dataset id. Default: asahi417/wikiart-all",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split name. Default: train",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset/oil_painting_style_hf_3k/train"),
        help="Output directory for sampled images.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3000,
        help="Number of images to save. Default: 3000",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260410,
        help="Shuffle seed for streaming sample order.",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=10000,
        help="Shuffle buffer size for streaming datasets. Default: 10000",
    )
    parser.add_argument(
        "--image-field",
        default="image",
        help="Image column name. Default: image",
    )
    parser.add_argument(
        "--media-field",
        default="media",
        help="Media column name used for oil-painting filtering. Default: media",
    )
    parser.add_argument(
        "--styles-field",
        default="styles",
        help="Styles column name used for optional style filtering. Default: styles",
    )
    parser.add_argument(
        "--require-oil-media",
        action="store_true",
        help="Only keep samples whose media metadata contains 'oil'.",
    )
    parser.add_argument(
        "--style-keywords",
        nargs="*",
        default=[],
        help="Optional style keywords; keep sample if any keyword appears in styles metadata.",
    )
    return parser


def save_image(value, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(value, Image.Image):
        image = value.convert("RGB")
    elif isinstance(value, dict):
        if "bytes" in value and value["bytes"] is not None:
            image = Image.open(BytesIO(value["bytes"])).convert("RGB")
        elif "path" in value and value["path"]:
            image = Image.open(value["path"]).convert("RGB")
        else:
            raise ValueError("Unsupported image dict format")
    else:
        raise ValueError(f"Unsupported image value type: {type(value)}")

    image.save(output_path, format="JPEG", quality=95)


def normalize_to_strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.lower()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).lower() for item in value if item is not None]
    return [str(value).lower()]


def row_matches(row: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.require_oil_media:
        media_values = normalize_to_strings(row.get(args.media_field))
        if not any("oil" in item for item in media_values):
            return False

    if args.style_keywords:
        style_values = normalize_to_strings(row.get(args.styles_field))
        if not any(keyword.lower() in item for keyword in args.style_keywords for item in style_values):
            return False

    return True


def main() -> None:
    args = build_argparser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir.parent / "manifest.csv"

    dataset = load_dataset(args.dataset, split=args.split, streaming=True)
    dataset = dataset.shuffle(seed=args.seed, buffer_size=args.buffer_size)

    saved = 0
    with manifest_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["index", "filename", "source_dataset", "split"])
        writer.writeheader()

        for row in dataset:
            if saved >= args.limit:
                break

            if not row_matches(row, args):
                continue

            if args.image_field not in row or row[args.image_field] is None:
                continue

            filename = f"oil_hf_{saved + 1:04d}.jpg"
            output_path = args.output_dir / filename

            try:
                save_image(row[args.image_field], output_path)
            except Exception as exc:
                print(f"[skip] {filename}: {exc}")
                continue

            writer.writerow(
                {
                    "index": saved + 1,
                    "filename": filename,
                    "source_dataset": args.dataset,
                    "split": args.split,
                }
            )
            saved += 1
            if saved % 100 == 0:
                print(f"[progress] saved={saved}")

    print(f"[done] saved={saved} output_dir={args.output_dir}")


if __name__ == "__main__":
    main()
