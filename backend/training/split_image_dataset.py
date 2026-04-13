from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split an image dataset into train/val/test directories.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing flat source images.")
    parser.add_argument("--output-root", type=Path, required=True, help="Output root with train/val/test folders.")
    parser.add_argument("--seed", type=int, default=20260412, help="Shuffle seed. Default: 20260412")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Train split ratio. Default: 0.8")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio. Default: 0.1")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test split ratio. Default: 0.1")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    files = [
        path for path in sorted(args.input_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]
    if not files:
        raise SystemExit(f"No images found in {args.input_dir}")

    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise SystemExit("train/val/test ratios must sum to 1.0")

    rng = random.Random(args.seed)
    rng.shuffle(files)

    total = len(files)
    train_count = int(total * args.train_ratio)
    val_count = int(total * args.val_ratio)
    test_count = total - train_count - val_count

    splits = {
        "train": files[:train_count],
        "val": files[train_count:train_count + val_count],
        "test": files[train_count + val_count:train_count + val_count + test_count],
    }

    for split_name, split_files in splits.items():
        split_dir = args.output_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for source in split_files:
            shutil.copy2(source, split_dir / source.name)

    manifest_path = args.output_root / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["filename", "split"])
        writer.writeheader()
        for split_name, split_files in splits.items():
            for source in split_files:
                writer.writerow({"filename": source.name, "split": split_name})

    print(
        f"[done] total={total} train={len(splits['train'])} val={len(splits['val'])} "
        f"test={len(splits['test'])} output_root={args.output_root}"
    )


if __name__ == "__main__":
    main()
