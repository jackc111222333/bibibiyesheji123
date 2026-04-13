from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class ImageRecord:
    source: Path
    width: int
    height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="整理风格数据集：过滤图片、划分 train/val/test、统一命名并生成预览拼图。"
    )
    parser.add_argument("--source-dir", required=True, help="原始图片目录，例如 dataset/raw_downloads/oil_painting/extracted")
    parser.add_argument("--output-dir", required=True, help="目标数据集目录，例如 dataset/oil_painting_style")
    parser.add_argument("--prefix", required=True, help="输出文件名前缀，例如 oil")
    parser.add_argument("--review-dir", default="dataset/review", help="预览拼图输出目录")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--min-side", type=int, default=512, help="最短边最小值，小于该尺寸的图片会跳过")
    parser.add_argument("--preview-count", type=int, default=16, help="预览拼图采样图片数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["copy", "move"], default="copy", help="复制或移动图片到目标目录")
    parser.add_argument("--flat", action="store_true", help="仅扫描 source-dir 当前层，不递归")
    return parser.parse_args()


def ensure_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"train/val/test 比例之和必须为 1，当前为 {total}")


def collect_images(source_dir: Path, min_side: int, recursive: bool) -> list[ImageRecord]:
    pattern = "*" if not recursive else "**/*"
    records: list[ImageRecord] = []

    for path in source_dir.glob(pattern):
        if not path.is_file():
            continue

        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
        except (UnidentifiedImageError, OSError):
            continue

        if min(width, height) < min_side:
            continue

        records.append(ImageRecord(source=path, width=width, height=height))

    return records


def split_records(records: list[ImageRecord], train_ratio: float, val_ratio: float) -> dict[str, list[ImageRecord]]:
    total = len(records)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return {
        "train": records[:train_end],
        "val": records[train_end:val_end],
        "test": records[val_end:],
    }


def prepare_output_dirs(output_dir: Path) -> None:
    for split in ("train", "val", "test"):
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)


def clear_existing_images(output_dir: Path) -> None:
    for split in ("train", "val", "test"):
        split_dir = output_dir / split
        if not split_dir.exists():
            continue
        for path in split_dir.iterdir():
            if path.is_file():
                path.unlink()


def save_records(groups: dict[str, list[ImageRecord]], output_dir: Path, prefix: str, mode: str) -> None:
    counter = 1
    for split in ("train", "val", "test"):
        for record in groups[split]:
            suffix = record.source.suffix.lower()
            if suffix not in IMAGE_SUFFIXES:
                suffix = ".jpg"
            elif suffix == ".jpeg":
                suffix = ".jpg"
            target = output_dir / split / f"{prefix}_{counter:04d}{suffix}"
            if mode == "copy":
                shutil.copy2(record.source, target)
            else:
                shutil.move(str(record.source), str(target))
            counter += 1


def build_contact_sheet(records: list[ImageRecord], review_dir: Path, prefix: str, preview_count: int, seed: int) -> Path | None:
    if not records:
        return None

    review_dir.mkdir(parents=True, exist_ok=True)
    sample_size = min(preview_count, len(records))
    rng = random.Random(seed)
    samples = rng.sample(records, sample_size)

    thumb_size = (256, 256)
    columns = 4
    rows = (sample_size + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_size[0], rows * thumb_size[1]), color=(245, 245, 245))

    for index, record in enumerate(samples):
        with Image.open(record.source) as image:
            thumb = ImageOps.fit(image.convert("RGB"), thumb_size, method=Image.Resampling.LANCZOS)
        x = (index % columns) * thumb_size[0]
        y = (index // columns) * thumb_size[1]
        sheet.paste(thumb, (x, y))

    output_path = review_dir / f"{prefix}_preview_sheet.jpg"
    sheet.save(output_path, quality=92)
    return output_path


def main() -> None:
    args = parse_args()
    ensure_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    source_dir = Path(args.source_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    review_dir = Path(args.review_dir).resolve()

    if not source_dir.exists():
        raise FileNotFoundError(f"原始目录不存在: {source_dir}")

    records = collect_images(source_dir, min_side=args.min_side, recursive=not args.flat)
    if not records:
        raise RuntimeError("没有找到符合条件的图片，请检查原始目录、图片格式或最小尺寸设置")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    groups = split_records(records, args.train_ratio, args.val_ratio)

    prepare_output_dirs(output_dir)
    clear_existing_images(output_dir)
    save_records(groups, output_dir, args.prefix, args.mode)
    preview_path = build_contact_sheet(records, review_dir, args.prefix, args.preview_count, args.seed)

    print(f"source_dir={source_dir}")
    print(f"output_dir={output_dir}")
    print(f"total_images={len(records)}")
    print(f"train_count={len(groups['train'])}")
    print(f"val_count={len(groups['val'])}")
    print(f"test_count={len(groups['test'])}")
    if preview_path is not None:
        print(f"preview_sheet={preview_path}")


if __name__ == "__main__":
    main()
