from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
from PIL import Image, UnidentifiedImageError

from animegan_adversarial_finetune import IMAGE_EXTENSIONS, crop_face_square


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Prepare aligned face-centric datasets for Face Portrait v2 fine-tuning.'
    )
    parser.add_argument('--input-root', type=Path, required=True, help='Root containing train/val/test folders.')
    parser.add_argument('--output-root', type=Path, required=True, help='Output root for aligned dataset.')
    parser.add_argument('--image-size', type=int, default=512, help='Output image size. Default: 512')
    parser.add_argument('--manifest', type=Path, help='Optional CSV manifest path.')
    return parser


def process_split(split_dir: Path, output_dir: Path, image_size: int, manifest_rows: list[list[str]]) -> tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    kept = 0
    skipped = 0
    for path in sorted(split_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            image = Image.open(path).convert('RGB')
        except (UnidentifiedImageError, OSError, ValueError):
            skipped += 1
            continue

        aligned = crop_face_square(image)
        aligned = aligned.resize((image_size, image_size), Image.LANCZOS)

        target = output_dir / f'{path.stem}.jpg'
        aligned.save(target, format='JPEG', quality=95)
        manifest_rows.append([path.name, split_dir.name, target.name, str(image.size[0]), str(image.size[1])])
        kept += 1
    return kept, skipped


def main() -> None:
    args = build_argparser().parse_args()
    split_names = ['train', 'val', 'test']
    manifest_rows: list[list[str]] = []

    for split in split_names:
        source = args.input_root / split
        if not source.exists():
            continue
        target = args.output_root / split
        kept, skipped = process_split(source, target, args.image_size, manifest_rows)
        print(f'[prepare] {split}: kept={kept} skipped={skipped}')

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.manifest.open('w', encoding='utf-8', newline='') as fp:
            writer = csv.writer(fp)
            writer.writerow(['source_name', 'split', 'output_name', 'source_width', 'source_height'])
            writer.writerows(manifest_rows)
        print(f'[prepare] manifest={args.manifest}')


if __name__ == '__main__':
    main()
