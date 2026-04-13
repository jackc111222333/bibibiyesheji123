from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

IMAGE_COLUMNS = ("context", "options")


def iter_parquet_files(source_root: Path) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    for config_dir in sorted(source_root.iterdir()):
        if not config_dir.is_dir() or config_dir.name.startswith('.'):
            continue
        for parquet_path in sorted(config_dir.glob('*.parquet')):
            pairs.append((config_dir.name, parquet_path))
    return pairs


def export_images(source_root: Path, output_root: Path) -> dict[str, int]:
    parquet_files = iter_parquet_files(source_root)
    if not parquet_files:
        raise SystemExit(f'No parquet files found in {source_root}')

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / 'manifest.csv'
    sha_seen: set[str] = set()
    counters = {
        'parquet_files': 0,
        'saved_images': 0,
        'duplicate_images': 0,
        'invalid_images': 0,
        'records': 0,
    }

    with manifest_path.open('w', newline='', encoding='utf-8-sig') as manifest_fp:
        writer = csv.writer(manifest_fp)
        writer.writerow(['image_name', 'config', 'parquet_file', 'row_index', 'column', 'item_index', 'sha1'])

        for config_name, parquet_path in parquet_files:
            counters['parquet_files'] += 1
            table = pq.read_table(parquet_path, columns=list(IMAGE_COLUMNS))
            rows = table.to_pylist()
            for row_index, row in enumerate(rows):
                counters['records'] += 1
                for column in IMAGE_COLUMNS:
                    items = row.get(column) or []
                    for item_index, item in enumerate(items):
                        image_bytes = (item or {}).get('bytes')
                        if not image_bytes:
                            continue
                        sha1 = hashlib.sha1(image_bytes).hexdigest()
                        if sha1 in sha_seen:
                            counters['duplicate_images'] += 1
                            continue
                        try:
                            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
                        except (UnidentifiedImageError, OSError, ValueError):
                            counters['invalid_images'] += 1
                            continue
                        sha_seen.add(sha1)
                        image_name = f'{config_name}_{counters["saved_images"] + 1:06d}.png'
                        image_path = output_root / image_name
                        image.save(image_path, format='PNG', optimize=True)
                        counters['saved_images'] += 1
                        writer.writerow([
                            image_name,
                            config_name,
                            parquet_path.name,
                            row_index,
                            column,
                            item_index,
                            sha1,
                        ])
                        if counters['saved_images'] % 500 == 0:
                            print(
                                f'[progress] saved={counters["saved_images"]} '
                                f'duplicates={counters["duplicate_images"]} '
                                f'invalid={counters["invalid_images"]}',
                                flush=True,
                            )
    return counters


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Extract images from downloaded ComicsPAP parquet files.')
    parser.add_argument('--source-root', type=Path, default=Path('dataset/raw_downloads/comic_style/ComicsPAP'))
    parser.add_argument('--output-root', type=Path, default=Path('dataset/raw_downloads/comic_style/ComicsPAP_extracted'))
    return parser


if __name__ == '__main__':
    args = build_argparser().parse_args()
    stats = export_images(args.source_root, args.output_root)
    print('[done]', stats, flush=True)
