from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def list_images(root: Path) -> list[Path]:
    return sorted([p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])


def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_binary_preview(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode('.png', mask)
    if ok:
        encoded.tofile(str(path))


def heuristic_text_ratio(image: np.ndarray) -> tuple[float, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    area = gray.shape[0] * gray.shape[1]

    # Speech balloons and caption boxes are usually bright and low-saturation.
    bright_mask = cv2.inRange(hsv, (0, 0, 170), (180, 90, 255))
    bright_mask = cv2.medianBlur(bright_mask, 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bright_mask, connectivity=8)
    text_block_mask = np.zeros_like(bright_mask)

    for label in range(1, num_labels):
        x, y, w, h, comp_area = stats[label]
        if comp_area < area * 0.003 or comp_area > area * 0.65:
            continue
        if w < 30 or h < 20:
            continue

        region_gray = gray[y:y + h, x:x + w]
        region_mask = labels[y:y + h, x:x + w] == label

        dark = (region_gray < 150).astype(np.uint8) * 255
        dark[~region_mask] = 0
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

        cc_num, _, cc_stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        char_like = 0
        char_pixels = 0
        for cc in range(1, cc_num):
            cx, cy, cw, ch, ca = cc_stats[cc]
            if ca < 8 or ca > min(800, comp_area * 0.12):
                continue
            if cw < 2 or ch < 4:
                continue
            aspect = cw / float(max(ch, 1))
            if aspect < 0.08 or aspect > 6.0:
                continue
            char_like += 1
            char_pixels += ca

        char_density = char_pixels / float(max(comp_area, 1))
        if char_like >= 12 and 0.01 <= char_density <= 0.35:
            text_block_mask[y:y + h, x:x + w][region_mask] = 255

    ratio = float(np.count_nonzero(text_block_mask)) / float(area)
    return ratio, text_block_mask


def export_file(src: Path, dst_dir: Path, action: str) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    index = 1
    while dst.exists():
        dst = dst_dir / f'{src.stem}_{index}{src.suffix}'
        index += 1
    if action == 'move':
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))


def main() -> None:
    parser = argparse.ArgumentParser(description='Filter text-heavy comic images using OpenCV heuristics.')
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--kept-dir', type=Path, required=True)
    parser.add_argument('--filtered-dir', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.5, help='Filter when estimated text block ratio >= threshold.')
    parser.add_argument('--action', choices=['copy', 'move'], default='copy')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--write-preview-mask', action='store_true')
    parser.add_argument('--preview-dir', type=Path)
    parser.add_argument('--report-csv', type=Path)
    args = parser.parse_args()

    files = list_images(args.input_dir)
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f'No images found in {args.input_dir}')

    report_path = args.report_csv or (args.filtered_dir.parent / 'text_filter_report.csv')
    report_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    filtered = 0
    failed = 0

    with report_path.open('w', newline='', encoding='utf-8-sig') as fp:
        writer = csv.writer(fp)
        writer.writerow(['file_name', 'text_ratio', 'decision'])

        for index, path in enumerate(files, start=1):
            image = read_image(path)
            if image is None:
                failed += 1
                writer.writerow([path.name, '', 'failed_read'])
                continue

            ratio, mask = heuristic_text_ratio(image)
            decision = 'filtered' if ratio >= args.threshold else 'kept'
            writer.writerow([path.name, f'{ratio:.4f}', decision])

            if decision == 'filtered':
                export_file(path, args.filtered_dir, args.action)
                filtered += 1
            else:
                export_file(path, args.kept_dir, args.action)
                kept += 1

            if args.write_preview_mask and args.preview_dir:
                write_binary_preview(args.preview_dir / f'{path.stem}_mask.png', mask)

            if index % 200 == 0 or index == len(files):
                print(
                    f'[progress] {index}/{len(files)} kept={kept} filtered={filtered} failed={failed}',
                    flush=True,
                )

    print(f'[done] kept={kept} filtered={filtered} failed={failed} report={report_path}', flush=True)


if __name__ == '__main__':
    main()
