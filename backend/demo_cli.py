import argparse
import os
import sys

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
sys.path.insert(0, os.path.dirname(__file__))

from apps.core.services.render_options import RenderOptions
from apps.core.services.task_service import TaskService


def main() -> None:
    parser = argparse.ArgumentParser(description='Local cartoonization demo runner')
    parser.add_argument('input_path', help='Path to input image or video')
    parser.add_argument('--media-type', choices=['image', 'video'], required=True)
    parser.add_argument('--model-name', default='auto')
    parser.add_argument('--style-preset', choices=['japanese_anime', 'american_comic', 'oil_painting'], default='japanese_anime')
    parser.add_argument('--style-strength', type=float, default=0.85)
    parser.add_argument('--preserve-structure', type=float, default=0.5)
    args = parser.parse_args()

    options = RenderOptions(
        model_name=args.model_name,
        style_preset=args.style_preset,
        style_strength=args.style_strength,
        preserve_structure=args.preserve_structure,
    )
    output_path = TaskService.process_local_file(
        input_path=args.input_path,
        media_type=args.media_type,
        render_options=options,
    )
    print(output_path)


if __name__ == '__main__':
    main()
