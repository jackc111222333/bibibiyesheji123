from pathlib import Path
from typing import Callable

from .cartoonizer import Cartoonizer
from .render_options import RenderOptions
from .storage import build_output_path
from .video_service import VideoCartoonizer

ProgressCallback = Callable[[int], None]


class TaskService:
    @staticmethod
    def process_local_file(
        input_path: str,
        media_type: str,
        render_options: RenderOptions,
        progress_callback: ProgressCallback | None = None,
    ) -> str:
        source = Path(input_path)
        if not source.exists():
            raise FileNotFoundError(input_path)

        if media_type == 'image':
            if progress_callback:
                progress_callback(15)
            suffix = source.suffix or '.png'
            output_path = build_output_path(suffix=suffix, prefix='image')
            result = Cartoonizer(render_options=render_options).process_image(str(source), str(output_path))
            if progress_callback:
                progress_callback(100)
            return result

        if media_type == 'video':
            output_path = build_output_path(suffix='.mp4', prefix='video')
            return VideoCartoonizer(render_options=render_options).process_video(
                str(source),
                str(output_path),
                progress_callback=progress_callback,
            )

        raise ValueError(f'Unsupported media type: {media_type}')
