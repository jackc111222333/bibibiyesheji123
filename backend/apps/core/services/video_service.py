import subprocess
import re
from math import ceil
from statistics import median
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Callable

import cv2
import numpy as np

from .cartoonizer import Cartoonizer, _short_path
from .render_options import RenderOptions

ProgressCallback = Callable[[int], None]
FAST_VIDEO_MODELS = {
    'animegan',
    'animegan_epoch10',
    'animegan_oil_epoch15',
    'animegan_oil_epoch19',
    'cartoongan',
    'whitebox',
}
MAX_INFER_SIDE = 960
QUALITY_LONGEST_SIDE = {
    'original': None,
    '1080p': 1080,
    '720p': 720,
}
FRAME_QUEUE_SIZE = 8
SCENE_CUT_THRESHOLD = 32.0
TEMPORAL_BLEND_WEIGHT = 0.35
MIN_REASONABLE_FPS = 1.0
MAX_REASONABLE_FPS = 120.0
FALLBACK_VIDEO_FPS = 30.0


class VideoCartoonizer:
    def __init__(self, render_options: RenderOptions) -> None:
        self.image_cartoonizer = Cartoonizer(render_options=render_options)

    def _resolve_inference_profile(self, width: int, height: int) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        model_name = self.image_cartoonizer.model_name
        if model_name not in FAST_VIDEO_MODELS:
            return None, None

        longest = max(height, width)
        quality = getattr(self.image_cartoonizer.render_options, 'video_quality', '1080p')
        quality_limit = QUALITY_LONGEST_SIDE.get(quality, 1080)
        if quality_limit is None:
            target_limit = longest
        else:
            target_limit = min(MAX_INFER_SIDE, quality_limit)

        if longest <= target_limit:
            return None, None

        scale = target_limit / float(longest)
        infer_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        return infer_size, (width, height)

    def _reader_loop(self, capture: cv2.VideoCapture, frame_queue: Queue) -> None:
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                frame_queue.put(frame)
        finally:
            frame_queue.put(None)
            capture.release()

    def _probe_duration_seconds(self, input_path: str) -> float | None:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        completed = subprocess.run(
            [ffmpeg_exe, '-i', input_path],
            capture_output=True,
        )
        text = ((completed.stderr or b'') + (completed.stdout or b'')).decode('utf-8', errors='ignore')
        match = re.search(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)', text)
        if not match:
            return None

        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        return hours * 3600 + minutes * 60 + seconds

    def _estimate_fps_from_timestamps(self, capture: cv2.VideoCapture) -> float | None:
        timestamps: list[float] = []
        sampled_frames = 0

        while sampled_frames < 24:
            success, _ = capture.read()
            if not success:
                break
            timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if timestamp > 0:
                timestamps.append(timestamp)
            sampled_frames += 1

        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        deltas = [
            later - earlier
            for earlier, later in zip(timestamps, timestamps[1:])
            if later > earlier
        ]
        if not deltas:
            return None

        median_delta = median(deltas)
        if median_delta <= 0:
            return None

        return 1000.0 / median_delta

    def _resolve_video_metadata(self, capture: cv2.VideoCapture, input_path: str) -> tuple[float, int]:
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        raw_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        fps = raw_fps if MIN_REASONABLE_FPS <= raw_fps <= MAX_REASONABLE_FPS else None
        if fps is None:
            fps = self._estimate_fps_from_timestamps(capture)
        if fps is None or not (MIN_REASONABLE_FPS <= fps <= MAX_REASONABLE_FPS):
            fps = FALLBACK_VIDEO_FPS

        duration_seconds = self._probe_duration_seconds(input_path)
        estimated_frame_count = 0
        if duration_seconds and duration_seconds > 0:
            estimated_frame_count = max(1, int(round(duration_seconds * fps)))

        raw_count_reasonable = raw_frame_count > 0 and raw_frame_count <= int(MAX_REASONABLE_FPS * max(duration_seconds or 1.0, 1.0) * 2)
        frame_count = raw_frame_count if raw_count_reasonable else estimated_frame_count
        if frame_count <= 0:
            frame_count = max(raw_frame_count, 1)

        return fps, frame_count

    def _warp_to_current(self, prev_frame: np.ndarray, flow_to_prev: np.ndarray) -> np.ndarray:
        height, width = flow_to_prev.shape[:2]
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        map_x = grid_x + flow_to_prev[..., 0]
        map_y = grid_y + flow_to_prev[..., 1]
        return cv2.remap(
            prev_frame,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    def _is_scene_cut(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> bool:
        diff = cv2.absdiff(prev_gray, curr_gray)
        return float(diff.mean()) >= SCENE_CUT_THRESHOLD

    def _temporal_consistency_blend(
        self,
        current_raw: np.ndarray,
        current_stylized: np.ndarray,
        prev_raw: np.ndarray | None,
        prev_stylized: np.ndarray | None,
    ) -> np.ndarray:
        if not getattr(self.image_cartoonizer.render_options, 'use_optical_flow', True):
            return current_stylized
        if prev_raw is None or prev_stylized is None:
            return current_stylized

        prev_gray = cv2.cvtColor(prev_raw, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(current_raw, cv2.COLOR_BGR2GRAY)
        if self._is_scene_cut(prev_gray, curr_gray):
            return current_stylized

        flow_to_prev = cv2.calcOpticalFlowFarneback(
            curr_gray,
            prev_gray,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.1,
            0,
        )
        warped_prev_raw = self._warp_to_current(prev_raw, flow_to_prev)
        warped_prev_stylized = self._warp_to_current(prev_stylized, flow_to_prev)

        structure_error = cv2.cvtColor(
            cv2.absdiff(current_raw, warped_prev_raw),
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32) / 255.0
        confidence = 1.0 - np.clip(structure_error * 2.0, 0.0, 1.0)
        alpha = (TEMPORAL_BLEND_WEIGHT * confidence)[..., None]

        blended = (
            current_stylized.astype(np.float32) * (1.0 - alpha)
            + warped_prev_stylized.astype(np.float32) * alpha
        )
        return np.clip(blended, 0, 255).astype(np.uint8)

    def _transcode_for_browser(self, src_path: str, dst_path: str) -> None:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            '-y',
            '-loglevel',
            'error',
            '-i',
            src_path,
            '-c:v',
            'libx264',
            '-preset',
            'veryfast',
            '-crf',
            '23',
            '-threads',
            '0',
            '-pix_fmt',
            'yuv420p',
            '-movflags',
            '+faststart',
            '-an',
            dst_path,
        ]
        completed = subprocess.run(cmd, capture_output=True)
        if completed.returncode != 0:
            stderr = completed.stderr.decode('utf-8', errors='ignore') if completed.stderr else ''
            stdout = completed.stdout.decode('utf-8', errors='ignore') if completed.stdout else ''
            raise RuntimeError((stderr or stdout).strip() or 'ffmpeg transcode failed')

    def process_video(
        self,
        input_path: str,
        output_path: str,
        progress_callback: ProgressCallback | None = None,
    ) -> str:
        capture = cv2.VideoCapture(_short_path(input_path))
        if not capture.isOpened():
            raise ValueError(f'Failed to open video: {input_path}')

        fps, frame_count = self._resolve_video_metadata(capture, input_path)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        infer_size, restore_size = self._resolve_inference_profile(width, height)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        temp_output = output_file.with_name(output_file.stem + '_raw.mp4')

        writer = cv2.VideoWriter(_short_path(str(temp_output)), fourcc, fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise ValueError(f'Failed to create output video: {temp_output}')

        frame_queue: Queue = Queue(maxsize=FRAME_QUEUE_SIZE)
        reader = Thread(target=self._reader_loop, args=(capture, frame_queue), daemon=True)
        reader.start()

        processed = 0
        prev_infer_frame: np.ndarray | None = None
        prev_stylized_frame: np.ndarray | None = None
        if progress_callback:
            progress_callback(5)

        while True:
            frame = frame_queue.get()
            if frame is None:
                break

            if infer_size is not None:
                infer_frame = cv2.resize(frame, infer_size, interpolation=cv2.INTER_AREA)
            else:
                infer_frame = frame

            cartoon_infer = self.image_cartoonizer.cartoonize_array(infer_frame)
            cartoon_infer = self._temporal_consistency_blend(
                current_raw=infer_frame,
                current_stylized=cartoon_infer,
                prev_raw=prev_infer_frame,
                prev_stylized=prev_stylized_frame,
            )
            cartoon = cartoon_infer
            if restore_size is not None:
                cartoon = cv2.resize(cartoon, restore_size, interpolation=cv2.INTER_LINEAR)
            writer.write(cartoon)

            prev_infer_frame = infer_frame.copy()
            prev_stylized_frame = cartoon_infer.copy()

            processed += 1
            if progress_callback:
                progress = min(94, 5 + ceil(processed * 89 / frame_count))
                progress_callback(progress)

        reader.join()
        writer.release()

        if progress_callback:
            progress_callback(95)

        self._transcode_for_browser(str(temp_output), str(output_file))

        try:
            temp_output.unlink(missing_ok=True)
        except Exception:
            pass

        if progress_callback:
            progress_callback(100)
        return str(output_file)
