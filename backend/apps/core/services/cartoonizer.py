import ctypes
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .animegan_adapter import cartoonize_bgr as animegan_cartoonize_bgr
from .animegan_adapter import cartoonize_face_portrait_bgr
from .cartoongan_adapter import cartoonize_bgr as cartoongan_cartoonize_bgr
from .render_options import RenderOptions, apply_render_controls
from .whitebox_adapter import cartoonize_bgr as whitebox_cartoonize_bgr

ModelName = Literal[
    'auto',
    'opencv_cartoon',
    'animegan',
    'animegan_epoch10',
    'face_portrait_v2',
    'animegan_oil_epoch15',
    'animegan_oil_epoch19',
    'cartoongan',
    'whitebox',
]
FAST_IMAGE_MODELS = {
    'animegan',
    'animegan_epoch10',
    'face_portrait_v2',
    'animegan_oil_epoch15',
    'animegan_oil_epoch19',
    'cartoongan',
    'whitebox',
}
MAX_IMAGE_INFER_SIDE = 1536


def _animegan_weight(relative_parts: tuple[str, ...]) -> str:
    return str(Path(__file__).resolve().parents[3].joinpath(*relative_parts))


def _cartoongan_weight(relative_parts: tuple[str, ...]) -> str:
    return str(Path(__file__).resolve().parents[3].joinpath(*relative_parts))


def _short_path(path: str) -> str:
    buffer = ctypes.create_unicode_buffer(260)
    result = ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer))
    if result == 0:
        return str(path)
    return buffer.value


def _read_image(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image(path: str, image) -> bool:
    ext = Path(path).suffix or '.png'
    success, encoded = cv2.imencode(ext, image)
    if not success:
        return False
    encoded.tofile(path)
    return True


def _opencv_cartoonize(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        9,
    )
    color = cv2.bilateralFilter(image, 9, 250, 250)
    return cv2.bitwise_and(color, color, mask=edges)


class Cartoonizer:
    def __init__(self, render_options: RenderOptions) -> None:
        self.render_options = render_options
        self.model_name: ModelName = render_options.resolved_model  # type: ignore[assignment]

    def _prepare_image_for_inference(self, image: np.ndarray) -> tuple[np.ndarray, tuple[int, int] | None]:
        if self.model_name not in FAST_IMAGE_MODELS:
            return image, None

        height, width = image.shape[:2]
        longest = max(height, width)
        if longest <= MAX_IMAGE_INFER_SIDE:
            return image, None

        scale = MAX_IMAGE_INFER_SIDE / float(longest)
        resized = cv2.resize(
            image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return resized, (width, height)

    def cartoonize_array(self, image: np.ndarray) -> np.ndarray:
        infer_image, restore_size = self._prepare_image_for_inference(image)

        if self.model_name == 'opencv_cartoon':
            stylized = _opencv_cartoonize(infer_image)
        elif self.model_name == 'whitebox':
            stylized = whitebox_cartoonize_bgr(infer_image)
        elif self.model_name == 'animegan':
            stylized = animegan_cartoonize_bgr(infer_image)
        elif self.model_name == 'animegan_epoch10':
            stylized = animegan_cartoonize_bgr(
                infer_image,
                weight_path=_animegan_weight(('training_runs', 'animegan2_adv_hayao_scene_run1', 'checkpoints', 'animegan2_adv_epoch_010.pth')),
            )
        elif self.model_name == 'face_portrait_v2':
            stylized = cartoonize_face_portrait_bgr(infer_image)
        elif self.model_name == 'animegan_oil_epoch15':
            stylized = animegan_cartoonize_bgr(
                infer_image,
                weight_path=_animegan_weight(('training_runs', 'animegan2_oil_hf3k_run1', 'checkpoints', 'animegan2_adv_epoch_015.pth')),
            )
        elif self.model_name == 'animegan_oil_epoch19':
            stylized = animegan_cartoonize_bgr(
                infer_image,
                weight_path=_animegan_weight(('training_runs', 'animegan2_oil_hf3k_run1', 'checkpoints', 'animegan2_adv_epoch_019.pth')),
            )
        elif self.model_name == 'cartoongan':
            stylized = cartoongan_cartoonize_bgr(
                infer_image,
                weight_path=_cartoongan_weight(('training_runs', 'cartoongan_adv_run2', 'checkpoints', 'cartoongan_adv_epoch_016.pth')),
            )
        else:
            raise NotImplementedError(f'Model {self.model_name} is reserved for future integration.')

        if restore_size is not None:
            stylized = cv2.resize(stylized, restore_size, interpolation=cv2.INTER_LINEAR)

        if stylized.shape[:2] != image.shape[:2]:
            stylized = cv2.resize(stylized, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)

        return apply_render_controls(image, stylized, self.render_options)

    def process_image(self, input_path: str, output_path: str) -> str:
        image = _read_image(input_path)
        if image is None:
            raise ValueError(f'Failed to read image: {input_path}')

        cartoon = self.cartoonize_array(image)
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        ok = _write_image(str(output_file), cartoon)
        if not ok:
            raise ValueError(f'Failed to write image: {output_path}')
        return str(output_file)


__all__ = ['Cartoonizer', '_short_path']

