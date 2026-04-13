from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


STYLE_MODEL_MAP = {
    'japanese_anime': 'animegan',
    'american_comic': 'cartoongan',
    'oil_painting': 'animegan_oil_epoch19',
}


@dataclass(frozen=True)
class RenderOptions:
    model_name: str = 'auto'
    style_preset: str = 'japanese_anime'
    video_quality: str = '1080p'
    use_optical_flow: bool = True
    style_strength: float = 0.9
    preserve_structure: float = 0.35

    @property
    def resolved_model(self) -> str:
        if self.model_name and self.model_name != 'auto':
            return self.model_name
        return STYLE_MODEL_MAP.get(self.style_preset, 'animegan')


def clamp_unit(value: float, fallback: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return max(0.0, min(1.0, value))


def apply_render_controls(original_bgr: np.ndarray, stylized_bgr: np.ndarray, options: RenderOptions) -> np.ndarray:
    style_strength = clamp_unit(options.style_strength, 0.9)
    preserve_structure = clamp_unit(options.preserve_structure, 0.35)
    resolved_model = options.resolved_model

    if original_bgr.shape[:2] != stylized_bgr.shape[:2]:
        stylized_bgr = cv2.resize(
            stylized_bgr,
            (original_bgr.shape[1], original_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    if original_bgr.ndim != stylized_bgr.ndim:
        raise ValueError(
            f'Render control input rank mismatch: original={original_bgr.shape}, stylized={stylized_bgr.shape}'
        )

    if resolved_model == 'face_portrait_v2':
        return stylized_bgr

    original = original_bgr.astype(np.float32)
    stylized = stylized_bgr.astype(np.float32)

    # Blend original content back in so the slider directly controls perceived stylization strength.
    blended = cv2.addWeighted(original, 1.0 - style_strength, stylized, style_strength, 0.0)

    # Preserve luminance structure from the source image to keep faces, buildings, and edges stable.
    original_lab = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    blended_lab = cv2.cvtColor(np.clip(blended, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    blended_lab[..., 0] = (
        (1.0 - preserve_structure) * blended_lab[..., 0]
        + preserve_structure * original_lab[..., 0]
    )
    restored = cv2.cvtColor(np.clip(blended_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return restored
