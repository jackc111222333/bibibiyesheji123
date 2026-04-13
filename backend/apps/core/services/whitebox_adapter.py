from __future__ import annotations

import sys
import gc
from pathlib import Path

import cv2
import numpy as np
import torch

THIRD_PARTY_DIR = Path(__file__).resolve().parents[4] / 'third_party' / 'whitebox_pytorch'
if str(THIRD_PARTY_DIR) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY_DIR))

from generator_model import Generator  # type: ignore
from surface_extractor import GuidedFilter  # type: ignore

if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DEFAULT_WEIGHT = THIRD_PARTY_DIR / 'weights' / 'sceneryonly.pth.tar'


def _scaled_dim(height: int, width: int, minimum: int = 256, scale: int = 32) -> tuple[int, int]:
    if height <= minimum:
        height = minimum
    else:
        height -= height % scale

    if width <= minimum:
        width = minimum
    else:
        width -= width % scale

    return height, width


_CACHED_MODEL: Generator | None = None
_CACHED_WEIGHT: Path | None = None


def _release_cached_model() -> None:
    global _CACHED_MODEL
    if _CACHED_MODEL is not None and DEVICE == 'cuda':
        _CACHED_MODEL.cpu()
    _CACHED_MODEL = None
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()


def load_whitebox_model(weight_path: str | None = None) -> Generator:
    global _CACHED_MODEL, _CACHED_WEIGHT

    weight = Path(weight_path) if weight_path else DEFAULT_WEIGHT
    if not weight.exists():
        raise FileNotFoundError(f'White-box weight not found: {weight}')

    if _CACHED_MODEL is not None and _CACHED_WEIGHT == weight:
        return _CACHED_MODEL

    _release_cached_model()

    model = Generator(img_channels=3)
    checkpoint = torch.load(str(weight), map_location='cpu', weights_only=False)
    state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    del checkpoint
    del state_dict
    model = model.to(DEVICE)
    model.eval()

    _CACHED_MODEL = model
    _CACHED_WEIGHT = weight
    return _CACHED_MODEL


def _preprocess_bgr(image: np.ndarray) -> tuple[torch.Tensor, tuple[int, int]]:
    original_hw = image.shape[:2]
    height, width = _scaled_dim(original_hw[0], original_hw[1])
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - 0.5) / 0.5
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    return tensor, original_hw


def _postprocess_tensor(input_tensor: torch.Tensor, output_tensor: torch.Tensor, original_hw: tuple[int, int]) -> np.ndarray:
    refined = GuidedFilter().process(input_tensor, output_tensor, r=1)
    image = refined.squeeze(0).detach().float().cpu().clamp(-1.0, 1.0)
    image = ((image * 0.5) + 0.5).permute(1, 2, 0).numpy()
    image = (image * 255.0).clip(0, 255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    restored = cv2.resize(image, (original_hw[1], original_hw[0]), interpolation=cv2.INTER_LINEAR)
    return restored


def cartoonize_bgr(image: np.ndarray, weight_path: str | None = None) -> np.ndarray:
    model = load_whitebox_model(weight_path)
    with torch.no_grad():
        input_tensor, original_hw = _preprocess_bgr(image)
        output = model(input_tensor)
        output = torch.tanh(output)
        return _postprocess_tensor(input_tensor, output, original_hw)
