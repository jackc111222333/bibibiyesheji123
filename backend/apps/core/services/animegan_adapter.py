from __future__ import annotations

import ctypes
import gc
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.backends.cudnn.enabled = True

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DEFAULT_WEIGHT = (
    Path(__file__).resolve().parents[3]
    / 'training_runs'
    / 'animegan2_adv_hayao_scene_run1'
    / 'checkpoints'
    / 'animegan2_adv_epoch_019.pth'
)
FACE_PORTRAIT_V2_WEIGHT = (
    Path(__file__).resolve().parents[3]
    / 'weights'
    / 'face_paint_512_v2.pt'
)
FACE_CASCADE_PATH = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
_FACE_CASCADE: cv2.CascadeClassifier | None = None
_FACE_CASCADE_FAILED = False
_CACHED_FACE_MODEL: nn.Module | None = None
_CACHED_FACE_WEIGHT: Path | None = None


class ConvNormLReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, pad_mode='reflect', groups=1, bias=False):
        pad_layer = {
            'zero': nn.ZeroPad2d,
            'same': nn.ReplicationPad2d,
            'reflect': nn.ReflectionPad2d,
        }
        if pad_mode not in pad_layer:
            raise NotImplementedError(pad_mode)

        super().__init__(
            pad_layer[pad_mode](padding),
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=0, groups=groups, bias=bias),
            nn.GroupNorm(num_groups=1, num_channels=out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )


class InvertedResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, expansion_ratio=2):
        super().__init__()
        self.use_res_connect = in_ch == out_ch
        bottleneck = int(round(in_ch * expansion_ratio))
        layers = []
        if expansion_ratio != 1:
            layers.append(ConvNormLReLU(in_ch, bottleneck, kernel_size=1, padding=0))
        layers.append(ConvNormLReLU(bottleneck, bottleneck, groups=bottleneck, bias=True))
        layers.append(nn.Conv2d(bottleneck, out_ch, kernel_size=1, padding=0, bias=False))
        layers.append(nn.GroupNorm(num_groups=1, num_channels=out_ch, affine=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, input_tensor):
        out = self.layers(input_tensor)
        if self.use_res_connect:
            out = input_tensor + out
        return out


class AnimeGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_a = nn.Sequential(
            ConvNormLReLU(3, 32, kernel_size=7, padding=3),
            ConvNormLReLU(32, 64, stride=2, padding=(0, 1, 0, 1)),
            ConvNormLReLU(64, 64),
        )
        self.block_b = nn.Sequential(
            ConvNormLReLU(64, 128, stride=2, padding=(0, 1, 0, 1)),
            ConvNormLReLU(128, 128),
        )
        self.block_c = nn.Sequential(
            ConvNormLReLU(128, 128),
            InvertedResBlock(128, 256, 2),
            InvertedResBlock(256, 256, 2),
            InvertedResBlock(256, 256, 2),
            InvertedResBlock(256, 256, 2),
            ConvNormLReLU(256, 128),
        )
        self.block_d = nn.Sequential(
            ConvNormLReLU(128, 128),
            ConvNormLReLU(128, 128),
        )
        self.block_e = nn.Sequential(
            ConvNormLReLU(128, 64),
            ConvNormLReLU(64, 64),
            ConvNormLReLU(64, 32, kernel_size=7, padding=3),
        )
        self.out_layer = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Tanh(),
        )

    def forward(self, input_tensor, align_corners=True):
        out = self.block_a(input_tensor)
        half_size = out.size()[-2:]
        out = self.block_b(out)
        out = self.block_c(out)

        if align_corners:
            out = F.interpolate(out, half_size, mode='bilinear', align_corners=True)
        else:
            out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = self.block_d(out)

        if align_corners:
            out = F.interpolate(out, input_tensor.size()[-2:], mode='bilinear', align_corners=True)
        else:
            out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        out = self.block_e(out)
        return self.out_layer(out)


_CACHED_MODEL: AnimeGenerator | None = None
_CACHED_WEIGHT: Path | None = None


def _release_cached_model() -> None:
    global _CACHED_MODEL, _CACHED_FACE_MODEL
    if _CACHED_MODEL is not None and DEVICE == 'cuda':
        _CACHED_MODEL.cpu()
    if _CACHED_FACE_MODEL is not None and DEVICE == 'cuda':
        _CACHED_FACE_MODEL.cpu()
    _CACHED_MODEL = None
    _CACHED_FACE_MODEL = None
    gc.collect()
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()


def _get_face_cascade() -> cv2.CascadeClassifier | None:
    global _FACE_CASCADE, _FACE_CASCADE_FAILED
    if _FACE_CASCADE_FAILED:
        return None
    if _FACE_CASCADE is None:
        if not FACE_CASCADE_PATH.exists():
            _FACE_CASCADE_FAILED = True
            return None
        short_buffer = ctypes.create_unicode_buffer(260)
        result = ctypes.windll.kernel32.GetShortPathNameW(str(FACE_CASCADE_PATH), short_buffer, len(short_buffer))
        cascade_path = short_buffer.value if result else str(FACE_CASCADE_PATH)
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            _FACE_CASCADE_FAILED = True
            return None
        _FACE_CASCADE = cascade
    return _FACE_CASCADE


def _extract_face_square_region(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    cascade = _get_face_cascade()
    if cascade is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(max(48, image.shape[1] // 8), max(48, image.shape[0] // 8)),
        )
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda item: item[2] * item[3])
            cx = x + w / 2.0
            cy = y + h / 2.0
            side = int(max(w, h) * 1.9)
            side = max(side, 64)
            half = side // 2

            left = max(0, int(cx) - half)
            top = max(0, int(cy) - half)
            right = min(image.shape[1], left + side)
            bottom = min(image.shape[0], top + side)

            if right - left < side:
                left = max(0, right - side)
            if bottom - top < side:
                top = max(0, bottom - side)

            crop = image[top:bottom, left:right]
            if crop.size > 0:
                return crop, (left, top, right, bottom)

    height, width = image.shape[:2]
    side = min(height, width)
    top = max(0, (height - side) // 2)
    left = max(0, (width - side) // 2)
    bottom = top + side
    right = left + side
    return image[top:bottom, left:right], (left, top, right, bottom)


def _extract_face_square(image: np.ndarray) -> np.ndarray:
    crop, _ = _extract_face_square_region(image)
    return crop


def load_animegan_model(weight_path: str | None = None) -> AnimeGenerator:
    global _CACHED_MODEL, _CACHED_WEIGHT

    weight = Path(weight_path) if weight_path else DEFAULT_WEIGHT
    if not weight.exists():
        raise FileNotFoundError(f'AnimeGAN weight not found: {weight}')

    if _CACHED_MODEL is not None and _CACHED_WEIGHT == weight:
        return _CACHED_MODEL

    _release_cached_model()

    model = AnimeGenerator()
    state_dict = torch.load(str(weight), map_location='cpu', weights_only=False)
    if isinstance(state_dict, dict) and 'generator' in state_dict:
        state_dict = state_dict['generator']
    model.load_state_dict(state_dict)
    del state_dict
    model = model.to(DEVICE)
    model.eval()

    _CACHED_MODEL = model
    _CACHED_WEIGHT = weight
    return _CACHED_MODEL


def load_face_portrait_v2_model(weight_path: str | None = None) -> nn.Module:
    global _CACHED_FACE_MODEL, _CACHED_FACE_WEIGHT

    weight = Path(weight_path) if weight_path else FACE_PORTRAIT_V2_WEIGHT
    if not weight.exists():
        raise FileNotFoundError(f'Face Portrait v2 weight not found: {weight}')

    if _CACHED_FACE_MODEL is not None and _CACHED_FACE_WEIGHT == weight:
        return _CACHED_FACE_MODEL

    _release_cached_model()

    model_path = Path(__file__).resolve().parents[4] / 'third_party' / 'animegan2_snapshot' / 'model.py'
    spec = importlib.util.spec_from_file_location('animegan2_snapshot_model', model_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Unable to load official Face Portrait v2 model from {model_path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator_cls = getattr(module, 'Generator')
    model = generator_cls()
    state_dict = torch.load(str(weight), map_location='cpu', weights_only=False)
    model.load_state_dict(state_dict)
    del state_dict
    model = model.to(DEVICE)
    model.eval()

    _CACHED_FACE_MODEL = model
    _CACHED_FACE_WEIGHT = weight
    return _CACHED_FACE_MODEL


def cartoonize_bgr(image: np.ndarray, weight_path: str | None = None) -> np.ndarray:
    model = load_animegan_model(weight_path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    input_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    input_tensor = input_tensor * 2.0 - 1.0

    with torch.no_grad():
        output = model(input_tensor).squeeze(0).detach().float().cpu()

    output = ((output * 0.5) + 0.5).clamp(0.0, 1.0)
    output = (output.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return cv2.cvtColor(output, cv2.COLOR_RGB2BGR)


def cartoonize_face_portrait_bgr(
    image: np.ndarray,
    weight_path: str | None = None,
    size: int = 512,
) -> np.ndarray:
    model = load_face_portrait_v2_model(weight_path)
    crop, (left, top, right, bottom) = _extract_face_square_region(image)

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    input_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    input_tensor = input_tensor * 2.0 - 1.0

    with torch.no_grad():
        output = model(input_tensor).squeeze(0).detach().float().cpu()

    output = ((output * 0.5) + 0.5).clamp(0.0, 1.0)
    output = (output.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    stylized_crop = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    target_width = max(1, right - left)
    target_height = max(1, bottom - top)
    stylized_crop = cv2.resize(stylized_crop, (target_width, target_height), interpolation=cv2.INTER_LINEAR)

    result = image.copy()
    result[top:bottom, left:right] = stylized_crop
    return result
