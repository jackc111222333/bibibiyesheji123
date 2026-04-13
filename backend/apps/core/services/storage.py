from pathlib import Path
from uuid import uuid4


def _default_media_root() -> Path:
    return Path(__file__).resolve().parents[3] / 'media'


def get_media_root() -> Path:
    try:
        from django.conf import settings
        media_root = getattr(settings, 'MEDIA_ROOT', None)
        if media_root:
            return Path(media_root)
    except Exception:
        pass
    return _default_media_root()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_output_path(suffix: str, prefix: str = 'result') -> Path:
    output_dir = ensure_dir(get_media_root() / 'outputs' / 'generated')
    filename = f'{prefix}_{uuid4().hex[:12]}{suffix}'
    return output_dir / filename
