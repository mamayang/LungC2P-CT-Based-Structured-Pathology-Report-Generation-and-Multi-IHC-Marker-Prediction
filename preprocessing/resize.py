from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image
import re


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def is_mask_like(path: Path) -> bool:
    n = path.name.lower()
    return ("mask" in n) or ("seg" in n) or ("label" in n)


def upscale_min_side(img: Image.Image, min_size: int, interp) -> Image.Image:
    w, h = img.size
    m = min(w, h)
    if m >= min_size:
        return img
    scale = float(min_size) / float(m)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if img.mode not in ("1", "L", "I", "F", "RGB", "RGBA"):
        img = img.convert("RGB")
    return img.resize((new_w, new_h), resample=interp)


def _estimate_background_color(img: Image.Image):
    base = img.convert("RGB")
    w, h = base.size
    if w == 0 or h == 0:
        return (0, 0, 0)

    samples = []
    sample_points = [
        (0, 0),
        (w - 1, 0),
        (0, h - 1),
        (w - 1, h - 1),
        (w // 2, 0),
        (w // 2, h - 1),
        (0, h // 2),
        (w - 1, h // 2),
    ]
    for x, y in sample_points:
        samples.append(base.getpixel((x, y)))

    channel_means = tuple(int(round(sum(px[i] for px in samples) / len(samples))) for i in range(3))
    return channel_means


def center_on_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = max(w, h)
    base = img.convert("RGBA") if img.mode != "RGBA" else img
    bg = _estimate_background_color(img)
    canvas = Image.new("RGBA", (side, side), (*bg, 255))
    canvas.paste(base, ((side - w) // 2, (side - h) // 2), base)
    return canvas.convert("RGB")


@dataclass
class ResizeConfig:
    input_root: Path
    output_root: Path
    min_size: int = 224
    overwrite: bool = False


class SliceResizer:
    def __init__(self, config: ResizeConfig):
        self.config = config
        self.config.input_root = Path(self.config.input_root).resolve()
        self.config.output_root = Path(self.config.output_root).resolve()
        self.config.output_root.mkdir(parents=True, exist_ok=True)

    def iter_images(self) -> Iterable[Path]:
        for p in sorted(self.config.input_root.rglob("*"), key=lambda x: natural_key(x.name)):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
                yield p

    def run(self) -> int:
        count = 0
        for p in self.iter_images():
            rel = p.relative_to(self.config.input_root)
            out_path = self.config.output_root / rel
            if out_path.exists() and not self.config.overwrite:
                count += 1
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(p) as im:
                interp = Image.Resampling.NEAREST if is_mask_like(p) else Image.Resampling.LANCZOS
                im2 = upscale_min_side(im, self.config.min_size, interp)
                im3 = center_on_square(im2)
                im3.save(out_path)
            count += 1
        return count
