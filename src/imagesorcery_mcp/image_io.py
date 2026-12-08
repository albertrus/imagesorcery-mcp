"""Photo-safe reading and writing for the geometry and color tools.

- 16-bit PNG/TIFF stay 16-bit through crop, resize and rotate.
- JPEG is written at quality 95 with 4:4:4 chroma (OpenCV's default drops color
  detail with 4:2:0), and the source ICC color profile is carried over, so
  edited photos don't shift color in browsers and print.
"""

import os
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from imagesorcery_mcp.logging_config import logger

JPEG_QUALITY = 95
PILLOW_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".tif": "TIFF",
                  ".tiff": "TIFF", ".webp": "WEBP"}


def read_image(path: str, keep_depth: bool = True) -> Optional[np.ndarray]:
    """Read like cv2.imread (BGR, EXIF orientation applied), keeping 16-bit depth if asked."""
    flags = cv2.IMREAD_COLOR | (cv2.IMREAD_ANYDEPTH if keep_depth else 0)
    return cv2.imread(path, flags)


def source_icc(path: Optional[str]) -> Optional[bytes]:
    if not path or not os.path.exists(path):
        return None
    try:
        with Image.open(path) as im:
            return im.info.get("icc_profile")
    except Exception:  # not an image Pillow can open; nothing to carry over
        return None


def write_image(output_path: str, img: np.ndarray, source_path: Optional[str] = None) -> bool:
    """Write an OpenCV image, keeping quality and the source color profile."""
    ext = os.path.splitext(output_path)[1].lower()
    icc = source_icc(source_path)

    if img.dtype == np.uint16 and ext in {".jpg", ".jpeg", ".webp"}:
        img = (img / 257.0 + 0.5).astype(np.uint8)  # these formats are 8-bit only

    if img.dtype == np.uint8 and ext in PILLOW_FORMATS and img.ndim in (2, 3):
        if img.ndim == 2:
            pil = Image.fromarray(img, "L")
        elif img.shape[2] == 4:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA), "RGBA")
        else:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), "RGB")
        fmt = PILLOW_FORMATS[ext]
        kwargs = {}
        if fmt == "JPEG":
            if pil.mode == "RGBA":
                pil = pil.convert("RGB")
            kwargs.update(quality=JPEG_QUALITY, subsampling=0, optimize=True)
        elif fmt == "WEBP":
            kwargs.update(quality=JPEG_QUALITY)
        if icc:
            kwargs["icc_profile"] = icc
        pil.save(output_path, fmt, **kwargs)
        return True

    params = []
    if ext in {".jpg", ".jpeg"}:
        params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    ok = cv2.imwrite(output_path, img, params)
    if icc:
        logger.debug(f"ICC profile not embedded for {output_path} (format/depth not supported)")
    return bool(ok)
