import cv2
import numpy as np
from fastmcp import Client
from PIL import Image, ImageCms

from imagesorcery_mcp.image_io import read_image, write_image
from imagesorcery_mcp.server import mcp

SRGB_ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def _srgb_icc() -> bytes:
    return SRGB_ICC  # generated once: profiles carry a creation timestamp


def test_jpeg_keeps_icc_and_full_chroma(tmp_path):
    src = tmp_path / "camera.jpg"
    rgb = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(src, quality=95, icc_profile=_srgb_icc())
    out = tmp_path / "out.jpg"
    assert write_image(str(out), read_image(str(src)), source_path=str(src))
    with Image.open(out) as im:
        assert im.info.get("icc_profile") == _srgb_icc()
        assert im.layer[0][1:3] == im.layer[1][1:3]  # 4:4:4, no chroma subsampling


def test_16bit_png_survives_read_write(tmp_path):
    src = tmp_path / "deep.png"
    img = (np.random.default_rng(1).random((32, 48, 3)) * 65535).astype(np.uint16)
    cv2.imwrite(str(src), img)
    loaded = read_image(str(src))
    assert loaded.dtype == np.uint16
    out = tmp_path / "out.png"
    write_image(str(out), loaded, source_path=str(src))
    assert np.array_equal(cv2.imread(str(out), cv2.IMREAD_UNCHANGED), img)


def test_16bit_to_jpeg_downconverts(tmp_path):
    img = np.full((8, 8, 3), 65535, np.uint16)
    out = tmp_path / "x.jpg"
    assert write_image(str(out), img)
    assert cv2.imread(str(out)).max() >= 250


async def test_crop_tool_keeps_16bit(tmp_path):
    src = tmp_path / "deep.png"
    img = (np.random.default_rng(2).random((100, 100, 3)) * 65535).astype(np.uint16)
    cv2.imwrite(str(src), img)
    out = tmp_path / "crop.png"
    async with Client(mcp) as client:
        await client.call_tool("crop", {"input_path": str(src), "x1": 10, "y1": 10,
                                        "x2": 60, "y2": 60, "output_path": str(out)})
    res = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert res.dtype == np.uint16 and np.array_equal(res, img[10:60, 10:60])


def test_webp_stays_lossless(tmp_path):
    img = (np.random.default_rng(3).random((40, 40, 3)) * 255).astype(np.uint8)
    out = tmp_path / "x.webp"
    write_image(str(out), img)
    assert np.array_equal(cv2.imread(str(out)), img)


def test_16bit_to_bmp_scales(tmp_path):
    img = np.full((8, 8, 3), 32768, np.uint16)
    out = tmp_path / "x.bmp"
    assert write_image(str(out), img)
    assert abs(int(cv2.imread(str(out)).mean()) - 128) <= 1


def test_rgb_profile_not_embedded_in_grayscale(tmp_path):
    src = tmp_path / "camera.jpg"
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(src, icc_profile=_srgb_icc())
    out = tmp_path / "gray.png"
    write_image(str(out), np.zeros((16, 16), np.uint8), source_path=str(src))
    with Image.open(out) as im:
        assert im.info.get("icc_profile") is None


def test_16bit_png_keeps_depth_and_icc(tmp_path):
    src = tmp_path / "camera.jpg"
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(src, icc_profile=SRGB_ICC)
    img = (np.random.default_rng(4).random((16, 16, 3)) * 65535).astype(np.uint16)
    out = tmp_path / "deep.png"
    assert write_image(str(out), img, source_path=str(src))
    assert np.array_equal(cv2.imread(str(out), cv2.IMREAD_UNCHANGED), img)
    with Image.open(out) as im:
        assert im.info.get("icc_profile") == SRGB_ICC
