"""Small pictures, and what Pillow and transformers make of them, for
`tests/pictures.rs`.

    python make_picture_fixtures.py   (Pillow, torch, torchvision, transformers)

Written: a few files of the same 61 x 37 picture (and one whose EXIF data
turns it), and pictures_ref.safetensors: their pixels as Pillow decodes them,
Pillow's sizes of it, and the patches of transformers' processors (every
29th of Gemma 4's, every third of Pixtral's).
"""

import io
import pathlib

import numpy as np
import torch
import transformers
from PIL import Image, ImageOps
from safetensors.torch import save_file

HERE = pathlib.Path(__file__).parent


def scene(w, h):
    """Smooth colours with hard edges and some noise, as a photo has."""
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.stack([128 + 100 * np.sin(x / 7), 255 * y / h, 128 + 90 * np.cos((x + 2 * y) / 9)], -1)
    rgb[h // 4:h // 2, w // 5:w // 2] = [250, 20, 30]
    return Image.fromarray(np.clip(rgb + rng.normal(0, 12, rgb.shape), 0, 255).astype(np.uint8))


def patches(pixels, side):
    """[3, h, w] as a row for each patch, a pixel's colours together."""
    c, h, w = pixels.shape
    x = pixels.reshape(c, h // side, side, w // side, side)
    return x.permute(1, 3, 2, 4, 0).reshape(-1, side * side * c)


def main():
    picture, made = scene(61, 37), {}
    alpha = picture.copy()
    alpha.putalpha(Image.fromarray((np.arange(61 * 37).reshape(37, 61) % 256).astype(np.uint8)))
    turned = Image.Exif()
    turned[0x0112] = 6  # shown turned by a quarter
    files = {
        "scene.png": (picture, {}), "alpha.png": (alpha, {}), "grey.png": (picture.convert("L"), {}),
        "palette.gif": (picture.quantize(64), {}), "scene.bmp": (picture, {}), "scene.webp": (picture, dict(lossless=True)),
        "scene.jpg": (picture, dict(quality=92, subsampling=0)), "turned.jpg": (picture, dict(quality=92, exif=turned)),
    }
    for name, (image, options) in files.items():
        out = io.BytesIO()
        image.save(out, format={"jpg": "JPEG"}.get(name[-3:], name.split(".")[1].upper()), **options)
        (HERE / name).write_bytes(out.getvalue())
        seen = ImageOps.exif_transpose(Image.open(HERE / name)).convert("RGB")
        made[name] = torch.from_numpy(np.array(seen))
    for resample, kind in [(Image.BILINEAR, "bilinear"), (Image.BICUBIC, "bicubic"), (Image.LANCZOS, "lanczos")]:
        for size in [(16, 16), (100, 20), (61, 90), (7, 37)]:
            made[f"{kind} {size[0]} {size[1]}"] = torch.from_numpy(np.array(picture.resize(size, resample)))
    size = dict(height=56, width=56)
    half = dict(image_mean=[0.5] * 3, image_std=[0.5] * 3)
    gemma3 = transformers.Gemma3ImageProcessor(size=size, **half)
    pali = transformers.SiglipImageProcessor(size=size, resample=3, **half)
    for name, processor in [("gemma3", gemma3), ("paligemma", pali)]:
        pixels = processor(images=picture, return_tensors="pt")["pixel_values"][0]
        made[name] = patches(pixels, 14)
    gemma4 = transformers.Gemma4ImageProcessor(max_soft_tokens=70)
    for name, image in [("gemma4", picture), ("gemma4 long", scene(200, 5)), ("gemma4 high", scene(5, 90))]:
        got = gemma4(images=image, return_tensors="pt")
        positions = got["image_position_ids"][0]
        n = int((positions[:, 0] >= 0).sum())
        made[name] = (2 * got["pixel_values"][0, :n] - 1)[::29]
        made[name + " shape"] = positions[:n].max(0).values.float() + 1
    # As it is, and with a side that is too long, in squares of 28 pixels.
    for name, longest in [("pixtral", 1540), ("pixtral small", 50)]:
        pixtral = transformers.PixtralImageProcessor(size=dict(longest_edge=longest), patch_size=dict(height=28, width=28))
        made[name] = patches(pixtral(images=picture, return_tensors="pt")["pixel_values"][0], 14)[::3]
    # Qwen's: whole squares of 32 pixels, no fewer and no more pixels than said.
    for name, least, most in [("qwen", 256, 10**6), ("qwen small", 256, 4096), ("qwen large", 65536, 10**6)]:
        qwen = transformers.Qwen2VLImageProcessor(
            patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3,
            size=dict(shortest_edge=least, longest_edge=most))(images=picture, return_tensors="pt")
        _, high, wide = qwen["image_grid_thw"][0].tolist()
        x = qwen["pixel_values"].reshape(high // 2, wide // 2, 2, 2, 3, 2, 16, 16)[:, :, :, :, :, 0]
        x = x.permute(4, 0, 2, 5, 1, 3, 6).reshape(3, high * 16, wide * 16)
        made[name], made[name + " shape"] = patches(x, 16)[::7], torch.tensor([wide, high]).float()
    made["long"], made["high"] = (torch.from_numpy(np.array(scene(*s))) for s in [(200, 5), (5, 90)])
    save_file({k: v.to(torch.float16).contiguous() for k, v in made.items()}, HERE / "pictures_ref.safetensors")
    print({k: tuple(v.shape) for k, v in made.items()})


main()
