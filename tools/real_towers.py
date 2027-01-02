#!/usr/bin/env python3
"""What transformers makes of a picture and a clip with a published model's own
towers, for the test `a_published_tower_makes_what_transformers_does`.

    python3 tools/real_towers.py <folder> unsloth/gemma-3n-E2B-it

Fetches only the towers of the model's weights (by ranges, 0.1 to 2 GB) and its
config.json into the folder, runs them on the CPU in 32 bits, and writes what
they read and make to ref.safetensors. Needs torch, transformers, torchvision
and, for Gemma 3n, timm. Then:

    ATTUNELLM_TOWER=<folder> cargo test --release -p attunellm-model \\
        --test gemma_vision published -- --ignored --nocapture
"""

import concurrent.futures
import json
import pathlib
import struct
import sys
import urllib.error
import urllib.request
import wave

HUB = "https://huggingface.co"
PARTS = ("vision_tower", "multi_modal_projector", "embed_vision", "audio_tower", "embed_audio", "vision_embedder",
         "visual.")
CRATES = pathlib.Path(__file__).resolve().parent.parent / "crates"
MOST = 64 << 20  # bytes a request


def fetch(url, first=None, last=None):
    ask = {"Range": f"bytes={first}-{last}"} if last is not None else {}
    for left in (3, 2, 1, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=ask), timeout=120) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError):
            if not left:
                raise


def towers(repo, out):
    """The towers' tensors as one safetensors file."""
    base = f"{HUB}/{repo}/resolve/main"
    try:
        index = json.loads(fetch(f"{base}/model.safetensors.index.json"))["weight_map"]
        files = sorted({f for n, f in index.items() if any(p in n for p in PARTS)})
    except urllib.error.HTTPError:
        files = ["model.safetensors"]
    head, runs, at = {}, [], 0
    for name in files:
        url = f"{base}/{name}"
        start = 8 + struct.unpack("<Q", fetch(url, 0, 7))[0]
        tensors = json.loads(fetch(url, 8, start - 1))
        tensors.pop("__metadata__", None)
        for key, t in sorted(tensors.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            if not any(p in key for p in PARTS):
                continue
            a, b = t["data_offsets"]
            head[key] = {**t, "data_offsets": [at, at + b - a]}
            last = runs[-1] if runs else None
            if last and last[0] == url and last[2] == start + a and b + start - last[1] <= MOST:
                last[2] = start + b
            elif b > a:
                runs.append([url, start + a, start + b, at])
            at += b - a
    text = json.dumps(head).encode()
    text += b" " * (-len(text) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        f.truncate(8 + len(text) + at)

    def put(run):
        url, first, end, to = run
        data = fetch(url, first, end - 1)
        with open(out, "r+b") as f:
            f.seek(8 + len(text) + to)
            f.write(data)

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(put, runs))
    print(f"{repo}: {len(head)} tensors, {at / 1e6:.0f} MB")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    folder, repo = pathlib.Path(sys.argv[1]), sys.argv[2]
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "model.safetensors"
    if not weights.exists():
        towers(repo, weights)
        (folder / "config.json").write_bytes(fetch(f"{HUB}/{repo}/resolve/main/config.json"))

    import numpy as np
    import torch
    import transformers
    from PIL import Image
    from safetensors.torch import save_file
    from torchvision.transforms.v2 import functional as tv

    torch.set_grad_enabled(False)
    config = transformers.AutoConfig.from_pretrained(folder)
    config._attn_implementation = "eager"
    # The decoder takes no part: as small as it goes at its width.
    text = config.text_config
    for key, value in dict(vocab_size=256, vocab_size_per_layer_input=256, num_hidden_layers=1,
                           num_kv_shared_layers=0, layer_types=["full_attention"]).items():
        if hasattr(text, key):
            setattr(text, key, value)
    if isinstance(getattr(text, "intermediate_size", None), list):
        text.intermediate_size = text.intermediate_size[:1]
        text.activation_sparsity_pattern = [0.0]
    family = getattr(transformers, config.architectures[0])
    model, info = family.from_pretrained(folder, config=config, dtype=torch.float32, output_loading_info=True)
    missing = [k for k in info["missing_keys"] if any(p in k for p in PARTS)]
    assert not missing, missing[:5]
    model.eval()
    inner, kind = model.model, config.model_type
    scene = tv.pil_to_tensor(Image.open(CRATES / "attunellm-image/tests/fixtures/scene.png").convert("RGB"))

    def sized(high, wide):
        mode = tv.InterpolationMode.BICUBIC
        return tv.resize(scene, [high, wide], interpolation=mode, antialias=True).float() / 255

    def patches(pixels, side):
        c, h, w = pixels.shape
        x = pixels.reshape(c, h // side, side, w // side, side)
        return x.permute(1, 3, 2, 4, 0).reshape(-1, side * side * c)

    def one(rows):
        return rows[0] if isinstance(rows, (list, tuple)) or rows.ndim == 3 else rows

    out, pieces = {}, []

    def keep(piece, features, rows):
        out[f"piece_{len(pieces)}"], out[f"rows_{len(pieces)}"] = features, rows
        pieces.append(piece)

    eye = config.vision_config
    if kind == "mistral3":
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
        side, pool = eye.patch_size, config.spatial_merge_size
        for wide, high in [(28, 18), (6, 20)]:
            pixels = (sized(high * side, wide * side) - mean) / std
            rows = inner.get_image_features(pixels[None], image_sizes=torch.tensor([[high * side, wide * side]]))
            keep(dict(picture=[wide, high], line=wide // pool + 1), patches(pixels, side), torch.cat(list(rows.pooler_output)))
    elif kind.startswith("qwen"):
        side, old = eye.patch_size, kind == "qwen2_5_vl"
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073] if old else [0.5] * 3).view(3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711] if old else [0.5] * 3).view(3, 1, 1)
        for wide, high in [(28, 18), (6, 20)]:
            pixels = (sized(high * side, wide * side) - mean) / std
            # Square by square of 2 x 2 patches, each patch's colours apart and its frame twice.
            x = pixels.reshape(3, high // 2, 2, side, wide // 2, 2, side).permute(1, 4, 2, 5, 0, 3, 6)
            x = x.reshape(high * wide, 3, 1, side, side).expand(-1, -1, 2, -1, -1).reshape(high * wide, -1)
            rows = inner.get_image_features(x, image_grid_thw=torch.tensor([[1, high, wide]])).pooler_output
            keep(dict(picture=[wide, high]), patches(pixels, side), torch.cat(list(rows)))
    elif kind == "gemma3n":
        pixels = sized(768, 768)
        rows = one(inner.get_image_features(pixels[None]).pooler_output)
        end = inner.embed_vision(torch.tensor([[config.eoi_token_id]]))[0]
        keep(dict(picture=[768, 768]), patches(pixels, 1), torch.cat([rows, end]))
    elif kind.startswith("gemma4"):
        side, pool = eye.patch_size, eye.pooling_kernel_size
        if kind == "gemma4_unified":
            side, pool = side * pool, 1
        wide, high = 36 // (3 // pool), 24 // (3 // pool)
        pixels = sized(high * side, wide * side)
        places = torch.stack(torch.meshgrid(torch.arange(wide), torch.arange(high), indexing="xy"), -1).reshape(1, -1, 2)
        x = patches(pixels, side)
        rows = one(inner.get_image_features(x[None], places).pooler_output)
        keep(dict(picture=[wide, high]), x if pool == 1 else 2 * x - 1, rows)
    else:
        side = eye.patch_size
        pixels = 2 * sized(eye.image_size, eye.image_size) - 1
        rows = one(inner.get_image_features(pixels[None]).pooler_output)
        keep(dict(picture=[eye.image_size // side] * 2), patches(pixels, side), rows)
    if getattr(config, "audio_config", None) is not None:
        with wave.open(str(CRATES / "attunellm-audio/tests/fixtures/speech.wav")) as w:
            clip = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        if kind == "gemma4_unified":
            n = config.audio_config.audio_embed_dim
            frames = torch.from_numpy(clip[:len(clip) // n * n].reshape(-1, n).copy())
        else:
            family = {"gemma3n": "Gemma3n", "gemma4": "Gemma4"}[kind]
            reader = getattr(transformers, f"{family}AudioFeatureExtractor")()
            frames = torch.as_tensor(np.asarray(reader([clip[:len(clip) // 128 * 128]])["input_features"][0]))
        heard = torch.ones(1, len(frames), dtype=torch.bool)
        if kind == "gemma3n":
            rows = one(inner.get_audio_features(frames[None], ~heard).pooler_output)
            first = config.audio_config.vocab_offset
            fill, end = inner.embed_audio(torch.tensor([[first + config.audio_config.vocab_size - 1, config.eoa_token_id]]))[0]
            rows = torch.cat([rows, fill.expand(config.audio_soft_tokens_per_image - len(rows), -1), end[None]])
        else:
            rows = one(inner.get_audio_features(frames[None], heard).pooler_output)
        keep(dict(sound=True), frames, rows)
    save_file({k: v.float().contiguous().clone() for k, v in out.items()}, folder / "ref.safetensors")
    (folder / "ref.json").write_text(json.dumps({"pieces": pieces}))
    print({k: list(v.shape) for k, v in out.items()})


main()
