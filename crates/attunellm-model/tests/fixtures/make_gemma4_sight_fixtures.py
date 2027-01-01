"""Tiny Gemma 4 models that see and hear: what transformers makes of pictures,
sound and prompts, for `tests/gemma_vision.rs` (sight_common.py says what is
written).

    python make_gemma4_sight_fixtures.py   (torch, transformers)

  gemma4_vision   as 31B: a tower whose rows are standardized, and a picture's
                  tokens that see each other in the layers that slide
  gemma4_small    as E2B: matrices with bounds, per-layer inputs, an audio
                  tower, every token sees those before it
  gemma4_unified  as 12B: no tower; patches of 12 x 12 pixels and frames of
                  640 samples, each through a matrix

The last two's folders also hold what a whole model's do, and `picture` and
`sound` in their ref.json are what transformers' processor and model make of
chats with a file of attunellm-image's and attunellm-audio's fixtures.
"""

import pathlib
import wave

import numpy as np
import torch
import transformers
from PIL import Image
from sight_common import chat, patches, save, tokenizer

HERE = pathlib.Path(__file__).parent
PATCH, POOL, MOST = 4, 3, 70
IMAGE, SOUND = 90, 95
torch.set_grad_enabled(False)


CRATES = HERE.parents[2]
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{{ '<|turn>' + ('model' if m.role == 'assistant' else m.role) + '\n' }}"
    "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
    "{% if p.type == 'image' %}<|image|>{% elif p.type == 'audio' %}<|audio|>{% elif p.type == 'text' %}{{ p.text }}"
    "{% endif %}{% endfor %}{% endif %}{{ '<turn|>\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|turn>model\n' }}{% endif %}")


def chats(name, model, processor, **how):
    """A chat about a picture, and one about a clip."""
    with wave.open(str(CRATES / "attunellm-audio/tests/fixtures/speech.wav")) as w:
        clip = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    scene = Image.open(CRATES / "attunellm-image/tests/fixtures/scene.png").convert("RGB")
    for key, part, given in [("picture", "image", dict(images=[[scene]])), ("sound", "audio", dict(audio=[clip]))]:
        said = [dict(role="user", content=[dict(type=part), dict(type="text", text="what is this")])]
        text = processor.apply_chat_template(said, add_generation_prompt=True)
        chat(HERE, name, model, processor, processor(text=[text], return_tensors="pt", **given), key, **how)


def words():
    special = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<|video|>": 89, "<|image|>": IMAGE, "<|image>": 91,
               "<image|>": 92, "<|turn>": 93, "<turn|>": 94, "<|audio|>": SOUND, "<|audio>": 88, "<audio|>": 87}
    return tokenizer(special, image_token="<|image|>", boi_token="<|image>", eoi_token="<image|>",
                     audio_token="<|audio|>", boa_token="<|audio>", eoa_token="<audio|>")


def text(**more):
    layers = ["sliding_attention", "sliding_attention", "full_attention"] * 2
    return dict(vocab_size=96, hidden_size=48, intermediate_size=64, num_hidden_layers=6, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, max_position_embeddings=128, rms_norm_eps=1e-6,
                hidden_activation="gelu_pytorch_tanh", bos_token_id=2, eos_token_id=1, pad_token_id=0,
                sliding_window=8, layer_types=layers, global_head_dim=64, final_logit_softcapping=None, **more)


def vision(**more):
    return dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=4, head_dim=8, patch_size=PATCH, pooling_kernel_size=POOL,
                position_embedding_size=210, default_output_length=MOST, **more)


def init(model, seed):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        small = "norm" in name or name.endswith("bias")
        torch.nn.init.normal_(p, std=0.3 if small else 0.05 if "embed_tokens" in name else 0.2)
        if "norm" in name and name.endswith("weight") or "_ln" in name and name.endswith("weight"):
            p.add_(1.0)
    # Never an answer: transformers takes them for a picture's wherever they are.
    model.get_input_embeddings().weight[[89, IMAGE, SOUND]] = 0.0
    for name, b in model.named_buffers():
        if name.endswith("layer_scalar"):
            b.fill_(0.8)
        if name.endswith("std_bias"):
            b.normal_(std=0.5)
        if name.endswith("std_scale"):
            b.uniform_(0.5, 1.5)
        for end, value in (("input_min", -1.1), ("input_max", 1.2), ("output_min", -1.5), ("output_max", 1.4)):
            if name.endswith(end):
                b.fill_(value)
    return model.float().eval()


def pictures(side, pool):
    """Three pictures in patches of `side` pixels, wide, high and small, and
    their places."""
    torch.manual_seed(5)
    made = []
    for wide, high in [(12, 9), (6, 15), (3, 6)]:
        wide, high = wide // POOL * pool, high // POOL * pool
        pixels = torch.rand(3, high * side, wide * side)
        places = torch.stack(torch.meshgrid(torch.arange(wide), torch.arange(high), indexing="xy"), -1).reshape(-1, 2)
        made.append((wide, high, patches(pixels, side), places))
    return made


def audio():
    return dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, subsampling_conv_channels=[128, 8],
                conv_kernel_size=5, attention_chunk_size=12, attention_context_left=13, output_proj_dims=24)


def see(name, model, side, pool, sounds=(), centred=True, **how):
    pieces = []
    for wide, high, x, places in pictures(side, pool):
        rows = model.model.get_image_features(x[None], places[None]).pooler_output
        rows = rows[0] if isinstance(rows, (tuple, list)) or rows.ndim == 3 else rows
        # The model itself takes values of 0 to 1 to -1 to 1, where it does.
        pieces.append(dict(picture=[wide, high], features=2 * x - 1 if centred else x, rows=rows,
                           given=dict(pixel_values=x[None], image_position_ids=places[None])))
    for x in sounds:
        mask = torch.ones(1, len(x), dtype=torch.bool)
        rows = model.model.get_audio_features(x[None], mask).pooler_output
        pieces.append(dict(sound=True, features=x, rows=rows.reshape(-1, rows.shape[-1]),
                           given=dict(input_features=x[None], input_features_mask=mask)))

    def run(k):
        return [SOUND if "sound" in pieces[k] else IMAGE] * len(pieces[k]["rows"])

    def inputs(ids, of):
        kinds = torch.where(ids == IMAGE, 1, torch.where(ids == SOUND, 3, 0))
        given = {}
        for k in of:
            given.update(pieces[k]["given"])
        return dict(mm_token_type_ids=kinds, **given)

    prompts = [([2, 7, 8, 91, *run(0), 92, 9, 10, 11], [0]),
               ([2, 91, *run(1), 92, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], [1]),
               ([2, 30, 31, 91, *run(2), 92, 33], [2]),
               ([2, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40], [])]
    if sounds:
        prompts += [([2, 7, 93, *run(3), 94, 9, 10, 11], [3]),
                    ([2, 91, *run(0), 92, 40, 93, *run(4), 94, 41, 42], [0, 4])]
    save(HERE, name, model, dict(image=IMAGE, sound=SOUND), pieces, prompts, inputs, **how)


def main():
    eager = {"attn_implementation": "eager"}
    ids = dict(image_token_id=IMAGE, boi_token_id=91, eoi_token_id=92, audio_token_id=SOUND, video_token_id=89)
    large = transformers.Gemma4Config(
        text_config=text(use_bidirectional_attention="vision", vocab_size_per_layer_input=96,
                         hidden_size_per_layer_input=0),
        vision_config=vision(standardize=True), audio_config=None, vision_soft_tokens_per_image=MOST, **ids, **eager)
    see("gemma4_vision", init(transformers.Gemma4ForConditionalGeneration(large), 1), PATCH, POOL)
    small = transformers.Gemma4Config(
        text_config=text(vocab_size_per_layer_input=96, hidden_size_per_layer_input=16),
        vision_config=vision(use_clipped_linears=True), audio_config=audio(), vision_soft_tokens_per_image=MOST,
        **ids, **eager)
    torch.manual_seed(7)
    frames = [torch.randn(n, 128) for n in (26, 41, 151)]
    model = init(transformers.Gemma4ForConditionalGeneration(small), 2)
    see("gemma4_small", model, PATCH, POOL, frames)
    cut = dict(max_soft_tokens=MOST, patch_size=PATCH, pooling_kernel_size=POOL)
    chats("gemma4_small", model, transformers.Gemma4Processor(
        transformers.Gemma4AudioFeatureExtractor(), transformers.Gemma4ImageProcessor(**cut), words(),
        transformers.Gemma4VideoProcessor(**cut), chat_template=TEMPLATE, image_seq_length=MOST))

    unified = transformers.Gemma4UnifiedConfig(
        text_config=text(use_bidirectional_attention="vision"),
        vision_config=dict(mm_embed_dim=40, mm_posemb_size=70, model_patch_size=PATCH * POOL, patch_size=PATCH,
                           pooling_kernel_size=POOL, num_soft_tokens=MOST, output_proj_dims=40),
        audio_config=dict(audio_embed_dim=640, hidden_size=640, output_proj_dims=640), **ids, **eager)
    torch.manual_seed(6)
    sounds = [torch.randn(n, 640) * 0.1 for n in (7, 11)]
    # transformers 5.27 has a function that masks the pictures of this model as
    # those of the other large ones (each other's tokens only where the layers
    # slide), as vLLM does, but calls it only for a cache that compiles.
    how = dict(cache_implementation="static", disable_compile=True)
    model = init(transformers.Gemma4UnifiedForConditionalGeneration(unified), 3)
    see("gemma4_unified", model, PATCH * POOL, 1, sounds, centred=False, **how)
    chats("gemma4_unified", model, transformers.Gemma4UnifiedProcessor(
        transformers.Gemma4UnifiedAudioFeatureExtractor(), transformers.Gemma4UnifiedImageProcessor(**cut), words(),
        transformers.Gemma4UnifiedVideoProcessor(**cut), chat_template=TEMPLATE, image_seq_length=MOST), **how)


main()
