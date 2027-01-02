"""Tiny Qwens that see: what transformers makes of pictures and prompts, for
`tests/gemma_vision.rs` (sight_common.py says what is written).

    python make_qwen_sight_fixtures.py   (torch, transformers, torchvision, pillow)

  qwen35_sight  as Qwen3.5 to 3.8: a token is a square of 2 x 2 patches, whose
                line and column turn it in the decoder, its axes interleaved;
                layers with a recurrent state beside one of attention
  qwen3_vl      as Qwen3-VL: what the eye has after two of its layers goes to
                the decoder's first two (deepstack)
  qwen3_vl_moe  the same with experts, whose matrices lie on their sides in the
                published files; qwen3_vl_moe_fp8 in Qwen's own 8 bits, a scale for each
                block of 8 x 8 (theirs 128), run by transformers in its values
  qwen25_vl     as Qwen2.5-VL: RMSNorm, SwiGLU, windows of 4 x 4 tokens but in
                one layer, and the axes one after another

The folders of qwen3_vl and qwen25_vl also hold what a whole model's does, and `picture`
in their ref.json is what transformers' processor and model make of a chat with
attunellm-image's scene.png.
"""

import json
import pathlib

import tokenizers
import torch
import transformers
from PIL import Image
from safetensors.torch import load_file, save_file
from sight_common import chat, patches, save

HERE = pathlib.Path(__file__).parent
CRATES = HERE.parents[2]
IMAGE, VIDEO, START, END = 10, 11, 12, 13
PATCH = 4
torch.set_grad_enabled(False)

IDS = dict(image_token_id=IMAGE, video_token_id=VIDEO, vision_start_token_id=START, vision_end_token_id=END)
TEXT = dict(vocab_size=96, hidden_size=48, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256, rms_norm_eps=1e-6, bos_token_id=1, eos_token_id=2, pad_token_id=0)
EYE = dict(hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=48, patch_size=PATCH,
           spatial_merge_size=2, temporal_patch_size=2)


def init(model, seed):
    torch.manual_seed(seed)
    zero_centred = "qwen3_5" in model.config.model_type
    for name, p in model.named_parameters():
        norm = "norm" in name or "ln_q" in name
        centred = zero_centred and "visual" not in name and "linear_attn" not in name
        mean = 1.0 if norm and not name.endswith("bias") and not centred else 0.0
        std = 0.5 if "pos_embed" in name else 0.1 if norm else 0.5 if name.endswith("A_log") else 0.2
        torch.nn.init.normal_(p, mean=mean, std=std)
    model = model.float().eval()
    model.set_attn_implementation("eager")
    return model


def given(pixels):
    """What the model takes of a picture: its patches square by square, each
    with its colours, its two frames, its lines and columns."""
    _, h, w = pixels.shape
    high, wide = h // PATCH, w // PATCH
    x = pixels.reshape(3, high // 2, 2, PATCH, wide // 2, 2, PATCH).permute(1, 4, 2, 5, 0, 3, 6)
    x = x.reshape(high * wide, 3, 1, PATCH, PATCH).expand(-1, -1, 2, -1, -1)
    return x.reshape(high * wide, -1), torch.tensor([[1, high, wide]])


def see(name, model):
    """Four pictures: wide, high, small, and one whose windows are cut."""
    torch.manual_seed(5)
    pieces = []
    for wide, high in [(12, 8), (4, 14), (4, 2), (10, 6)]:
        pixels = torch.randn(3, high * PATCH, wide * PATCH)
        values, grid = given(pixels)
        rows = model.model.get_image_features(values, image_grid_thw=grid).pooler_output
        pieces.append(dict(picture=[wide, high], features=patches(pixels, PATCH), rows=torch.cat(list(rows)),
                           given=(values, grid)))

    def run(k):
        wide, high = pieces[k]["picture"]
        return [START] + [IMAGE] * (wide * high // 4) + [END]

    def inputs(ids, of):
        kinds = (ids == IMAGE).int()
        if not of:
            return dict(mm_token_type_ids=kinds)
        values, grids = zip(*(pieces[k]["given"] for k in of))
        return dict(pixel_values=torch.cat(values), image_grid_thw=torch.cat(grids), mm_token_type_ids=kinds)

    prompts = [([20, 21, *run(0), 22, 23], [0]), ([*run(1), 30, 31, 32, 33, 34, 35], [1]),
               ([40, *run(2)], [2]), ([50, 51, 52], []), ([24, *run(3), 25, *run(2), 26, 27, 28], [3, 2])]
    save(HERE, name, model, {"image": IMAGE}, pieces, prompts, inputs, places=2)


def eight_bits(name, model):
    """The decoder's matrices rounded to FP8 with a scale a block, what the
    model then says, and its file as Qwen publishes one."""
    side, codes = 8, {}
    for key, p in model.model.language_model.named_parameters():
        if not key.endswith("_proj.weight") and "_proj" not in key.rsplit(".", 1)[-1]:
            continue
        w = p.data
        wide, high = w.shape[-1], w.shape[-2]
        blocks = w.reshape(*w.shape[:-2], high // side, side, wide // side, side)
        scale = blocks.abs().amax((-3, -1), keepdim=True) / 448
        code = (blocks / scale).to(torch.float8_e4m3fn)
        p.data = (code.float() * scale).reshape(w.shape)
        code, scale = code.reshape(w.shape), scale[..., 0, :, 0]
        if ".experts." in key:  # as the file has them
            code, scale = code.transpose(-1, -2), scale.transpose(-1, -2)
        codes["model.language_model." + key] = code.contiguous()
        codes["model.language_model." + key + "_scale_inv"] = scale.float().contiguous()
    see(name, model)
    out = HERE / f"tiny_{name}"
    save_file(load_file(out / "model.safetensors") | codes, out / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((out / "config.json").read_text())
    config["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                                     "weight_block_size": [side, side]}
    (out / "config.json").write_text(json.dumps(config, indent=1))


def tokenizer():
    special = {"<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<pad>": 3, "<|image_pad|>": IMAGE,
               "<|video_pad|>": VIDEO, "<|vision_start|>": START, "<|vision_end|>": END}
    words = iter([" ", "\n", "user", "assistant", "look", "at", "this", "and", "that", "what", "is", "here",
                  *(f"w{i}" for i in range(96))])
    vocab = special | {next(words): i for i in range(96) if i not in special.values()}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex("\n| "), "isolated")
    t.decoder = tokenizers.decoders.Fuse()
    t.add_special_tokens(list(special))
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=t, pad_token="<pad>", eos_token="<|im_end|>", unk_token="<unk>",
        extra_special_tokens=dict(image_token="<|image_pad|>", video_token="<|video_pad|>",
                                  vision_start_token="<|vision_start|>", vision_end_token="<|vision_end|>"))


TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.content is string %}{{ m.content }}{% else %}"
    "{% for p in m.content %}{% if p.type in ['image', 'image_url'] %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def picture(name, model, kind, video, mean, std):
    settings = dict(patch_size=PATCH, temporal_patch_size=2, merge_size=2, image_mean=mean, image_std=std,
                    size={"shortest_edge": 256, "longest_edge": 2400})
    processor = kind(image_processor=transformers.Qwen2VLImageProcessor(**settings), tokenizer=tokenizer(),
                     video_processor=video(), chat_template=TEMPLATE)
    scene = Image.open(CRATES / "attunellm-image/tests/fixtures/scene.png").convert("RGB")
    talk = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is this"}]}]
    text = processor.apply_chat_template(talk, add_generation_prompt=True)
    inputs = processor(text=text, images=[scene], return_tensors="pt")
    chat(HERE, name, model, processor, inputs, key="picture")


def main():
    half = [0.5, 0.5, 0.5]
    text = transformers.Qwen3_5Config(
        text_config=dict(TEXT, head_dim=32, num_hidden_layers=3,
                         layer_types=["linear_attention", "linear_attention", "full_attention"],
                         linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
                         linear_num_key_heads=2, linear_num_value_heads=4,
                         rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.5,
                                          "mrope_section": [4, 2, 2], "mrope_interleaved": True}),
        vision_config=dict(EYE, depth=2, num_position_embeddings=36), tie_word_embeddings=True, **IDS)
    see("qwen35_sight", init(transformers.Qwen3_5ForConditionalGeneration(text), 0))

    text = transformers.Qwen3VLConfig(
        text_config=dict(TEXT, head_dim=16, num_hidden_layers=3,
                         rope_parameters={"rope_type": "default", "rope_theta": 10_000.0,
                                          "mrope_section": [4, 2, 2], "mrope_interleaved": True}),
        vision_config=dict(EYE, depth=3, num_position_embeddings=36, deepstack_visual_indexes=[0, 2]),
        tie_word_embeddings=True, **IDS)
    model = init(transformers.Qwen3VLForConditionalGeneration(text), 1)
    see("qwen3_vl", model)
    picture("qwen3_vl", model, transformers.Qwen3VLProcessor, transformers.Qwen3VLVideoProcessor, half, half)

    text = transformers.Qwen3VLMoeConfig(
        text_config=dict(TEXT, head_dim=16, num_hidden_layers=2, moe_intermediate_size=32, num_experts=4,
                         num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
                         rope_parameters={"rope_type": "default", "rope_theta": 10_000.0,
                                          "mrope_section": [4, 2, 2], "mrope_interleaved": True}),
        vision_config=dict(EYE, depth=2, num_position_embeddings=36, deepstack_visual_indexes=[0]),
        tie_word_embeddings=True, **IDS)
    model = init(transformers.Qwen3VLMoeForConditionalGeneration(text), 3)
    see("qwen3_vl_moe", model)
    # transformers turns them as it reads the published files, and writes them as it has them.
    path = HERE / "tiny_qwen3_vl_moe/model.safetensors"
    turned = {k: v.transpose(-1, -2).contiguous() if ".experts." in k else v for k, v in load_file(path).items()}
    save_file(turned, path, metadata={"format": "pt"})
    eight_bits("qwen3_vl_moe_fp8", model)

    text = transformers.Qwen2_5_VLConfig(
        text_config=dict(TEXT, num_hidden_layers=2, hidden_size=64,
                         rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "mrope_section": [2, 3, 3]}),
        vision_config=dict(EYE, out_hidden_size=64, depth=3, window_size=32, fullatt_block_indexes=[1]),
        tie_word_embeddings=True, **IDS)
    model = init(transformers.Qwen2_5_VLForConditionalGeneration(text), 2)
    see("qwen25_vl", model)
    picture("qwen25_vl", model, transformers.Qwen2_5_VLProcessor, transformers.Qwen2VLVideoProcessor,
            [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])


if __name__ == "__main__":
    main()
