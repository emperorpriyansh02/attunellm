"""Tiny Mistral models that see: what transformers makes of pictures and
prompts, for `tests/gemma_vision.rs` (sight_common.py says what is written).

    python make_pixtral_fixtures.py   (torch, transformers, pillow)

  mistral3_sight      as Ministral 3: a token is a square of 2 x 2 patches,
                      YaRN and Llama 4's query scale act in the text
  pixtral             as the first Pixtral: a token is a patch, and the
                      projector's matrices have biases
  mistral3_sight_fp8  the first in the 8 bits Mistral publishes: E4M3 with one
                      `weight_scale_inv` and one `activation_scale` a matrix;
                      transformers runs its values

Each line of a picture's tokens ends with [IMG_BREAK], the last with [IMG_END].
The first and the last's folders also hold what a whole model's does, and
`picture` in their ref.json is what transformers' processor and model make of a chat with
attunellm-image's scene.png.
"""

import json
import pathlib
import shutil

import tokenizers
import torch
import transformers
from PIL import Image
from safetensors.torch import load_file, save_file
from sight_common import chat, patches, save

HERE = pathlib.Path(__file__).parent
CRATES = HERE.parents[2]
IMAGE, BREAK, END = 10, 12, 13
PATCH = 4
torch.set_grad_enabled(False)


def text(**more):
    return transformers.Ministral3Config(
        vocab_size=96, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=256, rms_norm_eps=1e-5, sliding_window=None,
        tie_word_embeddings=True, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        rope_parameters={"rope_type": "yarn", "type": "yarn", "rope_theta": 10000.0, "factor": 4.0, "beta_fast": 32.0,
                         "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
                         "original_max_position_embeddings": 32, "llama_4_scaling_beta": 0.1}, **more)


def vision():
    # Three layers: llama.cpp's converter names the projector's second matrix by a layer.
    return transformers.PixtralVisionConfig(
        hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4, image_size=64,
        patch_size=PATCH, num_channels=3, hidden_act="silu",
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0})


def init(model, seed):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        norm = "norm" in name or "ln_pre" in name
        torch.nn.init.normal_(p, mean=1.0 if norm else 0.0, std=0.2 if norm or "embed" not in name else 0.4)
    return model.float().eval()


def see(name, model, pool, folder=None):
    """Three pictures: wide, high and small."""
    torch.manual_seed(5)
    pieces = []
    for wide, high in [(12, 8), (4, 14), (4, 2)]:
        pixels = torch.randn(3, high * PATCH, wide * PATCH)
        sizes = torch.tensor([[high * PATCH, wide * PATCH]])
        rows = model.model.get_image_features(pixels[None], image_sizes=sizes).pooler_output
        rows = torch.cat(list(rows)) if isinstance(rows, (tuple, list)) else rows.reshape(-1, rows.shape[-1])
        pieces.append(dict(picture=[wide, high], line=wide // pool + 1,
                           features=patches(pixels, PATCH), rows=rows,
                           given=dict(pixel_values=pixels[None], image_sizes=sizes)))

    def run(k):
        wide, high = (n // pool for n in pieces[k]["picture"])
        return (([IMAGE] * wide + [BREAK]) * high)[:-1] + [END]

    def inputs(ids, of):
        given = {}
        for k in of:
            given.update(pieces[k]["given"])
        return given

    prompts = [([1, 20, 21, *run(0), 22, 23], [0]), ([1, *run(1), 30, 31, 32, 33, 34, 35], [1]),
               ([1, 40, *run(2)], [2]), ([1, 50, 51, 52], [])]
    save(HERE, name, model, {"image": IMAGE}, pieces, prompts, inputs)


def tokenizer():
    special = {"<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "<pad>": 11, "[IMG]": IMAGE,
               "[IMG_BREAK]": BREAK, "[IMG_END]": END}
    words = iter([" ", "\n", "look", "at", "this", "and", "that", "what", "is", "here", *(f"w{i}" for i in range(96))])
    vocab = special | {next(words): i for i in range(96) if i not in special.values()}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex("\n| "), "isolated")
    t.decoder = tokenizers.decoders.Fuse()
    t.add_special_tokens(list(special))
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=t, pad_token="<pad>", eos_token="</s>", bos_token="<s>", unk_token="<unk>")


TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{% if m.role == 'user' %}[INST]{% if m.content is string %}{{ m.content }}"
    "{% else %}{% for p in m.content %}{% if p.type in ['image', 'image_url'] %}[IMG]{% else %}{{ p.text }}{% endif %}"
    "{% endfor %}{% endif %}[/INST]{% else %}{{ m.content }}{{ eos_token }}{% endif %}{% endfor %}")


def eight_bits(source, name):
    """The same model with its text's matrices in E4M3, one scale each, and
    what transformers makes of those values."""
    out = HERE / f"tiny_{name}"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(HERE / f"tiny_{source}", out)
    tensors, values = load_file(out / "model.safetensors"), {}
    for k in list(tensors):
        w = tensors[k]
        if "language_model" in k and k.endswith("_proj.weight"):
            scale = (w.abs().max() / 448.0).to(torch.bfloat16)
            codes = (w / scale.float()).to(torch.float8_e4m3fn)
            tensors[k] = codes
            tensors[k + "_scale_inv"] = scale
            tensors[k.removesuffix("weight") + "activation_scale"] = torch.tensor(0.02, dtype=torch.bfloat16)
            values[k] = codes.float() * scale.float()
        elif w.is_floating_point():
            tensors[k] = values[k] = w.to(torch.float32)
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((out / "config.json").read_text())
    config["quantization_config"] = {
        "activation_scheme": "static", "dequantize": False, "quant_method": "fp8", "weight_block_size": None,
        "modules_to_not_convert": ["model.vision_tower", "model.multi_modal_projector", "lm_head"]}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    return out, values


sighted = init(transformers.AutoModelForImageTextToText.from_config(transformers.Mistral3Config(
    vision_config=vision(), text_config=text(), image_token_index=IMAGE, spatial_merge_size=2,
    projector_hidden_act="gelu", multimodal_projector_bias=False, tie_word_embeddings=True)), 2)
see("mistral3_sight", sighted, 2)

first = init(transformers.LlavaForConditionalGeneration(transformers.LlavaConfig(
    vision_config=vision(), text_config=transformers.MistralConfig(
        vocab_size=96, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=256, rms_norm_eps=1e-5, sliding_window=None,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, tie_word_embeddings=False),
    image_token_index=IMAGE, vision_feature_layer=-1, vision_feature_select_strategy="full",
    projector_hidden_act="gelu", image_seq_length=1, tie_word_embeddings=False)), 3)
see("pixtral", first, 1)

out, values = eight_bits("mistral3_sight", "mistral3_sight_fp8")
spare = HERE / "spare"
shutil.copytree(HERE / "tiny_mistral3_sight", spare)
save_file(values, spare / "model.safetensors", metadata={"format": "pt"})
rounded = transformers.AutoModelForImageTextToText.from_pretrained(spare, dtype=torch.float32).eval()
shutil.rmtree(spare)
kept = HERE / "kept"
shutil.move(out, kept)
see("mistral3_sight_fp8", rounded, 2)
shutil.rmtree(out)
shutil.move(kept, out)

words = tokenizer()
words.chat_template = TEMPLATE
processor = transformers.PixtralProcessor(
    image_processor=transformers.PixtralImageProcessor(
        size={"longest_edge": 64}, patch_size={"height": PATCH * 2, "width": PATCH * 2}),
    tokenizer=words, patch_size=PATCH, spatial_merge_size=2, chat_template=TEMPLATE)
scene = Image.open(CRATES / "attunellm-image/tests/fixtures/scene.png").convert("RGB")
said = [dict(role="user", content=[dict(type="image"), dict(type="text", text="what is this")])]
prompt = processor.apply_chat_template(said, add_generation_prompt=True)
for name, model in [("mistral3_sight", sighted), ("mistral3_sight_fp8", rounded)]:
    chat(HERE, name, model, processor, processor(text=[prompt], images=[[scene]], return_tensors="pt"), "picture")
