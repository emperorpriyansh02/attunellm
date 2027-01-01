"""Tiny models of the Gemma family that see: what transformers makes of their
pictures and prompts, for `tests/gemma_vision.rs`.

    python make_gemma_vision_fixtures.py   (torch, transformers)

Written, for each NAME:
  tiny_NAME/                 config.json and model.safetensors
  tiny_NAME_ref.safetensors  the pictures' patches (a row each, a pixel's
                             colours together), what the tower makes of them,
                             every position's logits
  tiny_NAME_ref.json         the prompts, their pictures, greedy answers

NAMEs:
  gemma3_vision   a SigLIP tower over 8 x 8 patches, the mean of 2 x 2 of them
                  a token; the decoder's windows are shorter than a picture
  paligemma       the tower without a mean, the first Gemma behind it
  paligemma2      the same before Gemma 2, whose windows are shorter than the
                  prompt

The folders of gemma3_vision and paligemma also hold what a whole model's do
(a tokenizer of a few words, the picture settings, a chat template), and
NAME_chat in their ref.json is what transformers' processor and model make of
a file of `attunellm-image`'s fixtures: the prompt's ids and the answer.
"""

import json
import pathlib
import shutil

import tokenizers
import torch
import transformers
from PIL import Image
from safetensors.torch import save_file

HERE = pathlib.Path(__file__).parent
SIDE, PATCH = 32, 4
IMAGE = 90
torch.set_grad_enabled(False)


def patches(pixels):
    """[n, 3, h, w] as rows of a patch each."""
    n, c, h, w = pixels.shape
    x = pixels.reshape(n, c, h // PATCH, PATCH, w // PATCH, PATCH)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(n, -1, PATCH * PATCH * c)


def vision(**more):
    return dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                image_size=SIDE, patch_size=PATCH, vision_use_head=False, **more)


def text(layers, **more):
    return dict(vocab_size=96, hidden_size=48, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, max_position_embeddings=128, rms_norm_eps=1e-6,
                hidden_activation="gelu_pytorch_tanh", bos_token_id=2, eos_token_id=1, pad_token_id=0, **more)


PICTURES = HERE.parents[2] / "attunellm-image" / "tests" / "fixtures"
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{{ '<start_of_turn>' + ('model' if m.role == 'assistant' else m.role) + '\n' }}"
    "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
    "{% if p.type == 'image' %}<start_of_image>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}"
    "{{ '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}")


def tokenizer(soft):
    """A word a token, and runs of line ends, as Gemma's has them."""
    special = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, soft: IMAGE, "<start_of_image>": 91,
               "<end_of_image>": 92, "<start_of_turn>": 93, "<end_of_turn>": 94}
    words = ["\n", "\n\n", "\n\n\n", " ", "user", "model", "look", "at", "this", "and", "that", "what", "is", "here"]
    words += [f"w{i}" for i in range(4 + len(words), 96)]
    vocab = special | {w: i for i, w in enumerate(words, 4) if i not in special.values()}
    t = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex("\n+| "), "isolated")
    t.decoder = tokenizers.decoders.Fuse()
    t.add_special_tokens(list(special))
    more = dict(image_token=soft, boi_token="<start_of_image>", eoi_token="<end_of_image>")
    return transformers.PreTrainedTokenizerFast(
        tokenizer_object=t, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>", unk_token="<unk>",
        extra_special_tokens=more)


def chat(name, model, processor, inputs):
    processor.save_pretrained(HERE / f"tiny_{name}")
    ids = inputs["input_ids"]
    new = model.generate(**inputs, max_new_tokens=8, do_sample=False, eos_token_id=None)[0, ids.shape[1]:]
    path = HERE / f"tiny_{name}_ref.json"
    ref = json.loads(path.read_text())
    ref["chat"] = {"ids": ids[0].tolist(), "answer": new.tolist(), "text": processor.tokenizer.decode(new)}
    path.write_text(json.dumps(ref, indent=1))
    print(name, ref["chat"]["ids"], ref["chat"]["text"].encode())


def init(model, seed):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        small = "norm" in name or name.endswith("bias")
        torch.nn.init.normal_(p, std=0.3 if small else 0.05 if "embed_tokens" in name else 0.2)
        if "vision" in name and "norm" in name and name.endswith("weight"):
            p.add_(1.0)  # LayerNorms, not Gemma's RMSNorms from 0
    return model.float().eval()


def save(name, model, prompts, types):
    """`prompts`: ids with IMAGE for a picture's tokens, and which pictures."""
    out = HERE / f"tiny_{name}"
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    (out / "generation_config.json").unlink(missing_ok=True)
    torch.manual_seed(5)
    pixels = torch.rand(3, 3, SIDE, SIDE) * 2 - 1
    made = {"patches": patches(pixels), "features": model.model.get_image_features(pixels).pooler_output}
    answers = []
    for i, (ids, pictures) in enumerate(prompts):
        ids = torch.tensor([ids])
        inputs = dict(input_ids=ids, token_type_ids=types(ids), attention_mask=torch.ones_like(ids))
        if pictures:
            inputs["pixel_values"] = pixels[pictures]
        made[f"logits_{i}"] = model(**inputs).logits[0]
        new = model.generate(**inputs, max_new_tokens=8, do_sample=False, eos_token_id=None)
        answers.append(new[0, ids.shape[1]:].tolist())
    save_file({k: v.float().contiguous().clone() for k, v in made.items()}, HERE / f"tiny_{name}_ref.safetensors")
    with open(HERE / f"tiny_{name}_ref.json", "w") as f:
        json.dump({"versions": {m.__name__: m.__version__ for m in (torch, transformers)}, "image_token": IMAGE,
                   "prompts": [{"ids": ids, "pictures": p} for ids, p in prompts], "answers": answers}, f, indent=1)
    print(name, [f"{f.name} {f.stat().st_size}" for f in sorted(out.iterdir())], answers)


def main():
    eager = {"attn_implementation": "eager"}
    sixteen = [IMAGE] * 16
    config = transformers.Gemma3Config(
        text_config=text(6, sliding_window=8, query_pre_attn_scalar=32,
                         layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2),
        vision_config=vision(), mm_tokens_per_image=16, image_token_id=IMAGE, boi_token_id=91, eoi_token_id=92, **eager)
    gemma = init(transformers.Gemma3ForConditionalGeneration(config), 1)
    save("gemma3_vision", gemma, [
        ([2, 7, 8, 91, *sixteen, 92, 9, 10, 11], [0]),
        ([2, 91, *sixteen, 92, 12, 13, 91, *sixteen, 92, 14, 15, 16, 17, 18, 19, 20, 21, 22], [1, 2]),
        ([2, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40], []),
    ], lambda ids: (ids == IMAGE).long())
    size, half = dict(height=SIDE, width=SIDE), dict(image_mean=[0.5] * 3, image_std=[0.5] * 3)
    processor = transformers.Gemma3Processor(
        transformers.Gemma3ImageProcessor(size=size, **half), tokenizer("<image_soft_token>"), chat_template=TEMPLATE,
        image_seq_length=16)
    scene = Image.open(PICTURES / "scene.png").convert("RGB")
    turns = [dict(role="user", content=[dict(type="image"), dict(type="text", text="look at this")]),
             dict(role="assistant", content="that is w40"),
             dict(role="user", content=[dict(type="text", text="and "), dict(type="image"), dict(type="text", text="w41")])]
    written = processor.apply_chat_template(turns, add_generation_prompt=True)
    chat("gemma3_vision", gemma, processor, processor(images=[[scene, scene]], text=[written], return_tensors="pt"))

    prompts = [([*[IMAGE] * 64, 2, 7, 8, 9, 10], [0]), ([*[IMAGE] * 64, 2, 20, 21, 22, 23, 24, 25, 26, 27], [1])]
    for name, family, more in [("paligemma", "gemma", {}),
                               ("paligemma2", "gemma2", dict(sliding_window=24, query_pre_attn_scalar=32))]:
        config = transformers.PaliGemmaConfig(
            text_config=dict(text(4, **more), model_type=family), vision_config=dict(vision(), projection_dim=48),
            image_token_index=IMAGE, projection_dim=48, hidden_size=48, **eager)
        pali = init(transformers.PaliGemmaForConditionalGeneration(config), 2)
        save(name, pali, prompts, torch.zeros_like)
        if name == "paligemma":
            images = transformers.SiglipImageProcessor(size=size, resample=3, **half)
            images.image_seq_length = 64
            processor = transformers.PaliGemmaProcessor(images, tokenizer("<image>"))
            chat(name, pali, processor, processor(images=scene, text="<image>what is here", return_tensors="pt"))


main()
