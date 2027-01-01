"""DiffusionGemma references: a tiny random one made and run by Hugging Face
transformers (CPU, float32, eager attention).

  tiny_diffusiongemma/   6 layers, each with 4 experts beside its feed-forward,
                         a window of 64, blocks ("canvases") of 12 tokens
  tiny_diffusiongemma_ref.json
      answers   two blocks after each prompt k, of at most 6 passes each: with
                the likeliest tokens, not drawn ones, and the noise the engine
                makes from the seed 100 + k
      steps     the passes each took
      chats     the same for a chat of text and one with a picture, from the
                seed 7

    python make_diffusiongemma_fixtures.py   (torch, transformers 5)
"""

import json
import pathlib
import shutil

import torch
import transformers
from PIL import Image
from sight_common import tokenizer
from transformers.models.diffusion_gemma import generation_diffusion_gemma as generation

HERE = pathlib.Path(__file__).parent
PATCH, POOL, MOST = 4, 3, 70  # of its pictures, as make_gemma4_sight_fixtures.py
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{{ '<|turn>' + ('model' if m.role == 'assistant' else m.role) + '\n' }}"
    "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
    "{% if p.type == 'image' %}<|image|>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}"
    "{{ '<turn|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|turn>model\n' }}{% endif %}")
BLOCK, WINDOW, STEPS, VOCAB = 12, 64, 12, 96
POST = 0.25
torch.set_grad_enabled(False)


state = seed = 0  # of the engine's own random numbers (splitmix64)


def number():
    global state
    state = (state + 0x9E3779B97F4A7C15) % 2**64
    z = state
    z = ((z ^ z >> 30) * 0xBF58476D1CE4E5B9) % 2**64
    z = ((z ^ z >> 27) * 0x94D049BB133111EB) % 2**64
    return z ^ z >> 31


def noise(_, batch_size, device):
    ids = [number() % VOCAB for _ in range(batch_size * BLOCK)]
    return torch.tensor(ids, device=device).view(batch_size, BLOCK)


def begin(self, cache, **how):
    """A block's numbers come from the seed and its place."""
    global state
    state = seed ^ cache.get_seq_length()
    state = number()
    return real_begin(self, cache=cache, **how)


real_begin = transformers.DiffusionGemmaForBlockDiffusion._prepare_denoiser_inputs
transformers.DiffusionGemmaForBlockDiffusion._prepare_denoiser_inputs = begin
generation.EntropyBoundSampler.initialize_canvas = noise
torch.multinomial = lambda probs, num_samples: probs.argmax(-1, keepdim=True)


def build():
    layers = ["sliding_attention", "sliding_attention", "full_attention"] * 2
    text = dict(
        vocab_size=VOCAB, hidden_size=48, intermediate_size=64, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, global_head_dim=32, num_global_key_value_heads=1, layer_types=layers,
        sliding_window=WINDOW, max_position_embeddings=256, num_experts=4, top_k_experts=2, moe_intermediate_size=32,
        final_logit_softcapping=3.0, rms_norm_eps=1e-6, use_bidirectional_attention="vision", bos_token_id=2,
        eos_token_id=1, pad_token_id=0)
    vision = dict(model_type="gemma4_vision", hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                  num_attention_heads=4, num_key_value_heads=4, head_dim=8, patch_size=PATCH, pooling_kernel_size=POOL,
                  position_embedding_size=210, default_output_length=MOST, standardize=True)
    config = transformers.DiffusionGemmaConfig(text_config=text, vision_config=vision, canvas_length=BLOCK,
                                               boi_token_id=91, eoi_token_id=92, image_token_id=90,
                                               vision_soft_tokens_per_image=MOST)
    model = transformers.DiffusionGemmaForBlockDiffusion._from_config(config, attn_implementation="eager")
    torch.manual_seed(8)
    for name, p in model.named_parameters():
        if "post_" in name and "vision" not in name:  # a token mostly stays what it is, so that blocks settle
            torch.nn.init.normal_(p, POST, 0.1)
        elif "norm" in name or name.endswith("scale"):
            torch.nn.init.normal_(p, 1.0, 0.3)
        else:
            torch.nn.init.normal_(p, std=0.05 if "embed_tokens" in name or "self_cond" in name else 0.2)
    for name, b in model.named_buffers():
        if name.endswith("layer_scalar"):
            b.fill_(0.8)
        if name.endswith("std_bias"):
            b.normal_(std=0.5)
        if name.endswith("std_scale"):
            b.uniform_(0.5, 1.5)
    return model.float().eval()


def main():
    global seed
    model = build()
    out = HERE / "tiny_diffusiongemma"
    shutil.rmtree(out, ignore_errors=True)
    settings = dict(max_denoising_steps=STEPS, sampler_config=generation.EntropyBoundSamplerConfig(entropy_bound=30.0),
                    t_min=0.05, t_max=0.3, stability_threshold=1, confidence_threshold=2.5, eos_token_id=[1],
                    pad_token_id=0)
    model.generation_config = transformers.DiffusionGemmaGenerationConfig(**settings)
    model.save_pretrained(out)

    prompts = [[2, 17, 42, 9], [2] + [(7 * i + 3) % 84 + 3 for i in range(90)], [2, 63, 30, 11, 77, 24, 58, 13, 82, 40, 5]]
    special = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<|image|>": 90, "<|image>": 91, "<image|>": 92,
               "<|turn>": 93, "<turn|>": 94, "<|video|>": 89, "<|audio|>": 95, "<|audio>": 88, "<audio|>": 87}
    words = tokenizer(special, image_token="<|image|>", boi_token="<|image>", eoi_token="<image|>",
                      audio_token="<|audio|>", boa_token="<|audio>", eoa_token="<audio|>")
    cut = dict(max_soft_tokens=MOST, patch_size=PATCH, pooling_kernel_size=POOL)
    processor = transformers.Gemma4Processor(
        transformers.Gemma4AudioFeatureExtractor(), transformers.Gemma4ImageProcessor(**cut), words,
        transformers.Gemma4VideoProcessor(**cut), chat_template=TEMPLATE, image_seq_length=MOST)
    processor.save_pretrained(out)
    answers, steps = [], []
    how_long = dict(max_new_tokens=2 * BLOCK, disable_compile=True, cache_implementation="dynamic")
    real = model._denoising_step
    for k, prompt in enumerate(prompts):
        ids = torch.tensor([prompt])
        seed, count = 100 + k, []

        def counted(*args, **how):
            count.append(1)
            return real(*args, **how)

        model._denoising_step = counted
        found = model.generate(ids, **how_long)
        answers.append(found.sequences[0, len(prompt):].tolist())
        steps.append(len(count))
    chats = {}
    scene = Image.open(HERE.parents[2] / "attunellm-image/tests/fixtures/scene.png").convert("RGB")
    for key, parts, given in [("text", [], {}), ("picture", [dict(type="image")], dict(images=[[scene]]))]:
        said = [dict(role="user", content=[*parts, dict(type="text", text="what is this")])]
        text = processor.apply_chat_template(said, add_generation_prompt=True)
        inputs = processor(text=[text], return_tensors="pt", **given)
        seed, n = 7, inputs["input_ids"].shape[1]
        new = model.generate(**inputs, **how_long).sequences[0, n:].tolist()
        end = new.index(1) if 1 in new else len(new)
        chats[key] = dict(ids=inputs["input_ids"][0].tolist(), answer=new,
                          text=words.decode(new[:end], skip_special_tokens=True))
        print(key, chats[key])
    (HERE / "tiny_diffusiongemma_ref.json").write_text(json.dumps(dict(
        versions={m.__name__: m.__version__ for m in (torch, transformers)}, prompts=prompts, answers=answers,
        steps=steps, chats=chats), indent=1))
    print(answers, steps)
    print([f"{f.name} {f.stat().st_size}" for f in out.iterdir()])


main()
