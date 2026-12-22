"""Slice 15 references for Qwen3-ASR: a tiny random model made and run by
Hugging Face transformers (CPU, float32).

  tiny_qwen3_asr/                 Qwen3ASRForConditionalGeneration: a 2-layer audio
                                  tower over 1 s chunks (attention windows of 2 chunks),
                                  the projector, a 2-layer Qwen3
  tiny_qwen3_asr_ref.safetensors  for two clips: features, audio tower output,
                                  projected audio, every position's logits
  tiny_qwen3_asr_ref.json         the prompts (audio tokens in place), greedy tokens, and the
                                  transcript of speech.wav as AttuneLLM's CLI makes it

Clip a is speech.wav (2.5 s: three chunks, the last half full); clip b is a
synthetic 4.3 s voice (five chunks, three attention windows). Run with any
Python that has torch, transformers and safetensors.
"""

import json
import os
import wave

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
torch.set_grad_enabled(False)
versions = {"torch": torch.__version__, "transformers": transformers.__version__}
rate = 16000

with wave.open(os.path.join(AUDIO, "speech.wav")) as w:
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
rng = np.random.default_rng(3)
t = np.arange(int(4.3 * rate)) / rate
b = (0.3 * np.sin(2 * np.pi * 180 * t) * np.sin(2 * np.pi * 2 * t) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)

AUDIO_TOKEN = 90
cfg = Qwen3ASRConfig(
    audio_config=dict(num_mel_bins=128, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=128,
                      d_model=64, n_window=50, n_window_infer=200, downsample_hidden_size=8, output_dim=64,
                      max_position_embeddings=13, activation_function="gelu"),
    text_config=dict(model_type="qwen3", vocab_size=96, hidden_size=64, intermediate_size=128,
                     num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                     max_position_embeddings=512, tie_word_embeddings=True, rms_norm_eps=1e-6,
                     rope_theta=1000000.0),
    audio_token_id=AUDIO_TOKEN, pad_token_id=0, eos_token_id=[2, 3], tie_word_embeddings=True)
torch.manual_seed(0)
model = Qwen3ASRForConditionalGeneration(cfg)
for name, p in model.named_parameters():
    if ("norm" in name or "ln_post" in name) and name.endswith("weight"):
        torch.nn.init.normal_(p, mean=1.0, std=0.1)
    elif name.endswith("bias"):
        torch.nn.init.normal_(p, mean=0.0, std=0.1)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.2)
model = model.float().eval()
model.config._attn_implementation = "eager"
FOLDER = os.path.join(HERE, "tiny_qwen3_asr")
model.save_pretrained(FOLDER, safe_serialization=True)
fe = Qwen3ASRFeatureExtractor(feature_size=128, n_window=50)

# A word-level tokenizer whose special tokens play Qwen3-ASR's roles, and a
# chat template of the same shape: the user turn holds the audio between its
# start and end tokens; the forced language follows the assistant's start.
from tokenizers import Tokenizer, models, pre_tokenizers
special = {0: "<|pad|>", 1: "<|x1|>", 2: "<|endoftext|>", 3: "<|im_end|>", 5: "<|im_start|>",
           6: "<|user|>", 7: "<|audio_start|>", 8: "<|audio_end|>", 9: "<|assistant|>",
           12: "<asr_text>", AUDIO_TOKEN: "<|audio_pad|>"}
words = {10: "language", 11: "English"}
vocab = {t: i for i, t in {**special, **words}.items()}
vocab.update({f"w{i}": i for i in range(96) if i not in special and i not in words})
tok = Tokenizer(models.WordLevel(vocab, unk_token="<|pad|>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(list(special.values()))
tok.save(os.path.join(FOLDER, "tokenizer.json"))
TEMPLATE = ("{% for m in messages %}<|im_start|>{% if m.role == 'user' %}<|user|>{% endif %}"
            "{% for p in m.content %}{% if p.type == 'audio' %}<|audio_start|><|audio_pad|><|audio_end|>"
            "{% endif %}{% endfor %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}")
open(os.path.join(FOLDER, "chat_template.jinja"), "w").write(TEMPLATE)
with open(os.path.join(FOLDER, "generation_config.json"), "w") as fh:
    json.dump({"eos_token_id": [2, 3], "max_new_tokens": 10}, fh, indent=1)
PREFIX = tok.encode("<|im_start|><|user|><|audio_start|>").ids
SUFFIX = tok.encode("<|audio_end|><|assistant|>language English<asr_text>").ids
assert PREFIX == [5, 6, 7] and SUFFIX == [8, 9, 10, 11, 12], (PREFIX, SUFFIX)

out, meta = {}, {"versions": versions, "audio_token": AUDIO_TOKEN}
for key, audio in [("a", a), ("b", b)]:
    f = fe(audio, sampling_rate=rate, padding=True, truncation=False, return_attention_mask=True,
           n_window=50, return_tensors="pt")
    x, mask = f["input_features"], f["attention_mask"]          # [1, 128, T], [1, T]
    frames = int(mask.sum())
    out[f"features_{key}"] = x[0].numpy().astype(np.float32)     # mel-major, padded to chunks
    tower = model.model.audio_tower(input_features=x, input_features_mask=mask).last_hidden_state
    out[f"tower_{key}"] = tower.numpy().astype(np.float32)
    audio_rows = model.model.multi_modal_projector(tower)
    out[f"audio_{key}"] = audio_rows.numpy().astype(np.float32)
    n = tower.shape[0]
    prompt = PREFIX + [AUDIO_TOKEN] * n + SUFFIX
    logits = model(input_ids=torch.tensor([prompt]), input_features=x, input_features_mask=mask).logits[0]
    out[f"logits_{key}"] = logits.numpy().astype(np.float32)
    ids = list(prompt)
    for _ in range(10):
        nxt = int(model(input_ids=torch.tensor([ids]), input_features=x, input_features_mask=mask).logits[0, -1].argmax())
        ids.append(nxt)
    meta[key] = {"samples": len(audio), "frames": frames, "audio_rows": n, "prompt": prompt,
                 "greedy_10": ids[len(prompt):]}
    np.save(os.path.join(HERE, f"_tmp_{key}.npy"), audio)
# All of speech.wav through AttuneLLM's CLI: one window (2.5 s), greedy for
# max_new_tokens, the text after <asr_text> without special tokens.
meta["transcript"] = tok.decode(meta["a"]["greedy_10"], skip_special_tokens=True).strip()
save_file(out, os.path.join(HERE, "tiny_qwen3_asr_ref.safetensors"))
with open(os.path.join(HERE, "tiny_qwen3_asr_ref.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
for key in "ab":
    os.remove(os.path.join(HERE, f"_tmp_{key}.npy"))
print({k: (v["frames"], v["audio_rows"], v["greedy_10"]) for k, v in meta.items() if k in "ab"})
print(sorted(n for n, _ in model.named_parameters())[:40])
