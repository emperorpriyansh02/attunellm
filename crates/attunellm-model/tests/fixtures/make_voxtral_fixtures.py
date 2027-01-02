"""Voxtral references: a tiny random VoxtralForConditionalGeneration (a
2-layer Whisper-style encoder over 30 s windows, the projector over every 4
encoder rows, a 2-layer Llama decoder) and what transformers computes for it.

  tiny_voxtral/                the model, as transformers saves it, and a
                               word-level tokenizer with Mistral's special tokens
  tiny_voxtral_ref.safetensors the features of speech.wav (one window) and of a
                               40 s clip (two windows), and the projected rows
  tiny_voxtral_ref.json        the prompts and the greedy tokens for both, to
                               write them down and in a chat

Run with any Python that has torch, transformers and safetensors:
    python make_voxtral_fixtures.py
"""
import json
import os
import shutil
import wave

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (LlamaConfig, VoxtralConfig, VoxtralEncoderConfig, VoxtralForConditionalGeneration,
                          WhisperFeatureExtractor)

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
torch.set_grad_enabled(False)
torch.manual_seed(0)
RATE = 16000

# Mistral's special tokens at their places in tekken (0 <unk>, 1 <s>, 2 </s>,
# 3 [INST], 4 [/INST], 24 [AUDIO], 25 [BEGIN_AUDIO], 34 [TRANSCRIBE]), and words.
special = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 24: "[AUDIO]", 25: "[BEGIN_AUDIO]", 34: "[TRANSCRIBE]"}
vocab = {tok: i for i, tok in special.items()}
for i in range(96):
    if i not in special:
        vocab[f"w{i}"] = i
vocab["lang:en"] = 96
vocab["lang:hi"] = 97
VOCAB = 98

audio_cfg = VoxtralEncoderConfig(hidden_size=32, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                                 num_mel_bins=128, max_source_positions=1500, vocab_size=VOCAB)
text_cfg = LlamaConfig(vocab_size=VOCAB, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, head_dim=12, max_position_embeddings=2048,
                       rms_norm_eps=1e-5, rope_theta=1e8, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
cfg = VoxtralConfig(audio_config=audio_cfg.to_dict(), text_config=text_cfg.to_dict(), audio_token_id=24,
                    projector_hidden_act="gelu")
model = VoxtralForConditionalGeneration(cfg)
for name, p in model.named_parameters():
    if "norm" in name and name.endswith("weight"):
        torch.nn.init.normal_(p, mean=1.0, std=0.1)
    elif name.endswith("bias"):
        torch.nn.init.normal_(p, mean=0.0, std=0.1)
    elif "embed_positions" in name:
        continue
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.25)
model = model.float().eval()
folder = os.path.join(HERE, "tiny_voxtral")
model.save_pretrained(folder)
tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(list(special.values()))
tok.save(os.path.join(folder, "tokenizer.json"))
# What the engine gives a Voxtral, which comes without a template.
shutil.copy(os.path.join(HERE, "..", "..", "..", "attunellm-loader", "src", "templates", "tekken_v7.jinja"),
            os.path.join(folder, "chat_template.jinja"))
json.dump({"bos_token": "<s>", "eos_token": "</s>"}, open(os.path.join(folder, "tokenizer_config.json"), "w"))
json.dump({"feature_size": 128, "sampling_rate": RATE, "hop_length": 160, "chunk_length": 30, "n_fft": 400,
           "padding_value": 0.0, "feature_extractor_type": "WhisperFeatureExtractor"},
          open(os.path.join(folder, "preprocessor_config.json"), "w"), indent=1)

with wave.open(os.path.join(AUDIO, "speech.wav")) as w:
    speech = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
t = np.arange(40 * RATE) / RATE
long = (0.2 * np.sin(2 * np.pi * 180 * t) * np.sin(2 * np.pi * 0.7 * t)).astype(np.float32)
long[: len(speech)] += speech
fe = WhisperFeatureExtractor(feature_size=128)
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
for key, audio in [("a", speech), ("b", long)]:
    f = fe(audio, sampling_rate=RATE, padding=True, truncation=False, pad_to_multiple_of=480000, return_tensors="pt")
    feats = f["input_features"][0]  # [128, n * 3000]
    windows = feats.shape[-1] // 3000
    chunks = feats.reshape(128, windows, 3000).transpose(0, 1)
    rows = model.get_audio_features(chunks).pooler_output  # [windows * 375, 48]
    prompt = [1, 3, 25] + [24] * rows.shape[0] + [4, 96, 34]
    ids = torch.tensor([prompt])
    gen = model.generate(input_ids=ids, input_features=chunks, max_new_tokens=12, do_sample=False,
                         eos_token_id=2, pad_token_id=2)
    out[f"features_{key}"] = feats.numpy().astype(np.float32)
    out[f"audio_{key}"] = rows.numpy().astype(np.float32)
    meta[key] = {"samples": int(len(audio)), "windows": int(windows), "frames": int(feats.shape[-1]),
                 "prompt": prompt, "tokens": gen[0, len(prompt):].tolist()}
    # The same clip in a chat, with the words after it.
    chat = [1, 3, 25] + [24] * rows.shape[0] + [70, 71, 4]
    gen = model.generate(input_ids=torch.tensor([chat]), input_features=chunks, max_new_tokens=8, do_sample=False,
                         eos_token_id=2, pad_token_id=2)
    meta[key]["chat"] = {"prompt": chat, "tokens": gen[0, len(chat):].tolist()}
save_file(out, os.path.join(HERE, "tiny_voxtral_ref.safetensors"))
with open(os.path.join(HERE, "tiny_voxtral_ref.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
from safetensors import safe_open
with safe_open(os.path.join(folder, "model.safetensors"), "np") as fh:
    keys = sorted(fh.keys())
print([k for k in keys if "layers.1" not in k and "layers.0." not in k][:30])
print({k: (v["windows"], len(v["prompt"]), v["tokens"]) for k, v in meta.items() if k in "ab"})
