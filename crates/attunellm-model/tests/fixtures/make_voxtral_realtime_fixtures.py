"""Voxtral Realtime references: a tiny random model, and what transformers
computes for it.

  tiny_voxtral_realtime/       the model (a causal encoder of 2 layers in which
                               a row sees 20, a decoder of 2 layers with the
                               delay's factors), and a word-level tokenizer with
                               Mistral's special tokens
  tiny_voxtral_realtime_ref.safetensors   the features of speech.wav and of a
                               40 s clip, padded as mistral-common pads them,
                               and the projected rows
  tiny_voxtral_realtime_ref.json          the prompts and the greedy tokens

Run with any Python that has torch, transformers (5.27+), mistral-common and
safetensors.
"""
import json
import shutil
import wave
from pathlib import Path

import numpy as np
import torch
import transformers
from mistral_common.tokens.tokenizers.audio import AudioConfig, AudioSpectrogramConfig, TranscriptionFormat
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (VoxtralRealtimeConfig, VoxtralRealtimeEncoderConfig, VoxtralRealtimeFeatureExtractor,
                          VoxtralRealtimeForConditionalGeneration, VoxtralRealtimeTextConfig)

HERE = Path(__file__).resolve().parent
AUDIO = HERE.parents[2] / "attunellm-audio" / "tests" / "fixtures"
OUT = HERE / "tiny_voxtral_realtime"
torch.set_grad_enabled(False)
torch.manual_seed(3)
RATE, PAD, WORD = 16000, 32, 33

special = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 24: "[AUDIO]", 25: "[BEGIN_AUDIO]",
           PAD: "[STREAMING_PAD]", WORD: "[STREAMING_WORD]"}
vocab = {special.get(i, f"w{i}"): i for i in range(96)}

ear = VoxtralRealtimeEncoderConfig(
    hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=16,
    num_mel_bins=128, sliding_window=20, rms_norm_eps=1e-5, max_position_embeddings=1500, vocab_size=96,
    rope_parameters={"rope_type": "default", "rope_theta": 1000000.0})
text = VoxtralRealtimeTextConfig(
    vocab_size=96, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, rms_norm_eps=1e-5, sliding_window=8192,
    rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}, bos_token_id=1, eos_token_id=2,
    tie_word_embeddings=True)
model = VoxtralRealtimeForConditionalGeneration(VoxtralRealtimeConfig(
    audio_config=ear.to_dict(), text_config=text.to_dict(), projector_hidden_act="gelu", audio_length_per_tok=8,
    default_num_delay_tokens=6, downsample_factor=4))
for name, p in model.named_parameters():
    if "norm" in name and name.endswith("weight") and "ada_" not in name:
        torch.nn.init.normal_(p, mean=1.0, std=0.1)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.1 if name.endswith("bias") else 0.25)
model = model.float().eval()
model.config._attn_implementation = "eager"
shutil.rmtree(OUT, ignore_errors=True)
model.save_pretrained(OUT)
tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(list(special.values()))
tok.save(str(OUT / "tokenizer.json"))
(OUT / "processor_config.json").write_text(json.dumps({"feature_extractor": {
    "feature_extractor_type": "VoxtralRealtimeFeatureExtractor", "feature_size": 128, "global_log_mel_max": 1.5,
    "hop_length": 160, "n_fft": 400, "win_length": 400, "sampling_rate": RATE}}, indent=1))

said = AudioConfig(sampling_rate=RATE, frame_rate=12.5, encoding_config=AudioSpectrogramConfig(128, 160, 400),
                   transcription_format=TranscriptionFormat.STREAMING, transcription_delay_ms=480,
                   streaming_look_ahead_ms=2.5, streaming_look_back_ms=52.5, streaming_n_left_pad_tokens=32)
each, delay = said.raw_audio_length_per_tok, said.get_num_delay_tokens()
with wave.open(str(AUDIO / "speech.wav")) as w:
    speech = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
t = np.arange(40 * RATE) / RATE
long = (0.2 * np.sin(2 * np.pi * 180 * t) * np.sin(2 * np.pi * 0.7 * t)).astype(np.float32)
long[: len(speech)] += speech
long = long[:-777]  # no whole number of tokens
fe = VoxtralRealtimeFeatureExtractor()
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
for key, audio in [("a", speech), ("b", long)]:
    right = -len(audio) % each + said.n_right_pad_tokens() * each
    padded = np.concatenate([np.zeros(said.n_left_pad_tokens * each), audio, np.zeros(right)]).astype(np.float32)
    feats = fe(padded, sampling_rate=RATE, return_tensors="pt")["input_features"]  # [1, 128, frames]
    feats = feats.half().float()  # as they are kept
    rows = model.model.get_audio_features(feats).pooler_output[0]
    prompt = [1] + [PAD] * (said.n_left_pad_tokens + delay)
    made = model.generate(input_ids=torch.tensor([prompt]), input_features=feats, num_delay_tokens=delay,
                          do_sample=False, eos_token_id=2, pad_token_id=2)
    out[f"features_{key}"] = feats[0].numpy().astype(np.float16)
    out[f"rows_{key}"] = rows.numpy().astype(np.float32)
    meta[key] = {"samples": len(audio), "frames": feats.shape[-1], "prompt": prompt,
                 "tokens": made[0, len(prompt):].tolist()}
save_file(out, HERE / "tiny_voxtral_realtime_ref.safetensors")
(HERE / "tiny_voxtral_realtime_ref.json").write_text(json.dumps(meta) + "\n")
print({k: (v["frames"], len(v["prompt"]), len(v["tokens"]), v["tokens"][:16], out[f"rows_{k}"].shape)
       for k, v in meta.items() if k in "ab"})
