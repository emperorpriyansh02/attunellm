"""Slice 15 references: Whisper's features and a tiny random Whisper, made
and run by Hugging Face transformers (CPU, float32).

  ../../../attunellm-audio/tests/fixtures/speech.wav    2.5 s of a synthetic voice-like
                                                         signal, 16 kHz, 16-bit
  ../../../attunellm-audio/tests/fixtures/features.safetensors
                                                         WhisperFeatureExtractor's
                                                         log-mel of it: 80 and 128 bins
  tiny_whisper/                 WhisperForConditionalGeneration (2 + 2 layers, 1 s windows),
                                a word-level tokenizer and Whisper's generation settings
  tiny_whisper_ref.safetensors  for two audios: features, encoder output,
                                teacher-forced logits
  tiny_whisper_ref.json         the decoder ids, greedy tokens, the transcript of all of
                                speech.wav in 1 s windows, versions

Run with any Python that has torch, transformers and safetensors:
    python make_whisper_fixtures.py
"""

import json
import os
import wave

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
torch.set_grad_enabled(False)
versions = {"torch": torch.__version__, "transformers": transformers.__version__}
rate = 16000

def voice(seconds, f0, seed):
    """A buzzy glottal-like source through three moving formants, with noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    pitch = f0 * (1 + 0.1 * np.sin(2 * np.pi * 3 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / rate
    src = sum(np.sin(k * phase) / k for k in range(1, 30))
    out = np.zeros_like(t)
    for f, bw in [(700, 80), (1200, 90), (2600, 120)]:
        fm = f * (1 + 0.2 * np.sin(2 * np.pi * 1.5 * t + f))
        out += np.sin(2 * np.pi * np.cumsum(fm) / rate) * src * np.exp(-bw / 1000)
    out = out / np.abs(out).max() * 0.6 + 0.01 * rng.standard_normal(len(t))
    env = np.minimum(1, 4 * t) * np.minimum(1, 4 * (seconds - t))
    return (out * env).astype(np.float32)

def write_wav(path, x):
    q = np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(q.tobytes())
    return q.astype(np.float32) / 32768.0  # what a reader gets back

os.makedirs(AUDIO, exist_ok=True)
speech = write_wav(os.path.join(AUDIO, "speech.wav"), voice(2.5, 140, 0))
feats = {}
for bins in (80, 128):
    fe = WhisperFeatureExtractor(feature_size=bins)
    feats[f"mel{bins}"] = fe(speech, sampling_rate=rate, return_tensors="np").input_features[0].astype(np.float32)
save_file(feats, os.path.join(AUDIO, "features.safetensors"))
with open(os.path.join(AUDIO, "features.json"), "w") as f:
    json.dump({"versions": versions, "note": "WhisperFeatureExtractor of speech.wav as read back (int16 / 32768)"}, f, indent=1)

# A tiny Whisper over 1 s windows (100 frames, 50 positions).
cfg = WhisperConfig(vocab_size=96, num_mel_bins=80, encoder_layers=2, decoder_layers=2,
                    encoder_attention_heads=2, decoder_attention_heads=2, d_model=64,
                    encoder_ffn_dim=128, decoder_ffn_dim=128, max_source_positions=50,
                    max_target_positions=32, decoder_start_token_id=1, eos_token_id=2, pad_token_id=0,
                    bos_token_id=1, suppress_tokens=None, begin_suppress_tokens=None,
                    activation_function="gelu", dropout=0.0)
torch.manual_seed(0)
model = WhisperForConditionalGeneration(cfg)
for name, p in model.named_parameters():
    if "layer_norm" in name and name.endswith("weight"):
        torch.nn.init.normal_(p, mean=1.0, std=0.1)
    elif name.endswith("bias"):
        torch.nn.init.normal_(p, mean=0.0, std=0.1)
    elif "embed_positions" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.5)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.3)
model = model.float().eval()
model.config._attn_implementation = "eager"
model.save_pretrained(os.path.join(HERE, "tiny_whisper"), safe_serialization=True)
fe = WhisperFeatureExtractor(feature_size=80, chunk_length=1)
fe.save_pretrained(os.path.join(HERE, "tiny_whisper"))

out, greedy = {}, {}
FORCED = [1, 5, 6, 7, 10, 20, 30]
PROMPT = [1, 5, 6, 7]
audios = {"a": speech[:rate], "b": voice(1.0, 210, 1)}
for key, audio in audios.items():
    x = fe(audio, sampling_rate=rate, return_tensors="pt").input_features  # [1, 80, 100]
    out[f"features_{key}"] = x[0].numpy().astype(np.float32)
    enc = model.model.encoder(x).last_hidden_state
    out[f"encoder_{key}"] = enc[0].numpy().astype(np.float32)
    logits = model(input_features=x, decoder_input_ids=torch.tensor([FORCED])).logits[0]
    out[f"logits_{key}"] = logits.numpy().astype(np.float32)
    ids = list(PROMPT)
    for _ in range(12):
        nxt = int(model(input_features=x, decoder_input_ids=torch.tensor([ids])).logits[0, -1].argmax())
        ids.append(nxt)
    greedy[key] = ids[len(PROMPT):]
save_file(out, os.path.join(HERE, "tiny_whisper_ref.safetensors"))

# A tokenizer and Whisper's decoding settings for the tiny model, then the
# transcript of all of speech.wav as AttuneLLM's CLI makes it: 1 s windows
# side by side, greedy until <|endoftext|>, special tokens left out, joined.
from tokenizers import Tokenizer, models, pre_tokenizers
special = ["<|pad|>", "<|startoftranscript|>", "<|endoftext|>", "<|s3|>", "<|s4|>",
           "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
vocab = {t: i for i, t in enumerate(special)}
vocab.update({f"w{i}": i for i in range(len(special), cfg.vocab_size)})
tok = Tokenizer(models.WordLevel(vocab, unk_token="<|pad|>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(special)
tok.save(os.path.join(HERE, "tiny_whisper", "tokenizer.json"))
generation = {"decoder_start_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
              "is_multilingual": True, "lang_to_id": {"<|en|>": 5},
              "task_to_id": {"transcribe": 6}, "no_timestamps_token_id": 7,
              "suppress_tokens": [], "begin_suppress_tokens": [], "max_length": 32}
with open(os.path.join(HERE, "tiny_whisper", "generation_config.json"), "w") as f:
    json.dump(generation, f, indent=1)
texts, window_ids = [], []
for start in range(0, len(speech), rate):
    x = fe(speech[start:start + rate], sampling_rate=rate, return_tensors="pt").input_features
    ids = list(PROMPT)
    while len(ids) < cfg.max_target_positions:
        nxt = int(model(input_features=x, decoder_input_ids=torch.tensor([ids])).logits[0, -1].argmax())
        ids.append(nxt)
        if nxt == 2:
            break
    window_ids.append(ids[len(PROMPT):])
    texts.append(tok.decode(ids[len(PROMPT):], skip_special_tokens=True))
transcript = "".join(texts).strip()
with open(os.path.join(HERE, "tiny_whisper_ref.json"), "w") as f:
    json.dump({"versions": versions, "forced": FORCED, "prompt": PROMPT, "greedy_12": greedy,
               "windows": window_ids, "transcript": transcript}, f, indent=1)
print("transcript", repr(transcript), [len(w) for w in window_ids])
print("greedy", greedy)
print([n for n, _ in model.named_parameters()][:12])
