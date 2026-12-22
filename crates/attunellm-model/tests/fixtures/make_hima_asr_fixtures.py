"""Hima-ASR references (Prahaladha/hima's current release, model_type
hima_asr): a tiny random HimaASRForConditionalGeneration, built and run with
Hima's own code (modeling_hima_asr.py and configuration_hima_asr.py from the
model repo; set HIMA_ASR_CODE to a folder that holds them).

  tiny_hima_asr/                 the model as save_pretrained writes it (with
                                 its trimmed piece table, keep_ids) and a
                                 word-level tokenizer
  tiny_hima_asr_ref.safetensors  the features of two clips and their
                                 projected rows
  tiny_hima_asr_ref.json         the pieces Hima's _write gives, without and
                                 with a language label, and their text

The tokenizer and the feature extractor are given to _hear and _write by
hand here (Hima's helpers would load a Gemma tokenizer from the repo).

    HIMA_ASR_CODE=/path/to/code python make_hima_asr_fixtures.py
"""
import importlib.util
import json
import os
import shutil
import sys
import types
import wave

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
CODE = os.environ["HIMA_ASR_CODE"]

# Hima's two files as a package, so its relative import works.
pkg = types.ModuleType("hima_asr_code")
pkg.__path__ = [CODE]
sys.modules["hima_asr_code"] = pkg
def load(name):
    spec = importlib.util.spec_from_file_location(f"hima_asr_code.{name}", os.path.join(CODE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"hima_asr_code.{name}"] = mod
    spec.loader.exec_module(mod)
    return mod
config_mod = load("configuration_hima_asr")
code = load("modeling_hima_asr")

torch.set_grad_enabled(False)
torch.manual_seed(3)
RATE = 16000
with wave.open(os.path.join(AUDIO, "speech.wav")) as w:
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
t = np.arange(int(1.7 * RATE)) / RATE
b = (0.3 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 3 * t)).astype(np.float32)

# The tokenizer: 0 <pad>, 1 <eos>, 2 <bos>, then words, and the label's two words.
special = {0: "<pad>", 1: "<eos>", 2: "<bos>"}
vocab = {v: k for k, v in special.items()}
vocab.update({f"w{i}": i for i in range(3, 118)})
vocab["<hindi"] = 118
vocab["native>"] = 119
TOKENS = 120
# The trimmed piece table: 80 of the 120 ids, shuffled, with the special ones and the label.
rng = np.random.default_rng(5)
others = rng.permutation(np.arange(3, 118))[:75].tolist()
keep = [1, 0, 2, 118, 119] + others
rng.shuffle(keep)
KEPT = len(keep)

audio_cfg = dict(num_mel_bins=128, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=128, d_model=64,
                 n_window=50, n_window_infer=200, downsample_hidden_size=8, output_dim=64)
text_cfg = dict(vocab_size=KEPT, hidden_size=48, intermediate_size=96, num_hidden_layers=2, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, query_pre_attn_scalar=32, sliding_window=256,
                max_position_embeddings=512, layer_types=["sliding_attention", "full_attention"], rms_norm_eps=1e-6,
                hidden_activation="gelu_pytorch_tanh", bos_token_id=2, eos_token_id=1, pad_token_id=0,
                tie_word_embeddings=True)
cfg = config_mod.HimaASRConfig(audio_encoder_config=audio_cfg, text_decoder_config=text_cfg,
                               projector_hidden_size=40, kept_pieces=KEPT)
model = code.HimaASRForConditionalGeneration(cfg)
for name, p in model.named_parameters():
    if "text_decoder" in name and "norm" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.3)          # Gemma: offsets from 1
    elif ("norm" in name or "ln_post" in name) and name.endswith("weight"):
        torch.nn.init.normal_(p, mean=1.0, std=0.1)
    elif "embed" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.02)
    elif name.endswith("bias"):
        torch.nn.init.normal_(p, mean=0.0, std=0.1)
    elif "text_decoder" in name or "start_of_text" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.6)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.2)
model.keep_ids.copy_(torch.tensor(keep))
# The end row of the (tied) table at zero: the writer goes on until a guard stops it.
end_row = keep.index(1)
model.text_decoder.model.embed_tokens.weight[end_row].zero_()
model = model.float().eval()
model.text_decoder.config._attn_implementation = "eager"
model.audio_encoder.config._attn_implementation = "eager"

folder = os.path.join(HERE, "tiny_hima_asr")
if os.path.exists(folder):
    shutil.rmtree(folder)
model.save_pretrained(folder)
tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(list(special.values()))
tok.save(os.path.join(folder, "tokenizer.json"))
json.dump({"tokenizer_class": "GemmaTokenizer", "bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>"},
          open(os.path.join(folder, "tokenizer_config.json"), "w"), indent=1)
json.dump({"feature_extractor_type": "Qwen3ASRFeatureExtractor", "feature_size": 128, "hop_length": 160,
           "min_length": 8000, "n_fft": 400, "n_window": 50, "sampling_rate": 16000},
          open(os.path.join(folder, "preprocessor_config.json"), "w"), indent=1)

fe = Qwen3ASRFeatureExtractor(feature_size=128, n_window=50)
label = tok.encode("<hindi native>").ids
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                 "keep_ids": keep, "label": label}
for key, audio in [("a", a), ("b", b)]:
    f = fe(audio, sampling_rate=RATE, padding=True, truncation=False, return_attention_mask=True, n_window=50,
           return_tensors="pt")
    picture, mask = f["input_features"].float(), f["attention_mask"].long()
    frames = model.audio_encoder(picture, mask).last_hidden_state
    counts = code._get_feat_extract_output_lengths(mask.sum(-1), 50)
    out[f"features_{key}"] = picture[0].numpy().astype(np.float32)
    out[f"projected_{key}"] = np.ascontiguousarray(model.projector(frames).numpy(), dtype=np.float32)
    plain = model._write(frames, counts)[0]
    labelled = model._write(frames, counts, labels=[label])[0]
    meta[key] = {"frames": int(mask.sum()), "rows": int(counts[0]), "pieces": plain, "pieces_hi": labelled,
                 "text": code.clean_text(tok.decode(plain, skip_special_tokens=True)),
                 "text_hi": code.clean_text(tok.decode(labelled, skip_special_tokens=True))}
save_file(out, os.path.join(HERE, "tiny_hima_asr_ref.safetensors"))
with open(os.path.join(HERE, "tiny_hima_asr_ref.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
from safetensors import safe_open
with safe_open(os.path.join(folder, "model.safetensors"), "np") as fh:
    print(sorted(k for k in fh.keys() if ".layers." not in k))
print({k: (v["rows"], len(v["pieces"]), v["pieces"][:12], len(v["pieces_hi"])) for k, v in meta.items() if k in "ab"})
