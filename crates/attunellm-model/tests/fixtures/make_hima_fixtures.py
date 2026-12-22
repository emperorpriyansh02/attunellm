"""Hima references: a tiny random Hima built with Hima's own code
(github.com/Prahaladha-Reddy/hima; set HIMA_SRC to a clone's src folder),
written as a folder by tools/convert_hima.py, and run by its own `hear` and
`write` (greedy, with its length and loop guards).

  tiny_hima/                 the converted folder: a 2-layer audio tower, the bridge,
                             the "now write" vector, a 2-layer Gemma 3 writer, a
                             word-level tokenizer
  tiny_hima_ref.safetensors  for two clips: the features and the bridged rows
  tiny_hima_ref.json         the pieces Hima writes, and its text (clean_text)

Run with any Python that has torch, transformers and safetensors:
    HIMA_SRC=/path/to/hima/src python make_hima_fixtures.py
"""

import json
import os
import sys
import wave

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Gemma3ForCausalLM, Gemma3TextConfig
from transformers.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASREncoderConfig
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor
from transformers.models.qwen3_asr.modeling_qwen3_asr import Qwen3ASREncoder

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ["HIMA_SRC"])
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "tools"))
from hima.model import Hima  # noqa: E402
from hima.text import clean_text  # noqa: E402
from convert_hima import convert  # noqa: E402

AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
torch.set_grad_enabled(False)
rate = 16000
with wave.open(os.path.join(AUDIO, "speech.wav")) as w:
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
t = np.arange(int(1.7 * rate)) / rate
b = (0.3 * np.sin(2 * np.pi * 220 * t) * np.sin(2 * np.pi * 3 * t)).astype(np.float32)

ears_cfg = Qwen3ASREncoderConfig(num_mel_bins=128, encoder_layers=2, encoder_attention_heads=2,
                                 encoder_ffn_dim=128, d_model=64, n_window=50, n_window_infer=200,
                                 downsample_hidden_size=8, output_dim=64)
writer_cfg = Gemma3TextConfig(vocab_size=96, hidden_size=48, intermediate_size=96, num_hidden_layers=2,
                              num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                              query_pre_attn_scalar=32, sliding_window=256, max_position_embeddings=512,
                              layer_types=["sliding_attention", "full_attention"], rms_norm_eps=1e-6,
                              hidden_activation="gelu_pytorch_tanh", bos_token_id=2, eos_token_id=1,
                              pad_token_id=0, tie_word_embeddings=True)
# Seed and spreads chosen so that clip a's text loops (the guard cuts it)
# and clip b's does not.
torch.manual_seed(2)
ears = Qwen3ASREncoder(ears_cfg)
writer = Gemma3ForCausalLM(writer_cfg)
model = Hima(ears, number_of_votes=None, writer=writer, vote_hidden=32, dropout=0.0, bridge_hidden=40)
for name, p in model.named_parameters():
    if "writer" in name and "norm" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.3)          # Gemma: offsets from 1
    elif ("norm" in name or "ln_post" in name) and name.endswith("weight"):
        torch.nn.init.normal_(p, mean=1.0, std=0.1)
    elif "embed" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.02)
    elif name.endswith("bias"):
        torch.nn.init.normal_(p, mean=0.0, std=0.1)
    elif "writer" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.6)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.2)
# The end token's row of the (tied) table at zero: its logit is 0, so the
# writer goes on until its length or loop guard stops it.
model.head.writer.model.embed_tokens.weight[1].zero_()
model = model.float().eval()
model.head.writer.config._attn_implementation = "eager"
ears.config._attn_implementation = "eager"

# The writer's tokenizer: word-level, w3 ... w95 beside its special tokens.
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
special = {0: "<pad>", 1: "<eos>", 2: "<bos>"}
vocab = {v: k for k, v in special.items()}
vocab.update({f"w{i}": i for i in range(3, 96)})
tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.add_special_tokens(list(special.values()))
tok_path = os.path.join(HERE, "_tmp_tokenizer.json")
tok.save(tok_path)
folder = os.path.join(HERE, "tiny_hima")
convert(model.state_dict(), ears_cfg.to_dict(), writer_cfg.to_dict(), {"bridge_hidden": 40}, folder, tok_path,
        {"note": "a tiny random Hima for tests"})
os.remove(tok_path)

fe = Qwen3ASRFeatureExtractor(feature_size=128, n_window=50)
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
for key, audio in [("a", a), ("b", b)]:
    f = fe(audio, sampling_rate=rate, padding=True, truncation=False, return_attention_mask=True,
           n_window=50, return_tensors="pt")
    frames, counts = model.hear(f["input_features"].float(), f["attention_mask"].long())
    out[f"features_{key}"] = f["input_features"][0].numpy().astype(np.float32)  # mel-major, padded
    out[f"bridged_{key}"] = model.head.bridge(frames).numpy().astype(np.float32)
    pieces = model.head.write(frames, counts)[0]
    meta[key] = {"frames": int(f["attention_mask"].sum()), "rows": int(counts[0]), "pieces": pieces,
                 "text": clean_text(tok.decode(pieces, skip_special_tokens=True))}
save_file(out, os.path.join(HERE, "tiny_hima_ref.safetensors"))
with open(os.path.join(HERE, "tiny_hima_ref.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print({k: (v["rows"], v["pieces"], v["text"]) for k, v in meta.items() if k in "ab"})
