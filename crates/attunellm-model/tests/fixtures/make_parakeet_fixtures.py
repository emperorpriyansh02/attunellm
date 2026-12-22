"""Parakeet (FastConformer + CTC) references: a tiny random ParakeetForCTC
and what transformers computes for it.

  tiny_parakeet/                 the model, its preprocessor config and a
                                 word-level tokenizer
  tiny_parakeet_ref.safetensors  for two clips: the features, the
                                 subsampling's output, the encoder's output
                                 and the CTC logits
  tiny_parakeet_ref.json         frames, and the greedy CTC ids (repeats
                                 merged, blanks dropped)

    python make_parakeet_fixtures.py   (needs torch, transformers 5, safetensors)
"""
import json, os, shutil, wave
import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import ParakeetCTCConfig, ParakeetEncoderConfig, ParakeetFeatureExtractor, ParakeetForCTC

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
torch.set_grad_enabled(False)
torch.manual_seed(7)
RATE = 16000
with wave.open(os.path.join(AUDIO, "speech.wav")) as w:
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
t = np.arange(int(1.3 * RATE)) / RATE
b = (0.3 * np.sin(2 * np.pi * 300 * t) * np.sin(2 * np.pi * 2 * t)).astype(np.float32)

VOCAB = 40  # 39 pieces and the blank (the last id)
enc = ParakeetEncoderConfig(hidden_size=48, num_hidden_layers=2, num_attention_heads=4, intermediate_size=96,
                            conv_kernel_size=9, subsampling_factor=8, subsampling_conv_channels=16,
                            num_mel_bins=80, max_position_embeddings=512, scale_input=True,
                            dropout=0.0, dropout_positions=0.0, layerdrop=0.0, activation_dropout=0.0,
                            attention_dropout=0.0)
cfg = ParakeetCTCConfig(vocab_size=VOCAB, encoder_config=enc.to_dict(), pad_token_id=VOCAB - 1)
model = ParakeetForCTC(cfg)
for name, p in model.named_parameters():
    if "norm" in name and name.endswith("weight"):
        torch.nn.init.normal_(p, mean=1.0, std=0.1)
    elif name.endswith("bias") or "bias_u" in name or "bias_v" in name:
        torch.nn.init.normal_(p, mean=0.0, std=0.1)
    else:
        torch.nn.init.normal_(p, mean=0.0, std=0.3)
for m in model.modules():
    if isinstance(m, torch.nn.BatchNorm1d):
        m.running_mean.normal_(0.0, 0.2)
        m.running_var.uniform_(0.5, 1.5)
model = model.float().eval()
model.config._attn_implementation = "eager"
folder = os.path.join(HERE, "tiny_parakeet")
if os.path.exists(folder):
    shutil.rmtree(folder)
model.save_pretrained(folder)
fe = ParakeetFeatureExtractor(feature_size=80)
fe.save_pretrained(folder)
vocab = {f"p{i}": i for i in range(VOCAB - 1)}
vocab["<blank>"] = VOCAB - 1
tok = Tokenizer(models.WordLevel(vocab, unk_token="<blank>"))
tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tok.save(os.path.join(folder, "tokenizer.json"))

captured = {}
model.encoder.subsampling.register_forward_hook(lambda mod, i, o: captured.__setitem__("sub", o))
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
for key, audio in [("a", a), ("b", b)]:
    f = fe(audio, sampling_rate=RATE, return_attention_mask=True, return_tensors="pt")
    res = model(input_features=f["input_features"], attention_mask=f["attention_mask"], output_hidden_states=True)
    logits = res.logits[0]
    ids = logits.argmax(-1).tolist()
    merged = [x for i, x in enumerate(ids) if (i == 0 or x != ids[i - 1]) and x != VOCAB - 1]
    out[f"features_{key}"] = np.ascontiguousarray(f["input_features"][0].numpy(), dtype=np.float32)
    out[f"sub_{key}"] = np.ascontiguousarray(captured["sub"][0].numpy(), dtype=np.float32)
    out[f"logits_{key}"] = np.ascontiguousarray(logits.numpy(), dtype=np.float32)
    meta[key] = {"samples": int(len(audio)), "frames": int(f["input_features"].shape[1]),
                 "real": int(f["attention_mask"].sum()), "rows": int(logits.shape[0]), "ids": merged}
save_file(out, os.path.join(HERE, "tiny_parakeet_ref.safetensors"))
json.dump(meta, open(os.path.join(HERE, "tiny_parakeet_ref.json"), "w"), indent=1)
from safetensors import safe_open
with safe_open(os.path.join(folder, "model.safetensors"), "np") as fh:
    for k in sorted(fh.keys()):
        if ".layers.1." not in k:
            print(k, fh.get_slice(k).get_shape())
print({k: (v["frames"], v["real"], v["rows"], v["ids"]) for k, v in meta.items() if k in "ab"})
