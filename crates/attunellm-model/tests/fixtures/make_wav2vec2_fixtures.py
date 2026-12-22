"""wav2vec2 CTC references: two tiny random Wav2Vec2ForCTC models and what
transformers computes for them.

  tiny_wav2vec2/          base-style: GroupNorm on the first convolution,
                          post-norm layers, no convolution bias
  tiny_wav2vec2_stable/   large/MMS-style: LayerNorm convolutions, pre-norm
                          ("stable") layers with a language adapter,
                          convolution bias
  tiny_wav2vec2_ref.safetensors   the normalized samples of two clips and
                                  each model's CTC logits
  tiny_wav2vec2_ref.json          rows, greedy ids, and the processor's text

    python make_wav2vec2_fixtures.py   (needs torch, transformers 5, safetensors)
"""
import json, os, shutil, wave
import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
torch.set_grad_enabled(False)
RATE = 16000
with wave.open(os.path.join(AUDIO, "speech.wav")) as w:
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
t = np.arange(int(1.1 * RATE)) / RATE
b = (0.3 * np.sin(2 * np.pi * 300 * t) * np.sin(2 * np.pi * 2 * t)).astype(np.float32)

chars = ["<pad>", "<s>", "</s>", "<unk>", "|"] + list("abcdefghijklmnopqrstuvwxyz'")
vocab = {c: i for i, c in enumerate(chars)}
V = len(vocab)
common = dict(vocab_size=V, pad_token_id=0, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
              intermediate_size=64, conv_dim=[16, 16, 16], conv_kernel=[10, 3, 3], conv_stride=[5, 2, 2],
              num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=4, hidden_dropout=0.0,
              attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0, layerdrop=0.0,
              mask_time_prob=0.0, final_dropout=0.0)
variants = {
    "tiny_wav2vec2": dict(feat_extract_norm="group", do_stable_layer_norm=False, conv_bias=False),
    "tiny_wav2vec2_stable": dict(feat_extract_norm="layer", do_stable_layer_norm=True, conv_bias=True,
                                 adapter_attn_dim=8),
}
fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=RATE, padding_value=0.0, do_normalize=True,
                              return_attention_mask=False)
out, meta = {}, {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
for key, audio in [("a", a), ("b", b)]:
    out[f"samples_{key}"] = fe(audio, sampling_rate=RATE, return_tensors="np")["input_values"][0].astype(np.float32)
for seed, (name, extra) in enumerate(variants.items()):
    torch.manual_seed(10 + seed)
    model = Wav2Vec2ForCTC(Wav2Vec2Config(**common, **extra)).eval()
    for n, p in model.named_parameters():
        if ("norm" in n) and n.endswith("weight"):
            torch.nn.init.normal_(p, mean=1.0, std=0.1)
        elif n.endswith("bias"):
            torch.nn.init.normal_(p, mean=0.0, std=0.1)
        elif "pos_conv" in n:
            torch.nn.init.normal_(p, mean=0.0, std=0.3)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.3)
    model.config._attn_implementation = "eager"
    folder = os.path.join(HERE, name)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    model.save_pretrained(folder)
    json.dump(vocab, open(os.path.join(folder, "vocab.json"), "w"))
    tok = Wav2Vec2CTCTokenizer(os.path.join(folder, "vocab.json"), word_delimiter_token="|")
    Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok).save_pretrained(folder)
    meta[name] = {}
    for key in "ab":
        x = torch.from_numpy(out[f"samples_{key}"])[None]
        logits = model(x).logits[0]
        ids = logits.argmax(-1)
        out[f"logits_{name}_{key}"] = np.ascontiguousarray(logits.numpy(), dtype=np.float32)
        merged = [int(i) for j, i in enumerate(ids.tolist()) if (j == 0 or i != ids[j - 1]) and i != 0]
        meta[name][key] = {"samples": int(x.shape[1]), "rows": int(logits.shape[0]), "ids": merged,
                           "text": tok.decode(ids.tolist())}
save_file(out, os.path.join(HERE, "tiny_wav2vec2_ref.safetensors"))
json.dump(meta, open(os.path.join(HERE, "tiny_wav2vec2_ref.json"), "w"), indent=1)
from safetensors import safe_open
with safe_open(os.path.join(HERE, "tiny_wav2vec2_stable", "model.safetensors"), "np") as fh:
    print(sorted(k for k in fh.keys() if ".layers.1." not in k))
print({n: {k: (v["rows"], len(v["ids"]), v["text"][:40]) for k, v in m.items()} for n, m in meta.items() if n.startswith("tiny")})
