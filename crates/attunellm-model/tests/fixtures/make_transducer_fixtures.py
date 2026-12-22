"""Parakeet transducer references: tiny random ParakeetForTDT and
ParakeetForRNNT (the encoder as make_parakeet_fixtures.py's), and the pieces
transformers' generate gives them, greedy.

  tiny_parakeet_tdt/, tiny_parakeet_rnnt/   the models (decoder_start_token_id
                                            = the blank, as NeMo starts), a
                                            preprocessor config and a
                                            word-level tokenizer
  tiny_transducer_ref.safetensors           the features of two clips
  tiny_transducer_ref.json                  real frames, and for each model
                                            the sequences and durations
                                            generate gives, and the pieces

    python make_transducer_fixtures.py   (needs torch, transformers 5, safetensors)
"""
import json, os, shutil, wave
import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (ParakeetEncoderConfig, ParakeetFeatureExtractor, ParakeetForRNNT, ParakeetForTDT,
                          ParakeetRNNTConfig, ParakeetTDTConfig)

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO = os.path.join(HERE, "..", "..", "..", "attunellm-audio", "tests", "fixtures")
torch.set_grad_enabled(False)
RATE = 16000
with wave.open(os.path.join(AUDIO, "speech.wav")) as w:
    a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
t = np.arange(int(1.3 * RATE)) / RATE
b = (0.3 * np.sin(2 * np.pi * 300 * t) * np.sin(2 * np.pi * 2 * t)).astype(np.float32)

V = 40  # 39 pieces and the blank (the last id)
enc = ParakeetEncoderConfig(hidden_size=48, num_hidden_layers=2, num_attention_heads=4, intermediate_size=96,
                            conv_kernel_size=9, subsampling_factor=8, subsampling_conv_channels=16,
                            num_mel_bins=80, max_position_embeddings=512, scale_input=True,
                            dropout=0.0, dropout_positions=0.0, layerdrop=0.0, activation_dropout=0.0,
                            attention_dropout=0.0)
fe = ParakeetFeatureExtractor(feature_size=80)
feats = {k: fe(x, sampling_rate=RATE, return_attention_mask=True, return_tensors="pt") for k, x in [("a", a), ("b", b)]}
meta = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "a": {"real": int(feats["a"]["attention_mask"].sum())}, "b": {"real": int(feats["b"]["attention_mask"].sum())}}
save_file({f"features_{k}": np.ascontiguousarray(f["input_features"][0].numpy(), dtype=np.float32)
           for k, f in feats.items()}, os.path.join(HERE, "tiny_transducer_ref.safetensors"))

PROJ = 0.05
BLANK = {"tdt": 1.5, "rnnt": -1.5}
vocab = {f"p{i}": i for i in range(V - 1)}
vocab["<blank>"] = V - 1


def build(kind, seed, decoder_std, variant=None, encoder=None, blank=None):
    """A tiny transducer; `variant`, `encoder` and `blank` for a variant (the no-bias
    TDT is laid out as parakeet-tdt-0.6b-v3: processor_config.json only)."""
    torch.manual_seed(seed)
    common = dict(vocab_size=V, blank_token_id=V - 1, pad_token_id=V - 1, decoder_hidden_size=32,
                  num_decoder_layers=2, encoder_config=(encoder or enc).to_dict(), max_symbols_per_step=3)
    model = (ParakeetForTDT(ParakeetTDTConfig(**common)) if kind == "tdt"
             else ParakeetForRNNT(ParakeetRNNTConfig(**common)))
    for name, p in model.named_parameters():
        if "norm" in name and name.endswith("weight") and name.startswith("encoder"):
            torch.nn.init.normal_(p, mean=1.0, std=0.1)
        elif name.endswith("bias") or "bias_u" in name or "bias_v" in name:
            torch.nn.init.normal_(p, mean=0.0, std=0.1)
        elif name.startswith("encoder_projector"):
            torch.nn.init.normal_(p, mean=0.0, std=PROJ)
        elif name.startswith("joint"):
            torch.nn.init.normal_(p, mean=0.0, std=0.5)
        elif name.startswith("decoder"):
            torch.nn.init.normal_(p, mean=0.0, std=decoder_std)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.3)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.normal_(0.0, 0.2)
            m.running_var.uniform_(0.5, 1.5)
    # transformers' generate takes the next token as the argmax over every
    # column, durations included (NeMo, and AttuneLLM, over the pieces
    # only): lift the pieces' biases so the two agree here.
    # Biases set so that the tiny models write some pieces, skip some
    # frames and stay below the step limit.
    model.joint.head.bias[V - 1] += BLANK[kind] if blank is None else blank
    if kind == "tdt":
        model.joint.head.bias[V:] = torch.tensor([-4.0, -2.0, -2.5, -3.0, -3.5])
    model = model.float().eval()
    model.config._attn_implementation = "eager"
    model.generation_config.decoder_start_token_id = V - 1
    folder = os.path.join(HERE, f"tiny_parakeet_{variant or kind}")
    if os.path.exists(folder):
        shutil.rmtree(folder)
    model.save_pretrained(folder)
    if variant is None:
        fe.save_pretrained(folder)
    else:
        json.dump({"feature_extractor": fe.to_dict(), "processor_class": "ParakeetProcessor"},
                  open(os.path.join(folder, "processor_config.json"), "w"), indent=1)
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<blank>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(os.path.join(folder, "tokenizer.json"))
    out = {}
    for key, f in feats.items():
        g = model.generate(input_features=f["input_features"], attention_mask=f["attention_mask"])
        seq = g.sequences[0].tolist()
        out[key] = {"sequence": seq, "durations": g.durations[0].tolist(),
                    "pieces": [x for x in seq[1:] if x != V - 1]}
        if kind == "tdt":
            out[key]["pieces_nemo"] = nemo_greedy(model, f, 1)
    return out


def nemo_greedy(model, f, max_symbols):
    """NeMo's greedy TDT, as SraVaani's modeling_sravaani.py _greedy_one has it:
    at most max_symbols steps at one frame, then one more frame (here 1, below
    the model's 3, so that the rule changes what is written)."""
    cfg = model.config
    enc = model.get_audio_features(input_features=f["input_features"],
                                   attention_mask=f["attention_mask"]).pooler_output[0]
    dec, emb, blank, durs = model.decoder, model.decoder.embedding.weight, cfg.blank_token_id, cfg.durations
    def step(tok, state):
        o, state = dec.lstm(emb[tok][None, None], state)
        return dec.decoder_projector(o[0, 0]), state
    g, state = step(blank, None)
    toks, t, T = [], 0, enc.shape[0]
    while t < T:
        added, need = 0, True
        while need and added < max_symbols:
            logits = model.joint.head(torch.relu(enc[t] + g))
            k = int(logits[:V].argmax())
            skip = durs[int(logits[V:].argmax())]
            if k != blank:
                toks.append(k)
                g, state = step(k, state)
            added += 1
            t += skip
            need = skip == 0
        if added == max_symbols:
            t += 1
    return toks


meta["tdt"] = build("tdt", 11, 0.3)
meta["rnnt"] = build("rnnt", 12, 0.3)
nobias = ParakeetEncoderConfig(**{**enc.to_dict(), "attention_bias": False, "convolution_bias": False,
                                  "scale_input": False})
meta["tdt_nobias"] = build("tdt", 13, 0.3, variant="tdt_nobias", encoder=nobias, blank=-1.0)
json.dump(meta, open(os.path.join(HERE, "tiny_transducer_ref.json"), "w"), indent=1)
for kind in ("tdt", "rnnt", "tdt_nobias"):
    for k in "ab":
        r = meta[kind][k]
        print(kind, k, "steps", len(r["sequence"]) - 1, "pieces", len(r["pieces"]), r["pieces"][:10],
              "durations", sorted(set(r["durations"])), "nemo", r.get("pieces_nemo", [])[:10],
              len(r.get("pieces_nemo", [])))
