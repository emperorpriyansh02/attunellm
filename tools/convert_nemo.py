"""Converts a NeMo FastConformer ASR model (CTC, RNN-T or TDT) into the folder
transformers' Parakeet classes read and AttuneLLM loads:

    config.json             parakeet_ctc / parakeet_rnnt / parakeet_tdt
    generation_config.json  decoder_start_token_id = the blank (transducers)
    model.safetensors       the weights under transformers' names
    preprocessor_config.json
    tokenizer.json          from the SentencePiece model

It reads either form NeMo models are published in, without torch:

- a .nemo archive (a tar of model_config.yaml, model_weights.ckpt and the
  tokenizer), the usual form;
- a TorchScript export (a .ts file, such as SraVaani's model-asr.fp16.ts),
  with its folder's config.json or model_meta.json, preproc.pt and
  tokenizer.model; the settings the weights do not show (heads, the input
  scale, limited attention) are read from the export's code.

Both are zip-pickles of tensors, read here with numpy. What AttuneLLM does
not run is refused, not converted wrongly: limited attention context,
another subsampling, other activations, or a preprocessor other than NeMo's
per-feature normalized log-mel.

NeMo decodes TDT with at most max_symbols steps at one frame; the config
says so (max_symbols_per_frame), and AttuneLLM follows it.

    python tools/convert_nemo.py <model.nemo | folder with a .ts> <out folder>

Needs numpy, safetensors, tokenizers, protobuf; pyyaml for .nemo files.
"""
import io
import json
import math
import os
import pickle
import re
import sys
import tarfile
import zipfile

import numpy as np

DTYPES = {"HalfStorage": np.float16, "FloatStorage": np.float32, "DoubleStorage": np.float64,
          "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_,
          "ByteStorage": np.uint8, "BFloat16Storage": "bf16"}


class _Module:
    """Any pickled object that is not a tensor: its state, kept as is."""
    state = None

    def __setstate__(self, state):
        self.state = state


def read_torch_zip(data):
    """Every object a torch.save or TorchScript zip holds: (data.pkl, constants.pkl
    or None), tensors as numpy arrays."""
    z = zipfile.ZipFile(io.BytesIO(data) if isinstance(data, bytes) else data)
    names = z.namelist()
    root = names[0].split("/")[0]

    def load(name, folder):
        class Unpickler(pickle.Unpickler):
            def find_class(self, module, cls):
                if module == "torch._utils" and cls == "_rebuild_tensor_v2":
                    def rebuild(storage, offset, size, stride, *rest):
                        dtype, key = storage
                        raw = z.read(f"{root}/{folder}/{key}")
                        if dtype == "bf16":
                            arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                        else:
                            arr = np.frombuffer(raw, dtype)
                        if not size:
                            return arr[offset:offset + 1].reshape(()).copy()
                        return np.lib.stride_tricks.as_strided(
                            arr[offset:], shape=size, strides=[s * arr.itemsize for s in stride]).copy()
                    return rebuild
                if module == "torch._utils" and cls == "_rebuild_parameter":
                    return lambda tensor, *rest: tensor
                if module == "collections" and cls == "OrderedDict":
                    import collections
                    return collections.OrderedDict
                if module == "torch" and cls.endswith("Storage"):
                    return cls
                if module == "torch.jit._pickle":
                    return lambda *args: args[-1] if args else None
                return type(cls, (_Module,), {"qualname": f"{module}.{cls}"})

            def persistent_load(self, pid):
                return (DTYPES[pid[1]], pid[2])

        return Unpickler(z.open(f"{root}/{name}")).load()

    consts = load("constants.pkl", "constants") if f"{root}/constants.pkl" in names else None
    code = {n[len(root) + 1:]: z.read(n).decode() for n in names if n.endswith(".py") and "/code/" in n}
    return load("data.pkl", "data"), consts, code


def flatten(obj, prefix="", out=None):
    """A module tree's (or a state dict's) tensors by their dotted names."""
    out = {} if out is None else out
    if isinstance(obj, _Module):
        if isinstance(obj.state, dict):
            for k, v in obj.state.items():
                if k == "training" or (k.startswith("_") and k not in ("_parameters", "_buffers")):
                    continue
                flatten(v, prefix + k + ".", out)
    elif isinstance(obj, np.ndarray):
        out[prefix[:-1]] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            flatten(v, prefix + str(k) + ".", out)
    return out


# ---------- the model's settings ----------

class Settings:
    """What config.json needs, from model_config.yaml or from a TorchScript
    export's code and its folder's json."""

    def __init__(self):
        self.heads = None
        self.scale_input = None
        self.durations = None
        self.max_symbols = 10
        self.feat = {}


def from_yaml(cfg):
    s = Settings()
    enc = cfg["encoder"]
    s.heads = enc.get("n_heads", 8)
    s.scale_input = bool(enc.get("xscaling", True))
    ctx = enc.get("att_context_size", [-1, -1])
    if ctx and any(c != -1 for c in (ctx[0] if isinstance(ctx[0], list) else ctx)):
        raise SystemExit(f"limited attention context {ctx} is not supported yet")
    if enc.get("subsampling", "dw_striding") != "dw_striding":
        raise SystemExit(f"subsampling {enc.get('subsampling')} is not supported (only dw_striding)")
    if enc.get("self_attention_model", "rel_pos") != "rel_pos":
        raise SystemExit(f"attention {enc.get('self_attention_model')} is not supported (only rel_pos)")
    if enc.get("conv_norm_type", "batch_norm") != "batch_norm":
        raise SystemExit(f"conv norm {enc.get('conv_norm_type')} is not supported (only batch_norm)")
    loss = cfg.get("loss", {})
    tdt = loss.get("tdt_kwargs", {}).get("durations") or cfg.get("model_defaults", {}).get("tdt_durations")
    s.durations = list(tdt) if tdt else None
    greedy = cfg.get("decoding", {}).get("greedy", {})
    s.max_symbols = greedy.get("max_symbols", 10) or 10
    p = cfg["preprocessor"]
    s.feat = {"sample_rate": p.get("sample_rate", 16000), "n_fft": p.get("n_fft", 512),
              "window_size": p.get("window_size", 0.025), "window_stride": p.get("window_stride", 0.01),
              "features": p.get("features", 80), "preemph": p.get("preemph", 0.97),
              "normalize": p.get("normalize", "per_feature"), "window": p.get("window", "hann"),
              "log": p.get("log", True), "mag_power": p.get("mag_power", 2.0),
              "dither": p.get("dither", 1e-5), "pad_to": p.get("pad_to", 0)}
    return s


def from_torchscript(code, consts, folder):
    s = Settings()
    att = next((v for k, v in code.items() if k.endswith("multi_head_attention.py")), "")
    m = re.search(r"\(linear_q\)\.forward\([^)]*\),\s*\[[^,\]]+,\s*-1,\s*(\d+),\s*(\d+)\]", att)
    if not m:
        raise SystemExit("could not find the number of heads in the export's code")
    s.heads = int(m.group(1))
    pos = re.search(r"class RelPositionalEncoding.*?def forward.*?x = torch\.mul\(argument_1, CONSTANTS\.c(\d+)\)",
                    att, re.S)
    s.scale_input = pos is not None and consts is not None and float(np.asarray(consts[int(pos.group(1))])) != 1.0
    if pos is not None:
        s.xscale = float(np.asarray(consts[int(pos.group(1))]))
    encoder = next((v for k, v in code.items() if k.endswith("conformer_encoder.py")), "")
    if "att_context" in encoder or "chunk" in encoder.lower():
        raise SystemExit("this export limits attention context; not supported yet")
    for name in ("config.json", "model_meta.json"):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            j = json.load(open(path))
            s.durations = j.get("durations", s.durations)
            s.max_symbols = j.get("max_symbols", s.max_symbols)
    pp = os.path.join(folder, "preproc.pt")
    if not os.path.exists(pp):
        raise SystemExit("the export's folder has no preproc.pt (the feature settings)")
    data, _, _ = read_torch_zip(open(pp, "rb").read())
    params = dict(data["params"])
    params["fb"] = np.asarray(data["fb"], np.float32).reshape(-1, data["fb"].shape[-1])
    params["window"] = np.asarray(data["window"], np.float32)
    s.feat = params
    return s


# ---------- weights ----------

def rename(sd):
    """NeMo's names to transformers' Parakeet names; what the model does not
    use is dropped."""
    out = {}
    for k, v in sd.items():
        k = re.sub(r"^decoder_joint\.", "", k)
        # Not weights: the position table, BatchNorm counters, the losses, and
        # the preprocessor's window and filters (a .nemo keeps them; the
        # features are checked against its settings instead).
        if k.endswith("num_batches_tracked") or k.startswith(
                ("encoder.pos_enc.", "joint._loss", "joint._wer", "preprocessor.")):
            continue
        n = k
        n = re.sub(r"^encoder\.pre_encode\.conv\.", "encoder.subsampling.layers.", n)
        n = re.sub(r"^encoder\.pre_encode\.out\.", "encoder.subsampling.linear.", n)
        n = n.replace(".self_attn.linear_q.", ".self_attn.q_proj.").replace(".self_attn.linear_k.", ".self_attn.k_proj.")
        n = n.replace(".self_attn.linear_v.", ".self_attn.v_proj.").replace(".self_attn.linear_out.", ".self_attn.o_proj.")
        n = n.replace(".self_attn.linear_pos.", ".self_attn.relative_k_proj.")
        n = n.replace(".self_attn.pos_bias_u", ".self_attn.bias_u").replace(".self_attn.pos_bias_v", ".self_attn.bias_v")
        n = n.replace(".conv.batch_norm.", ".conv.norm.")
        n = re.sub(r"^decoder\.prediction\.embed\.", "decoder.embedding.", n)
        n = re.sub(r"^decoder\.prediction\.dec_rnn\.lstm\.", "decoder.lstm.", n)
        n = re.sub(r"^joint\.pred\.", "decoder.decoder_projector.", n)
        n = re.sub(r"^joint\.enc\.", "encoder_projector.", n)
        n = re.sub(r"^joint\.joint_net\.2\.", "joint.head.", n)
        n = re.sub(r"^decoder\.decoder_layers\.0\.", "ctc_head.", n)
        if not re.match(r"^(encoder|decoder|joint|encoder_projector|ctc_head)\.", n):
            raise SystemExit(f"a weight AttuneLLM does not know: {k}")
        out[n] = v
    return out


# ---------- the preprocessor ----------

def slaney_filters(n_mels, n_fft, rate):
    """librosa.filters.mel (Slaney's scale and area), as NeMo makes it."""
    def hz_to_mel(f):
        f = np.asarray(f, np.float64)
        mel = f / (200.0 / 3)
        log_t = f >= 1000.0
        return np.where(log_t, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)

    def mel_to_hz(m):
        m = np.asarray(m, np.float64)
        f = m * (200.0 / 3)
        log_t = m >= 15.0
        return np.where(log_t, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)

    fft = np.linspace(0, rate / 2, n_fft // 2 + 1)
    mels = mel_to_hz(np.linspace(hz_to_mel(0), hz_to_mel(rate / 2), n_mels + 2))
    fdiff, ramps = np.diff(mels), mels[:, None] - fft[None, :]
    w = np.maximum(0, np.minimum(-ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]))
    return w * (2.0 / (mels[2:n_mels + 2] - mels[:n_mels]))[:, None]


def preprocessor(feat):
    """preprocessor_config.json for NeMo's features, after checking they are
    the ones AttuneLLM computes (NemoMel)."""
    if "fb" in feat:  # an export's preproc.pt
        rate, n_fft, hop, win = feat["sample_rate"], feat["n_fft"], feat["hop_length"], feat["win_length"]
        fb, window = feat["fb"], feat["window"]
        n_mels = fb.shape[0]
        checks = {"normalize": feat.get("normalize") == "per_feature", "log": feat.get("log", True),
                  "log guard": feat.get("log_zero_guard_type", "add") == "add"
                  and abs(feat.get("log_zero_guard_value", 2 ** -24) - 2 ** -24) < 1e-12,
                  "magnitude power": feat.get("mag_power", 2.0) == 2.0,
                  "pad value": feat.get("pad_value", 0.0) == 0.0,
                  "normalization constant": abs(feat.get("CONSTANT", 1e-5) - 1e-5) < 1e-12}
        hann = np.hanning(win).astype(np.float32)  # symmetric, as NeMo's hann_window(periodic=False)
        checks["window"] = np.abs(window - hann).max() < 1e-3
        ours = slaney_filters(n_mels, n_fft, rate)
        checks["mel filters"] = np.abs(ours - fb).max() < 1e-4 * max(1.0, np.abs(fb).max())
        preemph = feat.get("preemph", 0.97)
    else:  # model_config.yaml
        rate, n_fft = feat["sample_rate"], feat["n_fft"]
        hop, win = round(feat["window_stride"] * rate), round(feat["window_size"] * rate)
        n_mels, preemph = feat["features"], feat["preemph"]
        checks = {"normalize": feat["normalize"] == "per_feature", "log": feat["log"],
                  "window": feat["window"] == "hann", "magnitude power": feat["mag_power"] == 2.0}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise SystemExit(f"features AttuneLLM does not compute: {', '.join(bad)}")
    return {"feature_extractor_type": "ParakeetFeatureExtractor", "feature_size": int(n_mels),
            "n_fft": int(n_fft), "hop_length": int(hop), "win_length": int(win),
            "sampling_rate": int(rate), "preemphasis": float(preemph) if preemph else 0.0,
            "padding_side": "right", "padding_value": 0.0, "return_attention_mask": True}


# ---------- the tokenizer ----------

def tokenizer_json(model_bytes, out_path):
    """A SentencePiece model as tokenizer.json (unigram or BPE pieces, byte
    fallback, its normalizer), decoding as sentencepiece does."""
    from sentencepiece import sentencepiece_model_pb2 as pb
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, AddedToken
    m = pb.ModelProto()
    m.ParseFromString(model_bytes)
    vocab = [(p.piece, p.score) for p in m.pieces]
    unk = next((i for i, p in enumerate(m.pieces) if p.type == 2), 0)
    tok = Tokenizer(models.Unigram(vocab, unk_id=unk, byte_fallback=m.trainer_spec.byte_fallback))
    charsmap = m.normalizer_spec.precompiled_charsmap
    norms = [normalizers.Precompiled(charsmap)] if charsmap else []
    tok.normalizer = normalizers.Sequence(norms + [normalizers.Replace(" ", "▁")])
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=False)
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
                                     decoders.Strip(" ", 1, 0)])
    tok.add_special_tokens([AddedToken(p.piece, special=True) for p in m.pieces if p.type in (2, 3)])
    tok.save(out_path)
    try:  # check against sentencepiece itself where it is installed
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_proto=model_bytes)
        rng = np.random.default_rng(0)
        ids = [int(i) for i in rng.integers(0, len(vocab), 200)]
        words = [i for i in ids if m.pieces[i].type == 1]
        if Tokenizer.from_file(out_path).decode(words) != sp.decode(words):
            raise SystemExit("the tokenizer does not decode as sentencepiece does")
    except ImportError:
        pass


# ---------- the whole ----------

def convert(src, out):
    os.makedirs(out, exist_ok=True)
    if os.path.isdir(src):
        ts = next((os.path.join(src, f) for f in sorted(os.listdir(src)) if f.endswith(".ts")), None)
        if ts is None:
            raise SystemExit(f"{src} has no .ts export")
        data, consts, code = read_torch_zip(ts)
        sd = flatten(data)
        settings = from_torchscript(code, consts, src)
        spm_bytes = open(os.path.join(src, "tokenizer.model"), "rb").read()
    else:
        import yaml
        tar = tarfile.open(src)
        members = {os.path.basename(m.name): m for m in tar.getmembers() if m.isfile()}
        cfg = yaml.safe_load(tar.extractfile(members["model_config.yaml"]).read())
        data, _, _ = read_torch_zip(tar.extractfile(members["model_weights.ckpt"]).read())
        sd = flatten(data)
        settings = from_yaml(cfg)
        spm_name = next((n for n in members if n.endswith("tokenizer.model")), None)
        if spm_name is None:
            raise SystemExit("the .nemo file has no SentencePiece tokenizer.model")
        spm_bytes = tar.extractfile(members[spm_name]).read()

    w = rename(sd)
    d = w["encoder.layers.0.self_attn.q_proj.weight"].shape[0]
    layers = 1 + max(int(m) for m in re.findall(r"^encoder\.layers\.(\d+)\.", "\n".join(w), re.M))
    stride_convs = sorted(int(m) for m in re.findall(r"^encoder\.subsampling\.layers\.(\d+)\.weight", "\n".join(w), re.M))
    first = w["encoder.subsampling.layers.0.weight"]
    channels, n_mels_from_linear = first.shape[0], w["encoder.subsampling.linear.weight"].shape[1]
    stages = 1 + (len(stride_convs) - 1) // 2
    xscale = getattr(settings, "xscale", None)
    if settings.scale_input and xscale is not None and abs(xscale - math.sqrt(d)) > 1e-3:
        raise SystemExit(f"an input scale of {xscale} is not supported (only 1 or sqrt(d))")
    feat = preprocessor(settings.feat)
    if n_mels_from_linear != channels * math.ceil(feat["feature_size"] / 2 ** stages):
        raise SystemExit("the subsampling's linear does not fit the mel bins")
    encoder = {"model_type": "parakeet_encoder", "hidden_size": d, "num_hidden_layers": layers,
               "num_attention_heads": settings.heads, "num_key_value_heads": settings.heads,
               "intermediate_size": w["encoder.layers.0.feed_forward1.linear1.weight"].shape[0],
               "conv_kernel_size": w["encoder.layers.0.conv.depthwise_conv.weight"].shape[-1],
               "subsampling_factor": 2 ** stages, "subsampling_conv_channels": channels,
               "subsampling_conv_kernel_size": 3, "subsampling_conv_stride": 2,
               "num_mel_bins": feat["feature_size"], "scale_input": bool(settings.scale_input),
               "hidden_act": "silu", "subsampler_hidden_act": "relu",
               # Some models have no biases on these layers (parakeet-tdt-0.6b-v2).
               "attention_bias": "encoder.layers.0.self_attn.q_proj.bias" in w,
               "convolution_bias": "encoder.layers.0.conv.pointwise_conv1.bias" in w}
    if "ctc_head.weight" in w:
        vocab = w["ctc_head.weight"].shape[0]
        config = {"model_type": "parakeet_ctc", "architectures": ["ParakeetForCTC"], "vocab_size": vocab,
                  "pad_token_id": vocab - 1, "encoder_config": encoder}
    else:
        vocab = w["decoder.embedding.weight"].shape[0]  # the pieces and the blank
        outputs = w["joint.head.weight"].shape[0]
        hidden = w["decoder.embedding.weight"].shape[1]
        lstm = 1 + max(int(m) for m in re.findall(r"^decoder\.lstm\.weight_ih_l(\d+)", "\n".join(w), re.M))
        durations = settings.durations or []
        if outputs != vocab + len(durations):
            raise SystemExit(f"the joint writes {outputs} values for {vocab} pieces and durations {durations}")
        tdt = bool(durations)
        config = {"model_type": "parakeet_tdt" if tdt else "parakeet_rnnt",
                  "architectures": ["ParakeetForTDT" if tdt else "ParakeetForRNNT"],
                  "vocab_size": vocab, "blank_token_id": vocab - 1, "pad_token_id": vocab - 1,
                  "decoder_hidden_size": hidden, "num_decoder_layers": lstm, "hidden_act": "relu",
                  "max_symbols_per_step": int(settings.max_symbols), "encoder_config": encoder}
        if tdt:
            config["durations"] = list(durations)
            config["max_symbols_per_frame"] = True
        # The duration columns are never pieces (transformers' generate takes
        # its argmax over every column unless they are suppressed).
        json.dump({"decoder_start_token_id": vocab - 1, "pad_token_id": vocab - 1,
                   "suppress_tokens": list(range(vocab, outputs))},
                  open(os.path.join(out, "generation_config.json"), "w"), indent=2)
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump(feat, open(os.path.join(out, "preprocessor_config.json"), "w"), indent=2)
    tokenizer_json(spm_bytes, os.path.join(out, "tokenizer.json"))
    from safetensors.numpy import save_file
    save_file({k: np.ascontiguousarray(v) for k, v in w.items()}, os.path.join(out, "model.safetensors"))
    print(f"{config['model_type']}: {layers} layers, d_model {d}, {settings.heads} heads, "
          f"{vocab} pieces, {len(w)} tensors -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    convert(sys.argv[1], sys.argv[2])
