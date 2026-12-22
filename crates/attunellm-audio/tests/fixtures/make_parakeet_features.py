"""ParakeetFeatureExtractor's features of speech.wav (80 and 128 mel bins):
NeMo's front end, as transformers computes it. Frame-major [frames][bins],
every frame the STFT makes (the last ones past the clip are zero), and how
many are real.

    python make_parakeet_features.py   (needs torch, transformers 5, safetensors)
"""
import json, os, wave
import numpy as np
import transformers
from safetensors.numpy import save_file
from transformers import ParakeetFeatureExtractor

HERE = os.path.dirname(os.path.abspath(__file__))
with wave.open(os.path.join(HERE, "speech.wav")) as w:
    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
out, meta = {}, {"transformers": transformers.__version__, "samples": int(len(x))}
for bins in (80, 128):
    fe = ParakeetFeatureExtractor(feature_size=bins)
    f = fe(x, sampling_rate=16000, return_attention_mask=True, return_tensors="np")
    out[f"parakeet_{bins}"] = np.ascontiguousarray(f["input_features"][0], dtype=np.float32)
    meta[f"parakeet_{bins}"] = {"frames": int(f["input_features"].shape[1]), "real": int(f["attention_mask"][0].sum())}
save_file(out, os.path.join(HERE, "parakeet_features.safetensors"))
json.dump(meta, open(os.path.join(HERE, "parakeet_features.json"), "w"), indent=1)
print(meta)
