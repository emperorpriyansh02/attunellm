"""Log-mel features of speech.wav as transformers' Gemma 4 and Gemma 3n
feature extractors make them, for tests/usm_features.rs.

    python make_usm_features.py   (transformers, torch, safetensors)

Written: usm_features.safetensors, the real frames of each (every fifth).
"""

import pathlib
import wave

import numpy as np
import torch
import transformers
from safetensors.torch import save_file

HERE = pathlib.Path(__file__).parent


def main():
    with wave.open(str(HERE / "speech.wav")) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    made = {}
    for name, extractor in [("gemma4", transformers.Gemma4AudioFeatureExtractor()),
                            ("gemma3n", transformers.Gemma3nAudioFeatureExtractor())]:
        for samples in (len(x), 4001):
            got = extractor([x[:samples]], return_tensors="pt")
            n = int(got["input_features_mask"][0].sum())
            made[f"{name} {samples} {n}"] = got["input_features"][0, :n][::5].float().contiguous()
    save_file(made, HERE / "usm_features.safetensors")
    print({k: tuple(v.shape) for k, v in made.items()})


main()
