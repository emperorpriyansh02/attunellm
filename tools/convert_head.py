"""Turns an EAGLE-3 head's pytorch_model.bin into the model.safetensors that
--draft-model reads.

    python tools/convert_head.py DIR

Needs torch and safetensors. Only tensors are read from the .bin: it may come
from anyone, and a pickle can hold code.
"""

import os
import sys

import torch
from safetensors.torch import save_file

folder = sys.argv[1]
weights = torch.load(os.path.join(folder, "pytorch_model.bin"), map_location="cpu", weights_only=True)
save_file({name: w.contiguous().clone() for name, w in weights.items()}, os.path.join(folder, "model.safetensors"))
print(len(weights), "tensors in", os.path.join(folder, "model.safetensors"))
