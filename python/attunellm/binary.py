"""Where the engine is, and what it needs around it."""

import ctypes
import os
import sys
from importlib.util import find_spec
from pathlib import Path


def path():
    """The engine's binary: the one in this package, or `ATTUNELLM_BINARY`."""
    own = os.environ.get("ATTUNELLM_BINARY")
    found = Path(own) if own else Path(__file__).parent / "bin" / "attunellm"
    if not found.is_file():
        sys.exit(f"attunellm: no engine at {found}: install a wheel, or set ATTUNELLM_BINARY to your own build")
    return str(found)


def environment():
    """This process's environment, with pip's CUDA libraries where the engine finds them."""
    env = dict(os.environ)
    spec = find_spec("nvidia")
    folders = [str(Path(p) / "cublas" / "lib") for p in (spec.submodule_search_locations if spec else [])]
    folders = [f for f in folders if os.path.isdir(f)]
    if env.get("LD_LIBRARY_PATH"):
        folders.append(env["LD_LIBRARY_PATH"])
    if folders:
        env["LD_LIBRARY_PATH"] = ":".join(folders)
    return env


def gpus():
    """How many NVIDIA GPUs the driver shows."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        count = ctypes.c_int(0)
        if cuda.cuInit(0) == 0 and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0:
            return count.value
    except OSError:
        pass
    return 0
