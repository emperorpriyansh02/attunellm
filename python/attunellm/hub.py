"""Models by name: a folder or a .gguf file on disk, or a repository of the
Hugging Face Hub, downloaded once into its usual cache."""

import os
import re

WANTED = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]
# The same weights again in other forms.
UNWANTED = ["original/*", "consolidated*", "onnx/*", "openvino/*", "metal/*", "coreml/*", "*.gguf"]
GGUF_FIRST = ["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "F16"]
# GGUF files that go with a model and are none: its vision tower, drafters, statistics.
BESIDE = r"mmproj|imatrix|(^|/)(mtp|dflash|draft)-"


class ModelNotFound(Exception):
    pass


def resolve(name):
    """The path of model `name`, downloaded if need be. `owner/name:Q4_K_M` is
    a GGUF file of a repository that has several."""
    if os.path.exists(name):
        return os.path.realpath(name) if os.path.isfile(name) else name
    if not re.fullmatch(r"[\w.-]+/[\w.-]+(:[\w.-]+)?", name):
        raise ModelNotFound(f"{name}: no such folder, and not a name on Hugging Face such as Qwen/Qwen3-4B")
    from huggingface_hub import errors

    repo, _, quant = name.partition(":")
    try:
        return _download(repo, quant)
    except errors.GatedRepoError:
        raise ModelNotFound(
            f"{repo} asks you to accept its licence: do so on https://huggingface.co/{repo}, "
            "then sign in with `hf auth login` or set HF_TOKEN"
        ) from None
    except errors.RepositoryNotFoundError:
        raise ModelNotFound(
            f"{repo}: not on Hugging Face, or private (sign in with `hf auth login` or set HF_TOKEN)"
        ) from None


def _download(repo, quant):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    if not quant:
        try:  # downloaded before: no request at all
            found = snapshot_download(repo, allow_patterns=WANTED, ignore_patterns=UNWANTED, local_files_only=True)
            if _whole(found) or _whole_mistral(found):
                return found
        except LocalEntryNotFoundError:
            pass
    files = HfApi().list_repo_files(repo)
    ggufs = sorted(f for f in files if f.endswith(".gguf"))
    if quant or (ggufs and "config.json" not in files):
        found = [hf_hub_download(repo, f) for f in gguf_parts(pick_gguf(repo, ggufs, quant))]
        towers = pick_mmproj(ggufs)
        if towers:
            hf_hub_download(repo, towers)
        return found[0]
    # Mistral's own format, for a model that comes in no other.
    native = "params.json" in files and "config.json" not in files
    unwanted = [p for p in UNWANTED if not (native and p == "consolidated*")]
    return snapshot_download(repo, allow_patterns=WANTED, ignore_patterns=unwanted)


def _whole_mistral(folder):
    """The same for a model in Mistral's own format."""
    import json

    names = set(os.listdir(folder))
    if "config.json" in names or not {"params.json", "tekken.json"} <= names:
        return False
    index = os.path.join(folder, "consolidated.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return set(json.load(f)["weight_map"].values()) <= names
    return "consolidated.safetensors" in names


def _whole(folder):
    """Whether a download got to its end: every file of the weights is there."""
    import json

    names = os.listdir(folder)
    if "config.json" not in names or not any(n.startswith(("tokenizer", "tekken")) for n in names):
        return False
    if "model.safetensors.index.json" in names:
        with open(os.path.join(folder, "model.safetensors.index.json")) as f:
            return set(json.load(f)["weight_map"].values()) <= set(names)
    return any(n.endswith(".safetensors") for n in names)


def gguf_parts(file):
    """The files of the model `file` is the first of, itself mostly."""
    split = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", file)
    if not split:
        return [file]
    return [f"{split[1]}-{i:05}-of-{split[2]}.gguf" for i in range(1, int(split[2]) + 1)]


def pick_mmproj(files):
    """The file of a model's towers, for pictures and sound: the f16 one of
    several, which are the same weights."""
    files = [f for f in files if re.search("mmproj", f, re.IGNORECASE)]
    return min(files, key=lambda f: ("F16" not in f.upper(), "BF16" in f.upper(), f), default=None)


def pick_gguf(repo, files, quant):
    """The file of quantization `quant`, or the first usual one; of a model in
    several files the first."""
    files = [f for f in files if not re.search(BESIDE, f, re.IGNORECASE)]
    files = [f for f in files if not re.search(r"-(?!00001)\d{5}-of-\d{5}", f)]
    for want in [quant] if quant else GGUF_FIRST:
        # Q4_K_M must not find IQ4_K_M or Q4_K_M_L.
        fits = [f for f in files if re.search(rf"(?<![A-Za-z0-9]){re.escape(want)}(?![A-Za-z0-9_])", f, re.IGNORECASE)]
        if fits:
            return min(fits, key=len)
    if not quant and len(files) == 1:
        return files[0]
    raise ModelNotFound(f"{repo}: name one of its files, as in {repo}:Q4_K_M: {', '.join(files) or 'it has no .gguf'}")
