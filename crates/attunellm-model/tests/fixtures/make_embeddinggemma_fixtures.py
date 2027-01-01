"""A tiny EmbeddingGemma: a random Gemma3TextModel whose tokens see later ones
too, in a folder that sentence-transformers itself saved; and a tiny
EmbeddingGemma 2 in a folder like Google's.

  tiny_embeddinggemma/       6 layers, of which five of six see 4 tokens on each
                             side (`sliding_window` 8) and the last all of the
                             text; mean pooling, two layers after it by way of
                             96 values, normalized; prompts for "query" and
                             "document"; tiny_bert's tokenizer
  tiny_embeddinggemma2/      the language model of an EmbeddingGemma 2 beside
                             no towers: full layers with one key head of 64,
                             sliding ones with two of 32 that see 4 tokens on
                             each side, per-layer inputs of 16 from the
                             embeddings alone, vectors of 48 values.
                             sentence-transformers opens such a folder with the
                             towers' processors only, so its steps (the mean,
                             scaled to length 1) are done here
  tiny_embeddinggemma*_ref.safetensors / .json
                             the last hidden states of inputs shorter and much
                             longer than the window, and
                             SentenceTransformer.encode's vectors of TEXTS,
                             without a prompt and with "query"

    python make_embeddinggemma_fixtures.py   (torch, transformers 5,
                                              sentence-transformers 6)
"""

import json
import shutil
import tempfile
from pathlib import Path

import sentence_transformers
import torch
import transformers
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer, models

HERE = Path(__file__).resolve().parent
torch.set_grad_enabled(False)

INPUTS = [[2], [2, 17, 42, 9, 3], [2] + [(7 * i + 5) % 90 + 5 for i in range(30)] + [3]]
TEXTS = ["the cat sat", "a big red dog ran over the old road by the river at night",
         "moon", "she eats warm food and drinks cold water in the small house near the sea , is it good"]


def init(model, seed, centre):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        torch.nn.init.normal_(p, mean=centre if "norm" in name else 0.0,
                              std=0.3 if "norm" in name else 0.05 if "embed_tokens" in name else 0.2)
    return model.float().eval()


PROMPTS = {"query": "the cat ran : ", "document": "a good food : "}
tokenizer = transformers.PreTrainedTokenizerFast(
    tokenizer_file=str(HERE / "tiny_bert" / "tokenizer.json"), pad_token="[PAD]", unk_token="[UNK]",
    cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]", model_max_length=64)


def save(name, model, encode):
    """What `model` and `encode(texts, prompt)` give, beside the folder."""
    out = HERE / name
    made = {f"hidden_{i}": model(input_ids=torch.tensor([ids])).last_hidden_state[0] for i, ids in enumerate(INPUTS)}
    made["plain"], made["query"] = encode(None), encode("query")
    save_file({k: v.float().contiguous().clone() for k, v in made.items()}, HERE / f"{name}_ref.safetensors")
    versions = {m.__name__: m.__version__ for m in (torch, transformers, sentence_transformers)}
    with open(HERE / f"{name}_ref.json", "w") as f:
        json.dump({"versions": versions, "inputs": INPUTS, "texts": TEXTS}, f, indent=1)
    print(name, sorted(f"{f.relative_to(out)} {f.stat().st_size}" for f in out.rglob("*") if f.is_file()))


def like_google_s(name, model):
    out = HERE / name
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    library = "sentence_transformers."
    files = {
        "modules.json": [
            {"idx": 0, "name": "0", "path": "", "type": library + "base.modules.transformer.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling",
             "type": library + "sentence_transformer.modules.pooling.Pooling"},
            {"idx": 2, "name": "2", "path": "2_Normalize", "type": library + "base.modules.normalize.Normalize"}],
        "1_Pooling/config.json": {"embedding_dimension": 48, "pooling_mode": "mean", "include_prompt": True},
        "config_sentence_transformers.json": {"default_prompt_name": None, "prompts": PROMPTS},
    }
    for path, value in files.items():
        (out / path).parent.mkdir(exist_ok=True)
        (out / path).write_text(json.dumps(value, indent=1) + "\n")

    def encode(prompt):
        vectors = []
        for text in TEXTS:
            ids = tokenizer(PROMPTS.get(prompt, "") + text)["input_ids"]
            mean = model(input_ids=torch.tensor([ids])).last_hidden_state[0].mean(0)
            vectors.append(mean / mean.norm())
        return torch.stack(vectors)

    save(name, model, encode)


def by_the_library(name, model, dim, layers):
    out = HERE / name
    eager = {"attn_implementation": "eager"}
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        tokenizer.save_pretrained(d)
        st = SentenceTransformer(
            modules=[models.Transformer(d, model_kwargs=eager), models.Pooling(dim, pooling_mode="mean"), *layers,
                     models.Normalize()], device="cpu",
            prompts=PROMPTS)
        shutil.rmtree(out, ignore_errors=True)
        st.save(str(out), create_model_card=False)
    st = SentenceTransformer(str(out), device="cpu", model_kwargs=eager)
    save(name, st[0].model, lambda prompt: st.encode(TEXTS, prompt_name=prompt, convert_to_tensor=True))


def main():
    shared = dict(vocab_size=96, hidden_size=64, intermediate_size=128, num_attention_heads=2, head_dim=32,
                  max_position_embeddings=64, rms_norm_eps=1e-6, hidden_activation="gelu_pytorch_tanh",
                  bos_token_id=2, eos_token_id=3, pad_token_id=0)
    first = init(transformers.Gemma3TextModel(transformers.Gemma3TextConfig(
        **shared, num_hidden_layers=6, num_key_value_heads=1, query_pre_attn_scalar=32, sliding_window=8,
        use_bidirectional_attention=True, final_logit_softcapping=None, attn_logit_softcapping=None)), 7, 0.0)
    identity = torch.nn.Identity()
    layers = [models.Dense(a, b, bias=False, activation_function=identity) for a, b in ((64, 96), (96, 64))]
    for layer in layers:
        torch.nn.init.normal_(layer.linear.weight, std=0.1)
    by_the_library("tiny_embeddinggemma", first, 64, layers)

    text = dict(shared, num_hidden_layers=6, num_key_value_heads=2, sliding_window=4, sliding_window_pattern=3,
                global_head_dim=64, num_global_key_value_heads=1, hidden_size_per_layer_input=16, embedding_dim=48)
    config = transformers.EmbeddingGemma2Config(text_config=text, vision_config=None, audio_config=None)
    second = init(transformers.EmbeddingGemma2Model(config), 8, 1.0)
    for i, layer in enumerate(second.language_model.layers):
        layer.layer_scalar.fill_(0.6 + 0.15 * i)
    second.set_attn_implementation("eager")
    like_google_s("tiny_embeddinggemma2", second)


main()
