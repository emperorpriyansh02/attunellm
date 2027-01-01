"""A tiny EmbeddingGemma: a random Gemma3TextModel whose tokens see later ones
too, in a folder that sentence-transformers itself saved.

  tiny_embeddinggemma/       6 layers, of which five of six see 4 tokens on each
                             side (`sliding_window` 8) and the last all of the
                             text; mean pooling, two layers after it by way of
                             96 values, normalized; prompts for "query" and
                             "document"; tiny_bert's tokenizer
  tiny_embeddinggemma_ref.safetensors / .json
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
OUT = HERE / "tiny_embeddinggemma"
torch.set_grad_enabled(False)

INPUTS = [[2], [2, 17, 42, 9, 3], [2] + [(7 * i + 5) % 90 + 5 for i in range(30)] + [3]]
TEXTS = ["the cat sat", "a big red dog ran over the old road by the river at night",
         "moon", "she eats warm food and drinks cold water in the small house near the sea , is it good"]


def main():
    config = transformers.Gemma3TextConfig(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, query_pre_attn_scalar=32, sliding_window=8, max_position_embeddings=64,
        rms_norm_eps=1e-6, hidden_activation="gelu_pytorch_tanh", use_bidirectional_attention=True,
        final_logit_softcapping=None, attn_logit_softcapping=None, bos_token_id=2, eos_token_id=3, pad_token_id=0)
    model = transformers.Gemma3TextModel(config)
    torch.manual_seed(7)
    for name, p in model.named_parameters():
        torch.nn.init.normal_(p, mean=0.0, std=0.3 if "norm" in name else 0.05 if "embed" in name else 0.2)
    model = model.float().eval()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_file=str(HERE / "tiny_bert" / "tokenizer.json"), pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]", model_max_length=64)
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        tokenizer.save_pretrained(d)
        whole = models.Transformer(d, model_kwargs={"attn_implementation": "eager"})
        identity = torch.nn.Identity()
        wide = models.Dense(64, 96, bias=False, activation_function=identity)
        back = models.Dense(96, 64, bias=False, activation_function=identity)
        for layer in (wide, back):
            torch.nn.init.normal_(layer.linear.weight, std=0.1)
        st = SentenceTransformer(
            modules=[whole, models.Pooling(64, pooling_mode="mean"), wide, back, models.Normalize()], device="cpu",
            prompts={"query": "the cat ran : ", "document": "a good food : "})
        shutil.rmtree(OUT, ignore_errors=True)
        st.save(str(OUT), create_model_card=False)
        st = SentenceTransformer(str(OUT), device="cpu", model_kwargs={"attn_implementation": "eager"})
    inner = st[0].auto_model if hasattr(st[0], "auto_model") else st[0].model
    out = {f"hidden_{i}": inner(input_ids=torch.tensor([ids])).last_hidden_state[0] for i, ids in enumerate(INPUTS)}
    out["plain"] = st.encode(TEXTS, convert_to_tensor=True)
    out["query"] = st.encode(TEXTS, prompt_name="query", convert_to_tensor=True)
    save_file({k: v.float().contiguous().clone() for k, v in out.items()}, HERE / "tiny_embeddinggemma_ref.safetensors")
    versions = {m.__name__: m.__version__ for m in (torch, transformers, sentence_transformers)}
    with open(HERE / "tiny_embeddinggemma_ref.json", "w") as f:
        json.dump({"versions": versions, "inputs": INPUTS, "texts": TEXTS}, f, indent=1)
    # What seeing only the earlier tokens would change.
    inner.config.use_bidirectional_attention = False
    causal = inner(input_ids=torch.tensor([INPUTS[2]])).last_hidden_state[0]
    print("apart from a causal model:", (causal - out["hidden_2"]).abs().max().item())
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            print(f.relative_to(OUT), f.stat().st_size)


main()
