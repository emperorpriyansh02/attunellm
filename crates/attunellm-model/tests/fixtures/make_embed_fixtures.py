"""Slice 14 references: tiny random embedding models made and run by their
own code (CPU, float32), saved next to this script.

  tiny_bert/     BertModel (absolute positions, post-norm, GELU, biases)
  tiny_xlmr/     XLMRobertaModel (as tiny_bert, positions from 2: bge-m3, E5)
  tiny_nomic/    NomicBertModel (rotary, SwiGLU, no biases: nomic-embed-text),
                 from Nomic's modeling_hf_nomic_bert.py (contrastors)
  tiny_embed_ref.safetensors   every model's last hidden states, input by
                               input, and tiny_qwen3's (a decoder embedder);
                               and sentence-transformers' vectors of TEXTS
                               for tiny_bert (st_bert), which also gets a
                               WordPiece tokenizer and sentence-transformers'
                               files (mean pooling, normalized)
  tiny_embed_ref.json          the inputs and versions

Run with any Python that has torch, transformers, safetensors and einops,
with a folder holding contrastors' models/huggingface files as `nomic_hf`:
    PYTHONPATH=/path/with/nomic_hf python make_embed_fixtures.py
"""

import json
import os

import numpy as np
import torch
import transformers
from safetensors.numpy import save_file
from transformers import BertConfig, BertModel, Qwen3Model, XLMRobertaConfig, XLMRobertaModel

from nomic_hf.configuration_hf_nomic_bert import NomicBertConfig
from nomic_hf.modeling_hf_nomic_bert import NomicBertModel

# transformers 5 dropped get_extended_attention_mask, which Nomic's code calls;
# for one unpadded sequence the mask is no mask at all.
if not hasattr(NomicBertModel, "get_extended_attention_mask"):
    NomicBertModel.get_extended_attention_mask = lambda self, mask, shape: None

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_grad_enabled(False)
versions = {"torch": torch.__version__, "transformers": transformers.__version__}

# Inputs of 1, 5 and 9 tokens; each starts with 2 (a CLS-like id) and ends with 3.
INPUTS = [[2], [2, 17, 42, 9, 3], [2, 5, 63, 30, 11, 77, 24, 58, 3]]

def init(model):
    torch.manual_seed(0)
    for name, p in model.named_parameters():
        if ("LayerNorm" in name or "norm" in name or "emb_ln" in name) and name.endswith("weight"):
            torch.nn.init.normal_(p, mean=1.0, std=0.1)
        elif name.endswith("bias"):
            torch.nn.init.normal_(p, mean=0.0, std=0.1)
        else:
            torch.nn.init.normal_(p, mean=0.0, std=0.3)
    return model.float().eval()

common = dict(vocab_size=96, hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
              intermediate_size=128, hidden_act="gelu", layer_norm_eps=1e-12,
              hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
models = {
    "bert": init(BertModel(BertConfig(max_position_embeddings=64, type_vocab_size=2, **common),
                           add_pooling_layer=False)),
    "xlmr": init(XLMRobertaModel(XLMRobertaConfig(max_position_embeddings=66, type_vocab_size=1,
                                                  pad_token_id=1, **common), add_pooling_layer=False)),
    "nomic": init(NomicBertModel(NomicBertConfig(
        vocab_size=96, n_embd=64, n_head=2, n_layer=2, n_inner=256, n_positions=64,
        activation_function="swiglu", rotary_emb_fraction=1.0, rotary_emb_base=1000,
        qkv_proj_bias=False, mlp_fc1_bias=False, mlp_fc2_bias=False, prenorm=False,
        type_vocab_size=2, layer_norm_epsilon=1e-12, causal=False, use_flash_attn=False,
        fused_bias_fc=False, fused_dropout_add_ln=False, resid_pdrop=0.0, embd_pdrop=0.0,
        attn_pdrop=0.0), add_pooling_layer=False)),
}
for m in models.values():
    m.config._attn_implementation = "eager"

out = {}
for name, model in models.items():
    model.save_pretrained(os.path.join(HERE, f"tiny_{name}"), safe_serialization=True)
    for i, ids in enumerate(INPUTS):
        t = torch.tensor([ids])
        out[f"{name}_{i}"] = model(input_ids=t).last_hidden_state[0].numpy().astype(np.float32)
    print(name, [n for n, _ in model.named_parameters()][:6])

# A decoder embedder: tiny_qwen3 as a Qwen3Model (final norm included).
qwen = Qwen3Model.from_pretrained(os.path.join(HERE, "tiny_qwen3"), dtype=torch.float32,
                                  attn_implementation="eager").eval()
for i, ids in enumerate(INPUTS):
    out[f"qwen3_{i}"] = qwen(input_ids=torch.tensor([ids])).last_hidden_state[0].numpy().astype(np.float32)

# tiny_bert as a sentence-transformers model: a WordPiece tokenizer whose
# [CLS] and [SEP] are 2 and 3, mean pooling, normalized.
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
import sentence_transformers
from sentence_transformers import SentenceTransformer

WORDS = ("the a cat dog sat ran on in mat park sun moon red blue big small happy sad "
         "fast slow eats drinks water milk food tree house car road city river sea sky "
         "bird fish runs jumps over under near far light dark warm cold day night good "
         "bad old new one two three four five six seven eight nine ten is was and or "
         "but with from to of for by at it this that he she they we you i my your").split()
vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS)}
assert len(vocab) <= 96
tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
tok.normalizer = normalizers.BertNormalizer(lowercase=True)
tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
tok.post_processor = processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))
bert_dir = os.path.join(HERE, "tiny_bert")
tok.save(os.path.join(bert_dir, "tokenizer.json"))
with open(os.path.join(bert_dir, "tokenizer_config.json"), "w") as f:
    json.dump({"tokenizer_class": "BertTokenizerFast", "cls_token": "[CLS]", "sep_token": "[SEP]",
               "pad_token": "[PAD]", "unk_token": "[UNK]", "mask_token": "[MASK]",
               "do_lower_case": True, "model_max_length": 64}, f, indent=1)
with open(os.path.join(bert_dir, "modules.json"), "w") as f:
    json.dump([{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
               {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
               {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}],
              f, indent=1)
os.makedirs(os.path.join(bert_dir, "1_Pooling"), exist_ok=True)
with open(os.path.join(bert_dir, "1_Pooling", "config.json"), "w") as f:
    json.dump({"word_embedding_dimension": 64, "pooling_mode_cls_token": False,
               "pooling_mode_mean_tokens": True, "pooling_mode_max_tokens": False,
               "pooling_mode_mean_sqrt_len_tokens": False, "pooling_mode_weightedmean_tokens": False,
               "pooling_mode_lasttoken": False, "include_prompt": True}, f, indent=1)
with open(os.path.join(bert_dir, "sentence_bert_config.json"), "w") as f:
    json.dump({"max_seq_length": 32, "do_lower_case": False}, f, indent=1)
TEXTS = ["The cat sat on the mat.", "A happy dog runs in the park", "cold water",
         "The big red car was fast and the small blue car was slow"]
st = SentenceTransformer(bert_dir, device="cpu")
out["st_bert"] = st.encode(TEXTS, convert_to_numpy=True, normalize_embeddings=False).astype(np.float32)
versions["sentence_transformers"] = sentence_transformers.__version__
ids = [tok.encode(t).ids for t in TEXTS]

save_file(out, os.path.join(HERE, "tiny_embed_ref.safetensors"))
with open(os.path.join(HERE, "tiny_embed_ref.json"), "w") as f:
    json.dump({"versions": versions, "inputs": INPUTS, "texts": TEXTS, "text_ids": ids}, f, indent=1)
print({k: v.shape for k, v in out.items()})
