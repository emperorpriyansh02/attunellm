"""Two tokenizer-only GGUF files with a tiny SentencePiece BPE model, and
what the sentencepiece library makes of some texts:

    pip install gguf sentencepiece && python make_spm_gguf_fixtures.py

spm.gguf puts a space before the first word (Llama 2, Mistral);
spm_plain.gguf does not, and has a turn's end its metadata does not name as
an end of sequence (Gemma 2). Scores and no merges, as llama.cpp writes them.

No text starts with a space: sentencepiece puts its own before that one,
transformers does not, and AttuneLLM does as transformers.
"""

import io
import json
import pathlib

import gguf
import sentencepiece as spm

HERE = pathlib.Path(__file__).parent
OUT = HERE / "tiny_gguf"
TEXTS = [
    "the cat sat on the other mat",
    "then  there   they were",
    "words\nand\tmore words, more thoughts!",
    "भारत café 🙂",
    "",
    "a",
]


def write(name, space_first):
    corpus = (HERE / "make_gguf_fixtures.py").read_text().splitlines() + [
        "the cat sat on the other mat and then there they were with more words and thoughts",
    ] * 20
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus),
        model_writer=model,
        model_type="bpe",
        vocab_size=420,
        byte_fallback=True,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        add_dummy_prefix=space_first,
        control_symbols=["<end_of_turn>"],
        num_threads=1,
        minloglevel=2,
    )
    sp = spm.SentencePieceProcessor(model_proto=model.getvalue())
    tokens, scores, types = [], [], []
    for i in range(sp.get_piece_size()):
        tokens.append(sp.id_to_piece(i))
        scores.append(sp.get_score(i))
        types.append(2 if sp.is_unknown(i) else 3 if sp.is_control(i) else 6 if sp.is_byte(i) else 1)
    w = gguf.GGUFWriter(OUT / f"{name}.gguf", "llama")
    w.add_context_length(64)
    w.add_embedding_length(32)
    w.add_feed_forward_length(64)
    w.add_block_count(1)
    w.add_head_count(4)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model("llama")
    w.add_tokenizer_pre("default")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_bos_token_id(sp.bos_id())
    w.add_eos_token_id(sp.eos_id())
    w.add_add_bos_token(True)
    if not space_first:
        w.add_add_space_prefix(False)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return {
        "end_of_turn": sp.piece_to_id("<end_of_turn>"),
        "eos": sp.eos_id(),
        "texts": [{"text": t, "ids": [sp.bos_id()] + sp.encode(t)} for t in TEXTS],
    }


(OUT / "spm_ref.json").write_text(
    json.dumps({"spm": write("spm", True), "spm_plain": write("spm_plain", False)}, ensure_ascii=False, indent=1) + "\n"
)
