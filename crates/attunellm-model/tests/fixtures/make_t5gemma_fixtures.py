"""T5Gemma references: tiny random ones made and run by Hugging Face
transformers (CPU, float32, eager attention).

  tiny_t5gemma/    the first: Gemma 2's layers, an encoder 32 wide and a
                   decoder 48 wide whose layers attend to it apart
  tiny_t5gemma2/   the second: Gemma 3's layers, whose decoder attends to its
                   own text and the encoder's at once
  tiny_t5gemma_ref.safetensors   NAME_states_k, what the encoder makes of
                   prompt k; NAME_logits_k, those at every token of its answer
  tiny_t5gemma_ref.json          the prompts and greedy answers of 24 tokens,
                   and those to a chat of text and to one with a picture, with
                   the five largest log-probabilities of their first token

Both slide over 8 tokens in every other layer, fewer than a prompt and than an
answer.

    python make_t5gemma_fixtures.py   (torch, transformers 5)
"""

import json
import pathlib
import shutil

import torch
import transformers
from PIL import Image
from safetensors.torch import save_file
from sight_common import tokenizer

HERE = pathlib.Path(__file__).parent
VOCAB, NEW = 96, 24
TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{{ '<start_of_turn>' + ('model' if m.role == 'assistant' else m.role) + '\n' }}"
    "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
    "{% if p.type == 'image' %}<start_of_image>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}"
    "{{ '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}")
torch.set_grad_enabled(False)


def init(model, seed):
    torch.manual_seed(seed)
    for name, p in model.named_parameters():
        if "norm" in name:
            torch.nn.init.normal_(p, std=0.3)  # kept as what is added to 1
        else:
            torch.nn.init.normal_(p, std=0.05 if "embed" in name else 0.2)
    return model.float().eval()


def first():
    part = dict(vocab_size=VOCAB, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=8, sliding_window=8,
                max_position_embeddings=128, attn_logit_softcapping=5.0, final_logit_softcapping=3.0,
                attn_implementation="eager")
    config = transformers.T5GemmaConfig(encoder=dict(part, hidden_size=32), decoder=dict(part, hidden_size=48),
                                        vocab_size=VOCAB, attn_implementation="eager")
    return init(transformers.T5GemmaForConditionalGeneration(config), 3)


def second():
    part = dict(vocab_size=VOCAB, hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, query_pre_attn_scalar=8, sliding_window=8,
                max_position_embeddings=128, layer_types=["sliding_attention", "full_attention"] * 2)
    sight = dict(model_type="siglip_vision_model", hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                 num_attention_heads=2, image_size=16, patch_size=4)
    config = transformers.T5Gemma2Config(
        encoder=dict(text_config=part, vision_config=sight, mm_tokens_per_image=4, boi_token_index=91,
                     eoi_token_index=92, image_token_index=90),
        decoder=part, image_token_index=90, eoi_token_index=92, attn_implementation="eager")
    return init(transformers.T5Gemma2ForConditionalGeneration._from_config(config, attn_implementation="eager"), 17)


def chats(out, model):
    """Saves the processor with the model, and what the two make of a chat of
    text and, by the one that sees, of one with a picture."""
    special = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<image_soft_token>": 90, "<start_of_image>": 91,
               "<end_of_image>": 92, "<start_of_turn>": 93, "<end_of_turn>": 94}
    words = tokenizer(special, image_token="<image_soft_token>", boi_token="<start_of_image>",
                      eoi_token="<end_of_image>")
    sees = model.config.model_type == "t5gemma2"
    if sees:
        half = dict(image_mean=[0.5] * 3, image_std=[0.5] * 3)
        processor = transformers.Gemma3Processor(
            transformers.Gemma3ImageProcessor(size=dict(height=16, width=16), **half), words, chat_template=TEMPLATE,
            image_seq_length=4)
    else:
        words.chat_template, processor = TEMPLATE, words
    processor.save_pretrained(out)
    scene = Image.open(HERE.parents[2] / "attunellm-image/tests/fixtures/scene.png").convert("RGB")
    made = {}
    for key in ("text", "picture")[:1 + sees]:
        picture = [dict(type="image")] if key == "picture" else []
        said = [dict(role="user", content=[*picture, dict(type="text", text="what is this")])]
        text = processor.apply_chat_template(said, add_generation_prompt=True, tokenize=False)
        given = dict(images=[[scene]]) if picture else {}
        inputs = processor(text=[text], return_tensors="pt", add_special_tokens=False, **given)
        inputs.pop("token_type_ids", None)
        new = model.generate(**inputs, max_new_tokens=NEW, do_sample=False, eos_token_id=None,
                             decoder_start_token_id=2)[0, 1:].tolist()
        first = model(**inputs, decoder_input_ids=torch.tensor([[2]])).logits[0, 0].log_softmax(-1)
        made[key] = dict(ids=inputs["input_ids"][0].tolist(), answer=new, first=first.sort(descending=True)[0][:5].tolist(),
                         text=words.decode(new, skip_special_tokens=True))
    return made


def main():
    prompts = [[2, 17, 42, 9], [2] + [(7 * i + 3) % 84 + 3 for i in range(30)], [2, 63, 30, 11, 77, 24, 58, 13, 82, 40, 5]]
    made, ref = {}, {"versions": {m.__name__: m.__version__ for m in (torch, transformers)}, "prompts": prompts}
    for name, model in [("t5gemma", first()), ("t5gemma2", second())]:
        out = HERE / f"tiny_{name}"
        shutil.rmtree(out, ignore_errors=True)
        model.save_pretrained(out)
        answers = []
        for k, prompt in enumerate(prompts):
            ids = torch.tensor([prompt])
            new = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=NEW, do_sample=False,
                                 eos_token_id=None, decoder_start_token_id=2)[0]
            assert new[0] == 2
            whole = model(input_ids=ids, decoder_input_ids=new[None, :-1])
            made[f"{name}_states_{k}"] = whole.encoder_last_hidden_state[0]
            made[f"{name}_logits_{k}"] = whole.logits[0]
            # The cache and the whole text at once agree.
            assert whole.logits[0].argmax(-1).tolist() == new[1:].tolist(), (name, k)
            answers.append(new[1:].tolist())
        ref[name] = answers
        ref[name + "_chats"] = chats(out, model)
        print(name, [f"{f.name} {f.stat().st_size}" for f in sorted(out.iterdir())], [len(set(a)) for a in answers])
    save_file({k: v.contiguous().clone() for k, v in made.items()}, HERE / "tiny_t5gemma_ref.safetensors")
    (HERE / "tiny_t5gemma_ref.json").write_text(json.dumps(ref, indent=1))


main()
