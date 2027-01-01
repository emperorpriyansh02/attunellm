"""What the makers of fixtures of models that see and hear share.

Written by `save`:
  tiny_NAME/                 config.json and model.safetensors
  tiny_NAME_ref.safetensors  of each picture or clip k: piece_k, the rows its
                             tower reads, and rows_k, what it makes of them;
                             of each prompt i: logits_i, those after it
  tiny_NAME_ref.json         the pieces' shapes, the prompts with the pieces
                             they hold, greedy answers of 8 tokens
"""

import json
import shutil

import torch
import transformers
from safetensors.torch import save_file


def patches(pixels, side):
    """[3, h, w] as a row for each patch, row by row: its pixels row by row,
    each one's colours together."""
    c, h, w = pixels.shape
    x = pixels.reshape(c, h // side, side, w // side, side)
    return x.permute(1, 3, 2, 4, 0).reshape(-1, side * side * c)


def save(here, name, model, tokens, pieces, prompts, inputs, **how):
    """`tokens`: the ids that stand for a picture's or clip's; `pieces`: each a
    dict with `picture` ([wide, high]) or `sound` (True), `features` and
    `rows`; `prompts`: ids, and the pieces in them; `inputs(ids, pieces)`: what
    the model takes besides the ids; `how`: settings of `generate`."""
    out = here / f"tiny_{name}"
    shutil.rmtree(out, ignore_errors=True)
    model.save_pretrained(out)
    (out / "generation_config.json").unlink(missing_ok=True)
    made, answers = {}, []
    for k, p in enumerate(pieces):
        made[f"piece_{k}"], made[f"rows_{k}"] = p["features"], p["rows"]
    for i, (ids, of) in enumerate(prompts):
        ids = torch.tensor([ids])
        more = dict(input_ids=ids, attention_mask=torch.ones_like(ids), **inputs(ids, of))
        new = model.generate(**more, max_new_tokens=8, do_sample=False, eos_token_id=None, output_logits=True,
                             return_dict_in_generate=True, **how)
        made[f"logits_{i}"] = new.logits[0][0]
        answers.append(new.sequences[0, ids.shape[1]:].tolist())
    save_file({k: v.float().contiguous().clone() for k, v in made.items()}, here / f"tiny_{name}_ref.safetensors")
    shapes = [{k: v for k, v in p.items() if k in ("picture", "sound")} for p in pieces]
    with open(here / f"tiny_{name}_ref.json", "w") as f:
        json.dump({"versions": {m.__name__: m.__version__ for m in (torch, transformers)}, "tokens": tokens,
                   "pieces": shapes, "prompts": [{"ids": ids, "pieces": of} for ids, of in prompts],
                   "answers": answers}, f, indent=1)
    print(name, [f"{f.name} {f.stat().st_size}" for f in sorted(out.iterdir())], answers)
