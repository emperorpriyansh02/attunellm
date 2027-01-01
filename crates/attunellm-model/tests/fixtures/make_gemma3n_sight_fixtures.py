"""A tiny Gemma 3n that sees and hears: what transformers and timm make of
pictures, sound and prompts, for `tests/gemma_vision.rs` (sight_common.py says
what is written).

    python make_gemma3n_sight_fixtures.py   (torch, transformers, timm)

  gemma3n_sight  a MobileNetV5 of four stages with every kind of block the real
                 one has, over pictures of 96 x 96 pixels (4 tokens), and an
                 audio tower of two layers (20 tokens a clip, filled up)

A picture's or clip's rows end with that of the token that closes it, whose
embedding is the tower's too. `picture` and `sound` in ref.json are what
transformers' processor and model make of chats with a file of
attunellm-image's and attunellm-audio's fixtures; the clip is cut to a multiple
of 128 samples, as the processor fills up others with zeros in front and then
hides the first token.
"""

import pathlib
import wave

import numpy as np
import timm.models.mobilenetv5 as mobilenet
import torch
import transformers
from PIL import Image
from sight_common import chat, patches, save, tokenizer

HERE = pathlib.Path(__file__).parent
CRATES = HERE.parents[2]
SIDE, TOKENS, CLIP = 96, 4, 20
WORDS, EXTRA = 96, 8
BOI, BOA = 91, 88
EOI, IMAGE = WORDS, WORDS + 1
EOA, SOUND = WORDS + EXTRA, WORDS + EXTRA + 1
torch.set_grad_enabled(False)

STAGES = [
    ["er_r1_k3_s2_e4_c16", "er_r1_k3_s1_e4_c16"],
    ["uir_r1_a3_k5_s2_e6_c16", "uir_r1_a5_k0_s1_e4_c16"],
    ["uir_r1_a5_k5_s2_e6_c24", "uir_r1_a0_k0_s1_e1_c24", "mqa_r1_k3_h3_v2_s1_d8_c24", "uir_r1_a0_k0_s1_e2_c24"],
    ["uir_r1_a5_k5_s2_e6_c32", "mqa_r1_k3_h4_s1_d16_c32", "uir_r1_a0_k0_s1_e2_c32"],
]
real_arch, real_fusion = mobilenet.decode_arch_def, mobilenet.MobileNetV5MultiScaleFusionAdapter
mobilenet.decode_arch_def = lambda arch, **how: real_arch(STAGES, **how)
mobilenet.MobileNetV5MultiScaleFusionAdapter = lambda **how: real_fusion(**{**how, "out_chs": 40})

TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}{{ 'user' if m.role != 'assistant' else 'model' }}{{ '\n' }}"
    "{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
    "{% if p.type == 'image' %}<image_soft_token>{% elif p.type == 'audio' %}<audio_soft_token>"
    "{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{{ '\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ 'model\n' }}{% endif %}")


def build():
    layers = ["sliding_attention", "sliding_attention", "full_attention"] * 2
    vocab = WORDS + 2 * EXTRA
    text = dict(vocab_size=vocab, vocab_size_per_layer_input=WORDS, hidden_size=48, num_hidden_layers=6,
                intermediate_size=[64] * 6, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                hidden_size_per_layer_input=16, laurel_rank=8, layer_types=layers, num_kv_shared_layers=2,
                activation_sparsity_pattern=[0.95] * 3 + [0.0] * 3, sliding_window=8, max_position_embeddings=128,
                final_logit_softcapping=30.0, rms_norm_eps=1e-6, altup_num_inputs=4, bos_token_id=2, eos_token_id=1,
                pad_token_id=0, tie_word_embeddings=True)
    vision = dict(architecture="mobilenetv5_300m_enc", image_size=SIDE, hidden_size=40, vocab_size=EXTRA, vocab_offset=WORDS,
                  do_pooling=False, model_args=dict(stem_size=8, msfa_output_resolution=2))
    audio = dict(hidden_size=32, conf_num_hidden_layers=2, conf_num_attention_heads=2, vocab_size=EXTRA,
                 vocab_offset=WORDS + EXTRA, sscp_conv_channel_size=[8, 4])
    config = transformers.Gemma3nConfig(
        text_config=text, vision_config=vision, audio_config=audio, audio_soft_tokens_per_image=CLIP,
        vision_soft_tokens_per_image=TOKENS, boi_token_id=BOI, eoi_token_id=EOI, image_token_id=IMAGE,
        boa_token_id=BOA, eoa_token_id=EOA, audio_token_id=SOUND, attn_implementation="eager")
    model = transformers.Gemma3nForConditionalGeneration(config)
    torch.manual_seed(4)
    for name, p in model.named_parameters():
        ones = "norm" in name or ".bn" in name
        if ones or name.endswith("gamma"):
            torch.nn.init.normal_(p, 1.0 if ones else 0.5, 0.2)
        elif "correct_output_scale" in name:
            torch.nn.init.normal_(p, 0.5, 0.3)
        elif "coefs" in name or "modality_router" in name:
            torch.nn.init.normal_(p, std=0.5)
        elif p.ndim == 4:  # a convolution: about what its inputs vary by
            torch.nn.init.normal_(p, std=(p.shape[1] * p.shape[2] * p.shape[3]) ** -0.5)
        else:
            torch.nn.init.normal_(p, std=0.05 if "embed_tokens" in name else 0.2)
    # Never an answer, as it is not for the real one.
    model.get_input_embeddings().weight[WORDS:] = 0.0
    return model.float().eval()


def main():
    model = build()
    inner = model.model
    torch.manual_seed(5)
    end = {"picture": inner.embed_vision(torch.tensor([[EOI]]))[0], "sound": inner.embed_audio(torch.tensor([[EOA]]))[0]}
    fill = inner.embed_audio(torch.tensor([[model.config.text_config.vocab_size - 1]]))[0]
    pieces = []
    for k in range(2):
        pixels = torch.rand(3, SIDE, SIDE)
        rows = inner.get_image_features(pixels[None]).pooler_output[0]
        pieces.append(dict(picture=[SIDE, SIDE], features=patches(pixels, 1), rows=torch.cat([rows, end["picture"]]),
                           given=dict(pixel_values=pixels[None])))
    for n in (26, 41, 151):
        frames = torch.randn(n, 128)
        heard = torch.ones(1, n, dtype=torch.bool)
        rows = inner.get_audio_features(frames[None], ~heard).pooler_output[0]
        rows = torch.cat([rows, fill.expand(CLIP - len(rows), -1), end["sound"]])
        pieces.append(dict(sound=True, features=frames, rows=rows,
                           given=dict(input_features=frames[None], input_features_mask=heard)))

    def inputs(_, of):
        given = {}
        for k in of:
            given.update(pieces[k]["given"])
        return given

    picture, sound = [BOI, *[IMAGE] * TOKENS, EOI], [BOA, *[SOUND] * CLIP, EOA]
    prompts = [([2, 7, 8, *picture, 9, 10, 11], [0]),
               ([2, *picture, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], [1]),
               ([2, 7, *sound, 9, 10, 11], [2]),
               ([2, *picture, 40, *sound, 41, 42], [0, 4]),
               ([2, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40], [])]
    save(HERE, "gemma3n_sight", model, dict(image=IMAGE, sound=SOUND), pieces, prompts, inputs)

    special = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<start_of_image>": BOI, "<start_of_audio>": BOA,
               "<end_of_image>": EOI, "<image_soft_token>": IMAGE, "<end_of_audio>": EOA, "<audio_soft_token>": SOUND}
    words = tokenizer(special, image_token="<image_soft_token>", boi_token="<start_of_image>",
                      eoi_token="<end_of_image>", audio_token="<audio_soft_token>", boa_token="<start_of_audio>",
                      eoa_token="<end_of_audio>")
    square = dict(size=dict(height=SIDE, width=SIDE), resample=2, do_normalize=False)
    processor = transformers.Gemma3nProcessor(
        transformers.Gemma3nAudioFeatureExtractor(padding_side="left"), transformers.SiglipImageProcessor(**square),
        words, chat_template=TEMPLATE, audio_seq_length=CLIP, image_seq_length=TOKENS)
    with wave.open(str(CRATES / "attunellm-audio/tests/fixtures/speech.wav")) as w:
        clip = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    clip = clip[:len(clip) // 128 * 128]
    scene = Image.open(CRATES / "attunellm-image/tests/fixtures/scene.png").convert("RGB")
    for key, part, given in [("picture", "image", dict(images=[[scene]])), ("sound", "audio", dict(audio=[clip]))]:
        said = [dict(role="user", content=[dict(type=part), dict(type="text", text="what is this")])]
        text = processor.apply_chat_template(said, add_generation_prompt=True)
        inputs = processor(text=[text], return_tensors="pt", **given)
        inputs.pop("token_type_ids", None)
        chat(HERE, "gemma3n_sight", model, processor, inputs, key)


main()
