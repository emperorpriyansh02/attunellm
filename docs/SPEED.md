# How the speeds were measured

The [README](../README.md#speed) compares AttuneLLM with vLLM, SGLang and Ollama. This page explains the comparison with speculative decoding: what each engine was set to, every number, and where the others are ahead.

## Two ways to guess

With speculative decoding an engine guesses the next few tokens, and the model checks them all in one step. Right guesses save steps; wrong ones are thrown away. There are two ways to guess:

- **From the text:** the tokens that followed the same words earlier. This is best where an answer repeats its prompt, as edited code does. vLLM calls it `ngram`, SGLang `NGRAM`.
- **With an EAGLE-3 model:** a small model trained for the large one. It can guess new text too.

**AttuneLLM uses both at once when you give it `--draft-model`.** It takes the EAGLE-3 model's guess where the text offers none that is as likely to be right. vLLM and SGLang ran with one of the two at a time. So setting AttuneLLM against their EAGLE-3 runs alone would compare two ways of guessing with one. The README sets it against the faster of their two runs.

## Settings

| Engine | Guesses | The most tokens in a guess | Options |
| --- | --- | --- | --- |
| AttuneLLM | both | 5 with EAGLE-3, 16 from the text | `--draft-model HEAD` |
| AttuneLLM | from the text | 16 | `--draft-tokens 16` |
| vLLM 0.36.0 | EAGLE-3 | 5 | `--speculative-config '{"method":"eagle3","model":"HEAD","num_speculative_tokens":5}'` |
| vLLM 0.36.0 | from the text | 16 | `--speculative-config '{"method":"ngram","num_speculative_tokens":16,"prompt_lookup_min":2,"prompt_lookup_max":5}'` |
| SGLang 1.0.1 | EAGLE-3 | 3, SGLang's default for this model | `--speculative-algorithm EAGLE3 --speculative-draft-model-path HEAD` |
| SGLang 1.0.1 | from the text | 12, SGLang's default | `--speculative-algorithm NGRAM` |

AttuneLLM's numbers are upper limits: it guesses fewer tokens, or none, when more are not worth their time.

**Two of SGLang's defaults held it back here, and we left them as they were.** It guessed 3 tokens with EAGLE-3 where the others had up to 5. And with guessing it answers at most 48 requests at a time unless `--max-running-requests` says otherwise, so with 64 users some had to wait. The next test gives every engine 5 tokens and room for all 64, and times AttuneLLM with the EAGLE-3 model alone. Its numbers will replace these.

The same for all:

- **Machine:** one NVIDIA L4 (24 GB), one server at a time, 29 December 2026.
- **Model:** Qwen3-4B-Instruct-2507, not quantized, with room for 2,048 tokens a chat. `HEAD` is [taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3](https://huggingface.co/taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3).
- **Tasks:** [`tools/draft_bench.py`](../tools/draft_bench.py), five kinds of task, greedy, every request about other names and numbers.

AttuneLLM was built from commit 092c67b, two days before 0.1.0. Two later changes to how it weighs its guesses are in 0.1.0 and have not been timed against the others.

## Every number

Tokens per second, all users together. The fastest in each row is bold:

| Users | Task | AttuneLLM, both | AttuneLLM, text | vLLM, EAGLE-3 | vLLM, text | SGLang, EAGLE-3 | SGLang, text | AttuneLLM, no guessing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | edit code or text | 152.6 | **157.9** | 86.1 | 143.6 | 72.1 | 143.6 | 30.7 |
| 1 | quote a document | **73.6** | 54.1 | 72.0 | 52.2 | 63.9 | 61.8 | 30.6 |
| 1 | take data out of a text | **73.8** | 54.9 | 73.7 | 49.5 | 64.8 | 61.9 | 30.7 |
| 1 | chat | **41.2** | 32.0 | 41.0 | 28.5 | **41.2** | 31.6 | 30.8 |
| 1 | maths | **65.3** | 41.0 | 64.0 | 36.6 | 58.9 | 44.0 | 30.8 |
| 8 | edit code or text | 822.0 | 880.9 | 456.0 | 628.1 | 404.1 | **953.1** | 194.1 |
| 8 | quote a document | 299.0 | 248.9 | 268.8 | 189.6 | 262.0 | **315.6** | 115.9 |
| 8 | take data out of a text | 401.1 | 323.1 | 362.3 | 236.4 | 345.8 | **420.4** | 184.6 |
| 8 | chat | 255.3 | 227.4 | 254.6 | 163.5 | **261.2** | 204.7 | 227.7 |
| 8 | maths | 315.0 | 222.0 | **321.8** | 181.1 | 285.9 | 268.2 | 153.5 |
| 64 | edit code or text | 1,549.9 | **1,668.5** | 1,388.9 | 1,178.6 | 1,225.4 | 1,513.5 | 942.5 |
| 64 | quote a document | 900.5 | 841.8 | 927.3 | 426.8 | **972.9** | 843.6 | 642.7 |
| 64 | take data out of a text | 1,219.1 | 1,159.1 | **1,268.7** | 490.4 | 1,177.3 | 846.0 | 1,029.8 |
| 64 | chat | 1,124.3 | 1,339.4 | 979.2 | 331.5 | 920.2 | 448.3 | **1,376.9** |
| 64 | maths | **1,284.6** | 1,120.7 | 1,194.7 | 397.9 | 1,169.1 | 801.9 | 968.0 |

AttuneLLM with both, against the faster run of each other engine:

- **One user, editing code:** 6% ahead (152.6 against 143.6). Almost all of this speed comes from repeated text.
- **One user, every other task:** level with the best of the others, within 3%.
- **8 users:** one of the others is ahead in every task, by 2 to 16%.
- **64 users:** ahead in chat (15%), maths (8%) and editing (2%); behind in quotes (SGLang by 8%) and taking data out (vLLM by 4%).
- **64 users, chat:** guessing does not pay. It makes AttuneLLM 18% slower with both ways, and 3% slower with guesses from the text alone. The other two were not timed without guessing in this run; in the README's table without guessing all three are level.

Each number is one run, so differences of a few percent may be noise. No engine was tuned for these tasks: other lengths may suit vLLM and SGLang better.

## Correction, 2 January 2027

The README of 0.1.0 gave one user editing code "with an EAGLE-3 model" as 153 for AttuneLLM, 86 for vLLM and 72 for SGLang. A chart that was shared with the release called it 78% faster. AttuneLLM was guessing from the text as well in that run, and the other two were not. With each at its faster way, vLLM and SGLang both make 144, and AttuneLLM is 6% ahead. Thank you to the reader who asked about it.

## How we compare from now on

- The same machine, model, tasks and answer lengths for every engine.
- Every other engine gets the fastest setting we have measured for it in that row.
- The settings are written down, and so is any difference between them.
- Rows where another engine is faster are shown too.

## Time it yourself

Start a server of any of the engines with the options above, then:

```bash
python tools/draft_bench.py --url http://127.0.0.1:8000 --model NAME --users 1,8,64 --out result.json
```

To time AttuneLLM with the EAGLE-3 model alone, switch off the guesses from the text:

```bash
attunellm serve MODEL --draft-model HEAD --draft-match 100000 --draft-own-text
```

We have not timed that on a GPU yet.
