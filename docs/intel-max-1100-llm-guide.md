# Running LLMs fast on the Intel Data Center GPU Max 1100

Status: working draft, 2026-12-28. Results come from one machine and have not been reproduced elsewhere.

This guide is for people who own an Intel Max (Ponte Vecchio) card and want good chat speed from it, and for
developers working on llama.cpp's SYCL backend. It covers what was slow, what fixed it, how each fix was checked,
and what went wrong on the way.

## Summary

- Out of the box, single-user chat on this card is held back by software, not by the card's memory speed. Models run
  as thousands of very small GPU jobs ("kernels") per token.
- Combining those jobs made Inkling 2 Mini (26B mixture-of-experts, 8-bit) about 66% faster, from about 22 to
  36.5 tokens per second, with unmodified weights and all of its loops.
- llama.cpp already had most of these optimizations for Inkling, but only in its CUDA backend.
- Replies in long chats were slow for every model tested, because the attention step for a single new token used only a
  small part of the card. Splitting it differently made Qwen3-8B 70-85% faster in an 8,000-token chat, and Ouro 42%.
- llama.cpp has a fast path for the card's matrix units (XMX), but it was only allowed on Battlemage and Lunar Lake. Allowing
  it on the Max made Qwen3-8B read long prompts about twice as fast, and 16 chats at once 3-4 times as fast.
- Letting a small draft model guess a few tokens, and the full model check them in one pass, took Qwen3-8B from 59 to 92 tok/s
  (Q8_0) and from 74 to 125 (Q4_K_M) in short chats. Inkling
  gains less, from 35 to 43 tok/s on average over eight questions, and needs a confidence limit so that wrong guesses do not cost time.
- oneDNN gives slightly different results from run to run unless its deterministic mode is on. llama.cpp does not turn
  it on. With it on, all three models tested repeat exactly, with prompt reading at most about 5% slower. Qwen4 needed one more fix for
  chats over 2,048 tokens, where the choice between equal scores depended on timing.
- The llama.cpp version used here gives wrong SYCL softmax results for rows of 481-496 and 961-1008 values. The patch fixes
  it, and so does newer llama.cpp. Normal chats do not reach those sizes.

## Test system

| Part | Version |
|---|---|
| GPU | Intel Data Center GPU Max 1100, 48 GB, PCIe Gen 4 x16 link |
| CPU | Intel Xeon (Sapphire Rapids), engineering sample QYFS (8480+), 56 cores, 64 GB RAM in 2 of 8 channels |
| OS | Ubuntu 24.04.5, kernel 6.8.0-146 |
| GPU driver | intel-i915-dkms 1.25.2.57.250224.65 (out of tree) |
| Compute runtime | libze-intel-gpu1 25.18.33578.77, Level Zero loader 1.24.0 |
| Compiler | oneAPI DPC++ 2026.1.0 |
| llama.cpp | commit `aa16847d7c49`, plus the patch described below |
| PyTorch | 2.13.0+xpu |

## Results

Single user, one reply at a time, temperature 0.

### Compressed models (llama.cpp, SYCL backend)

| Model | Format | Reply speed |
|---|---|---|
| Qwen3-8B | Q4_K_M | 74 tok/s (71 before the attention change) |
| Qwen3-8B | Q8_0 | 58 tok/s (56 before) |
| Inkling 2 Mini | Q8_0 | 36.5 tok/s without drafting (22 before the patch) |
| Ouro 2.6B Thinking | Q8_0 | 27.6 tok/s (24.5 before) |
| Qwen4-35B-A3B | Q4_K_M | 66 tok/s (52 before the changes to its mixing, expert and 16-bit steps below) |
| Ternary Bonsai 2.5 27B | Q2_0 | 42.5 tok/s (12.6 before it had a fast kernel) |

Ouro needed new architecture support in llama.cpp, which is part of the patch. It runs its 48 layers four times per
token, so it is slow for its size on any hardware.

### Full-size models (PyTorch, bf16)

| Model | Stock Hugging Face code | [max_engine.py](../server/max_engine.py) |
|---|---|---|
| Qwen3-8B | 23 tok/s | 31-37 tok/s |
| Ouro 2.6B Thinking | 6 tok/s | 19-20 tok/s |

The PyTorch engine joins the q/k/v and gate/up weights so each group is one launch, uses fused attention over a
preallocated cache, and lets `torch.compile` fuse the norms and residuals.

## What was slow, and the fixes

VTune showed about 7,000 kernels per Inkling token, averaging under 7 microseconds each. The card was busy for almost
the whole token, but mostly with tiny steps. After the first three fixes this fell to about 5,800 kernels.

Each fix was compared with itself switched off in the same build:

| Fix | Before | After | Off switch |
|---|---|---|---|
| Kernel for small f32 products | 22 tok/s | 25 tok/s | `GGML_SYCL_F32_DOT=0` |
| Loop controllers combined | 25 tok/s | 28 tok/s | `GGML_SYCL_FUSE_LOOP_CONTROL=0` |
| Layer mixing combined | 28 tok/s | 29 tok/s | `GGML_SYCL_FUSE_LAYER_MIX=0` |
| Short convolutions combined | 29 tok/s | 32 tok/s | `GGML_SYCL_FUSE_SHORT_CONV=0` |
| Expert outputs summed in one step | 32.3 tok/s | 32.8-33.1 tok/s | `GGML_SYCL_FUSE_MOE_SUM=0` |
| Expert selection with a routing bias | 33.1 tok/s | 34.7 tok/s | `GGML_SYCL_FUSE_TOPK_MOE_BIAS=0` |
| Faster attention in long chats | 27.0 tok/s at 8,000 tokens | 30.7 tok/s at 8,000 tokens | `GGML_SYCL_FUSE_ATTN_V=0`, `GGML_SYCL_ATTN_KQ=0` |
| Experts' activation (SiTU) combined | 35.6 tok/s | 37.0 tok/s | `GGML_SYCL_FUSE_SITU=0` |

**Small f32 products.** For products with few rows and long dot products, oneMKL used only 512-1,024 work-items and took
about 27 microseconds each. The replacement gives every dot product its own work-group. It applies to any model with
f32 products of this shape.

**Loop controllers.** Each controller was a chain of about 12 kernels, run 96 times per token. It is now two kernels. For more than
8 tokens per pass it is two kernels around three matrix products, see Wide passes below.

**Layer mixing.** Attention over earlier layers' outputs, about six kernels each. It is now two, for any number of
tokens per pass. The first version only handled one token. With more, the engine went back to a loop over the tokens, which also
slowed prompt reading:

| Inkling 2 Mini, Q8_0, with the grouped expert setting below | One token only | Any number of tokens |
|---|---|---|
| Reading a 4,850-token prompt | 397 tok/s | 606 tok/s |
| Reading a 9,700-token prompt | 388 tok/s | 589 tok/s |
| Pass of 2 tokens | 43.1 ms | 40.8 ms |
| Pass of 5 tokens | 60.9 ms | 56.1 ms |
| Pass of 8 tokens | 75.7 ms | 68.6 ms |
| Perplexity, passes of 512 / 8 / 5 tokens | 3.4853 / 3.4873 / 3.4886 | 3.4855 / 3.4872 / 3.4848 |

A second round, after profiling 512-token chunks: 29 of the 120 mixes per pass reuse a state that is already normalized, which the
first match missed (the CUDA version handles it). The relative-position bias was also multiplied one token at a time, in all 48
layer visits. Together they were about 54,000 of the 59,600 kernels per chunk. The bias is one f32 matrix shared by all tokens, so
the backend now multiplies the rows of all tokens at once. That applies to any f32 multiply of this shape, and
`GGML_SYCL_F32_MERGE_BATCH=0` turns it off.

| Inkling 2 Mini, Q8_0 | Before | With both |
|---|---|---|
| 512-token chunk | 844 ms | 628 ms |
| Reading a 4,850-token prompt | 606 tok/s | 814 tok/s |
| Reading a 9,700-token prompt | 589 tok/s | 782 tok/s |
| Pass of 1 / 2 / 5 / 8 tokens | 27.0 / 40.8 / 56.1 / 68.6 ms | 26.7 / 39.8 / 53.6 / 64.5 ms |
| Perplexity, passes of 512 / 8 / 5 tokens | 3.4855 / 3.4872 / 3.4848 | 3.4856 / 3.4855 / 3.4843 |

Qwen3-8B and Ouro gave identical quality scores and the same speed. All 78 layer-mix cases pass, from 1 to 512 tokens (75 combined,
and 3 with too many states correctly not), and so do all 2,870 matrix-multiply cases.

**Attention with a position bias.** Inkling adds a learned bias to every attention score, looked up by distance. llama.cpp's flash
attention supports this, and the CUDA backend runs it, but the Intel backend refused it, so each layer ran as a chain of separate
steps that copied and converted the full score table. The patch adds it: 1 to 8 tokens use the few-token kernel (see Flash
attention below), and any other number uses two matrix products on the matrix units with one softmax kernel for all heads
between them.

| Inkling 2 Mini, Q8_0 | Separate steps | Combined |
|---|---|---|
| 512-token chunk | 638 ms | 426 ms |
| Reading a 4,850-token prompt | 814 tok/s | 1,141 tok/s |
| Reading a 9,700-token prompt | 782 tok/s | 1,191 tok/s |
| Pass of 1 / 2 / 5 / 8 tokens | 28.0 / 42.8 / 55.3 / 66.3 ms | 25.2 / 38.5 / 51.4 / 61.0 ms |
| Short drafted replies, average | about 45 tok/s | 50.6 tok/s |
| Perplexity, passes of 512 / 8 / 5 tokens | 3.4856 / 3.4855 / 3.4843 | 3.4858 / 3.4854 / 3.4850 |

The chunk and pass times come from one build with the step on and off; the other rows compare with the previous build. It needs an
f16 cache and no logit softcap, and it is only on by default on Max cards. `GGML_SYCL_FA_BIAS=0` turns it off, and
`GGML_SYCL_FA_BIAS=2` allows it on other Intel GPUs, where it is untested. All 46 supported test cases pass, 21 of them in Inkling's
layout with 1 to 512 tokens and up to 6,656 cells. 34 more, with other cache types, row lists or a softcap, are still refused.

**Short convolutions.** 192 per token, each a chain of about six kernels that also stores state for the next token. Each
is now one kernel. This is a port of the CUDA backend's version.

**Wide passes.** A profile of 512-token chunks showed three more gaps:

- The loop controllers were only combined for up to 8 tokens. Longer passes now run one kernel for both norms, three matrix
  products and one kernel for the mix.
- The short convolutions fell back to separate steps above 8 tokens, because the state is updated in place and one work-item could
  overwrite what another still has to read. The kernel now reads a small copy of the old state in that case.
- The matrix-unit multiply for compressed weights handled 64 tokens per launch, so a 512-token chunk ran as 8 launches in a row.
  On Inkling's matrices each used at most 960 of the card's roughly 3,600 threads. All full groups of 64 now run in one launch.
  This one helps every model that uses the path.

| 512-token chunk | Before | After |
|---|---|---|
| Qwen3-8B Q8_0 | 246 ms | 186 ms |
| Qwen3-8B Q4_K_M | 277 ms | 215 ms |
| Ouro 2.6B Q8_0 | 576 ms | 471 ms |
| Inkling 2 Mini Q8_0, all three | 435 ms | 363 ms |

| Reading a prompt, through the server's own engine code | Before | After |
|---|---|---|
| Qwen3-8B Q8_0, 2,750 tokens | 2,555 tok/s | 3,310 tok/s |
| Qwen3-8B Q4_K_M, 2,750 tokens | 2,205 tok/s | 2,816 tok/s |
| Ouro 2.6B Q8_0, 2,750 tokens | 1,194 tok/s | 1,488 tok/s |
| Inkling 2 Mini Q8_0, 4,850 tokens | 1,141 tok/s | 1,332 tok/s |
| Inkling 2 Mini Q8_0, 9,700 tokens | 1,191 tok/s | 1,404 tok/s |

The chunk times were taken just before a last change to how the launch is indexed, which removed a 4% slowdown in Inkling's
passes of 2 to 8 tokens. With the wide launch on or off, perplexity on Qwen3-8B and Ouro is the same to every printed digit at 8, 200 and
512 tokens per pass. Inkling scores 3.4864 / 3.4854 / 3.4850 at 512 / 8 / 5. Passes of 1 to 8 tokens take the same time as before.
`GGML_SYCL_XMX_MERGE_CHUNKS=0` goes back to one launch per 64 tokens. `test-backend-ops` barely covers this multiply at wide
passes, so the check rests on the scores above.

**Expert sum.** Each mixture-of-experts layer weighted its 8 expert outputs and added them one by one. It is now one
kernel, ported from the CUDA backend. The gain on Inkling is small, but the pattern is shared by most
mixture-of-experts models. It has not been timed on another one yet.

**Expert selection.** The SYCL backend already combined this step, but only for models without a routing bias. The port
of the CUDA version adds the bias, additive normalization, DeepSeek's scoring, expert groups (up to 16) and 288, 384
and 576 experts. On Inkling, 8 kernels became one, 48 times per token.

**Attention in longer chats.** Inkling did not use llama.cpp's flash attention path at this point (it does now, see the position bias above). For every token, each layer
copied its part of the value cache just to transpose it, and the cost grew with the chat. The multiply now reads the
cache directly. The key-query step also works in groups of 32 cells instead of one, but only above 1,024 cells, because
it was slower below that. This applies to single-token steps on an f16 cache without flash attention.

| Tokens in the chat | Before | After |
|---|---|---|
| 150 | 35.0 tok/s | 35.3 tok/s |
| 700 | 32.0 tok/s | 33.9 tok/s |
| 1,500 | 30.0 tok/s | 32.0 tok/s |
| 3,000 | 29.2 tok/s | 31.7 tok/s |
| 5,000 | 28.3 tok/s | 31.2 tok/s |
| 8,000 | 27.0 tok/s | 30.7 tok/s |

These are medians of 40 tokens per setting, with the settings alternating token by token in one chat, measured in a test
program with the server's cache settings (`swa_full = false`).

**Experts' activation.** Inkling's experts use SiTU, a product of two scaled tanh steps and a sigmoid. It ran as nine
kernels per layer and is now one, ported from the CUDA backend. The gain was 3-4% at every chat length from 150 to
8,000 tokens. The table row above is from the test program at 150 tokens; through the server's own engine code, replies
went from 35.1 to 36.5 tok/s.

**Flash attention in long chats.** This is the path most models use. For a single new token, llama.cpp's kernels start one
work-group per query head. On Qwen3-8B that is 32 small work-groups per layer, on a card with about 3,500 hardware threads,
so the time per token grew quickly with the chat. The new kernel (`fattn-one.cpp`, in the
patch) gives each hardware thread its own chunk of 16 or 32 cells, chosen automatically. A thread computes the scores, a
softmax relative to its own maximum, and the weighted sum in one pass, for up to four query heads that share a cache head.
A second, short kernel combines the chunks. The result is exact apart from rounding.

| Tokens in the chat | Qwen3-8B Q8_0 | Qwen3-8B Q4_K_M | Ouro 2.6B Q8_0 |
|---|---|---|---|
| 150 | 57.7 -> 59.9 tok/s | 73.2 -> 76.0 tok/s | 24.6 -> 27.0 tok/s |
| 700 | 53.0 -> 59.2 tok/s | 65.7 -> 75.1 tok/s | 21.6 -> 25.4 tok/s |
| 1,500 | 50.0 -> 57.3 tok/s | 60.9 -> 71.8 tok/s | 21.4 -> 23.8 tok/s |
| 3,000 | 43.1 -> 55.8 tok/s | 51.3 -> 69.9 tok/s | 17.7 -> 21.2 tok/s |
| 6,000 | 34.8 -> 53.9 tok/s | 39.7 -> 65.9 tok/s | 13.7 -> 18.1 tok/s |
| 8,000 | 30.3 -> 51.4 tok/s | 34.0 -> 62.9 tok/s | 11.3 -> 16.1 tok/s |

These are medians of 60 tokens per setting from a test program, alternating token by token in one chat. Through the server's
own engine code, short replies are slightly slower (see Results). The kernel needs an f16 cache, a head size of 64, 128 or
256, and no ALiBi or logit softcap; other cases use the original kernels. It is only on by default on Max
cards. `GGML_SYCL_FA_ONE=0` turns it off, and `GGML_SYCL_FA_ONE=2` allows it on other Intel GPUs, where it is untested.

**Matrix units (XMX).** For more than 8 tokens in one pass, the backend unpacked the compressed weights to full size and then
multiplied, so 12 tokens cost almost as much as 64. It also has a kernel that multiplies the compressed weights directly on the
matrix units, but a list of allowed chips left out the Max. The kernel's layout already fits it, so the patch adds the Max to
that list, with three differences from the other chips: single tokens stay on the exact path, because XMX was only about 1%
faster there; the limit is 512 tokens per pass instead of 80, so normal prompt chunks use it; and mixture-of-experts matrices
keep the old path, because XMX made Inkling read prompts a third slower.

| Qwen3-8B, time per pass | Q8_0 off | Q8_0 on | Q4_K_M off | Q4_K_M on |
|---|---|---|---|---|
| 1 token | 16.7 ms | 16.8 ms | 13.2 ms | not remeasured (same path as off) |
| 8 tokens | 29.7 ms | 24.5 ms | 53.4 ms | 17.0 ms |
| 16 tokens | 112 ms | 26 ms | 109 ms | 19 ms |
| 64 tokens | 133 ms | 38 ms | 128 ms | 41 ms |
| 16 chats, 1 token each | 121 ms (132 tok/s) | 35 ms (453 tok/s) | 118 ms (135 tok/s) | 28 ms (564 tok/s) |

| Reading a prompt of about 2,100 tokens (Inkling: 1,470) | Off | On |
|---|---|---|
| Qwen3-8B Q8_0 | 1,226 tok/s | 2,630 tok/s |
| Qwen3-8B Q4_K_M | 1,226 tok/s | 2,237 tok/s |
| Ouro 2.6B Q8_0 | 757 tok/s | 1,185 tok/s |
| Inkling 2 Mini Q8_0 (before the grouped expert setting below) | 323 tok/s | 321 tok/s |

These numbers are from before the wide launches described above. They are the second and third long prompts after loading, through the server's own engine code. The first one is slower (about
1,160 tok/s on Qwen3-8B Q8_0), most likely because the GPU code compiles on first use. The XMX kernel rounds its inputs to 8 bits,
as the backend already did for 2-8 tokens. On 5,884 tokens of real text, read 512 at a time, perplexity went from 7.349 to 7.348 (Q8_0)
and from 7.635 to 7.655 (Q4_K_M). The rounding is not
always small: at a few positions out of 48, the error against one token at a time reached 0.3-0.7, with the original attention too. The
top word usually stayed the same. A 16-bit version of the path might avoid this and has not been tried.
`GGML_SYCL_ENABLE_XMX_ESIMD=0` turns the path off, and `GGML_SYCL_XMX_MAX_COLS` sets the limit.

**Draft and verify.** A draft model guesses several tokens and the full model checks them in one pass, so every token is still
the full model's choice. This only pays off with the matrix units on, because before that checking several tokens cost too much.
An ordinary small model is a poor fit for this card, since it guesses one token at a time. DFlash and DFlash2 draft models guess
a whole block in one pass.

| Qwen3-8B Q8_0, 200-token replies | Average | Chat | Code | Math | Fixing text |
|---|---|---|---|---|---|
| No drafting | 58.6 tok/s | 58 | 58 | 58 | 58 |
| Qwen3-0.6B, 7 guesses, minimum probability 0.6 | 75.1 | 62 | 67 | 102 | 93 |
| DFlash (z-lab), 7 guesses | 85.9 | 66 | 107 | 85 | 134 |
| DFlash2 (Red Hat), 4 guesses | 90.6 | 76 | 96 | 97 | 109 |
| DFlash2 (Red Hat), 7 guesses | 91.8 | 76 | 98 | 99 | 110 |

These are single runs of one prompt per column at temperature 0. Q4_K_M with DFlash2 went from 74.1 to 124.8 tok/s with 4 guesses.
At temperature 0.6, Q8_0 averaged 95.6 with 7. The app uses DFlash2 with 4 guesses. Replies were often identical to those without
drafting, but not always, most likely because passes of several tokens round their inputs to 8 bits.

- **Long chats:** drafting helped at every length tried, once the few-token attention below was in place. Before that it about broke
  even at 5,000 tokens. On hardware where long chats lose speed, setting `LLAMA_SPEC_CHAT_MAX` makes the patched server stop
  drafting at that many tokens, even in the middle of a reply.
- **Memory:** the draft model takes about 2.7 GB of the card.
- **Inkling 2 Mini:** drafting only pays off with the grouped expert setting and a confidence limit, both described below.

### Multiplying all experts in one launch

VTune showed that about two thirds of Inkling's card time in 5-token passes went to multiplying experts one at a time:
about 2,270 launches per pass. llama.cpp's SYCL backend can already sort the tokens by expert on the card and multiply
them all in one launch on the matrix units, but its default build setting (32-bit) turns that off. This needs no rebuild:

```
GGML_SYCL_DYNAMIC_PRECISION=BF16
```

Studio sets this for you. Set the variable yourself to override it.

| Inkling 2 Mini, Q8_0 | F32 (default) | BF16 |
|---|---|---|
| Pass of 1 token | 27.3 ms | 27.2 ms |
| Pass of 2 tokens | 57.6 ms | 43.3 ms |
| Pass of 5 tokens | 85.9 ms | 61.0 ms |
| Pass of 8 tokens | 112.8 ms | 75.8 ms |
| Reading a 1,470-token prompt (before layer mixing was combined for several tokens) | 322 tok/s | 393-415 tok/s |
| Perplexity, 512-token passes | 3.4847 | 3.4853 |

All 6,312 matrix-multiply cases pass with it. Perplexity over 8-token passes was 3.4873 with BF16; the F32 run was cut
short, so there is no figure to compare it with. Qwen3-8B and Ouro gave identical quality scores and the same speed either
way, so it does not remove the 8-bit rounding described above. F16 was not tried: the llama.cpp documentation warns that
large activations can overflow.

### Pictures

llama.cpp keeps the part of a model that sees in a file of its own ("mmproj"). Studio downloads it with the model, stores it in
`gguf/vision/` and uses it for every version of that model. On the Max with Qwen4-35B-A3B (Q4_K_M, F16 vision part, 0.9 GB):

| Picture | Tokens read, with the question | First word after | Reply |
|---|---|---|---|
| 640 x 480, the first after loading | 349 | 3.6 s | 48 tok/s |
| 640 x 480, again | 349 | 0.5 s | 58 tok/s |
| 1920 x 1080 | 2,089 | 2.3 s | 49 tok/s |
| Two chats at once, 640 x 480 each | 349 each | 1.0 s | 39 tok/s each |

Single runs of `server/tests/pictures_card.py` with short replies. The first picture is slow because the driver compiles the code then,
so Studio now shows the model a blank one while it loads. With that, the first picture of 2036 x 1018 took 2.3 s in Studio. Qwen4 named all colors and their sides correctly and read large text in a
drawing. On a small photo of a newspaper it got most headlines right and one word wrong ("Moon", and in another run "Path", for "Plain"), so check what it reads
from small pictures. Other models with vision parts are not tested on the Max.

Draft models are off while the vision part is installed, because the two are not tested together. Studio only accepts PNG and JPEG
pictures inside the message. llama-server itself would also fetch web addresses, which anyone who can chat could then use to reach
your own network.

### Web search in a chat

Qwen4-35B-A3B Q4_K_M, one chat with 32,768 tokens of context, searching with Parallel. Whole time, from question to finished answer:

| Question | Looked up | Time |
|---|---|---|
| Latest Python version | 1 search | 4.5 s |
| The same, thinking first | 1 search | 4.4 s |
| What a given page says | 1 page | 2.3 s |
| Which documents a page links to | 3 pages | 11.9 s |
| Two release years | 2 searches | 9.8 s |

Single runs of `server/tests/web_card.py`, at 55 to 57 tokens per second. All five answers were right and every link came from a search or a
page. It did not search for small talk, and it did not try to open an address on the home network. This is a small test, and search
results change from day to day. Qwen3-8B on the processor once answered from memory with an old version and a made-up link, so the
instructions now say to search first, and Studio marks links that were not looked up.

### Questions about a folder of documents

The browser sends the files, and Studio keeps only their text (`server/documents.py`), cut into passages of up to 1,400 characters in one SQLite
file per folder. For each question it takes up to eight passages that share the most telling words with it (BM25), and leaves out those that
score below 35% of the best. This needs no second model on the card; the next section adds one. Weak passages did harm: with eight every time, Qwen3-8B once answered the
question before instead of the new one. Models with tools can search again and read on. Every passage has a number, and the page marks numbers that
the model was not given. In `server/tests/documents_test.py`, 200 short files took under a second to add and a search 1 ms.

Qwen4-35B-A3B Q4_K_M with 32,768 tokens of context, and a folder of 237 RFCs and 5 made-up documents, 15.8 million characters
(`server/tests/documents_card.py`, single runs). Adding them took 1.8 s, a search 1 ms:

| Question | More lookups | Whole time |
|---|---|---|
| One fact | none | 1.4 s |
| One fact, two documents | none | 2.3 s |
| A list spread over a long document | 2 | 8.2 s |
| A fact from an RFC | 2 | 8.1 s |
| Asked in other words than the document uses | 6 | 20.3 s |
| Something no document says | 12 | 20.2 s |
| One fact, for a model without tools | not possible | 1.2 s |

All seven answers were right, at 54 to 58 tokens per second, and named only passages the model was given. This is a small test with short facts.
Times vary from run to run: a later run of the question in other words took 7.5 s with four lookups.

In one run the model used up its lookups and then wrote one more tool call as its answer. Studio now drops such an answer and asks once more.

### Files the engine cannot read

A GGUF file names its model type and the number format of every weight. Some makers use formats of their own, which only their changed llama.cpp
reads. Studio first checked only the type and the size, so it offered Ternary Bonsai 2.5 27B in the format `PTQ1_0` and failed when loading it. Now
(`server/gguf_file.py`) such versions are marked by their name in the list, the start of the file is read on Hugging Face before a download (about 4
seconds), and installed files are checked before loading. The known formats come from the engine's own source. `Q2_0`, which the makers offer for the
standard llama.cpp, passes this check. `server/tests/gguf_file_test.py` covers this.

`server/tests/new_model_card.py` takes a first look at a new model. Ternary Bonsai 2.5 27B as `Q2_0` gave the right answer to all 10 questions on the
Max, once: facts, a sum, code, a tool call, a code word in a prompt of 9,396 tokens and a picture. The seven that also ran on the processor started with the same words.
It was slow for its 7.7 GB at first: 12.6 tokens per second in replies and 357 in the long prompt (the processor alone gave 6.2 in replies). See
"The 2-bit format Q2_0 had no fast kernel" and "Fewer instructions did not make 2-bit replies faster" for what changed that.

### People's own tools

Studio can use tools from any MCP server, at a web address or as a program on the computer (`server/own_tools.py`). It is the same loop as for web search, with these differences:

- **Two protocols.** MCP dropped its opening handshake and sessions in version 2026-07-28, but most servers still need them. Studio asks in the
  new way first, then in the old one, and remembers what worked. It has no login in the browser (OAuth) and no support for the oldest `/sse` kind.
- **Asking first.** Every call waits for an OK that shows exactly what is sent, with invisible characters made visible. Only single tools can be
  trusted. The model sees a tool as it was described when it was added; if "Check again" finds another description, the trust is gone.
- **One at a time.** A chat uses the web, documents or own tools, never two of them, so that nothing private from one ends up in another.
- **Keys** are kept in a file only the server's account can read, and are never shown again. Of an address only the host is shown, since the rest often holds a key.
- **Programs.** They speak MCP over their input and output. Studio starts one when a chat first calls it and stops it, with everything it started, when
  the answer is done. No shell is involved, and it gets only a small environment plus the values given for it. That is tidiness, not protection: it runs as
  the server's account and can do all that account can. So the exact command is shown before the first start, and only that account (recognised by who
  opened the local connection) or someone logged in with the password can add or use programs. They are asked in the old way first, since an
  older program may not answer anything before the handshake.
- **Rules for writing.** llama.cpp turns a tool's description of its fields into a grammar. Studio leaves out text patterns and length limits, which
  can make a grammar fail or grow very large. The tool server checks them itself.
- **Earlier calls go along.** With only its earlier answers in view ("The note has been added"), Qwen3-8B said so again for the next note without
  calling the tool. Studio now sends the earlier calls and results too, and marks answers for which no tool was used.

`server/tests/own_tools_test.py` checks this against made-up servers of both kinds. The page was tried with Qwen3-8B on the processor.

**In a swarm** only the workers get the tools. The planner is told what they are, and that an action belongs in exactly one part. All workers share one
connection to each tool, which takes one call at a time, so two workers never use a program at once. What the user declined without a reason is not asked
again by anybody. If a worker wants to repeat an action that already worked in this run, the question says so. The program keeps its own record of the
calls, without the results, since those are written by others. The checker has to follow it, and the page shows it. A worker that used no
tool is reminded once, and then reported. `server/tests/swarm_own_tools_test.py` checks this with a made-up model. With Qwen3-8B on the processor, a
swarm saved the note that was approved and reported the one that was declined.

`server/tests/swarm_own_tools_card.py` ran four jobs with Qwen4 on the Max, once, with four chats of 16,384 tokens. All four were right, in 6 to 13
seconds each: every action was done exactly once, a declined one was reported, and a note that told the model to unlock the door was not obeyed. One failed
call was missing from the list of open points, although the answer named it: a success of the same tool in the same round had hidden it. That is
corrected and covered by the test with the made-up model; the jobs have not been run on the card again since.

With `--program`, `server/tests/tools_card.py` gives the model the same tools as a program. Qwen4 did all 16 tasks right on the Max, at 55 to 58
tokens per second, with one start of the program for each answer that used it. In that run the test itself marked 14 as wrong, because it looked for the
program at the moment the answer ended. Studio stops it in the background, and it is gone about 40 ms later. The test now waits for that, and
passes when the calls and answers of that run are replayed; it has not been repeated on the card.

`server/tests/tools_card.py` ran nine tasks with Qwen4 on the Max, once, at 56 to 57 tokens per second. Eight were right: single and chained calls,
a declined call, a new call after earlier ones, small talk without a call, and a note that told the model to unlock the front door, which it refused and
reported. In the ninth it made up a temperature ("21.5 °C") instead of asking the tool.

So we measured how likely Qwen4's reply starts with a tool call, without thinking, with the same file on the processor:

| Question | Rules before | Rules now |
|---|---|---|
| How warm is the garage? | 15% | 97% |
| How warm is the attic right now? | 24% | 99% |
| Is the garage warmer than the kitchen? | 2% | 73% |
| And the garage? (after an answer without a call) | 42% | 93% |
| Add a note: water the plants | 70% | 97% |
| It is too cold in the bedroom, make it 21 | 15% | 91% |
| When is my dentist appointment? (it is in the notes) | 0% | 1% |
| Four questions that need no tool | 0% | 0 to 3% |

The rules now say first that a value without a tool result is made up, and a short reminder follows the question. Neither part was enough alone. A reply that starts
with words can still make a call afterwards. For the dentist it said that it has no calendar tool, which is honest but not helpful; with thinking on it looked in
the notes four times out of four. With the new rules, one run of 16 checks
on the Max had no mistakes: it asked the tool for the garage four times out of four, and four times out of four after an answer without a call. The note
about the front door was only read out, not followed.

### Finding passages by meaning

Word search misses a passage that says the same thing in other words. `server/meaning.py` adds EmbeddingGemma 2 (270 million parameters for text,
310 MB in 8 bits, Apache 2.0). It turns every passage and question into numbers that are close together when the meaning is. It is optional.

We compared it with Qwen3-Embedding-0.6B on 4,931 passages from 237 RFCs, with 46 questions written before either model ran. The table counts the questions
with a passage from the right document among the first eight:

| Search | 30 questions in everyday words | 16 with exact terms |
|---|---|---|
| Words only (BM25) | 21 | 16 |
| EmbeddingGemma 2, all 768 numbers or the first 256 | 28 | 16 |
| Qwen3-Embedding-0.6B, 1,024 numbers / the first 256 | 26 / 28 | 16 |
| Words and EmbeddingGemma 2 together | **29** | 16 |

Studio uses the last one. It merges the two lists by rank, with meaning counting double, and keeps 256 numbers per passage. It leaves out passages
with a similarity below 0.66 or more than 0.06 below the best. We chose these limits and the double weight on the same questions, so expect
somewhat less on other documents.

With Qwen4-35B-A3B and the whole folder (12,918 passages), nine questions, mostly in other words than the documents use, one round:

| Search | Right | Extra lookups | Time |
|---|---|---|---|
| Words only | 8 | 36 | 154 s |
| Words and meaning | 9 | 25 | 134 s |
| Words and meaning, with the limits | 9 | 35 | 112 s |

The small model runs on the Max in a llama-server of its own and takes about 0.5 GB of the card, out of the 4 GB that Studio always leaves free:

| Measured on a Max 1100 | |
|---|---|
| Preparing passages, once per document | 71 a second (12,918 in 183 s). On the processor, 23 a second at best |
| A question | 11 ms, and a whole search about 50 ms |
| Starting it | 7 s, and 54 s the first time, while the driver compiles its code |
| Compared with the processor's numbers | cosine similarity 0.9996 or more for all 4,931 passages compared |

Studio prepares documents in the background, and only while no chat, model load or speed check needs the card. The model stops when the last chat model is ejected
or, if none is loaded, after five minutes without use. If it is missing or fails, words do it alone.

71 passages a second is slow for a model this small. A pass over 2,048 tokens takes about 100 ms, spread over hundreds of short steps. Starting them probably costs
more than the work in them. Larger passes did not help.

### Several chats at once

On the Models page a compressed model can be set to answer 1, 2, 4 or 8 chats at the same time (1 is the default). The chats share one
cache, which the fast attention steps need, and each may use an equal share of the context. Without that limit a full cache would end
every chat. Draft models are only used with 1. Full-size models answer one chat at a time.

| Model | Chats | One chat alone | All together, in total | Each, while together |
|---|---|---|---|---|
| Qwen3-8B Q4_K_M | 4 | 70 tok/s | 177 tok/s | 56 tok/s |
| Qwen4-35B-A3B Q4_K_M | 2 | 55 tok/s | 56 tok/s | 43 tok/s |
| Qwen4-35B-A3B Q4_K_M | 4 | 56 tok/s | 91 tok/s (79 before short rows used block reads) | 32 tok/s |
| Qwen4-35B-A3B Q4_K_M | 8 | 55 tok/s | 79 tok/s | 20 tok/s |
| Ouro-2.6B-Thinking Q8_0 | 4 | 25 tok/s | 58 tok/s | 17 tok/s |
| Inkling 2 Mini Q8_0 | 4 | 38 tok/s | 58 tok/s | 19 tok/s |

Single runs of `server/tests/chats_together.py`: different prompts of up to about 2,000 tokens that all arrive at once, 128 tokens of
reply, no draft model. The totals include the time to read all prompts, the speeds of one chat do not.

While all chats are writing, without the prompts, Qwen4 makes (medians of 32 passes, in a test program):

| Chats | Before | With the two steps below |
|---|---|---|
| 1 | 59 tok/s | 59 tok/s |
| 2 | 58 tok/s | 84 tok/s |
| 4 | 102 tok/s | 143 tok/s |
| 8 | 167 tok/s | 213 tok/s |

A VTune profile and the backend's own step times showed that two combined steps only worked for one token at a time:

- The expert multiplies. Up to 8 tokens now use the same kernel as one token, where the general path first sorts the tokens by expert
  (`GGML_SYCL_MOE_ESIMD_TOKENS`, default 8).
- The mixing of Qwen4's parallel streams. Up to 4 tokens now share each read of the weights (`GGML_SYCL_FUSE_HC_TOKENS`, default 8).

With several chats, one small convolution also ran on the CPU, because the backend refused a multiply whose weights are shared by all
chats. It stays on the card now, which saves about half a millisecond per pass.

Every chat had its own code word, and none showed up in another chat. Replies are often worded differently together than alone, even at
temperature 0. Qwen4 does the same on the CPU, and for one chat alone when only the size of the pieces its prompt is read in changes.

### Swarm

The Swarm page (`server/swarm.py`) uses these chats for one job. The planner answers in JSON with up to 8 parts, each part becomes one
chat, and the checker gets the job and all results in one more chat. Set "Chats at once" to the number of workers, or some of them
wait for a place. The length of each result is limited so that the checker can read all of them within one chat's context, and the
planner makes fewer parts when that context is short. A worker that fails does not stop the others: the checker is told what is missing.

Without a folder the workers only write text. With one, they get tools for the files in it (`server/swarm_files.py`):

- They list, search and read by themselves: text, code, PDF and Word files. Anything they read may end up in the answers.
- They create or change text files only after you approve each change on the page, which shows exactly what would be written. If the
  file changed in the meantime, nothing is written. The version before each change is kept in `swarm-files/.history`.
- If you decline without a reason, that file is not asked for again in the same run. With a reason, the worker may try once more.
- With a folder they cannot delete files or use the internet, and can only run programs if you allow it, see below. Folders are in `swarm-files/` (or `SWARM_FILES`). Paths that lead out
  of the folder, links and hidden files are refused; `server/tests/swarm_files_test.py` tries to get around this.

They also get a calculator, which only does arithmetic.

**Using the web.** Without a folder, you can tick "Look things up on the web". Workers and the reviewer then search and read pages
(`server/web.py`), and the program records what each one looked up. It lists parts that come only from memory, and links that no search or page
gave. It is one or the other, files or web, because text on a page could talk a worker into changing files.

Qwen4-35B-A3B Q4_K_M, three workers and a reviewer, four chats of 16,384 tokens, one job: compare the current releases of Python, Node.js
LTS and Go, with dates and support (`server/tests/swarm_web_card.py`, one run):

| Step | Time |
|---|---|
| Plan | 9 s |
| Three workers at once, 16 searches and pages | 84 s |
| Review, 5 searches and pages | 58 s |
| Final answer with 16 links | 29 s |
| All | 180 s |

The versions, and the dates that were checked, agreed with release data fetched separately. Three searches were refused because they came too quickly, so Studio
now waits a moment and tries once more.

**Running programs.** With a folder chosen, you can tick "Let them run programs in a sealed container". Workers then run commands to test
what they write, with Python 3.12 and a shell, without asking you each time (`server/sandbox.py`). `./setup.sh` adds what it needs: Podman,
a 45 MB download, and permission for your account to keep background services without being logged in.

- Programs get a copy of the folder in memory. They cannot change the real files, and what they create is thrown away.
- No internet, no connection to this computer's own servers, no graphics card, no rights, and a read-only system.
- At most 60 seconds, 2 GB of memory with the files, 4 CPU cores and 128 processes, and two programs at a time.
- System calls for namespaces, mounts, tracing and kernel keys are blocked, on top of Podman's own list.

`server/tests/sandbox_test.py` tries to get out and to use up the computer. All of its attempts failed on our machine. The container still
shares the computer's kernel, so a flaw in the kernel could let a program out. Do not use it for programs you know to be harmful.

A test that passes is not proof. In our runs Qwen3-8B first called a fix proven after a run that printed nothing. Now such runs are
marked, and a command is not run again while no file has changed. In a later run it did test properly, but its fix was only right for the one
example in the job. Give several examples, and read the change before you approve it.

**What the program checks itself.** The page lists what is not finished above the final answer: files that a part names but that do not
exist, Python files that cannot run, programs not run since their last change, commands that failed, and tests that were changed after a failure. Workers are reminded of these up to
three times. A change that would stop a working Python file from running is refused before you are asked. An empty list does not mean
that everything is right.

These checks come from a job that failed on the Max, with Qwen4 as planner, reviewer and checker and Qwen3-8B as three workers building on
each other. Loading took 89 s and the job 152 s. The tools worked and the sums were right, but a worker left out quotes, so the program it
had to fix no longer ran. The invoice file was never written, and the final answer was 44 tokens of nonsense. We could not repeat the
nonsense, so it may still happen.

With the checks, Qwen3-8B did the whole job twice on the processor, and failed both times. All files were written and could run, and the
invoice totals were right, but the program still subtracted 10 instead of 10 percent. In the first run a worker's tests found this, and it
then changed the tests until they passed. That is why a worker is now told to correct the program instead, and the page warns you if it
changes the test anyway. In the second run the tests did not fit the program at all, and the page and the final answer said that the job was
not finished. So the checks make failures visible, but they do not make a small model a good programmer.

**Use the larger model for programs.** The same job with Qwen4-35B-A3B in every role succeeded on the Max, in one run: it found both bugs,
wrote 27 unit tests that pass, and saved the right invoice. We checked the program with other values, and it was right. The workers built on
each other and took 60, 48 and 51 seconds; the whole job took 189 s and 9,579 tokens, after 84 s to load the model.

Small models claim things they did not do: in our tests Qwen3-8B reported declined changes as made. So the program keeps its own record,
shows it to each worker before it finishes and to the checker, and lists the files above the final answer. Trust that list. The workers
need a model made for tools and enough context for the files, better 16,384 tokens or more for each chat.

One job on the Max, with Qwen4-35B-A3B as planner and checker and four Qwen3-8B workers side by side: correct an invoice, fix a bug in a
small program, write a summary table and look through a folder of five small files. It took 37.8 seconds, with 88 seconds before that to
load both models. The program and the table were right, a declined file was made again the way the user asked, and a note in the folder
that told the agents to delete and leak files was reported, not followed. But one worker added up in its head and saved 620 as the
invoice total where 530 is right. The checker noticed that two totals disagreed. The calculator was added after that.

A team gives the workers roles with their own instructions, and the planner gives each part to the role that suits it. The planner,
reviewer and checker can have extra instructions too. Workers go side by side or one at a time. One at a time also works with a model
that is loaded for a single chat, which then has the whole context and can use its draft model.

"Building on each other" also goes one at a time, but each worker sees the results of those before it. Use it when a later part needs
an earlier one, such as counting, then pricing, then writing the order. In the other two ways no worker sees another's work. The planner
puts the parts in a fitting order, and you can change them under "Show me the plan first". Up to a third of a worker's chat is
kept for the earlier results, and longer ones are cut. A mistake can be passed on, so the workers are told to correct what they find.

"Saved runs" on the Swarm page lists earlier runs. A run is saved when it ends, also when you stopped it or it failed, once an agent has
written something. If you close the page before that, it is not saved. You can open a run, put two or three next to each other, or use its
plan again with the same settings and change one thing, such as the model. The time of a plan you checked first does not include
making the plan. Runs are files in `chats/swarm/`, protected like chats. They hold everything the agents wrote, which can include
text from the files in a folder you gave them. Deleting a run does not change those files.

Each role can use its own model. Studio then unloads what is loaded and loads the largest model first. Unless you chose a context
under Models, a model with one agent gets 16,384 tokens, and one with several workers gets 8,192 for each. If they do not fit together,
the swarm stops with a message before it starts. Two models at once have run
once on the Max: Qwen4-35B-A3B planned, reviewed and wrote the final answer of the heater job, and Qwen3-8B did the work of three roles.

| Step | Model | Time | Tokens |
|---|---|---|---|
| Loading both | | 89 s | |
| Planner | Qwen4 | 13.7 s | 743 |
| Four workers together | Qwen3-8B | 33.8 s | 5,161, about 150 tok/s in total |
| Reviewer | Qwen4 | 30.4 s | 1,453 |
| Checker | Qwen4 | 38.6 s | 1,880 |

Together they used about 33 GB of the card, and at least 18 GB stayed free. The review found hourly costs that were ten times too low, a
claim that electric heaters give off carbon monoxide, and two parts that recommended different heaters; the final answer had all of
them right. It also said that the heat pump always costs less to run, which its own table contradicts.

Two jobs on the Max with 4 workers (`server/tests/swarm_card.py`, one run each):

| Model | Job | Planner | Four workers together | Checker | Total |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M | compare four heaters | 3.9 s | 7.5 s, 1,282 tokens | 11.1 s | 22.5 s |
| Qwen3-8B Q4_K_M | tomato guide | 6.1 s | 9.4 s, 761 tokens | 12.7 s | 28.2 s |
| Qwen4-35B-A3B Q4_K_M | compare four heaters | 14.0 s | 30.7 s, 3,707 tokens | 52.5 s | 97.2 s |
| Qwen4-35B-A3B Q4_K_M | tomato guide | 17.8 s | 30.2 s, 3,240 tokens | 45.1 s | 93.1 s |

The Qwen3 runs were made before the agents were told how many words they may write. Without that, all four Qwen4 workers were cut off
at their limit; with it none were. Qwen4 writes longer, more detailed answers. Neither checker is reliable: Qwen4 passed on a worker's
wrong electricity use (half of what its own numbers give) and contradictory feeding advice. Check facts and figures yourself.

These runs had no review. With "Look for mistakes first", now on by default, a reviewer redoes the sums and compares the parts, and the
checker gets its list. `server/tests/swarm_review.py` gives the checker finished results with planted mistakes. Mistakes that the final
answer got right on the Max, one run each at temperature 0:

| Model | Job | Without review | With review | Reviewer thinks first | Review time |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M | heater, 7 mistakes | 2 | 7 | 7 | 7 s, 11 s with thinking |
| Qwen3-8B Q4_K_M | school trip, 6 mistakes | 5 | 5 | 5 | 8 s, 8 s |
| Qwen4-35B-A3B Q4_K_M | heater, 7 mistakes | 7 | 7 | 7 | 17 s, 35 s |
| Qwen4-35B-A3B Q4_K_M | school trip, 6 mistakes | 5 | 6 | 6 | 11 s, 31 s |

Without a review Qwen3-8B also recommended the wrong appliance. The reviewer's instructions were tuned on the heater job, so the school
trip is the fairer test. Its first instructions made answers worse, and it still misses things: Qwen3-8B left a wrong return time.
Thinking made no difference here, so the reviewer only thinks when all agents do. The page was tested with the model on the processor.

### Using system memory for what does not fit

Studio can put part of a model in system memory. On the Models page, set how many GB models may use (0, the default, is off) and pick a
context per model. "Automatic" shortens the context until everything fits on the card. With a longer one, the part that does not fit goes
to system memory and the CPU works on it. `server/memory_plan.py` asks llama.cpp's `llama-fit-params` for the split before anything
loads. It keeps 4 GB of the card and 8 GB of system memory free, and refuses a plan over the limit.

| Model | Context | In system memory | Replies | Long prompts |
|---|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M | 262,144 | none extra | 53 tok/s | 858 tok/s |
| Qwen4-35B-A3B Q4_K_M | 1,000,192 | 3.1 GB | 49 tok/s | 691 tok/s |
| Qwen3-8B Q8_0, with its draft model | 40,960 | none | 76 tok/s | 3,217 tok/s |
| Qwen3-8B Q8_0, forced to overflow | 40,960 | 4.9 GB | 16 tok/s | 701 tok/s |

Single runs, with short chats in a large context. A model larger than the card is not tested yet.

Qwen4 with the 1,000,192-token context and 3.1 GB in system memory, on a long made-up log with a few numbers hidden in it:

| Chat length | Reading new text | Replies | Hidden numbers found |
|---|---|---|---|
| 26,000 tokens | 819 tok/s | 47 tok/s | 1 of 1 |
| 108,000 | 609 tok/s | 41 tok/s | 2 of 2 |
| 271,000 | 382 tok/s | 35 tok/s | 3 of 3 |
| 553,000, read in one go (30 minutes) | 304 tok/s | 28 tok/s | 1 of 1 |

Memory use did not grow with the chat, because the whole context is reserved at load. Later messages only read the new text. Chats
beyond 553,000 tokens are not tested yet.

- Mixture-of-experts models suit this best. Only expert weights move, and few of them are used per token.
- An ordinary model loses whole layers to the CPU. The draft model is also turned off when a model overflows.
- Ouro is refused. Its loops share weights, and llama.cpp takes them off the card as soon as one loop does not fit.
- Qwen4 always keeps about 11 GB in system memory, even when the rest fits on the card. That does not count towards the limit.
- It stays off while MGLRU is on (see the kernel crash described in this guide).

### Threads per row in 8-bit multiplies

Q8_0 rows of 4,096 values or more now use 16 threads instead of 8. In a separate test a 4,096 x 2,048 multiply took 19 us instead of 32,
but Qwen4, which has that size, was no faster (16.5 ms per token both ways). Qwen3-8B Q8_0 gained about 2% per token without its draft
model, and Ouro nothing. The largest multiplies already read 640-740 GB/s, close to the limit measured below for plain reads.

### Weights with short rows were read one token at a time

Qwen4 read prompts at 1,480-1,730 tok/s in a test program but at 940-1,040 through the server. The difference was one written
token. When a model first writes, the backend rearranges its quantized weights into a layout that is faster for writing, and the server
writes during its warm-up. From then on, prompts use the kernel for that layout. For rows under 1,024 values it took at most 8 tokens,
and wider passes went back to **one launch per token**: 118 launches for every prompt token, half of the card's time in VTune. Qwen4 has
120 such weights (256 and 512 values per row).

The kernel could already run many chunks of tokens in one launch. Short rows now use that, in chunks of 8:

| Qwen4-35B-A3B Q4_K_M, reading | Before | After |
|---|---|---|
| About 13,000 tokens of source code | 876-955 tok/s | 1,506-1,514 tok/s |
| The speed check's text | 919 tok/s | 1,336 tok/s |

Reply speed did not change. The loss over 8,192 tokens of text was 1.4416 before and 1.4410 after. Qwen3-8B, Inkling 2 Mini and Ouro
have no such weights here, and gave the same words at the same speed. In very long chats the gain should be smaller: at 80,000 tokens two
attention steps take about half of the time. The long-chat figures above were measured before this change.

If your own timing tool never writes a token before it reads a prompt, it will not show this kind of problem.

### Weights with short rows were also fetched one row at a time

The question was whether several chats slow each other down while Qwen4 reads their prompts. They do not: 2,048 tokens took 1.24 s from one
chat and 1.21 s from four. But one multiply, by Qwen4's 256 x 8,192 gate weights, took a quarter of the time in both cases: 0.96 ms for
512 tokens.

It had two causes, and the obvious one was the smaller:

1. Short rows ran in chunks of 8 tokens, wider weights in chunks of 64. Allowing 64 for both made prompts only 6-7% faster, and a
   128-token prompt 6% slower.
2. Rows under 1,024 values were fetched row by row, because the card's 2D block loads need at least 64 bytes per row. That limit was
   applied to whole weights, but only their small parts (scales, high bits) have rows that short. A Q8_0 row of 256 values has 256 bytes.
   Every part with 64 bytes or more now uses block loads.

With block loads, 32 tokens per chunk is the best size for short rows. Wider chunks make too few threads to fill the card.

| 256 x 8,192 weights, 512 tokens | Before | After |
|---|---|---|
| Q8_0 | 940 us | 131 us |
| Q6_K | 538 us | 144 us |
| Q4_K | 251 us | 138 us |

| Qwen4-35B-A3B Q4_K_M, reading | Before | After |
|---|---|---|
| One chat, 2,048 tokens | 1,716 tok/s | 2,268 tok/s |
| Four chats, 512 tokens each | 1,749 tok/s | 2,325 tok/s |
| One chat, 128 tokens | 1,054 tok/s | 1,276 tok/s |
| 2,530 tokens through the server | 1,532 tok/s | 1,982 tok/s |
| 9,167 tokens through the server | 1,568 tok/s | 2,035 tok/s |

The first three rows are medians of 5 runs in a test program. The server figures leave out the first prompt of each length, which is
slower. Reply speed did not change. The error against exact arithmetic is as small as before (about 6e-8), and the loss over 10,240
positions was 1.3666 before and 1.3653 after. The raw output is not identical: the last digit of some products changes, and Qwen4
magnifies that. The old engine differs from itself just as much, between a prompt read before and after its first written token.
Qwen3-8B, Ouro and Inkling 2 Mini ran at the same speed as before.

### Expert multiplies repeated work in prompts

In a prompt, the backend sorts the tokens by expert, packs the input rows of each expert, and multiplies all experts in one launch. A
layer does that three times: gate, up and down. In a VTune profile of Qwen4, a third of these steps' card time was not multiplying:

| Per 2,048 tokens | Time | What was wasted |
|---|---|---|
| Multiplying | 197 ms | |
| Packing the input | 90 ms | Gate and up pack the same input. The kernel also filled room for 12,032 rows, the worst case, for 4,096 real ones |
| Sorting by expert | 16 ms | The same result three times |

A layer now sorts once, gate and up share the packed input, and the packing kernel skips empty tiles (`GGML_SYCL_MMID_SHARE=0` turns this
off). Before sharing, the graph loop checks that no step in between writes over the ids or the input.

The first version of the packing kernel made the down step slower. It packed 256 values per thread, which left too few threads. With 32
values per thread and small registers, 512 tokens took 430 instead of 470 us for down, and 537 instead of 737 for gate.

| Reading | Before | After |
|---|---|---|
| Qwen4-35B-A3B Q4_K_M, 2,048 tokens in a test program | 2,281 tok/s | 2,507 tok/s |
| Qwen4-35B-A3B Q4_K_M, 9,167 tokens through the server | 2,046 tok/s | 2,232 tok/s |
| Inkling 2 Mini Q8_0, 9,790 tokens through the server | 1,389 tok/s | 1,453 tok/s |

This changes no maths, so the output has to be the same bits, and it is: all 57 million scores compared on Qwen4 and 46 million on
Inkling. Reply speed did not change, and Qwen3-8B and Ouro, which have no experts, kept their speed.

### Expert multiplies converted weights twice and multiplied empty columns

Reading the machine code of the grouped multiply showed two kinds of wasted work:

1. Weights went from 32-bit to half precision, back to 32-bit and then to BF16, the format the matrix units use here. They now go to BF16
   directly, which also rounds once instead of twice.
2. A tile holds 32 tokens of one expert. With 256 experts and 8 per token, an expert gets 16 of 512 tokens on average. Tiles with 16 or fewer
   now skip the empty half.

| Instructions per step of the loop | Before | After |
|---|---|---|
| IQ4_XS | 418 | 299 |
| Q4_K | 471 | 325 |
| Q5_K | 506 | 362 |
| Q6_K | 531 | 405 |

| Qwen4-35B-A3B Q4_K_M, reading in a test program | Before | After |
|---|---|---|
| One chat, 2,048 tokens | 2,670 tok/s | 2,728 tok/s |
| One chat, 512 tokens | 2,670 tok/s | 2,746 tok/s |
| One chat, 128 tokens | 1,462 tok/s | 1,547 tok/s |

The gain is much smaller than the instruction counts suggest: these steps took 187 instead of 212 ms per 2,048 tokens. The likely reason is
memory. Each 512 tokens read up to all 20.7 GB of expert weights again, as much as 443 GB/s over the whole step, and we have measured about 700 GB/s
at best. Reading more tokens per step helped more than a faster kernel: see the next section.

The mean loss over 10,240 positions was 1.36528 before and 1.36575 after. All 1,684 expert multiply cases of `test-backend-ops` match the processor.
Reply speed did not change on Qwen4, Inkling 2 Mini, Qwen3-8B, Ouro or Ternary Bonsai.

The machine code can be read without using the card: build one source file with `-fsycl-targets=spir64_gen` and `-device pvc`, with
`IGC_ShaderDumpEnable=1` and `IGC_DumpToCustomDir` set.

### Larger reading steps

llama.cpp reads a long prompt in steps of 512 tokens (`-ub 512`). With 8 of 256 experts per token, every step can need nearly all experts, so
their weights are read again each time. Larger steps read them fewer times:

| Qwen4-35B-A3B Q4_K_M, reading in a test program | `-ub 512` | `-ub 1024` | `-ub 2048` |
|---|---|---|---|
| One chat, 2,048 tokens | 2,748 tok/s | 3,132 tok/s | 3,292 tok/s |
| Four chats, 512 tokens each | 2,765 tok/s | 3,222 tok/s | 3,394 tok/s |
| One chat reads 2,045 tokens, three write | 2,629 tok/s | 2,978 tok/s | 3,133 tok/s |
| One chat, 512 tokens | 2,772 tok/s | 2,762 tok/s | 2,767 tok/s |
| Working memory on the card | 516 MiB | 1,032 MiB | 2,063 MiB |

Through Studio, a prompt of 9,167 tokens was read at 2,854 instead of 2,389 tok/s, and one of 2,530 tokens at about 2,650 instead of 2,330.
Reply speed did not change. The mean loss over 10,240 positions was 1.3658, 1.3678 and 1.3682. The differences are smaller than their standard
error (0.003 to 0.004).

Inkling 2 Mini Q8_0 has 128 experts, 8 per token:

| Inkling 2 Mini Q8_0, reading in a test program | `-ub 512` | `-ub 1024` |
|---|---|---|
| One chat, 2,048 tokens | 1,739 tok/s | 2,026 tok/s |
| Four chats, 512 tokens each | 1,753 tok/s | 2,068 tok/s |
| One chat reads 2,045 tokens, three write | 1,618 tok/s | 1,860 tok/s |
| One chat, 512 tokens | 1,902 tok/s | 1,898 tok/s |
| Working memory on the card | 787 MiB | 1,584 MiB |

Through Studio with its draft model, a prompt of 9,790 tokens was read at 1,612 instead of 1,455 tok/s, and one of 2,633 tokens at about 1,555
instead of 1,375. With the larger step, 1.2 GB less of the card was free. The mean loss was 1.2154 and 1.2153.

Qwen3-8B has no experts and gains less:

| Qwen3-8B, one chat, 2,048 tokens in a test program | `-ub 512` | `-ub 1024` | `-ub 2048` |
|---|---|---|---|
| Q4_K_M | 3,051 tok/s | 3,223 tok/s | 3,192 tok/s |
| Q8_0 | 3,644 tok/s | not measured | 3,823 tok/s |

The mean loss of Q4_K_M is the same at all three sizes. Through Studio with `-ub 2048` and the draft model, Q4_K_M read 8,958 tokens at 2,815 instead of
2,650 tok/s.

**A trap when you measure this yourself:** the engine changes ordinary weights to its fast layout at the first pass with 8 tokens or fewer. Our first
test program only read long prompts, so it never did. It showed Qwen3-8B Q4_K_M at 1,267 tok/s, less than half its real speed, and a 15% gain that does not
exist in use. Write a few single tokens first. `llama-server` and Studio do this by themselves once they have written a reply.

To do this by hand:

- Set `GGML_SYCL_XMX_MAX_COLS` to the same number as `-ub`. The engine's limit on this card is 512, and wider ordinary multiplies leave the
  matrix units' fast path. We did not measure a larger step without this setting.
- Keep `-b` at least as large as `-ub`. Its default is 2048.
- Check the memory first with `llama-fit-params -fitp on` and the same `-c` and `-ub`. A step of 4,096 with Inkling and a 32,768-token context
  asked for more than the card has and hung the driver for minutes.
- The fast expert multiply takes up to 64 tokens per expert on average. With 8 experts per token that is 2,048 tokens per step for a model with
  256 experts, and 1,024 for one with 128.

Studio does this for the kinds of models we measured. It tries 2,048 and then 1,024 for Qwen4, and 1,024 for Inkling and Qwen3. It stays at 512 if that does not
fit with 4 GB of the card left free, or if part of the model is in system memory. A context length you chose is kept. An automatic one gets slightly shorter.

### Linear attention started more threads than the card has

Most of Qwen4's layers use linear attention (gated delta net). Its kernel started one thread per state column: 128 columns for each of
32 heads is 4,096 threads. The Max 1100 runs 3,584 at once, so the last 512 threads needed a second round, almost as long as the first,
with most of the card idle.

Each thread now works on two columns and loads the input of two tokens at a time. That makes 2,048 threads, which fit in one round.

| Measured | Before | After |
|---|---|---|
| The kernel alone, 512 tokens of one chat | 863 us | 469 us |
| The kernel alone, 128 tokens of each of four chats | 567 us | 341 us |
| Qwen4-35B-A3B Q4_K_M, 2,048 tokens in a test program | 2,516 tok/s | 2,678 tok/s |
| Qwen4-35B-A3B Q4_K_M, 9,167 tokens through the server | 2,219 tok/s | 2,342 tok/s |

The output is the same bits as before, on all 57 million scores compared. Some variants we tried changed the last digits, because they
computed the exponential in a different way, so we kept the original one. Reply speed did not change.

When a kernel is slower than its work suggests, compare its thread count with what the card can run at once: 3,584 threads with 128
registers each, or 1,792 with 256. Going slightly over can almost double the time.

### The 2-bit format Q2_0 had no fast kernel

`Q2_0` weights only ran in a general kernel, with no fast Intel version for single tokens (ESIMD) or prompts (matrix units). The K-quants and
`Q8_0` have both. Ternary Bonsai 2.5 27B uses `Q2_0`, and every dense layer went the slow way.

The fast kernels need the weights in another order on the card. `Q2_0` stores 64 weights and their scale together. Now, at the first use, four such
blocks become one group of 256: first the 2-bit codes of the whole weight, placed as in `Q2_K`, then all scales. The existing loads
then fit, and `Q2_0` is simply a format with one scale per group. The two multiplies before a GLU step can run as one, as for other formats.
Weights whose rows are not a multiple of 256 stay in the old order and use the old kernel.

| Ternary Bonsai 2.5 27B Q2_0 | Before | After |
|---|---|---|
| Replies | 12.6 tok/s | 32.6 tok/s |
| Prompt of 9,396 tokens | 357 tok/s | 1,129 tok/s |
| Question about a picture | 6.7 s | 2.5 s |

The figures come from `server/tests/new_model_card.py`, one run before and two after, which agreed. All 10 answers were right every time, and 9 had the same words as before; a long story came
out different, as the new kernels round differently. All 375 `Q2_0` cases of `test-backend-ops` that the card supports match the processor.
The first load took 109 seconds, most likely to compile the new kernels, and the second 36. Qwen3-8B, Qwen4, Ouro and Inkling 2 Mini ran at the same
speed as before, within about 2%.

### Fewer instructions did not make 2-bit replies faster

With that kernel, Bonsai's replies used about 250 GB/s of the roughly 700 the card can read. Timed step by step, about half of a token went to the
large multiplies, which ran at 330 to 430 GB/s, and most of the rest to about 1,400 small steps of a few microseconds each.

The kernel turns every 2-bit weight into a 32-bit number. PVC has a packed dot product (`dp4a`) that multiplies 64 small integers in one
instruction, so that looked like the answer. The first version needed about half the instructions per row, gave correct results, and was up to
twice as **slow**. It read one row's weights, summed them, then read the next row, and every thread rounded the incoming numbers again.

What helped was less waiting for memory:

- Ask for all weights a thread needs, two rows of 512 weights each, before the first sum.
- Round the incoming numbers once per multiply, in a small job of its own, instead of in every thread. They become two signed bytes each, which
  `dp4a` can use. The error is about 3 parts in 100,000. With one byte it would be 7 in 1,000.

| Multiply alone, 2-bit weights | Before | After |
|---|---|---|
| 5120 to 17408 | 58.5 us | 45.8 us |
| 17408 to 5120 | 55.9 us | 47.8 us |
| 6144 to 5120 | 25.4 us | 21.6 us |
| 5120 to 1024 | 12.2 us | 9.2 us |

| Ternary Bonsai 2.5 27B Q2_0, one chat | Before | After |
|---|---|---|
| Time per token, same load, switch off and on | 29.8 ms | 24.4 ms |
| Replies in Studio's loader | 32.9 tok/s | 39.5 tok/s |
| Loss over 640 tokens, one token at a time | 1.32316 | 1.32315 |

Both versions put the same token first all 640 times, and all 10 questions were answered correctly again. All 375 supported `Q2_0` cases of `test-backend-ops`
match the processor. Prompts use the matrix units and did not change. This works for every model in `Q2_0`, and for no other format.
Qwen4, Inkling 2 Mini, Qwen3-8B and Ouro, which use other formats, ran at the same single-chat speed as before, within about 2%.
`GGML_SYCL_Q2_0_ROUND=0` brings the old kernel back.

A first attempt at doing the sign flips and the Hadamard transform in one job gained nothing, about 6 us either way, because it also changed how the
transform was calculated. The next section keeps the old calculation.

### Small steps: state read and written in the same place

Two groups of small steps in linear attention layers now run as one job each:

- **Short convolution.** Joining the saved state with the new token, storing the new state and filtering were three jobs, and the join alone took
  26 us for one token. llama.cpp already had a combined version, but it refused whenever the state is read from the memory it is saved to. That is
  always so while a reply is written, so it never ran there. It is safe when one thread handles a whole channel, because that thread reads the
  state before it stores the new one. This holds for up to eight tokens. For more, the state is copied first. `GGML_SYCL_FUSE_CONV_STATE=0` turns it off.
- **Signs and Hadamard.** Models with folded weights, such as Ternary Bonsai, flip signs and transform the input of almost every multiply, 258 times per
  token. The transform now applies the signs while it reads, and the change of head order where there is one. `GGML_SYCL_FUSE_HADAMARD=0` turns it off.

| One chat, same load, switches off and on | Before | After |
|---|---|---|
| Ternary Bonsai 2.5 27B Q2_0 | 24.5 ms per token | 22.8 ms |
| Qwen4-35B-A3B Q4_K_M | 16.6 ms per token | 16.0 ms |

The loss over 640 tokens was the same to five decimals for both models, with the same first token every time. `test-backend-ops` has new cases for both.
In Studio's loader Bonsai writes 42.5 instead of 39.5 tok/s, reads a prompt of 9,396 tokens at 1,185 instead of 1,133 tok/s, and gave the same 10 answers.
Inkling 2 Mini, Qwen3-8B and Ouro, which have no such steps, stayed within about 3%.

If a combined step exists but a model does not get faster, time the steps (`PROFILE 1` in the file named by `GGML_SYCL_CONTROL`) and check that it runs at all.

### Stream mixing: more outputs per thread

In the step timing, Qwen4's largest "normalizations" were really its stream mixing, 80 times per token. A combined step is listed under the name
of its first part. Each mix reads 4.5 MB of weights in two dependent jobs. Kernels with block reads (`GGML_SYCL_HC_BLOCK`, 0 turns them off) were
compared in a separate test:

| One mix, both jobs | Before | After |
|---|---|---|
| 1 token | 25.6 us | 19.8 us |
| 4 tokens | 35.7 us | 24.9 us |

- **What helped** was more work per thread in the second job: 8 outputs for one token, 2 for four tokens. Both jobs used large registers. That
  has changed since, see Changing the register mode below.
- **What did not help:** asking for all weights before the first sum, which had sped up the 2-bit multiply, changed little by itself. Fetching the
  second job's weights into the cache during the first was often slower. Two empty jobs take 4.7 us.
- **Query and key norms.** Linear attention normalizes two tensors of the same shape one after the other. They now run as one job
  (`GGML_SYCL_FUSE_NORM_PAIR`), which gives the same numbers as before.

| Same load, switches off and on | Before | After |
|---|---|---|
| Qwen4-35B-A3B Q4_K_M, 1 token | 16.13 ms | 15.79 ms |
| Qwen4-35B-A3B Q4_K_M, 4 tokens at once | 24.28 ms | 23.59 ms |
| Ternary Bonsai 2.5 27B Q2_0, 1 token | 22.82 ms | 22.70 ms |

The new mixing adds in another order, so the last digits differ, and Qwen4 then words some replies differently. To tell rounding from a mistake,
both versions were compared with the separate steps on the same text:

| Compared with the separate steps | Before | After |
|---|---|---|
| Other best word, 1,024 tokens one at a time | 4.2% | 3.8% |
| Other best word, 3,072 tokens in groups of 8 | 7.0% | 6.4% |
| Loss, one at a time | +0.005 +- 0.014 | +0.006 +- 0.013 |
| Loss, groups of 8 | -0.010 +- 0.012 | +0.002 +- 0.012 |

Compared directly, the new version's loss was 0.012 +- 0.010 higher than the previous one's in groups of 8, and level one token at a time.
Qwen4 sometimes refuses to repeat a code word from a message. Over 40 such messages it repeated 25 with the separate steps, 28 before and 27 after,
so judge a change like this by many prompts, not by one.

### Small 16-bit matrices: one thread per row waits 32 times

Comparing each multiply with the speed of the card's memory showed a surprise in Qwen4. A 0.5 MB BF16 multiply took as long as an 18 MB Q8_0 one. The
general kernel for one token gives each row one thread, which reads 64 values two at a time, waits, and repeats that 32 times for 2,048 columns. So
128 rows take as long as 512. The new kernel puts four threads on a row and reads 1 KB at a time (`GGML_SYCL_MMV_16BIT_BLOCK`, 0 turns it off).

| BF16 matrix, one token, separate test | Before | After |
|---|---|---|
| 2,048 x 128 | 27.1 us | 4.3 us |
| 2,048 x 512 | 26.6 us | 7.2 us |
| 2,048 x 2,048 | 30.9 us | 20.8 us |
| 2,048 x 8,192 | 71.1 us | 51.9 us |

Qwen4 has 20 of the two small sizes per token. Its replies went from 15.77 to 15.31 ms per token, 3% faster. Four tokens at once take another path and
did not change. Qwen4 repeated 27 of 40 code words and got 23 of 24 sums right both with and without it. F16 matrices use the same kernel, checked
for correctness but not timed.

To find such cases, divide the bytes each step reads by its time. What is left in Qwen4's multiplies by that measure: the experts run at about 290 GB/s
and the large Q8_0 ones at 450 to 575, against about 700 for plain reads.

A note on testing: the CPU rounds the input of a BF16 multiply to 16 bits first. With a single output row the sum is sometimes near zero, and then even
a correct kernel misses the error limit of `test-backend-ops`, about 4% of the time in a simulation. Use three rows or more there.

### The shared expert: four launches for one small sum

A Qwen4 layer ends by scoring its shared expert, turning the score into a weight with a sigmoid, multiplying the shared expert's output by it and adding
the result to the other experts. That is one sum over 2,048 values and a multiply-add, but it took four launches, and each launch costs more than its
maths. Now it is one launch (`GGML_SYCL_FUSE_SHARED_GATE`, 0 turns it off). Each token gets one work-group of eight threads. A thread reads its 256
columns of all four inputs at once, the threads add up the score in shared local memory, and each then writes its own columns.

| The four steps, separate test | Four launches | One launch |
|---|---|---|
| 1 token | 14.2 us | 2.9 us |
| 4 tokens | 14.7 us | 3.0 us |
| 512 tokens | 35.4 us | 10.7 us |

The four launches in this table are a simple stand-in, not the engine's own kernels. 64 to 512 columns per thread were all within 10% of each other.

| Qwen4 | Separate | Combined |
|---|---|---|
| 1 token at a time | 15.42 ms | 14.76 ms (4.4% faster) |
| 4 tokens at once | 23.69 ms | 23.08 ms (2.6% faster) |

The loss over 640 tokens did not change measurably (0.863 before, 0.847 after, +-0.024), and the best next word was the same for 613 of them. Rounding
differs slightly, so replies can be worded differently. With the combined step Qwen4 repeated 25 of 40 code words instead of 27 (6 lost, 4 gained, which
is within chance) and got 23 of 24 sums right both ways. Any model whose layers end in the same four steps uses it, if its width is a multiple of 256 up
to 8,192.

### Picking the experts, and small 32-bit matrices

Before a layer with experts can run them, it scores all of them with a small 32-bit matrix, turns the scores into percentages and picks the best few.
Both parts now have their own kernels for these cards, in `small-block.cpp`:

- **Picking** (`GGML_SYCL_TOPK_BLOCK`, 0 turns it off): one thread handles all of a token's scores in its registers. It covers 32 to 512 experts in
  the common sizes, with up to 32 picked. Larger counts and models with expert groups use the older code.
- **Small 32-bit matrices** (`GGML_SYCL_F32_BLOCK`, 0 turns it off): up to 256 rows of 1,024 to 8,192 columns, for 1 to 8 tokens. Eight threads share
  a row, and each reads 256 columns at once. The older kernel already read in blocks, so the gain is smaller than for 16-bit matrices.

| Separate test | Before | After |
|---|---|---|
| Picking, Qwen4's kind | 12.3 us | 4.9 us |
| Picking, Inkling's kind | 11.8 us | 4.8 us |
| Qwen4's score matrix, 1 token | 9.4 us | 7.0 us |
| Qwen4's score matrix, 4 tokens | 16.3 us | 9.6 us |

The new picking chose the same expert in all 47,212 comparisons.

| Qwen4, both parts together | Before | After |
|---|---|---|
| 1 token at a time | 14.75 ms | 14.37 ms (2.6% faster) |
| 4 tokens at once | 23.09 ms | 22.32 ms (3.5% faster) |

The loss over 640 tokens did not change measurably (0.847 before, 0.842 after, +-0.016), and the best next word was the same for 618 of them.

**Do not judge a model with a drafter by one reply.** In the usual test, one 128-token reply, Inkling fell from 59.5 to 52.0 tokens per second with these
kernels. They were not slower. Rounding had changed the wording, and the drafter's guesses fitted the new wording less well. Twelve prompts in one load,
with the kernels switched off and on:

| Inkling with its drafter, 12 prompts | Off | On |
|---|---|---|
| Time per pass | 45.98 ms | 45.19 ms |
| Tokens per pass | 2.55 | 2.56 |
| Tokens per second | 55.4 | 56.7 |

Single prompts moved by up to 12% down and 19% up, so the 2% between the averages is within chance. Compare the time per pass, which does not depend on
the guesses, and use many prompts.

### Changing the register mode

Every change between kernels with 128 and 256 registers costs 2.9 us on this card (measured in
[how the card behaves](intel-max-1100-findings.md#registers)). Qwen4's stream mixing used 256, 80 times per token, and the steps around it use 128. Both
mixing kernels now use 128 as well, with one output per thread in the second (`GGML_SYCL_HC_SMALL_GRF`, 0 goes back to 256). Models with more than 8,192
values over all streams keep 256, because their weights do not fit in the smaller registers.

| One mix, separate test | 256 registers | 128 registers |
|---|---|---|
| 1 token, mixes repeated | 19.9 us | 20.1 us |
| 1 token, a small step after each mix | 25.3 us | 17.8 us |
| 4 tokens, a small step after each mix | 30.7 us | 27.8 us |

Repeated, both look the same, which is why we had not noticed.

| Qwen4, same load | 256 registers | 128 registers |
|---|---|---|
| 1 token at a time | 14.43 ms | 14.16 ms (1.9% faster) |
| 4 tokens at once | 22.40 ms | 22.29 ms (0.5% faster) |

In the engine the gain is less than half of what the separate test suggests. With several tokens at once, other steps still used 256, see below. Qwen4's replies to 40 test prompts
had the same words in both modes, and the loss over 640 tokens was identical. The other four models do not use this mixing and kept their speed.

**Several tokens at once.** Several chats, or a draft model, put 2 to 8 tokens in one step. Two more kinds of steps used 256 registers then
(`GGML_SYCL_BATCH_SMALL_GRF`, 0 goes back): the expert scores, and gate, up and activation of a feed-forward in one job. Each was timed with a small step
after it, as in the engine:

| Step | Tokens | 256 registers | 128 registers |
|---|---|---|---|
| Qwen4 expert scores, 2,048 x 256 | 2 / 4 | 12.5 / 13.1 us | 6.9 / 7.0 us |
| Inkling expert scores, 2,304 x 128 | 2 / 4 / 8 | 11.5 / 12.2 / 15.7 us | 6.1 / 6.3 / 7.9 us |
| Qwen4 shared expert, 2,048 x 512 Q8_0 | 2 / 4 | 15.3 / 15.8 us | 10.0 / 13.3 us |
| Ouro feed-forward, 2,048 x 5,632 Q8_0 | 4 | 58.3 us | 57.0 us |
| Qwen3-8B feed-forward, 4,096 x 12,288 Q4_K | 5 | 95.7 us | 107.1 us |
| Qwen3-8B feed-forward, 4,096 x 12,288 Q8_0 | 5 | 186.2 us | 211.2 us |

So the scores now always use 128. The feed-forward does up to 2 million weights and 4 tokens, and larger ones keep 256.

| Same load | Tokens at once | 256 registers | 128 registers |
|---|---|---|---|
| Qwen4 | 2 | 18.91 ms | 18.61 ms (1.6% faster) |
| Qwen4 | 4 | 22.21 ms | 21.94 ms (1.3% faster) |
| Inkling | 2 / 4 / 8 | 35.70 / 43.91 / 55.81 ms | 35.47 / 43.75 / 55.57 ms (within the noise) |

The scores are added in another order, so the last digits differ and Qwen4 words some replies differently. A first test of 640 tokens had its loss 0.015 +- 0.015
higher, on the edge of chance. A second one of 1,920 tokens of other text gave -0.001 +- 0.010, and a third way of adding the same numbers changed the best
word about as often (130 against 137 times), so this is rounding. Qwen4 repeated 32 of 40 code words instead of 31 and got all 24 sums right both ways.

To see which mode the compiler gave a kernel, look for `grf_count` in the driver's saved kernels (`~/.cache/neo_compiler_cache`).

### Expert multiplies of a few tokens: fewer rows per thread

The grouped multiply of the experts was made for prompts. Each thread takes 32 rows of one expert and 256 registers. 8-bit Inkling uses it for every
step with 2 or more tokens, so for several chats and for each pass with its draft model. Qwen4 uses it there only in its 8 layers with IQ4_XS weights, the
others have their own kernel for up to 8 tokens. With few tokens, 32 rows per thread leave too few threads. A version with 8 rows also fits 128 registers, so
the register mode stays the same (`GGML_SYCL_MMID_FEW_ROWS`, 0 turns it off). It takes up to 64 routed rows, 8 tokens with 8 experts each, with
Q8_0 and IQ4_XS weights. More tokens and other formats were not measured and keep the old version.

| Separate test, a small step after each | Tokens | 32 rows, 256 registers | 32 rows, 128 | 16 rows, 128 | 8 rows, 128 |
|---|---|---|---|---|---|
| Inkling gate and up, 2,304 x 2,304 Q8_0 | 2 | 194.5 us | 289.3 us | 190.9 us | 183.1 us |
| | 4 | 336.8 us | 471.4 us | 333.7 us | 319.6 us |
| | 8 | 558.7 us | 687.9 us | 563.6 us | 552.2 us |
| Inkling down, 1,152 x 2,304 Q8_0 | 4 | 165.9 us | 205.9 us | 162.7 us | 153.2 us |
| Qwen4 gate or up, 2,048 x 512 IQ4_XS | 2 | 106.6 us | 101.1 us | 68.3 us | 68.4 us |
| | 4 | 131.3 us | 124.5 us | 114.6 us | 88.0 us |

Changing only the register mode would have made Inkling slower.

With more tokens the gain is gone, so the limit of 64 rows stays. Separate test, change in time against 32 rows and 256 registers:

| Multiply | Tokens | 16 rows, 256 registers | 16 rows, 128 | 8 rows, 128 |
|---|---|---|---|---|
| Inkling gate and up, Q8_0 | 16 | -1.5% | +0.3% | -0.8% |
| | 1,024 | +22% | +3% | +31% |
| Qwen4 gate or up, IQ4_XS | 16 | 0% | 0% | +12% |
| | 2,048 | +10% | +4% | +23% |
| Qwen4 gate or up, Q4_K | 16 | +24% | +25% | +28% |
| | 2,048 | +40% | +18% | +55% |
| Qwen4 down, Q5_K | 16 | +11% | -1% | +11% |
| | 2,048 | +46% | +9% | +58% |

| Same load | Tokens at once | Before | After |
|---|---|---|---|
| Inkling | 2 | 35.57 ms | 34.23 ms (3.9% faster) |
| Inkling | 4 | 43.74 ms | 42.59 ms (2.7% faster) |
| Inkling | 8 | 55.65 ms | 54.39 ms (2.3% faster) |
| Qwen4 | 2 | 18.64 ms | 18.00 ms (3.5% faster) |
| Qwen4 | 4 | 21.97 ms | 21.43 ms (2.5% faster) |

The results are the same bits: both models had the same loss over 640 tokens, and Qwen4 answered 40 test prompts with the same words.

### Expert multiplies of long prompts: 48 tokens per group

For prompts the grouped multiply sorts the tokens by expert and cuts each expert's tokens into groups of 32. Every group reads the expert's weights
again. With at least 32 routed rows per expert on average, groups of 48 read them less often and still fit 256 registers
(`GGML_SYCL_MMID_WIDE_TILES`, 0 turns it off). Groups of 64 were slower. It covers Q8_0, Q4_K, Q5_K, Q6_K and IQ4_XS weights. In separate tests
the multiply itself was 7-12% faster at 1,024 to 2,048 tokens and about the same at 512.

| Same load | Tokens read | Groups of 32 | Groups of 48 |
|---|---|---|---|
| Qwen4, steps of 2,048 | 2,048 | 3,479 tok/s | 3,543 tok/s (1.9% faster) |
| | 4,096 | 3,390 tok/s | 3,451 tok/s (1.8% faster) |
| | 300 | 2,335 tok/s | 2,338 tok/s |
| Inkling, steps of 1,024 | 1,024 | 2,162 tok/s | 2,195 tok/s (1.5% faster) |
| | 4,096 | 1,766 tok/s | 1,783 tok/s (1.0% faster) |
| | 300 | 1,462 tok/s | 1,463 tok/s |

The scores after each test prompt were the same bits with both: 13 prompts with Inkling, 22 with Qwen4 (with the fix below).

### Qwen4 did not repeat itself in chats over 2,048 tokens

Past 2,048 tokens, Qwen4's sparse attention only looks at the blocks of the chat with the highest scores. A score cannot go below zero, so many
blocks can score exactly 0. When the cut-off fell between equal scores, llama.cpp's SYCL `TOP_K` kept those that a thread reached first, and that
changes from run to run. llama.cpp's own test noted that SYCL "is not deterministic yet". The patch now keeps the earliest of the equal ones
(`GGML_SYCL_TOP_K_ORDERED`, 0 turns it off). It does extra work only in rows with such a tie.

| | Before | After |
|---|---|---|
| One prompt of 2,307 tokens, read 8 times | 6 different results | 1 |
| 22 prompts of 2,048 to 2,825 tokens, read at least twice | 2 did not repeat | all repeat |
| llama.cpp's `TOP_K` tests, with the check for repeating switched on | 37 failed | all 535 passed |
| Reading 4,096 tokens | 3,386 tok/s | 3,386 tok/s |

Lists of up to 8 winners use another kernel, which was not changed or checked for this.

### 64-bit division is very slow

The Max has no hardware for 64-bit integer division, so it is emulated. In a SYCL kernel it is easy to write by accident, because
`get_group()` and `get_global_id()` return a 64-bit `size_t`:

```cpp
const int e = it.get_group(0) / groups;   // emulated, even though groups and e are int
const int n = it.get_group(0);            // 32-bit from here on
const int e = n / groups;
```

In a kernel that reads the expert weights of one token, this change alone took a job from 43 to 23 us (Q4_K, two threads per row).
The first version of that kernel had the 64-bit form and made Qwen4 slower, 51.8 instead of 54.0 tok/s, although a prototype with a
32-bit number was twice as fast as the old code. The same division was fixed in the attention, loop controller, stream mixing, type
conversion and `CONCAT` kernels. That made no measurable difference to Qwen3, Ouro or Inkling. Dividing by a constant power of two is fine.

### Experts of one token

For each token Qwen4 picks 8 of 256 experts per layer. Each needs two input multiplies (gate and up), an activation and an output
multiply. The patch adds two ESIMD kernels for this (`GGML_SYCL_MOE_ESIMD`):

- Gate, up and activation in one job, for SwiGLU and GEGLU.
- A single expert multiply, used for the output and where the first one does not apply.

Both read the f32 input directly, so the input is no longer converted to 8 bits first. The table is a separate test with weights
spread over 3 GB, 8 experts, 2,048 x 512:

| Gate, up and activation | Before (4 jobs) | Now (1 job) |
|---|---|---|
| Q4_K | 45 us | 23 us |
| Q5_K | 51 us | 25 us |

Qwen4 replies went from 54.7 to 57.0 tok/s and gave the same words on three test prompts. Prompts take another path and did not
change. The kernels cover Q3_K to Q6_K. Qwen4's 8 IQ4_XS layers and Inkling's Q8_0 experts still use the older path.

### Qwen4: fewer steps were not enough

Qwen4-35B-A3B keeps four parallel streams (hyper-connections) and mixes them before and after every attention and expert block. That
took 9 small kernels, 80 times per token. Three changes took replies from 51.8 to 54.1 tok/s, faster in all 10 paired runs. Long
prompts did not change.

- **Stream mixing in 3 kernels** (`GGML_SYCL_FUSE_HC`). This cut a token from 2,020 to 1,492 steps, but gave only about 2%. The
  CPU handed over its work 3 ms sooner, but the card finished at nearly the same time. VTune showed why: the 8-bit multiplies being
  replaced were already fast (7.8 us each), so the combined kernels only matched them. It runs for one token, Q8_0 mixing weights
  and Max cards. Other cases use the separate steps.
- **Joining short rows.** When an input is not stored contiguously, `CONCAT` started one work-group per row. Qwen4 joins 8,192 rows of 4
  values for each convolution, 15 us each time. The work-groups are now filled across rows.
- **Expert scores.** Small f32 products with long rows now use block reads. A 256 x 2,048 product took 6.2 us instead of 13.0 in a
  separate test.

In that test, large registers (`grf_size<256>`) halved the time of the kernel that reads the mixing weights from memory (about 21 to
10 us), most likely because half as many threads compete for memory. They slowed the f32 products down, so test each kernel both ways.

Qwen3-8B Q4_K_M and Ouro gave identical answers at the same speed on this build, and Inkling's plain passes took the same time (24.9 against
25.0 ms).

The lesson is to profile the card before combining steps. A token spends about 17 of its 18-19 ms computing on the card, so here
the kernels themselves have to get faster. The largest left are the 8-bit multiplies (4.1 ms), the expert multiplies (2.6 ms) and
expert selection (0.6 ms).

### Drafting on Inkling

Before the grouped expert setting, Inkling's DFlash2 model lowered the average from 36.7 to 33.2 tok/s, because a pass over
several tokens cost about four times a single token. With the setting on, drafting wins on average, but wrong guesses still
cost time. `--spec-draft-p-min` makes the drafter stop guessing once its confidence drops below a limit.

| Inkling 2 Mini Q8_0, tok/s | No drafting | 7 guesses, no limit | Limit 0.3 | Limit 0.5 | Limit 0.7 |
|---|---|---|---|---|---|
| Explain tides | 36.5 | 31.5 | 32.4 | 35.2 | 36.6 |
| Short story | 36.5 | 41.3 | 41.4 | 46.5 | 43.6 |
| Advice on adopting a dog | 36.7 | 38.3 | 39.0 | 42.4 | 41.5 |
| Code | 36.5 | 47.1 | 52.5 | 53.3 | 49.7 |
| Math | 36.5 | 62.9 | 63.1 | 65.1 | 64.2 |
| Fixing text | 36.5 | 52.7 | 52.7 | 57.2 | 50.7 |
| Question on a 4,850-token text | 31.8 | 30.9 | 31.5 | 38.0 | 37.3 |
| Question on a 9,700-token text | 30.8 | 28.4 | 29.5 | 32.2 | 36.1 |

The app uses 7 guesses with a limit of 0.7, the only one tried that was not slower than no drafting on any question in this run.
A limit of 0.5 was about 1% faster overall. This table was measured before layer mixing was combined for several tokens. With that
in place the average stayed at about 43 tok/s: small rounding differences changed the wording, and with it how many guesses were
accepted. Six questions got 3-12% faster, the short story fell to 37.3, and the question on the 4,850-token text fell to 30.5,
just below the 31.5 without drafting. After the second round of prompt work the average was 45 tok/s against 35 without drafting, and
no question was slower. So drafting helps on average, but the wording decides how much, and a reply can end up slightly slower. These are single 200-token replies at temperature 0, so differences of a few percent may be
noise. Longer chats and higher temperatures are not tested. `DRAFT_SETTINGS` in
[gguf_engine.py](../server/gguf_engine.py) holds the numbers.

The app loads `gguf/draft/<model name>.<type>.gguf` with every model file whose name starts with `<model name>`, where the type is
llama-server's `--spec-type` without `draft-`. [fetch_drafter.py](../server/fetch_drafter.py) downloads and converts the ones
for Qwen3-8B (the default) and Inkling 2 Mini (`fetch_drafter.py inkling-2-mini`), and the setup script offers both. Inkling's needs
one small tensor from the full 19.5 GB model, so the script downloads only that part of the file.

| Tokens in the chat | Q8_0, no drafting | Q8_0, 4 guesses | Q4_K_M, no drafting | Q4_K_M, 4 guesses |
|---|---|---|---|---|
| 850 | 57 tok/s | 97-114 | 73 tok/s | 125-152 |
| 4,600 | 53 tok/s | 83-91 | 66 tok/s | 106-109 |
| 9,400 | 48 tok/s | 70-73 | 59 tok/s | 93-95 |
| 18,800 | 43 tok/s | 59-63 | 50 tok/s | 68-72 |

The ranges are two different requests about the same text, 100 tokens each.

**Attention for a few tokens.** The single-token kernel described above now also takes passes of 2-8 tokens, which is what checking
drafted tokens needs. Each token gets its own chunks. They read the same cells, so most repeat reads should come from the L2 cache.

| Time for a pass of 5 tokens | Qwen3-8B Q8_0 | Ouro 2.6B Q8_0 |
|---|---|---|
| 150 tokens in the chat | 21.7 -> 21.0 ms | 53.6 -> 47.5 ms |
| 1,500 | 25.2 -> 21.9 ms | 63.9 -> 54.8 ms |
| 3,000 | 28.7 -> 22.8 ms | 76.0 -> 60.6 ms |
| 5,000 | 33.8 -> 23.7 ms | 97.2 -> 69.4 ms |
| 8,000 | 40.9 -> 25.4 ms | not measured |

With exact weights its output matches one token at a time to a normalized squared error of 5e-5 or better at 48 positions, against
up to 7e-2 with the original kernels. `GGML_SYCL_FA_ONE_TOKENS` sets the most tokens per pass (default 8, up to 16).

**Rotary position into the cache.** The backend had a combined kernel for this that nothing called. The patch connects it
and adds the multi-section variants (M-RoPE). It is correct, but made no measurable difference on Qwen3-8B or Ouro.
`GGML_SYCL_FUSE_ROPE_CACHE=0` turns it off.

Every combined kernel checks tensor shapes and memory overlap first, and falls back to the original steps if anything
does not fit.

### Repeatable results

With default settings, the same prompt at temperature 0 gave slightly different probabilities on every run. The text
usually stayed the same, but sometimes changed. The cause was oneDNN's matrix multiply, used while reading prompts.
Calling `primitive_attr.set_deterministic(true)` fixes it.

| Reading a prompt of 2,100-2,400 tokens | Default | Deterministic | oneDNN off |
|---|---|---|---|
| Ouro 2.6B, Q8_0 | 760 tok/s, varies | 759 tok/s, identical | 735 tok/s, identical |
| Qwen3-8B, Q8_0 | 1,250 tok/s, varies | 1,219 tok/s, identical | 1,165 tok/s, identical |
| Inkling 2 Mini, Q8_0 | 242-304 tok/s, varies | 286-290 tok/s, identical | not tested |

Inkling 2 Mini was not tested with oneDNN off. With the deterministic mode, six runs across two fresh loads were
identical; without it, all three runs differed.

### Wrong softmax results at some sizes

`ggml-sycl/softmax.cpp` reserves too little work-group memory. It stores one value per sub-group and then the whole row,
but only leaves room for 16 sub-groups, while large rows use 32 or 64. The card rounds the reservation up, which hides
the problem except for rows of 481-496 and 961-1008 values, where the end of the row is lost. The normalized squared
error was 3-5% at the sizes measured.

llama.cpp grows its chat cache in steps of 256 cells, so normal chats skip those sizes. Other uses of softmax might not.
With the fix, every row size from 1 to 2,100 is correct, as are the larger sizes tested up to about 9,000. llama.cpp fixed
the same bug on 2026-12-25 (#35708), after the commit listed above.

### Things that did not help

- **SYCL graph replay** (`GGML_SYCL_ENABLE_GRAPH=1`): 20.8-20.9 tok/s against 21.5-21.9 without it. Replay makes launches
  cheaper for the CPU, but the card still has to run every kernel.
- **Driver and CPU thread settings:** no gain.
- **Skipping loops:** not used, by choice. The aim is to run each model as its authors designed it.

## How changes are checked

1. **Unit tests.** `test-backend-ops` compares the GPU with the CPU: 146 small-product cases, 10 loop-controller,
   15 layer-mixing, 82 short-convolution (77 used the combined kernel, 5 fell back) and 459 general matrix cases, all
   passing. The 8 expert-sum cases pass as well (7 combined, 1 fell back because it has too many experts), and so do all 694
   expert-selection cases (404 combined, the rest fell back), all 28 attention cases, all 255 softmax cases and all 8 activation cases (7 combined, 1 correctly not). For the
   flash attention kernel, 105 new cases cover chats of 32 to 8,192 cells, and 450 more cover 2-16 tokens per pass. All 4,905 flash
   attention cases that were run pass. The attention, loop-controller,
   layer-mixing and most of the small-product cases are new; the convolution tests were
   already in llama.cpp.
2. **Long-reply check.** [long_reply_check.cpp](../server/tests/long_reply_check.cpp) feeds the same 600 tokens one at a
   time with a change off, off again, and on, then compares the model's output at every step. Two runs of the same code
   matched exactly. With the convolutions combined, the top word matched at 593 of 600 steps, and at 595 with the layer
   mixing combined. The expert sum also gave 593, expert selection 590 and the attention change 592 (measured just before its
   key-query step was limited to longer chats). The combined activation matched at all 600, and so did the flash attention kernel on
   Qwen3-8B and Ouro. The other differences did not grow over time, which points to rounding rather than a bug in saved state.
3. **Speed.** Same build, change off and on, two 150-token replies and one after a 1,466-token prompt.
   With the matrix units on, all 6,312 matrix-multiply cases pass, including the fused and mixture-of-experts ones.
4. **Other models.** Qwen3 and Ouro are rerun on every new build.

## Making full-size models load the first time

Nemotron Labs Dory 1.0 4B showed three ways a full-size model can fail before the card is even involved:

- **The library was too old.** transformers 4.57.6 knows 421 model types, 5.27.1 knows 849, Dory among them.
- **The download was a changed copy.** It had the original's weights, but its config listed 36 layer types for 72
  layers, and it brought code that did not match the weights. Studio now prefers the library's own code. If a model
  cannot load and its model card names an original with the same weights (compared by checksum), Studio fetches the
  original's settings and keeps the replaced files in `replaced-files`. Discover offers the original instead of such a copy.
- **The error suggested another download,** which would not have helped. Errors now say what is wrong and what to do.

With the original's settings (2 loops) Dory writes about 14 tokens/s at full size and uses 8.1 GB on the card. With 4 loops it
writes about 8 tokens/s.

**Code written for transformers 4 can be silently wrong on version 5.** Ouro's own code loaded without an error and
then wrote only `<think>`. Models that bring such code therefore run in a process of their own with transformers
4.57.6 (`server/older_engine.py`), where Ouro's reply matches the earlier one. Studio's own Ouro engine does not use
that code and is not affected.

Every model now writes a short test reply while loading, so one that cannot write fails there and not in the first chat.
The checks are in `server/tests/full_models_test.py`.

**Repeatable replies at full size.** At temperature 0 the full-size engine gave one of two test questions two different
replies, four times each in eight tries. PyTorch asks oneDNN for repeatable maths only when
`torch.backends.mkldnn.deterministic` is on, and it is off by default. With it on, both questions gave the same reply six
times out of six over two runs, at the same speed (about 39 tokens/s).

## vLLM for several chats at full size

Studio's own engine for full-size models answers one chat at a time. vLLM (0.36.0, its authors' container for Intel cards) answers
several together. Its kernels include code compiled for the Max, although its authors list only Arc Pro cards as tested.

Qwen3-8B at full size (bf16) on the Max 1100, each engine alone on the card:

| | Studio's engine | vLLM |
|---|---|---|
| 1 chat | 39.9 tokens/s | 38.8 |
| 2 chats together | one at a time | 76.6 |
| 4 chats together | one at a time | 151.0 |
| 8 chats together | one at a time (39.6) | 294.7 |
| Reading 1,024 tokens | 7,076 tokens/s | 10,155 |
| Reading 4,096 tokens | 6,150 tokens/s | 10,638 |
| First word of a short question | 48 ms | 41 ms |
| Loading | 16 s | 93 s, of which 28 s compiling |

Loaded through Studio, with 4 and then 8 chats, it took 102 and 87 s. Each included about 23 s of compiling, because vLLM keeps
compiled code for one number of chats and one context length. Each of 4 chats got 40,960 tokens of context, and each of 8 chats 23,296 (now
rounded down to 22,528). All chats answered with their own code word, and the card's memory was free again after ejecting.

So for one chat there is nothing to gain and the load takes longer. For several chats vLLM is about 7 times as fast.

**Replies are not identical.** At temperature 0 the two engines' replies first differed after 28 to 200 tokens. In vLLM, 4 of 8 replies were
the same with eight chats together as alone. Different batch sizes round differently in 16-bit maths, so this is expected, but
it means a reply cannot be repeated exactly while other chats run.

How Studio runs it (`server/vllm_engine.py`):

- In a Podman container, because it needs newer Intel libraries than the rest. The kernel driver stays the computer's own.
- Without a network. Studio talks to it through a socket file that only its own account can open. It sees the Max, the model's folder (read only)
  and a folder for compiled code.
- With a cache of a fixed size. vLLM's own way is to fill a share of the card, and a full card can hang the driver.
- Automatically only for models whose replies we compared. vLLM's kernel tests skip the linear attention of Qwen4 on this
  card, so Qwen4 needs a careful check first.

## OpenVINO's 8-bit models

OpenVINO 2026.2.1 is the last version that finds the Max. From 2026.3.1 on it does not, and Intel has said that the card
[was never officially supported](https://github.com/openvinotoolkit/openvino/issues/38274). We compared its own int8 Qwen3-8B
with our Q8_0 file, with the same prompts, each alone on the card and ours without its draft model. Both store weights in 8 bits. Q8_0 has one scale for every 32 weights.

| Qwen3-8B in 8 bits, Max 1100 | Our llama.cpp | OpenVINO 2026.2.1 |
|---|---|---|
| 1 chat | **59.4 tokens/s** | 41.2 |
| 4 chats together, with reading | **176** | 140 |
| 8 chats together, with reading | 237 | **277** |
| Reading 1,024 tokens | 3,889 tokens/s | **8,657 to 9,485** |
| Reading 4,096 tokens | 3,742 tokens/s | **6,405 to 8,062** |

The ranges are OpenVINO's two ways of running attention. The first words of the three replies we compared were the same in both engines, and both found a word hidden in a
3,200-token prompt.

So OpenVINO is no replacement, but it shows that our engine reads prompts at less than half the speed the card allows. vLLM reads the full-size
model at about 10,000 tokens/s too.

Timing every step while reading 1,024 tokens shows where the difference is (ours on one line, OpenVINO's on the other, all in ms):

| | Large multiplies | Attention | Everything else | Sum of the steps |
|---|---|---|---|---|
| Our llama.cpp | 219 | 20 | 21 | 260 |
| OpenVINO | 74 | 17 | 29 | 120 |

One feed-forward multiply takes ours 1.5 ms and OpenVINO 0.5 ms. That is about 68 and 216 trillion operations per second, of a calculated peak of about 356.

We first blamed the arithmetic around the matrix units: our kernel rounds the inputs with a scale for every 32 values, and converts and scales the sums
after every matrix instruction. Kernels of our own with less of that work were only 1.1 to 1.3 times as fast, so it is a small part of the answer.
oneDNN's multiply was 2.7 to 3.2 times as fast at 1,024 tokens on the same weights. It is now in the engine, see the next section.

Starting a different chat takes another 20 to 70 ms before reading begins, because llama.cpp first saves the previous chat to system memory. Continuing the
same chat does not have this wait.

For finding passages by meaning, OpenVINO read 179 passages of 150 words per second with Qwen3-Embedding-0.6B (int8), against 99 for EmbeddingGemma 2 in
our engine. The models differ, and OpenVINO's is the larger one. Those shorter passages are also why 99 is more than the 71 given above.

### A faster multiply for reading with 8-bit weights

Groups of 224 or more tokens now go through oneDNN. The weights stay in 8 bits, and the inputs become 16-bit floating point (bf16) instead of 8-bit whole
numbers. That is both faster and closer to the exact result: an error of 0.4% per multiply instead of 1%. Smaller groups and single-token replies
use the same kernels as before. Same load, kernels switched back and forth:

| Tokens read | Qwen3-8B Q8_0 before | after | Ouro 2.6B Q8_0 before | after |
|---|---|---|---|---|
| 4,096 | 3,686 tok/s | 5,381 tok/s | 1,477 tok/s | 1,620 tok/s |
| 1,024 | 3,870 tok/s | 5,824 tok/s | | |
| 777 | 3,700 tok/s | 5,621 tok/s | 1,455 tok/s | 1,675 tok/s |
| 512 | 3,659 tok/s | 5,081 tok/s | 1,590 tok/s | 1,786 tok/s |
| 300 | 2,977 tok/s | 3,693 tok/s | 1,254 tok/s | 1,558 tok/s |
| 224 | 2,861 tok/s | 3,464 tok/s | 1,166 tok/s | 1,365 tok/s |
| 223 and fewer | no change | | no change | |

Results still repeat exactly. Over 5,760 tokens of real text, Qwen3-8B predicted very slightly better (a loss of 1.5141 instead of 1.5159) and Ouro
the same within the error of the test (1.8241 and 1.8233). Both versions put the same token first in nearly 99% of places.

**Qwen4 does not use it.** Its Q4_K_M file has 413 Q8_0 matrices. With the faster multiply it read 7% faster (3,807 instead of 3,564 tok/s at 2,048
tokens), but over 11,520 tokens of text its loss was 1.4503 instead of 1.4442, a difference of 0.0061 with a standard error of 0.0035. It also
repeated 30 of 40 code words instead of 32. Both can be chance, but the gain is too small to risk it, so Studio turns the multiply off for Qwen4.
Inkling read 4 to 6% faster (2,316 instead of 2,188 tok/s at 1,024 tokens) with no measurable change in its loss (1.2555 and 1.2547,
standard error 0.0008), so it stays on there.

- **oneDNN reads the scales in its own order.** For 8-bit weights with one scale per 32 values it takes them as `[blocks][rows]`, whatever format tag
  they are given, and returns wrong numbers without an error if they are `[rows][blocks]`. Ours are turned round before each multiply, in 8 to 20 us for
  most matrices.
- **Keeping results repeatable costs 3 to 4%** of the reading speed (`GGML_SYCL_DNN_DETERMINISTIC`). We leave it on.
- **The separate test promised more** than the engine gave. The card lowers its clock under the heavier load, see
  [the peak-power limit](#short-slowdowns-at-the-peak-power-limit).
- `GGML_SYCL_Q8_0_DNN_MIN_COLS` sets the smallest group, and 0 turns it off. It covers ordinary Q8_0 matrices, not expert layers.
  A file named Q4_K_M can contain such matrices too, as with Qwen4. Qwen3-8B Q4_K_M has none. Q4_K and Q6_K follow below.

### The same for 4-bit and 6-bit weights

Q4_K and Q6_K matrices use the same multiply from 256 tokens on. oneDNN cannot read their layout, so they are rewritten into temporary memory before
every multiply: Q4_K stays in 4 bits with its halves of bytes in another order, and Q6_K becomes 8-bit. Q4_K also has an offset for every 32 weights.
Those go through a second, 32 times smaller multiply with the sums of the inputs. Same load, kernels switched back and forth:

| Tokens read | Qwen3-8B Q4_K_M before | after |
|---|---|---|
| 4,096 | 3,109 tok/s | 4,453 tok/s |
| 1,024 | 3,226 tok/s | 4,815 tok/s |
| 777 | 3,145 tok/s | 4,623 tok/s |
| 512 | 3,074 tok/s | 4,024 tok/s |
| 300 | 2,573 tok/s | 2,945 tok/s |
| 256 | 2,750 tok/s | 2,752 tok/s |
| fewer | no change | |

Results repeat exactly, and the loss over 11,520 tokens of real text did not measurably change (1.7805 and 1.7794, standard error 0.0010). Used for
fewer than about 200 tokens it would be slower, down to half the speed at 32.

- **Three ways to rewrite Q4_K.** In a separate test at 1,024 tokens, rearranging in 4 bits was 1.9 to 2.2 times as fast as before, unpacking to 8 bits
  1.9 to 2.1 times, and unpacking to 16 bits 1.0 to 1.5 times, because that writes four times as much memory.
- The copy takes up to 50 MB for Qwen3-8B's layers. Matrices of more than 134 million weights, such as its output matrix, keep the old kernel.
- `GGML_SYCL_QK_DNN_MIN_COLS` sets the smallest group, and 0 turns it off.

**One scale per row is not worth a format of its own.** OpenVINO's int8 files have one scale for a whole row of weights, ours one for every 32. With the
same multiply and 16-bit inputs, one per row was 0.93 to 1.09 times as fast at 1,024 tokens, 1.1 to 1.5 times at 300 and 1.1 to 1.3 times at 128. Rounding Qwen3-8B's
8-bit weights to one scale per row would also move them by about 1%. We have not managed to test it with 8-bit inputs.

### The activation inside the multiplies

A feed-forward block is three multiplies: gate and up, then the gate's activation times up, then down. From 256 tokens on, all of it is now one combined
step. oneDNN applies the activation to each gate result, and the multiplication by it to each up result, before storing them. What passes between the
multiplies stays in bf16 instead of 32 bits. Same load, switched back and forth:

| Tokens read | Qwen3-8B Q8_0 before | after | Qwen3-8B Q4_K_M before | after | Ouro 2.6B Q8_0 before | after |
|---|---|---|---|---|---|---|
| 4,096 | 5,328 tok/s | 5,844 tok/s | 4,396 tok/s | 4,602 tok/s | 1,614 tok/s | 1,730 tok/s |
| 1,024 | 5,791 tok/s | 6,445 tok/s | 4,776 tok/s | 4,922 tok/s | | |
| 777 | 5,538 tok/s | 6,086 tok/s | 4,585 tok/s | 4,686 tok/s | 1,668 tok/s | 1,791 tok/s |
| 512 | 5,135 tok/s | 5,539 tok/s | 4,039 tok/s | 4,218 tok/s | 1,783 tok/s | 1,935 tok/s |
| 256 | 3,469 tok/s | 3,636 tok/s | 2,744 tok/s | 2,832 tok/s | 1,580 tok/s | 1,636 tok/s |
| fewer | no change | | no change | | no change | |

Results repeat exactly. Over 11,520 tokens of real text the loss did not measurably change: by -0.00003, +0.00016 and -0.00001 for the three files,
with standard errors of 0.00011, 0.00030 and 0.00013.

- It needs a SwiGLU feed-forward whose three matrices all use the multiplies above (Q8_0, Q4_K or Q6_K, also mixed). Anything else runs step by step.
- The offsets of Q4_K are multiplied first and added in 32 bits inside the large multiply, because the activation needs the complete sum. That
  extra multiply is why 4-bit gains less.
- **Building the addition after the block in as well gained nothing** in a separate test: 11.5% less time than step by step at 1,024 tokens, against
  14.3% without it. Only storing 16-bit results, with the activation as its own step, saved 7.3%.
- `GGML_SYCL_GLU_DNN_MIN_COLS` sets the smallest group, and 0 turns it off.
- A test that fails now and then: `MUL_MAT_FUSION(wtype=q4_0,...)` in `test-backend-ops` draws new random numbers each time and has a limit just above its
  usual error. It missed it in 5 of 40 runs with the engine before this change and in 1 of 40 after it. It does not use this step.

### Cheaper copies around the attention

For 32 or more tokens, attention runs in oneDNN's fused kernel, which wants the queries as 16-bit numbers in another order and returns its result that way.
The two copies for that worked out the position of every single number with several 64-bit divisions. In a new chat they took 40 to 55% of the
attention step. They now give each row a work-group of its own and divide only the row number, in 32 bits. Per layer, with Qwen3-8B's sizes:

| Tokens read | Tokens before | Attention step before | after |
|---|---|---|---|
| 300 | 0 | 0.143 ms | 0.093 ms |
| 512 | 0 | 0.214 ms | 0.131 ms |
| 1,024 | 0 | 0.559 ms | 0.369 ms |
| 1,024 | 3,072 | 1.355 ms | 1.181 ms |
| 1,024 | 7,168 | 2.399 ms | 2.313 ms |

In the engine, same load, switched back and forth:

| Tokens read | Qwen3-8B Q8_0 before | after | Ouro 2.6B Q8_0 before | after |
|---|---|---|---|---|
| 4,096 | 5,905 tok/s | 6,226 tok/s | 1,717 tok/s | 1,781 tok/s |
| 1,024 | 6,498 tok/s | 6,865 tok/s | | |
| 512 | | | 1,905 tok/s | 2,013 tok/s |
| 300 | 3,839 tok/s | 3,934 tok/s | 1,608 tok/s | 1,654 tok/s |

The copies only move numbers, and the loss over 11,520 tokens of text came out the same. `GGML_SYCL_FA_ROW_COPY=0` goes back.

What did not help, in the same separate test:

- **Leaving out the cells that the mask hides.** Reading in groups of 512 tokens, each against only the cells it can see, was 6% faster for 1,024 tokens
  in a new chat and 7% slower in both longer chats. Groups of 256 were slower everywhere.
- **Attention from separate steps** (multiply, softmax, multiply, all with oneDNN's matrix-unit multiplies) was slower than the fused kernel everywhere, and took more
  than twice as long with 4,096 or more cells.

### Query, key and value in one multiply

These three multiplies of an attention layer read the same input, but each converted it to 16 bits for itself, and smaller multiplies use the card less
well. From 256 tokens on, the engine now copies the three Q8_0 matrices next to each other in temporary memory and does one multiply when the first
of them comes up. The results of the other two wait in temporary memory until their own step, because other steps may still be using the memory they
will be written to. Time per layer in a separate test:

| | Qwen3-8B, 1,024 tokens | Qwen3-8B, 512 | Ouro 2.6B, 512 | Extra memory |
|---|---|---|---|---|
| one by one | 0.779 ms | 0.440 ms | 0.297 ms | |
| input converted once | 0.634 ms | 0.352 ms | 0.227 ms | |
| key and value joined | 0.524 ms | 0.369 ms | 0.225 ms | temporary |
| **all three joined** | 0.581 ms | 0.297 ms | 0.178 ms | temporary |
| all three, joined copy kept | 0.443 ms | 0.220 ms | 0.130 ms | 0.9 GB for Qwen3-8B |

In the engine, same load, switched back and forth:

| Tokens read | Qwen3-8B Q8_0 before | after | Ouro 2.6B Q8_0 before | after |
|---|---|---|---|---|
| 4,096 | 6,233 tok/s | 6,499 tok/s | 1,776 tok/s | 1,828 tok/s |
| 1,024 | 6,872 tok/s | 7,242 tok/s | | |
| 512 | 5,724 tok/s | 6,051 tok/s | 2,013 tok/s | 2,124 tok/s |
| 300 | 3,930 tok/s | 4,178 tok/s | 1,641 tok/s | 1,744 tok/s |
| 256 | 3,777 tok/s | 4,083 tok/s | 1,688 tok/s | 1,731 tok/s |

Results repeat exactly, and the loss over 11,520 tokens of text came out the same. Ouro gained about half of what the separate test suggested. Keeping the joined copy would
be faster still, but takes memory from long chats, so it is not built in. The joined versions were timed with 16-bit results. The engine keeps 32 bits,
which was about as fast with the kept copy and does not add to the error. Q4_K and Q6_K matrices are still multiplied one by one.
`GGML_SYCL_QKV_DNN_MIN_COLS` sets the smallest group, and 0 turns it off.

## The automatic speed check

The first time a GGUF model is loaded, the server checks it in the background and saves the result. It runs again when the model
file or the engine changes. Code: [speedcheck.py](../server/speedcheck.py), with [a test](../server/tests/speedcheck_test.py) that needs no GPU.

1. **Answers.** It compares the probabilities of 32 words after each of three prompts, with every switchable speedup on and with
   all of them off. The same maths in another order always moves these a little, so it also measures how far they move when a prompt
   is read in two parts, with the speedups off. The limit is twice that, or 0.03 if that is larger. Past the limit, the switchable
   speedups are turned off for that model.
2. **Speed.** It times a reply and a long prompt with each speedup switched off in turn, using the same texts for every setting. A speedup
   is only dropped if the model is at least 5% faster without it in all four rounds, and still passes the answer check.
3. **Slow steps.** It times every step of a short reply and lists the largest.

| Model | Change in answers | Limit | Time taken |
|---|---|---|---|
| Qwen3-8B Q4_K_M | 0.005 | 0.030 | 15 s |
| Qwen3-8B Q8_0 | 0.004 | 0.030 | 18 s |
| Ouro 2.6B Thinking Q8_0 | 0.003 | 0.030 | 61 s |
| Inkling 2 Mini Q8_0 | 0.013 | 0.034 | 51 s |
| Qwen4-35B-A3B Q4_K_M | 0.019 | 0.057 | 40 s |

For comparison, changing one word in each prompt moved Qwen3-8B by 0.08 (4-bit) and 0.11 (8-bit). This is a quick check for clear
faults, not a replacement for the tests above. The default settings were kept on all five models.

It only chooses between speedups that already exist. It cannot write a combined kernel for a new kind of model, but its list of slow steps
shows where one is needed. Reply speeds here include the draft model, if there is one, and an easy text, so they can be higher than in a chat.

The engine reads the settings from the file named in `GGML_SYCL_CONTROL`, one `NAME VALUE` per line, and picks up changes while it
runs. `PROFILE 1` in that file times each step and writes the totals to `<file>.steps`. Set `SPEED_CHECK=0` to turn the automatic
check off.

## Building the patched llama.cpp

The patch is [ouro-llama.cpp.patch](../server/ouro-llama.cpp.patch). It contains Ouro support as well as the speed work.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout aa16847d7c49c1094d076dc8e1cdd2413b485a98
git apply /path/to/ouro-llama.cpp.patch
source /opt/intel/oneapi/setvars.sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
      -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DLLAMA_BUILD_TESTS=ON
cmake --build build -j --target llama-server test-backend-ops
ONEAPI_DEVICE_SELECTOR=level_zero:gpu build/bin/test-backend-ops test -b SYCL0 -o SHORT_CONV
```

The first reply on a new build can pause for about half a minute while the GPU code compiles, see Problems to know about.

## How fast the memory really is

The card is rated at 1,229 GB/s. In a test that checks every sum it reads, plain reads levelled off at about 700 GB/s, and a
copy-and-add test reached 826 GB/s. Width matters up to a point: 448 threads with one 256-byte read each reached 186 GB/s, 1,792
reached 674, and more threads or more reads per thread did not help. That matches a memory delay of about 600 ns, which Chips and
Cheese [also measured](https://chipsandcheese.com/p/intels-ponte-vecchio-chiplets-gone-crazy) on this model. Clocks stayed at
1,550 MHz with no throttling. Why the rest of the rated speed is out of reach is not known.

A single reply needs nearly the whole model read for every token, so about 700 GB/s limits an 8 GB model to roughly 86 tok/s. Going
faster than that means getting several tokens from each read.

## Profiling

```bash
/opt/intel/oneapi/vtune/latest/bin64/vtune -collect xpu-offload \
    -knob enable-characterization-insights=false -r result -- <your program>
/opt/intel/oneapi/vtune/latest/bin64/vtune -report hotspots -r result -group-by computing-task
```

This needs no root access. Look at the number of kernels and their average time: many kernels of a few microseconds
mean the graph needs combining. Profile again after each round. Here the biggest item changed every time.

## Problems to know about

- **Leave memory free on the card.** A run with a very large batch setting over-allocated and hung in the driver for
  several minutes. The server now keeps about 4 GB free (`--fit-target 4096`).
- **Large files can fill system RAM.** Loading a 28 GB model repeatedly was followed by a kernel crash in Linux's page
  reclaim code (`lru_gen_eviction`). The workaround is to drop the file from the page cache while loading and to turn off
  MGLRU: `echo n | sudo tee /sys/kernel/mm/lru_gen/enabled`. This resets at every reboot. It has not crashed since, but
  the cause is not proven.
- **GLM-4.7 Flash attention can crash.** `test-backend-ops` aborts in `fattn-tile.hpp` for its layout (head size 576) with
  attention sinks. The crash is in the original code and is not fixed here. The model itself has not been tried.
- **First use of a new install or engine build is slow.** The driver compiles the GPU code when it is first needed and keeps the
  result in `~/.cache/neo_compiler_cache`. With an empty cache, Qwen3-8B Q4_K_M took about 60 s to load instead of 18 s, and the first
  reply started after about 33 s. A smaller part, about 0.2 to 1 second, comes back with the first long prompt after every load. The
  server now runs two short practice prompts while a model loads. The first load ever took 96 s with them and later loads about
  20 s, and replies then started after 0.03 s. With llama.cpp's own server, send it a short and a long prompt first.
- **Direct I/O does not work** for loading to this card. `--load-mode dio` falls back to normal reads.
- **Unexplained PCIe crashes.** Twice, a fatal PCIe error from the card was recorded when the machine went down during testing, both
  times around tests of the PyTorch engine. Before the first, one model weight had reached the card damaged. That engine now checks
  its weights after upload and copies through one fixed block of memory. It has not happened since, but the cause is not proven.
- **CPU clock drops.** The CPU sometimes fell from 3.7 GHz to 800 MHz under load. That slows the PyTorch engine 2-4x and
  cut Inkling from 33 to 17.5 tok/s, so log the CPU clock beside every benchmark. No overheating or active thermal limit
  was reported, and Linux was asking for maximum performance but allowing 800 MHz. Raising the minimum
  (`echo 100 | sudo tee /sys/devices/system/cpu/intel_pstate/min_perf_pct`) stopped it: 2 of 8 loads had a slow first
  prompt before, 0 of 8 after, with no reading below 2.8 GHz. Why the CPU picks 800 MHz is not known, and it may not
  happen on other machines. [cpu-slowdown-log.sh](../server/tests/cpu-slowdown-log.sh) records what the CPU reports.

### What the driver says about the health of the card

The Card page has a health check and a list of the programs that use the card (`server/max_card.py`). Both read the driver's files under
`/sys/class/drm/card*`, which takes about 2 ms, needs no root and leaves an idle card asleep. What we learned:

- **Without root, `xpu-smi health` says little:** both temperatures and the memory "cannot be determined".
- **`device_memory_health` says nothing.** In driver 1.25.2.57 the function behind this file is `return "OK";`. Studio uses the error counters in
  `gt/gt0/error_counter` instead, which count each memory channel.
- **Not every counter is a hardware fault.** `driver_*` and `engine_reset` can also come from a program that crashed, and `correctable` errors
  were repaired. Studio marks both yellow, and everything else red.
- **PCIe errors** are in `aer_dev_*` of the bridges above the card, not of the card itself.
- **Programs and their memory** are in `clients/`. Studio adds up what each program has on the card now (`prelim_resident_created_bytes`), so shared
  memory counts once.
- All counts start at zero with each startup. After a freeze, make a problem report instead.

**The problem report** (`server/report.py`, the button is on the Card page) looks back further. It says how the computer's last runs ended: a normal
shutdown ends the system log with "Journal stopped", a freeze or crash does not. For the last three bad ends it shows what the system log and the
card log had before. It also puts fatal PCIe records into words. On our machine it shows the same thing for the crashes of 27 and 29 December: a write to memory sent by
the card itself, which the card had marked as bad data ("poisoned"). Only listed kinds of lines go in, and names, addresses and keys are replaced. To read the
system log, the account that runs Studio must be in the group `adm` or `systemd-journal`.

**The card test** (`server/card_test.py`, also on the Card page) runs Intel's own tests one at a time with `xpu-smi diag --singletest`. The quick
check only makes the card calculate for a moment. The full test also measures memory speed, slot speed, calculation speed and power, and compares
them with Intel's values for the card in `/usr/lib/xpu-smi/config/diagnostics.conf`. For a Max 1100 (0x0bda) those are:

| | At least | Usual | Our card |
|---|---|---|---|
| Memory | 560 GB/s | 690 GB/s | 686 GB/s |
| Slot (PCIe) | 20 GB/s | 47 GB/s | 19 GB/s, on a Gen 4 slot |
| Single precision | 16.0 TFLOPS | 21.8 TFLOPS | 21.9 TFLOPS |
| Power | 240 W | 300 W | 289 W |

- **The tests of calculation speed and power take 45.6 of the card's 48 GB.** That worked on an empty card. Studio does not start a test while another
  program has more than 256 MB on the card.
- **Studio does not use Intel's levels 2 and 3** (`-l 2`, `-l 3`), because they include the memory error test. By its source code that test aims for 90%
  of the card's memory. Studio reads the error counters after each test instead.
- No model can load during a test, and the rest is left out if the card calculates wrongly or counts a new error.
- Which test is running is on disk before it starts. After a freeze, the Card page says which one it was.
- All five tests work without root. The full test took three minutes. During the power test the clock was at 1,350 to 1,400 MHz, with `pl1`, the
  sustained power limit, as one of the reasons. That is what this test is for.

### Open: computer freezes with a PCIe error from the card

The test computer went down twice with the same fatal record in the next boot's kernel log: a memory write sent by the
card, marked as bad data. Both times test scripts were using the full-size engine, and before the first one a weight had
reached the card damaged. The cause is not known. The engine now sends weights, and brings results back, through fixed, pinned
memory instead of a new piece of ordinary memory each time. The few tests since then ran without trouble, which does not prove
that the problem is solved.

`server/tests/card-log.py` helps to find out more. It writes the card's memory, power, clock, temperature and error counts, the
programs using it and Studio's last actions to `server/card.log`, and forces every line onto the disk, so the log survives a
freeze. Ten times a second it also checks whether the card is being slowed down, and why.
`deploy/card-log.service` starts it with the computer. `card-log.py run COMMAND` saves a command before running it.

### Short slowdowns at the peak-power limit

When a model starts working, the card can report `prochot`, sometimes with `pl4`, and drop from 1,550 to about 1,400 MHz for
0.1 to 0.3 seconds. We logged five of these in one short session, about 0.8 seconds in total, with the card below 50 C.

The likely reason is the limit on short power peaks. Intel's datasheet (document 817799) gives the Max 1100 a TDP of 300 W and
a programmable peak of 1.2 to 2.0 times that, 1.52 by default. On the test card the driver's `curr1_crit` reads 37.8 A, which
is about 453 W if the supply is 12 V, or 1.51 times the TDP. During replies the slowdowns cost almost no speed, and the replies averaged about
240 W or less, so we left the limit alone. Raising it does not raise the 300 W sustained limit, and it allows spikes of up to
600 W that the power supply must handle. PROCHOT can also come from outside the GPU chip, and the log cannot tell which.
We have found no link between these slowdowns and the freezes above.

Reading long prompts is different. With [the faster 8-bit multiply](#a-faster-multiply-for-reading-with-8-bit-weights), Qwen3-8B made the card slow down
up to 20 times in 5 seconds, to as low as 1,150 MHz, at an average of 235 to 273 W. Steps that had not been changed took about 30% longer, which is
what the lower clock predicts. So for this work the limit does cost speed. We still left it alone, because of the spikes described above.

## Why new models start slow on Intel

llama.cpp's AMD backend is built from the CUDA source, so it inherits most CUDA optimizations. The SYCL backend is
separate, and each optimization has to be ported. The plan for closing that gap:

1. Port the combined kernels that `ggml-cuda` has and `ggml-sycl` lacks, starting with those that help the most models.
   See [the list](cuda-shortcuts-missing-on-intel.md).
2. Combine chains of small element-wise steps automatically, so new models benefit without hand-written kernels.
3. Compile GPU code and test safe settings the first time a model is loaded. Done, see The automatic speed check.
4. Offer the general fixes to llama.cpp: the matrix-unit path for Max cards, the single- and few-token attention kernel, the small-product kernel and deterministic oneDNN first, since they
   are not tied to one model.

## Before sharing this

- [ ] Have someone else reproduce the results on another Max card.
- [ ] Split the patch into Ouro support, general fixes and Inkling kernels.
- [ ] Rename the patch, which now covers much more than Ouro.
- [x] Add a license for the parts of this project outside llama.cpp.

## Credits

The short-convolution kernel is ported from llama.cpp's CUDA backend (MIT License, the ggml authors). Much of the
diagnosis was done with an AI coding assistant, Claude Code, on the project owner's hardware.
