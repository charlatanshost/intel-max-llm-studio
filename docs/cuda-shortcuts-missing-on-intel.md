# CUDA shortcuts missing from llama.cpp's Intel backend

Status: working draft, 2026-12-28. Based on llama.cpp commit `aa16847d7c49`, by reading `ggml-cuda/fusion.cu` and the SYCL
backend. None of the gains have been measured unless stated.

A "shortcut" (llama.cpp calls it a fusion) runs several small graph steps as one GPU job. The Intel Max spends much of
each token on very small jobs, so these matter more here than raw compute speed. AMD gets the CUDA versions because its
backend is built from the CUDA source. The Intel (SYCL) backend needs each one ported.

"Model files" counts files in `src/models` (193 in total) that use the feature. It is a rough guide to reach, not a count of
files where the shortcut is certain to apply.

## Missing, in suggested order

| # | Shortcut | What it combines | Model files | Notes |
|---|---|---|---|---|
| 1 | Expert output sum | Multiply by weights, then add all experts | 78 (all MoE) | **Done in this project's patch.** About 2% faster replies on Inkling. |
| 2 | Expert selection with a routing bias | Gate, bias, sort, pick, normalize, scale | 47 | **Done in this project's patch.** About 5% faster replies on Inkling. DeepSeek, GLM, Kimi, MiniMax and Inkling files use a bias. |
| 3 | Expert gate + up + activation | Two expert multiplies and the GLU | up to 78 (MoE) | **Done in this project's patch** for Q3_K to Q6_K, one token, SwiGLU and GEGLU. About 4% faster replies on Qwen4. Models that store gate and up as one tensor, like Inkling, do not use it. |
| 4 | Rotary position + cache write | RoPE, view, write to the KV cache | 157 | **Done in this project's patch.** No measurable gain on Qwen3-8B or Ouro. The backend had the kernel, but nothing called it. |
| 5 | Norm + scale + rotary position | RMS norm, multiply, RoPE | part of 157 | Only for models that normalize queries and keys, such as Qwen3. |
| 6 | Matrix multiply + bias | Multiply, add | 60 | Also gate/up/GLU with biases. |
| 7 | LayerNorm + scale + bias | Norm, multiply, add | 38 | The Intel backend has the RMS norm version only. |
| 8 | Final logit soft-cap | Scale, tanh, scale | 13 | Once per token, so little to gain. |
| 9 | ReLU squared | ReLU, square | 9 | |
| 10 | State-space scan + cache write | Scan, copy | 8 | Mamba-style models. |
| 11 | Limit on vector length (L2 clip) | L2 norm, scale, and the multiplies around them | 7 | Inkling's attention uses it. |
| 12 | SiTU activation | Scales, tanh, sigmoid, multiplies | 4 | **Done in this project's patch.** About 3-4% faster replies on Inkling. Kimi's experts use it too, not tested. |
| 13 | DeepSeek V4 hyper-connections | Sigmoid, scales, custom step | up to 9 | The Intel backend runs the custom step but does not combine it. Qwen4's version is **done in this project's patch**, about 2% faster replies. DeepSeek V4's is not. |
| 14 | Snake activation | Multiply, sine, square, multiply, add | audio models | |
| 15 | Flash attention with an indexed position bias | Bias lookup, mask, sink, softmax and both multiplies | Inkling | **Done in this project's patch**, for f16 caches. Not a fusion: CUDA's flash attention accepts the bias, Intel's refused it. Long prompts about 40-50% faster. |

CUDA also combines runs of more than two adds, and runs of multiplies.

## Already on Intel

- Expert selection without a bias
- Dense gate + up + activation
- RMS norm with multiply, add or scale
- Pairs of adds, and an activation followed by a multiply
- State-space convolution with SiLU, and gated delta net with its cache write
- With this project's patch: Inkling's loop controllers, layer mixing (any number of tokens), short convolutions, the expert output sum, expert selection with a routing bias, the SiTU activation, and single-token attention that reads the value cache without copying it

## Why this order

Rows 1 and 2 cover many current mixture-of-experts models, which are also the best match for a 48 GB card. In our last profile
of Inkling, simple adds alone were about 700 of its 5,800 jobs per token, and up to 336 of those can come from summing experts.

Row 4 reaches the most models but saves only one job per layer. It turned out to make no measurable difference. Its history
shows no reason for leaving it disconnected: it came over with a port of the CUDA code and was never hooked up.

## Next steps

1. Row 1 is ported and measured on Inkling. Measure it on a standard mixture-of-experts model.
2. Row 2 is ported and measured on Inkling. Measure it on another model that uses a bias. Row 12 is done as well.
3. Row 4 is connected and measured, with no gain. A profile of Qwen3-8B then showed that attention in long chats and the
   weight multiplies matter far more there than small steps. The attention part is fixed, see the guide.
4. Use what is left to decide how far automatic combining needs to go.

## Related: a path that was switched off

Not a CUDA shortcut, but the same kind of gap: the SYCL backend's matrix-unit (XMX) multiply for compressed weights was not
allowed on Max cards. The patch allows it, which about doubled prompt reading on Qwen3-8B. Mixture-of-experts
models gain from a separate setting, `GGML_SYCL_DYNAMIC_PRECISION=BF16`, which multiplies all experts in one launch
(Inkling's long prompts: 322 to about 393-415 tok/s). The multiply also ran 64 tokens per launch, one launch after another.
Running them side by side made 512-token chunks 18-24% shorter on Qwen3-8B and Ouro. See
[the guide](intel-max-1100-llm-guide.md).
