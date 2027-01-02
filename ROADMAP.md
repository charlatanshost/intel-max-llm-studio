# Roadmap

What we plan to do with Local LLM Studio for Intel Max, roughly in order. There are no dates, and the order can change. What already
works is in the [README](README.md). Ideas and test results are welcome as GitHub issues, above all from other Max cards.

The aim stays the same: run models as their authors designed them, as fast as a Max card allows, and make that as easy as it is with CUDA.

## Next: the swarm

- [x] Roles, and a model for each role
- [x] A review for mistakes before the final answer
- [x] Workers can use the files in one folder, with your approval for each change
- [x] Workers can build on each other: each one sees the results before its own
- [x] Saved runs: each run is kept on the computer, to open it again, compare it with others or run its plan again
- [x] Running programs: workers can test the code they write, in a sealed container without internet access. Python only
- [x] A list of what is not finished, made by the program and not by a model
- [x] Repeat the file and program job on a Max card with these checks. Qwen4 did it right in one run
- [ ] More in the container, such as pytest, NumPy, a C compiler or Node.js
- [ ] A calculator for the reviewer. Only workers with a folder have one now

## Studio

- [x] Pause, cancel and continue downloads, also after a restart
- [x] A waiting list, so that several downloads run one after the other
- [x] Search in chats, and save a chat as a file, and open it again
- [x] Formulas in replies drawn as formulas, offline
- [x] Pictures as input, for models that can see. Works on a Max card with Qwen4
- [ ] Try a draft model together with pictures. Until then, Inkling with its vision part runs without one
- [x] An optional password, for use on a network, and a layout for phones
- [x] Web search and page reading in chats, off by default. Tested with Qwen4 on the Max
- [x] Web access for swarm workers and the reviewer, never together with files. Tested with Qwen4 on the Max
- [x] Questions about a whole folder of documents, with the passages behind each answer. Tested with Qwen4 on the Max
- [x] Finding passages by meaning too, with a small second model
- [x] Your own tools in chats, through MCP: add a server by its web address, and approve each call. Tested with Qwen4 on the Max
- [x] Your own tools that run as programs on this computer, with a clear warning, since they can do anything your account can. Tested with Qwen4 on the Max
- [x] Your own tools for swarm workers, with every call in the result. Tested with Qwen4 on the Max
- [x] A plain health check on the Card page, and which programs use the card and how much of its memory
- [x] A problem report in one click: the card, versions, how the computer's last runs ended, and recent errors, without private details
- [x] A card test on the Card page that runs Intel's diagnostics (`xpu-smi diag`) one by one and says what the results mean. Tested
      on the Max
- [ ] Make that small model faster on the card. Starting its many small steps takes longer than the maths in them
- [ ] vLLM as an optional second engine, for full-size models and several chats at once. Built, with Qwen3-8B chosen automatically. Still to
      do: Ouro and Qwen4, and swarms with full-size models
- [x] Compare with OpenVINO's 8-bit models. It is slower for one chat, but reads prompts more than twice as fast
- [x] Read prompts faster with 8-bit models. Qwen3-8B went from about 3,900 to 5,800 tokens/s, Ouro from about 1,590 to 1,790
- [ ] Close the rest of the gap. OpenVINO and vLLM read Qwen3-8B at 8,000 to 10,000 tokens/s on the Max
- [x] The same for 4-bit models. Qwen3-8B went from about 3,200 to 4,800 tokens/s. Qwen4 is not affected, its 4-bit weights are in the expert layers
- [x] Build the activation into the large multiplies. Qwen3-8B 8-bit went from about 5,800 to 6,400 tokens/s, 4-bit from 4,800 to 4,900, Ouro from 1,780 to 1,940
- [x] Cheaper copies around the attention. Qwen3-8B 8-bit reads about 6,900 tokens/s, Ouro about 2,000
- [x] Query, key and value in one multiply for 8-bit models. Qwen3-8B reads about 7,200 tokens/s, Ouro about 2,100
- [ ] The same for 4-bit models
- [ ] Pass 16-bit results between the other steps too
- [ ] Using several Max cards together. Now models run on the first one

## Speed

- [x] Read prompts faster when several chats run at once. Several chats turned out to cost nothing extra. The slow step was in every prompt,
      and Qwen4 now reads prompts about 30% faster
- [x] Stop repeating the sorting and packing for expert multiplies. Qwen4 reads prompts another 10% faster, Inkling 4-5%
- [x] Run the linear attention step in one round of threads instead of two. Qwen4 reads prompts another 5-6% faster
- [x] A fast kernel for the 2-bit format `Q2_0`. Ternary Bonsai 27B writes 2.6 times faster, 32.6 instead of 12.6 tokens per second,
      and reads long prompts 3 times faster
- [x] Faster replies for the 2-bit format `Q2_0`. Ternary Bonsai 27B writes about 20% faster in Studio, 39.5 tokens per second
- [x] Combine the short convolution's three steps, and Bonsai's sign flips with its Hadamard steps. Bonsai writes 7% faster, Qwen4 4%
- [x] Faster stream mixing in Qwen4 and paired normalizations in linear attention: replies about 2% faster, 3% with four chats
- [x] A fast kernel for small 16-bit matrices. Qwen4 writes another 3% faster with one chat
- [x] The last four steps of a layer with a shared expert run as one. Qwen4 writes about 4% faster
- [x] Faster expert picking, and a fast kernel for small 32-bit matrices. Qwen4 writes about 3% faster
- [x] Stream mixing without changes of register mode. Qwen4 writes about 2% faster with one chat, with the same words
- [x] The same for steps of several chats at once. Qwen4 is about 1.5% faster with 2 to 4 chats
- [x] Expert multiplies of a few tokens with more threads. Inkling is 2-4% faster, Qwen4 about 3% with 2 to 4 chats, with the same words
- [x] Larger groups for expert multiplies in long prompts. Qwen4 reads them about 2% faster, Inkling 1-1.5%
- [x] Qwen4 gives the same scores every time in chats over 2,048 tokens. Before, equal scores were chosen by timing
- [ ] Combine more of the small steps in each layer
- [x] Make the expert multiplies themselves faster in prompts. Qwen4 reads long prompts 2% faster and short ones 6%. Memory speed is
      now the likely limit
- [x] Larger reading steps for long prompts on Qwen4: 2,048 tokens instead of 512, which reads long prompts 14 to 19% faster in Studio. It falls
      back to smaller steps when the card has too little room
- [x] The same for Inkling with 1,024 tokens per step: long prompts read 11 to 13% faster in Studio
- [x] The same for Qwen3, which has no experts: about 5% faster with 1,024 tokens per step
- [ ] Port more of the [CUDA shortcuts missing on Intel](docs/cuda-shortcuts-missing-on-intel.md), and measure the finished ones on
      more models

## Testing

- [ ] Other Max cards, such as the Max 1550, and machines with several cards. We only have one Max 1100
- [ ] The kernel driver step on a new machine
- [ ] A model larger than the card, partly in system memory
- [ ] A chat that fills Qwen4's whole context, about a million tokens. We have tested up to 553,000
- [ ] Draft models in longer chats and at higher temperatures

## Known problems

- **Freezes.** Our test machine has frozen or restarted a few times during this work, twice with a fatal PCIe error recorded for the
  card. We have not found the cause. A [small logger](server/tests/card-log.py) now records the card's state, to help find it.
- **Intel's software for these cards.** We do not count on new fixes from Intel for Max cards. That is why setup installs fixed
  versions that we have tested, and why we fix what we can here.
