# Local LLM Studio for Intel Max

An LM Studio-style app for running language models on Intel Data Center GPU Max (Ponte Vecchio) cards. Pick a model, load it
and chat, all in one browser window. The aim is to run models as their authors designed them, as fast as the card allows.

**Early work in progress.** It has only been tested on one machine with a Max 1100.

## What works

- Loading, chatting with and unloading models, with live card memory, power, temperature and error counts
- Compressed GGUF models through llama.cpp, with a patch that speeds up its Intel backend
- Full-size Qwen3 and Ouro through a faster PyTorch engine, and other Hugging Face models through the standard one

| Model | Format | Reply speed on a Max 1100 | Reading a long prompt |
|---|---|---|---|
| Qwen3-8B | 4-bit / 8-bit | about 125 / 91 tok/s with a draft model, 74 / 58 without; about 94 / 72 with it in a 9,400-token chat | 2,240 / 2,630 tok/s |
| Inkling 2 Mini (26B, mixture-of-experts) | 8-bit | 37-64 tok/s with a draft model, 36 without; about 36 / 31 in a 9,700-token chat | 390-415 tok/s |
| Ouro 2.6B Thinking | 8-bit | 28 tok/s, 16 in an 8,000-token chat | 1,190 tok/s |

## Documentation

- [Running LLMs fast on the Max 1100](docs/intel-max-1100-llm-guide.md): results, fixes, testing and known problems
- [CUDA shortcuts missing on Intel](docs/cuda-shortcuts-missing-on-intel.md): what to port next
- [Running it as a service](deploy/README.md)

## Setup

You need a working Intel GPU driver, Python 3.12 or newer and the oneAPI toolkit. Then:

```bash
./setup.sh --check   # shows what is ready and what is missing, changes nothing
./setup.sh           # does the rest
```

It installs the Python packages, builds the patched llama.cpp, and adds the service and an app icon. It skips anything that
is already done, and asks before using sudo. It also offers an optional draft model that speeds up
Qwen3-8B, and an optional fix for a CPU slowdown. Inkling's draft model still
has to be converted by hand. **It has not been run from start to finish on a fresh machine yet.**

Put single-file `.gguf` models in `gguf/` and Hugging Face model folders in `models/`, then open <http://localhost:8001>.
To do the steps by hand, see the [guide](docs/intel-max-1100-llm-guide.md#building-the-patched-llamacpp) and the
[service notes](deploy/README.md).

**Security:** the server accepts connections from your whole network and has no login. Use a firewall if you do not
want others on the network to reach it.

## License

Not chosen yet, so no permission to reuse the project's own code is given for now. The llama.cpp patch changes MIT-licensed code.
