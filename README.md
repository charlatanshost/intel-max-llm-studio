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
| Qwen3-8B | 4-bit / 8-bit | about 125 / 91 tok/s with a draft model, 74 / 58 without; about 94 / 72 with it in a 9,400-token chat | about 2,820 / 3,310 tok/s |
| Inkling 2 Mini (26B, mixture-of-experts) | 8-bit | 40-74 tok/s with a draft model, about 37 without; 36-45 with it in 4,850- to 9,700-token chats | about 1,330-1,400 tok/s |
| Ouro 2.6B Thinking | 8-bit | 28 tok/s, 16 in an 8,000-token chat | about 1,490 tok/s |

## Documentation

- [Running LLMs fast on the Max 1100](docs/intel-max-1100-llm-guide.md): results, fixes, testing and known problems
- [CUDA shortcuts missing on Intel](docs/cuda-shortcuts-missing-on-intel.md): what to port next
- [Running it as a service](deploy/README.md)

## Setup

You need Ubuntu 24.04 or similar, a working Intel GPU driver, the oneAPI toolkit, about 15 GB of free disk space, and these packages:

```bash
sudo apt install git cmake g++ make curl pkg-config python3-venv libze-dev
```

`libze-dev` comes from Intel's GPU driver repository. Without it the engine builds, but loses direct access to the card's memory. Then:

```bash
./setup.sh --check   # shows what is ready and what is missing, changes nothing
./setup.sh           # does the rest
```

It installs the Python packages, builds the patched llama.cpp, and adds the service and an app icon. It skips anything that
is already done, and asks before using sudo. It also offers optional draft models that speed up
Qwen3-8B and Inkling 2 Mini, and an optional fix for a CPU slowdown. From a fresh copy it took about
7 minutes on a fast connection and a 56-core CPU. **It has not been run on a freshly installed system yet**, only from a fresh copy
on the machine it was written on.

Put single-file `.gguf` models in `gguf/` and Hugging Face model folders in `models/`, then open <http://localhost:8001>.
To do the steps by hand, see the [guide](docs/intel-max-1100-llm-guide.md#building-the-patched-llamacpp) and the
[service notes](deploy/README.md).

**Security:** the server accepts connections from your whole network and has no login. Use a firewall if you do not
want others on the network to reach it.

## License

Not chosen yet, so no permission to reuse the project's own code is given for now. The llama.cpp patch changes MIT-licensed code.
