# Local LLM Studio for Intel Max

An LM Studio-style app for running language models on Intel Data Center GPU Max (Ponte Vecchio) cards. Pick a model, load it
and chat, all in one browser window. The aim is to run models as their authors designed them, as fast as the card allows.

**Early work in progress.** It has only been tested on one machine with a Max 1100.

## What works

- Loading, chatting with and unloading models, with live card memory, power, temperature and error counts
- Compressed GGUF models through llama.cpp, with a patch that speeds up its Intel backend
- Full-size Qwen3 and Ouro through a faster PyTorch engine, and other Hugging Face models through the standard one

| Model | Format | Reply speed on a Max 1100 |
|---|---|---|
| Qwen3-8B | 4-bit / 8-bit | 70 / 56 tok/s |
| Inkling 2 Mini (26B, mixture-of-experts) | 8-bit | 32 tok/s |
| Ouro 2.6B Thinking | 8-bit | 24 tok/s |

## Documentation

- [Running LLMs fast on the Max 1100](docs/intel-max-1100-llm-guide.md): results, fixes, testing and known problems
- [CUDA shortcuts missing on Intel](docs/cuda-shortcuts-missing-on-intel.md): what to port next
- [Running it as a service](deploy/README.md)

## Setup

You need a working Intel GPU driver, Python 3.12 and the oneAPI toolkit.

1. Create a virtual environment called `xpu-env` and install [requirements.txt](requirements.txt).
2. Build the patched llama.cpp in `llama.cpp/build-det`, following the [guide](docs/intel-max-1100-llm-guide.md#building-the-patched-llamacpp).
   The folder name is set by `SYCL_BIN` in [gguf_engine.py](server/gguf_engine.py).
3. Put single-file `.gguf` models in `gguf/` and Hugging Face model folders in `models/`.
4. Run `xpu-env/bin/python server/server.py` with `MODELS_DIR` set to your `models` folder, then open <http://localhost:8001>.

**Security:** the server accepts connections from your whole network and has no login. Use a firewall if you do not
want others on the network to reach it.

## License

Not chosen yet, so no permission to reuse the project's own code is given for now. The llama.cpp patch changes MIT-licensed code.
