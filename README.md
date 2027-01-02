# Local LLM Studio for Intel Max

An LM Studio-style app for running language models on Intel Data Center GPU Max (Ponte Vecchio) cards. Pick a model, load it
and chat, all in one browser window. The aim is to run models as their authors designed them, as fast as the card allows.

**Early work in progress.** It has only been tested on one machine with a Max 1100. Other Max cards have not been tried, and the kernel
driver step has not been done on a new machine.

## Screenshots

**Chat:** Qwen4-35B-A3B on a Max 1100, at about 66 tokens per second

![A chat in which Qwen4 writes a short Python function](docs/images/chat.png)

**Discover:** popular models and Hugging Face search, checked against the card's memory

![The Discover page with a list of models, filters and download buttons](docs/images/discover.png)

**Card:** live memory, power and temperature, a health check, and Intel's own card tests

![The Card page for a Max 1100 with its health check and test results](docs/images/card.png)

<details>
<summary>More: formulas, Models and Swarm</summary>

**Formulas** in replies are drawn as formulas, also offline

![A reply by Qwen4 with fractions, powers and indices drawn as formulas](docs/images/formulas.png)

**Models:** what is installed, with the context length and the number of chats at once for each model

![The Models page with four installed models](docs/images/models.png)

**Swarm:** several agents work on one job

![The Swarm page with a box for the job and options for the team](docs/images/swarm.png)

</details>

## What works

- Loading, chatting with and unloading models, with live card memory, power, temperature, a health check, a list of the programs that use the card, Intel's own card tests, and a problem report in one click
- Finding and downloading models: 40 popular ones and Hugging Face search, checked against the card's memory, with filters for type,
  format, size and family. Downloads run one after the other from a waiting list, and can be paused, cancelled and continued, also after a restart. We have only tested the models marked "Tested on the Max"
- Finding the Max card by itself, also next to other Intel or NVIDIA GPUs. Models run on one card: with several Max cards the first is
  used, and a card that shows up as two devices runs models on its first half. We have only been able to test this with one Max 1100
- Compressed GGUF models through llama.cpp, with a patch that speeds up its Intel backend
- A speed check the first time a GGUF model loads: it measures the model, switches off any speedup that slows it down or changes
  its answers, and shows which steps take the most time. It takes about 15 to 60 seconds in the background and waits while you chat
- Full-size Qwen3 and Ouro through a faster PyTorch engine, and other Hugging Face models through the standard one
- Copies of a model that somebody broke by changing its settings: Studio recognises the same weights and uses the original's settings
- Attaching text, code, PDF and Word (.docx) files to a message. Studio takes the text out of them, so pictures and scanned pages are
  not read. The page shows how many tokens a file takes and how much of it the model has read
- Pictures in chats, for compressed models that have a vision part. Studio downloads that part with the model. Tried on the Max with Qwen4
- Chats saved on the computer, so they are the same in every browser. You can search them, save one as a Markdown or JSON file, and open the JSON file again
- Formulas in replies drawn as formulas: fractions, roots, powers, sums, matrices and the usual symbols. It works offline. What Studio cannot draw stays as the model wrote it
- An OpenAI-compatible API, with tool calls and structured answers (JSON or your own schema) for GGUF models. Tested with Qwen3-8B,
  Qwen4 and Inkling 2 Mini. The OpenCode coding assistant works with Qwen4. Ouro has no tool support, but does structured answers. Studio passes tool calls to your program and never
  runs them itself. Coding assistants need long contexts, which you can set for each model under Models
- Up to 8 chats or programs answered at once by a compressed model
- vLLM as an optional second engine, so full-size models can also answer up to 8 chats at once. Studio uses it by itself for Qwen3-8B when you
  choose several chats, and you can pick the engine for each model. Ouro and a few other kinds can be tried in it but are not tested. It runs in a container without internet and needs about 17 GB of disk
  space. Tools and swarms do not work with it yet
- A Swarm page: a planner splits a job, up to 8 workers do the parts, and a checker writes the final answer. The workers go side by side,
  one at a time, or building on each other's results. Runs are saved, so you can compare them or run a plan again. You can build teams with your own roles. Each role can use its own model if they fit on the card together, tested
  on the Max with Qwen4 and Qwen3-8B. The workers can read the files in one folder that you choose, and create or change text files there
  after you approve each change. If you allow it, they can test Python programs on a copy of the folder, in a sealed container
  without internet. A reviewer can look for wrong sums and contradictions first. You can change the plan before the workers start. Tested with Qwen3-8B
- Optional use of system memory, up to a limit you set, for longer contexts and models that do not fit on the card (slower)

| Model | Format | Reply speed on a Max 1100 | Reading a long prompt |
|---|---|---|---|
| Qwen3-8B | 4-bit / 8-bit | about 125 / 91 tok/s with a draft model, 74 / 58 without; about 94 / 72 with it in a 9,400-token chat | about 4,600 / 5,850 tok/s |
| Inkling 2 Mini (26B, mixture-of-experts) | 8-bit | 40-74 tok/s with a draft model, about 37 without; 36-45 with it in 4,850- to 9,700-token chats | about 1,370-1,450 tok/s |
| Qwen4-35B-A3B (mixture-of-experts) | 4-bit | about 66 tok/s | about 2,300 tok/s |
| Ouro 2.6B Thinking | 8-bit | 28 tok/s, 16 in an 8,000-token chat | about 1,730 tok/s |

## Documentation

- [Roadmap](ROADMAP.md): what comes next
- [Running LLMs fast on the Max 1100](docs/intel-max-1100-llm-guide.md): results, fixes, testing and known problems
- [How the Max 1100 performs and behaves](docs/intel-max-1100-findings.md): measurements of the card itself, for developers
- [CUDA shortcuts missing on Intel](docs/cuda-shortcuts-missing-on-intel.md): what to port next
- [Running it as a service](deploy/README.md)

## Setup

You need Ubuntu 24.04, about 15 GB of free disk space for the app, 5 GB for Intel's toolkit, and more for models.

**1. Packages.** This adds Intel's source for GPU libraries, then installs those, the build tools and the parts of the oneAPI toolkit
the engine needs. The Intel versions are fixed to the ones we tested, listed in
[deploy/intel-packages.txt](deploy/intel-packages.txt). It asks for your password:

```bash
deploy/ubuntu-packages.sh
```

It also tells `apt` to stay on those versions of the card's driver and libraries in later upgrades. To undo that, delete
`/etc/apt/preferences.d/intel-max-gpu`.

Intel may stop offering old versions, so keep your own copies of the `.deb` files. If you put them in `intel-packages/gpu/` and
`intel-packages/oneapi/`, the script checks them against the list and installs those instead of downloading. They are not in this
repository, because they are Intel's files under Intel's licenses.

**2. The kernel driver (required).** Max cards do not run without Intel's own i915 driver, `intel-i915-dkms`. It is built for the kernel
you run and replaces the i915 that comes with Ubuntu, which does not run these cards. If your card already works, you have this driver
and do not need to install it again. `./setup.sh` checks for it. If it is missing:

```bash
sudo apt install linux-headers-$(uname -r) intel-i915-dkms intel-fw-gpu
sudo apt-mark hold linux-generic linux-image-generic linux-headers-generic
sudo reboot
```

- Our test machine runs Ubuntu's 6.8.0-146 kernel with driver 1.25.2.57.250224.65. That is the newest kernel we could use with this driver.
- The second line holds back kernel updates, so that an update cannot leave the card without a driver. It also holds back kernel
  security fixes, so check now and then whether the driver supports a newer kernel.
- Run step 1 first: it makes `apt` choose that driver version. Intel's server also offers a newer one, which we have not tested.
- With Secure Boot on, the driver has to be signed with a key your machine trusts. The install asks you to set one up.
- We have not tested this step on a new machine: the driver was already working on ours. It does install and compile in a clean
  Ubuntu 24.04 container, but a container cannot load it.

**3. The app.**

```bash
./setup.sh --check   # shows what is ready and what is missing, changes nothing
./setup.sh           # does the rest
```

It installs the Python packages, builds the patched llama.cpp, and adds the service and an app icon. It skips anything that
is already done, and asks before using sudo. It also offers optional draft models that speed up
Qwen3-8B and Inkling 2 Mini, and an optional fix for a CPU slowdown. It took about 7 minutes on
a fast connection and a 56-core CPU. The first time you load a model takes longer, about a minute and a half for Qwen3-8B, because
the card's driver compiles and saves its programs.

Steps 1 and 3 were tested in a clean Ubuntu 24.04 container: the packages, the build, a chat on the card, and the service, including
starting again after a restart. The service was tested without the card. A container uses the kernel of the machine it runs on, so
for step 2 only the compile was tested.

Put single-file `.gguf` models in `gguf/` and Hugging Face model folders in `models/`, then open <http://localhost:8001>.
To do the steps by hand, see the [guide](docs/intel-max-1100-llm-guide.md#building-the-patched-llamacpp) and the
[service notes](deploy/README.md).

**Questions about your documents:** click **Documents** in a chat and choose a folder of PDF, Word or text files. For each question Studio finds the
passages that matter, so the folder can be far larger than a chat. Answers name their passages with numbers; click one to read it. Models marked
"Tools" can also search again with other words and read on in a document. Only the text of the files is copied, into `chats/documents/`, and nothing leaves
the computer. Everyone who can see the chats can ask about the documents. Passages are found by their words. With a small extra
model (310 MB, one click in the Documents window) they are also found by their meaning, so "Can I have a pet?" finds "The tenant may keep one small dog",
and a question in one language can find a document in another. Scans without text cannot be read. A chat can use documents, the web or your own tools, one at a time.

**Web access:** models marked "Tools" can search the web and read pages, in chats where you turn on **Web** and in swarms where you tick **Look things up on the web**. It is off until you
choose under Settings who does the searching: [Parallel](https://parallel.ai), which needs no account but gets the search words, or your own
[SearXNG](https://docs.searxng.org) server (its `settings.yml` needs `json` under `search: formats:`). Studio opens the pages
itself. It opens only public addresses that you gave, that a search found, or that a page it read links to, and nothing on your own network.
Each search and page is listed above the answer, and links that did not come from them are marked. Search words are written by the model
and can contain things from the chat. Small models still make mistakes with what they find, so check what matters. In a swarm the workers and the reviewer get the web, but never together with a folder of files, because text on a page could talk a
worker into changing them. The program lists parts where nothing was looked up.

**Your own tools:** on the **Tools** page you can add any server that speaks MCP (Model Context Protocol) and runs at a web address or as a program on this computer, for example for your notes
or your home. Then click **Tools** in a chat and choose it. Before each call Studio shows what the model wants to send and waits for your OK. You can turn
that off for single tools you trust. If a tool's description changes, you are asked again. Add only servers you trust: they do the actual work, and
Studio cannot check it. It needs a model marked "Tools". Servers that need a login in the browser (OAuth) do not work yet.
A program is added by its command, or by the JSON block from its instructions. **It can do anything your account can**, and Studio cannot limit that, so it
shows the exact command before it starts anything. Only the account that Studio runs as, or someone logged in with the password, can add and use programs.
The workers of a swarm can use your tools too: choose them on the **Swarm** page under **Your own tools**. You are asked before each call there as well, and the
result lists every call that was made, declined or failed. A swarm uses files, the web or your tools, one at a time.

**Security:** by default only the computer it runs on can use Studio. Under Settings you can set a password,
turn it on and off, and reset it. It can also ask on this computer, for every account on it. To use Studio from a phone or another
computer, set a password, tick "Let other devices on the network connect" there, and restart the server. Without a password (`0.0.0.0` in
`server/listen-address`), anyone on the network can chat, and download, run or delete models. Programs send the
password as their API key. It does not encrypt the connection: use it at home or through a VPN,
and do not open the port to the internet. If you forget the password, run `xpu-env/bin/python server/access.py` to set a new one. If you added the sealed container, they can also run programs in it. Some models include their own Python code, which runs when you load them. Studio marks those.

**Your chats** and swarm runs are plain files in `chats/`, readable by the account that runs the server. The computer itself opens them without asking.
With a password set, logging in is enough on other devices. Without one, another device needs the code shown under Settings, and until it has it, that browser keeps its own chats. The code does
not encrypt anything: chats still cross your network as plain text. To change the code, delete `chats/code`.

## License

[MIT](LICENSE). The llama.cpp patch changes [llama.cpp](https://github.com/ggml-org/llama.cpp), which is also MIT-licensed, by the
ggml authors. Models and Intel's packages have their own licenses.

The font for formulas is [STIX Two Math](https://github.com/stipub/stixfonts), under the
[SIL Open Font License](server/fonts/STIX2Math-LICENSE.txt).
