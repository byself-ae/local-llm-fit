# local-llm-fit

**Which open AI models can your computer run, and how fast?**

Run one command. It reads your memory, chip and graphics card, works out how much memory a local model can safely take while you keep working, and lists the models that fit, with a rough speed for each.

Thinking of buying a new computer for local AI? Ask it "what if":

```bash
llm-fit --chip "Apple M4 Max" --memory 128
```

Works on macOS, Windows and Linux. One Python file, no dependencies, MIT licence.

**Don't want to install anything?** Open the [web page](https://byself-ae.github.io/local-llm-fit/), pick your computer and its memory, and see what runs.

**Need more than this?** [llmfit](https://github.com/AlexsJones/llmfit) covers hundreds of models and has real benchmarks. This one is small on purpose.

## Example

```text
$ llm-fit --chip "Apple M5 Pro" --memory 48
Computer     what-if, Apple M5 Pro
Memory       48 GB  (shared with the graphics chip)
Bandwidth    about 273 GB/s
For AI       36 GB safe (the rest stays free for the system and your apps)
             44 GB at the limit (every other app closed, nothing to spare)
Context      each model's usual size, shown on its line (change it with --context)

at limit Qwen 4 35B-A3B 6-bit (Q6_K)                    42.8 GB at  32k   ~36 tok/s, fast
         largest context that fits: none safe, 90k at the limit; newer design, less certain
fits     Qwen 4 35B-A3B 4-bit (Q4_K_M)                  28.1 GB at  32k   ~51 tok/s, fast
         measured: 42-44 tokens/s on an M5 Pro MacBook Pro, 48 GB
         largest context that fits: 410k safe, 791k at the limit; newer design, less certain
fits     Qwen3.8 27B 8-bit (Q8_0)                       32.9 GB at  32k   ~6 tok/s, slow but usable
         largest context that fits: 78k safe, 197k at the limit
fits     Qwen3.8 27B 5-bit (Q5_K_M)                     24.3 GB at  32k   ~8 tok/s, slow but usable
         measured: 9-10 tokens/s on an M5 Pro MacBook Pro, 48 GB
         largest context that fits: 206k safe, 256k (the most the model supports) at the limit
...
Our pick: Qwen 4 35B-A3B 4-bit (Q4_K_M) (the biggest that fits at a usable speed)
```

## Run it

```bash
pip install git+https://github.com/byself-ae/local-llm-fit
llm-fit                     # this computer
llm-fit --all               # also show what doesn't fit
llm-fit --memory 64         # this computer, with 64 GB
llm-fit --context 64k       # room for a 64k-token conversation with every model
llm-fit --memory 64 --card 24   # a PC with a 24 GB graphics card
llm-fit --chip "Apple M3 Ultra" --memory 256
llm-fit --bandwidth 90      # add speed estimates on a PC (see below)
llm-fit --json
```

Or run `python llm_fit.py` from a clone.

## How it decides

**What fits.** A model needs two things in memory: the model itself (its weights) and room for the conversation (the context). The figure on each line is both added together, and the line says which context it was worked out for: 32k tokens for most models, 16k for Gemma 4 12B and Qwen3.5 9B, 8k for Qwen3.5 4B. Each line also names the build (the quant, such as 4-bit Q4_K_M), because the same model in a different build needs a different amount of memory.

**Context.** A bigger context needs more memory, so a model that fits at 32k can stop fitting at 128k, or stop fitting on your graphics card and fall back to the much slower processor. Use `--context` (or the Context box on the web page) to see the figures for the context you plan to run. No model is given more context than it supports. How the conversation part is worked out is in [Where the context figures come from](#where-the-context-figures-come-from).

**Two figures: safe, and at the limit.** *Safe* keeps a reserve for your system and other apps: a quarter of your memory and at least 8 GB (half, below 16 GB). On a 48 GB Mac that leaves 36 GB for AI. *At the limit* keeps only 4 GB for the system (3 GB on 8 GB or less), so 44 GB on that Mac: it works with every other app closed, and the computer has nothing to spare. On a graphics card, safe is nine tenths of the card and the limit is the card less half a gigabyte. A model marked `at limit` fits only that way. Each line also gives the largest context that fits, for both figures, never more than the model supports. On a Mac, going far past the safe figure can also need the system's graphics memory limit raised (`iogpu.wired_limit_mb`). The pick is always a safe one. Being careful there is deliberate: a model that technically loads but makes your computer swap is no good to anyone.

**How fast.** Writing each word means reading the model's active weights from memory once, so speed mostly comes down to memory bandwidth divided by the size of those weights. "Mixture" models (like Qwen 4 35B-A3B or gpt-oss) use only a small part of their weights per word, which is why they are so much faster than dense models of the same size.

We checked the formula against our own two measurements on a 48 GB M5 Pro MacBook Pro; it lands within about 20% of both. Treat every estimate as roughly ±30%, and as a guide to compare models, not a promise.

**Apple Silicon** shares memory between chip and graphics, so the tool knows the bandwidth from the chip name (Apple's published figures).

**Windows and Linux** can't report memory bandwidth, so speeds only show if you pass `--bandwidth`. Rough figures: dual-channel DDR4 about 50 GB/s, dual-channel DDR5 about 80 to 100 GB/s. With an NVIDIA card it also tells you which models fit entirely on the card, which is the fastest way to run them.

## Where the context figures come from

The memory for the conversation is calculated from each model's published design (its `config.json` on Hugging Face, read on 23 December 2026). It is calculated, not measured.

Most of it is the context cache: for every attention layer that keeps the whole conversation, the keys and the values of each token, at 16 bits each. That part grows with every token. Some designs also have a part that does not grow: layers that only look back a fixed window, and layers that are not attention at all and keep a small fixed state.

| Model | Grows by, per token | Fixed part | At 32k | Most context the model supports | Read from its design |
|---|---|---|---|---|---|
| Nemotron 3 Ultra | 9 KB | 0.2 GB | 0.5 GB | 256k | 83 layers, of which 9 are attention (2 key/value heads of 128); the others keep a small fixed state. **Less certain** |
| GLM-5.3 | 166 KB | 0 GB | 5.6 GB | 1M | 78 layers of compressed attention: 576 for the keys and 512 for the values per layer; its index cache is not counted. **Less certain** |
| Mistral Medium 3.5 128B | 352 KB | 0 GB | 11.8 GB | 256k | 88 layers, 8 key/value heads of 128, all of them grow |
| gpt-oss 120B | 36 KB | 0 GB | 1.2 GB | 128k | 36 layers, 8 key/value heads of 64; every second layer only looks back 128 tokens, so 18 layers grow |
| Qwen 4 35B-A3B | 20 KB | 0.1 GB | 0.8 GB | 1M | 40 layers, of which 10 are full attention (2 key/value heads of 256); its small index cache is not counted. **Less certain** |
| Qwen3.8 27B | 64 KB | 0.2 GB | 2.3 GB | 256k | 64 layers, of which 16 are full attention (4 key/value heads of 256); the other 48 keep a small fixed state |
| GLM-4.7 Flash | 100 KB | 0 GB | 3.4 GB | 198k | 47 layers of compressed attention: 576 for the keys and 512 for the values per layer. **Less certain** |
| Gemma 4 31B | 80 KB | 0.84 GB | 3.5 GB | 256k | 60 layers, of which 10 are full attention (4 key/value heads of 512); the other 50 look back 1,024 tokens (0.84 GB, fixed) |
| Gemma 4 26B-A4B | 20 KB | 0.21 GB | 0.9 GB | 256k | 30 layers, of which 5 are full attention (2 key/value heads of 512); the other 25 look back 1,024 tokens (0.21 GB, fixed) |
| gpt-oss 20B | 24 KB | 0 GB | 0.8 GB | 128k | 24 layers, 8 key/value heads of 64; every second layer only looks back 128 tokens, so 12 layers grow |
| Gemma 4 12B | 16 KB | 0.34 GB | 0.9 GB | 256k | 48 layers, of which 8 are full attention (1 key/value head of 512); the other 40 look back 1,024 tokens (0.34 GB, fixed) |
| Qwen3.5 9B | 32 KB | 0.1 GB | 1.2 GB | 256k | 32 layers, of which 8 are full attention (4 key/value heads of 256); the other 24 keep a small fixed state |
| Qwen3.5 4B | 32 KB | 0.1 GB | 1.2 GB | 256k | 32 layers, of which 8 are full attention (4 key/value heads of 256); the other 24 keep a small fixed state |

Three things to know before you rely on these.

- **They assume an engine that stores each design the efficient way**: a windowed layer keeps only its window, a compressed-attention layer keeps the compressed form. An engine that keeps every layer in full uses more, for the Gemma 4 models several times more. If your engine has a setting for this, check it.
- **The four marked "less certain"** are newer designs. How engines store their conversations is less settled, and two of them have a small index cache this tool does not count. Treat their context figures as a guide.
- **Two parts are round figures, not calculated**: the weights figure is the file size plus 5% for the engine's own working memory, and the small fixed state of layers that are not attention is put at 0.1 to 0.2 GB.

Checked against our own two measurements on a 48 GB M5 Pro MacBook Pro at a 32k context: Qwen 4 35B (4-bit) used about 25.7 GB and this tool says 28.1 GB; Qwen3.8 27B (5-bit) used 22 to 23 GB and this tool says 24.3 GB. So it lands about 5 to 10% on the high side of both, which is the side to err on. `--json` prints the figures behind every model (`context_bytes_per_token`, `context_fixed_gb`, `context_basis`, `model_max_context`).

## The model list

Fifteen popular open models in common GGUF builds, from a 3 GB small model up to 744B-parameter giants. Sizes are the published file sizes. Only the two models marked "measured" were timed by us; everything else is an estimate.

After changing the list in `llm_fit.py`, run `python build_page.py` to update the web page.

Want another model in the list? Open an issue or a pull request with its GGUF file size, total parameters and active parameters.

## Where it comes from

This is a slimmed-down version of the Device Doctor in [byself](https://byself.ae), a desktop and phone app that runs up to three free offline AIs on your own computer and puts 16 online AIs side by side with one login. byself uses the same safe-memory and speed rules to recommend an offline AI that suits your machine, and to work out how many people an office computer can answer at once. For the conversation part byself uses a simpler rule of thumb; the per-design calculation and the "at the limit" figures are this tool's own.

One difference to know: on Windows, byself runs the offline AI on the processor for now. It does not use the graphics card yet, so a model this tool marks "fits entirely on your graphics card" will run slower in byself than with a tool that uses the card. Using the card is planned for a later update. byself has no Linux version.

## Licence

MIT. See [LICENSE](LICENSE). The models themselves have their own licences; check each one before you use it at work.
