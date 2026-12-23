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

fits     Qwen 4 35B-A3B 4-bit (Q4_K_M)                  29.5 GB at  32k   ~51 tok/s, fast
         measured: 42-44 tokens/s on an M5 Pro MacBook Pro, 48 GB
         largest context that fits: 128k or more
fits     Qwen3.8 27B 8-bit (Q8_0)                       32.9 GB at  32k   ~6 tok/s, slow but usable
         largest context that fits: 74k safe, 128k or more at the limit
fits     Qwen3.8 27B 5-bit (Q5_K_M)                     23.8 GB at  32k   ~8 tok/s, slow but usable
         measured: 9-10 tokens/s on an M5 Pro MacBook Pro, 48 GB
         largest context that fits: 128k or more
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

**Context.** A bigger context needs more memory, so a model that fits at 32k can stop fitting at 128k, or stop fitting on your graphics card and fall back to the much slower processor. Use `--context` (or the Context box on the web page) to see the figures for the context you plan to run. The conversation part is an estimate, not a measurement: it grows in step with the context, and the real figure depends on the model's design and on your engine's settings. Not every model supports a very large context; check the model's own page. `--json` gives the two parts separately (`weights_gb`, `conversation_gb`).

**Two figures: safe, and at the limit.** *Safe* keeps a reserve for your system and other apps: a quarter of your memory and at least 8 GB (half, below 16 GB). On a 48 GB Mac that leaves 36 GB for AI. *At the limit* keeps only 4 GB for the system (3 GB on 8 GB or less), so 44 GB on that Mac: it works with every other app closed, and the computer has nothing to spare. On a graphics card, safe is nine tenths of the card and the limit is the card less half a gigabyte. A model marked `at limit` fits only that way. Each line also gives the largest context that fits, for both figures, up to "128k or more" (past that, what the model itself supports matters more than memory). On a Mac, going far past the safe figure can also need the system's graphics memory limit raised (`iogpu.wired_limit_mb`). The pick is always a safe one. Being careful there is deliberate: a model that technically loads but makes your computer swap is no good to anyone.

**How fast.** Writing each word means reading the model's active weights from memory once, so speed mostly comes down to memory bandwidth divided by the size of those weights. "Mixture" models (like Qwen 4 35B-A3B or gpt-oss) use only a small part of their weights per word, which is why they are so much faster than dense models of the same size.

We checked the formula against our own two measurements on a 48 GB M5 Pro MacBook Pro; it lands within about 20% of both. Treat every estimate as roughly ±30%, and as a guide to compare models, not a promise.

**Apple Silicon** shares memory between chip and graphics, so the tool knows the bandwidth from the chip name (Apple's published figures).

**Windows and Linux** can't report memory bandwidth, so speeds only show if you pass `--bandwidth`. Rough figures: dual-channel DDR4 about 50 GB/s, dual-channel DDR5 about 80 to 100 GB/s. With an NVIDIA card it also tells you which models fit entirely on the card, which is the fastest way to run them.

## The model list

Fifteen popular open models in common GGUF builds, from a 3 GB small model up to 744B-parameter giants. Sizes are the published file sizes. Only the two models marked "measured" were timed by us; everything else is an estimate.

After changing the list in `llm_fit.py`, run `python build_page.py` to update the web page.

Want another model in the list? Open an issue or a pull request with its GGUF file size, total parameters and active parameters.

## Where it comes from

This is a slimmed-down version of the Device Doctor in [byself](https://byself.ae), a desktop and phone app that runs up to three free offline AIs on your own computer and puts 16 online AIs side by side with one login. byself uses these same rules to recommend an offline AI that suits your machine, and to work out how many people an office computer can answer at once.

One difference to know: on Windows, byself runs the offline AI on the processor for now. It does not use the graphics card yet, so a model this tool marks "fits entirely on your graphics card" will run slower in byself than with a tool that uses the card. Using the card is planned for a later update. byself has no Linux version.

## Licence

MIT. See [LICENSE](LICENSE). The models themselves have their own licences; check each one before you use it at work.
