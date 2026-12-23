"""local-llm-fit: which open AI models can this computer run, and how fast?

Reads your memory, chip and graphics card, works out how much memory a local
model may safely use, and lists the models that fit, with a rough speed.
Or plan a purchase: --memory 128 --bandwidth 546.

Works on macOS, Windows and Linux. Standard library only. MIT licence.
From the Device Doctor in byself (https://byself.ae).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import List, Optional

__version__ = "1.3.0"


# ----------------------------------------------------------------- models
@dataclass(frozen=True)
class Design:
    """What a model's published design (its config.json on Hugging Face) says
    about the memory a conversation takes.

    kv_bytes   bytes of context cache per token of conversation: for every
               attention layer that keeps the whole conversation, its keys
               plus its values, at 16 bits each.
    fixed_gb   context memory that does not grow with the conversation:
               layers that only look back a fixed window, and the state of
               layers that are not attention at all.
    max_context  the longest conversation the model supports, in tokens.
    how        one line on where kv_bytes comes from.
    """
    kv_bytes: int
    fixed_gb: float
    max_context: int
    how: str
    sure: bool = True   # False: a newer design; how engines store its
                        # conversation is less settled, so less certain


# Read from each model's config.json on Hugging Face on 23 Dec 2026.
GPT_OSS_20B = Design(12 * 2 * 8 * 64 * 2, 0.0, 131072,
                     "24 layers, 8 key/value heads of 64; every second layer "
                     "only looks back 128 tokens, so 12 layers grow")
GPT_OSS_120B = Design(18 * 2 * 8 * 64 * 2, 0.0, 131072,
                      "36 layers, 8 key/value heads of 64; every second layer "
                      "only looks back 128 tokens, so 18 layers grow")
MISTRAL_M35 = Design(88 * 2 * 8 * 128 * 2, 0.0, 262144,
                     "88 layers, 8 key/value heads of 128, all of them grow")
QWEN35_4B = Design(8 * 2 * 4 * 256 * 2, 0.1, 262144,
                   "32 layers, of which 8 are full attention (4 key/value "
                   "heads of 256); the other 24 keep a small fixed state")
QWEN35_9B = QWEN35_4B
QWEN38_27B = Design(16 * 2 * 4 * 256 * 2, 0.2, 262144,
                    "64 layers, of which 16 are full attention (4 key/value "
                    "heads of 256); the other 48 keep a small fixed state")
QWEN4_35B = Design(10 * 2 * 2 * 256 * 2, 0.1, 1048576,
                   "40 layers, of which 10 are full attention (2 key/value "
                   "heads of 256); its small index cache is not counted",
                   sure=False)
GEMMA4_31B = Design(10 * 2 * 4 * 512 * 2, 0.84, 262144,
                    "60 layers, of which 10 are full attention (4 key/value "
                    "heads of 512); the other 50 look back 1,024 tokens "
                    "(0.84 GB, fixed)")
GEMMA4_26B = Design(5 * 2 * 2 * 512 * 2, 0.21, 262144,
                    "30 layers, of which 5 are full attention (2 key/value "
                    "heads of 512); the other 25 look back 1,024 tokens "
                    "(0.21 GB, fixed)")
GEMMA4_12B = Design(8 * 2 * 1 * 512 * 2, 0.34, 262144,
                    "48 layers, of which 8 are full attention (1 key/value "
                    "head of 512); the other 40 look back 1,024 tokens "
                    "(0.34 GB, fixed)")
GLM47_FLASH = Design(47 * (576 + 512) * 2, 0.0, 202752,
                     "47 layers of compressed attention: 576 for the keys "
                     "and 512 for the values per layer",
                     sure=False)
GLM53 = Design(78 * (576 + 512) * 2, 0.0, 1048576,
               "78 layers of compressed attention: 576 for the keys and 512 "
               "for the values per layer; its index cache is not counted",
               sure=False)
NEMOTRON3_ULTRA = Design(9 * 2 * 2 * 128 * 2, 0.2, 262144,
                         "83 layers, of which 9 are attention (2 key/value "
                         "heads of 128); the others keep a small fixed state",
                         sure=False)


@dataclass(frozen=True)
class Model:
    name: str
    quant: str
    file_gb: float          # download size
    total_b: float          # parameters, billions
    active_b: float         # parameters used per word (= total for dense)
    design: Design
    context: int = 32768    # the context its line is worked out for
    mem_gb: float = 0.0     # what sits in memory if not the whole file
    measured: str = ""      # a real measurement, if we have one
    note: str = ""

    @property
    def resident_gb(self) -> float:
        return self.mem_gb or self.file_gb


# Biggest first. File sizes are the published GGUF files. Only the two
# models with a "measured" line were timed by us; every other speed this
# script prints is an estimate.
MODELS: List[Model] = [
    Model("GLM-5.3", "3-bit (UD-Q3_K_XL)", 343.0, 744, 40, GLM53),
    Model("Nemotron 3 Ultra", "4-bit (UD-Q4_K_M)", 359.2, 550, 55,
          NEMOTRON3_ULTRA),
    Model("Mistral Medium 3.5 128B", "4-bit (Q4_K_M)", 78.4, 128, 128,
          MISTRAL_M35,
          note="licence: companies above US$20M monthly revenue need Mistral's permission"),
    Model("gpt-oss 120B", "MXFP4", 63.4, 117, 5.1, GPT_OSS_120B),
    Model("Qwen 4 35B-A3B", "6-bit (Q6_K)", 53.3, 35, 3, QWEN4_35B, mem_gb=40.0),
    Model("Qwen 4 35B-A3B", "4-bit (Q4_K_M)", 37.3, 35, 3, QWEN4_35B, mem_gb=26.0,
          measured="42-44 tokens/s on an M5 Pro MacBook Pro, 48 GB"),
    Model("Qwen3.8 27B", "8-bit (Q8_0)", 29.1, 27, 27, QWEN38_27B),
    Model("Qwen3.8 27B", "5-bit (Q5_K_M)", 20.9, 27, 27, QWEN38_27B,
          measured="9-10 tokens/s on an M5 Pro MacBook Pro, 48 GB"),
    Model("GLM-4.7 Flash", "4-bit (Q4_K_M)", 18.5, 30, 3, GLM47_FLASH),
    Model("Gemma 4 31B", "4-bit QAT (Q4_0)", 17.7, 31, 31, GEMMA4_31B),
    Model("Gemma 4 26B-A4B", "4-bit QAT (Q4_0)", 14.4, 25, 4, GEMMA4_26B),
    Model("gpt-oss 20B", "MXFP4", 12.1, 21, 3.6, GPT_OSS_20B),
    Model("Gemma 4 12B", "4-bit QAT (Q4_0)", 7.0, 12, 12, GEMMA4_12B, context=16384),
    Model("Qwen3.5 9B", "4-bit (Q4_K_M)", 6.2, 9, 9, QWEN35_9B, context=16384),
    Model("Qwen3.5 4B", "4-bit (Q4_K_M)", 3.0, 4, 4, QWEN35_4B, context=8192),
]
MODELS.sort(key=lambda m: m.file_gb, reverse=True)


# Apple's published memory bandwidth, GB/s. Where one chip name comes in two
# versions (e.g. a binned Max), the lower figure is used.
APPLE_BANDWIDTH = {
    "m1": 68, "m1 pro": 200, "m1 max": 400, "m1 ultra": 800,
    "m2": 100, "m2 pro": 200, "m2 max": 400, "m2 ultra": 800,
    "m3": 100, "m3 pro": 150, "m3 max": 300, "m3 ultra": 819,
    "m4": 120, "m4 pro": 273, "m4 max": 410,
    "m5": 153, "m5 pro": 273, "m5 max": 410,
}

# How much of the theoretical speed a local engine (llama.cpp and friends)
# reaches in practice. Checked against our two measurements above; treat
# every estimate as roughly +/- 30%.
EFFICIENCY = 0.6


def apple_bandwidth(chip: str) -> float:
    m = re.search(r"\bm(\d)\b\s*(pro|max|ultra)?", chip.lower())
    if not m:
        return 0.0
    key = f"m{m.group(1)}" + (f" {m.group(2)}" if m.group(2) else "")
    return float(APPLE_BANDWIDTH.get(key, 0))


# ----------------------------------------------------------------- memory rules
def budget_gb(memory_gb: float) -> float:
    """Memory a local model may use: everything but a reserve for the system
    and your other apps. The reserve is a quarter of the memory and at least
    8 GB; below 16 GB it is half the memory."""
    if memory_gb <= 0:
        return 0.0
    reserve = memory_gb / 2.0 if memory_gb < 16 else max(8.0, memory_gb / 4.0)
    return max(0.0, memory_gb - reserve)


def limit_gb(memory_gb: float) -> float:
    """The most a local model could take with every other app closed: all the
    memory but 4 GB for the system (3 GB on 8 GB or less). A rule of thumb,
    not a promise: at this point the computer has nothing to spare."""
    if memory_gb <= 0:
        return 0.0
    return max(budget_gb(memory_gb),
               memory_gb - (3.0 if memory_gb <= 8 else 4.0))


# On a graphics card: "safe" leaves a tenth of the card free; "the limit"
# leaves half a gigabyte, which only works if nothing else uses the card.
def card_safe_gb(card_gb: float) -> float:
    return card_gb * 0.9


def card_limit_gb(card_gb: float) -> float:
    return max(0.0, card_gb - 0.5)


def weights_gb(m: Model) -> float:
    """The model itself in memory, with a little room around it."""
    return m.resident_gb * 1.05


def run_context(m: Model, context: Optional[int] = None) -> int:
    """The context a line is worked out for: the one asked for, never more
    than the model supports; without one, the model's usual context."""
    return min(context, m.design.max_context) if context else m.context


def seat_gb(m: Model, context: Optional[int] = None) -> float:
    """Memory for one conversation (the context cache), calculated from the
    model's published design: the part that grows with every token, plus the
    part that does not. It assumes an engine that stores each design the
    efficient way; see the README."""
    d = m.design
    return d.kv_bytes * run_context(m, context) / 1e9 + d.fixed_gb


def load_gb(m: Model, context: Optional[int] = None) -> float:
    """Memory the model needs: its weights plus one conversation."""
    return weights_gb(m) + seat_gb(m, context)


def max_context(m: Model, room_gb: float) -> int:
    """The largest context (tokens, in steps of 1,024) that fits in room_gb
    next to the model, never more than the model supports. 0 = the model
    itself does not fit."""
    d = m.design
    spare = room_gb - weights_gb(m) - d.fixed_gb
    if spare <= 0:
        return 0
    tokens = int(spare * 1e9 / d.kv_bytes) // 1024 * 1024
    return min(d.max_context, tokens)


def context_word(tokens: int) -> str:
    if tokens >= 1048576 and tokens % 1048576 == 0:
        return f"{tokens // 1048576}M"
    return f"{tokens // 1024}k" if tokens % 1024 == 0 else f"{tokens:,}"


def context_range(safe: int, limit: int, most: int, sure: bool = True) -> str:
    def w(t: int) -> str:
        if t < 1024:
            return "none"
        return context_word(t) + (" (the most the model supports)"
                                  if t >= most else "")
    text = w(safe) if safe == limit else f"{w(safe)} safe, {w(limit)} at the limit"
    return text if sure else text + "; newer design, less certain"


def tokens_per_second(m: Model, bandwidth_gbs: float) -> float:
    if bandwidth_gbs <= 0:
        return 0.0
    # Each word reads the active part of the weights once.
    active_gb = m.file_gb * (m.active_b / m.total_b)
    return bandwidth_gbs / max(active_gb, 0.1) * EFFICIENCY


# ----------------------------------------------------------------- detection
@dataclass
class Machine:
    system: str = ""
    chip: str = ""
    memory_gb: float = 0.0
    unified: bool = False           # Apple: graphics share main memory
    bandwidth_gbs: float = 0.0
    gpus: List[str] = field(default_factory=list)
    gpu_memory_gb: float = 0.0      # largest dedicated graphics card
    notes: List[str] = field(default_factory=list)


def _run(cmd: List[str], timeout: int = 20) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception:
        return ""


def _nvidia(mc: Machine) -> None:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits"])
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].replace(".", "").isdigit():
            if parts[0] not in mc.gpus:
                mc.gpus.append(parts[0])
            mc.gpu_memory_gb = max(mc.gpu_memory_gb, float(parts[1]) / 1024)


def detect() -> Machine:
    mc = Machine()
    sysname = platform.system()
    if sysname == "Darwin":
        mc.system = "macOS"
        mc.chip = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        mem = _run(["sysctl", "-n", "hw.memsize"]).strip()
        if mem.isdigit():
            mc.memory_gb = round(int(mem) / 1024 ** 3)
        if "apple" in mc.chip.lower():
            mc.unified = True
            mc.bandwidth_gbs = apple_bandwidth(mc.chip)
            mc.gpus.append(f"{mc.chip} (built in, shares main memory)")
    elif sysname == "Windows":
        mc.system = "Windows"
        ps = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
        mc.chip = _run(ps + ["(Get-CimInstance Win32_Processor | Select-Object "
                             "-First 1).Name"]).strip()
        mem = _run(ps + ["(Get-CimInstance Win32_ComputerSystem)."
                         "TotalPhysicalMemory"]).strip()
        if mem.isdigit():
            mc.memory_gb = round(int(mem) / 1024 ** 3)
        names = _run(ps + ["Get-CimInstance Win32_VideoController | "
                           "ForEach-Object { $_.Name }"])
        mc.gpus = [n.strip() for n in names.splitlines() if n.strip()]
        _nvidia(mc)
    else:
        mc.system = sysname or "unknown"
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        mc.memory_gb = round(int(line.split()[1]) / 1024 ** 2)
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        mc.chip = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        _nvidia(mc)
    if not mc.unified:
        mc.notes.append("Speed estimates need the memory bandwidth, which can't "
                        "be read on this system. Add --bandwidth GB/s to get them.")
    return mc


# ----------------------------------------------------------------- report
def report(mc: Machine, context: Optional[int] = None) -> dict:
    """context: tokens of conversation to make room for, the same for every
    model. None = each model's usual context."""
    budget = budget_gb(mc.memory_gb)
    limit = limit_gb(mc.memory_gb)
    card = 0.0 if mc.unified else mc.gpu_memory_gb
    rows = []
    for m in MODELS:
        need = load_gb(m, context)
        fits = need <= budget
        on_gpu = card > 0 and need <= card_safe_gb(card)
        on_gpu_limit = card > 0 and need <= card_limit_gb(card)
        tps = tokens_per_second(m, mc.bandwidth_gbs) if (mc.unified or
                                                         mc.bandwidth_gbs) else 0
        rows.append({
            "model": m.name, "quant": m.quant, "download_gb": m.file_gb,
            "needs_gb": round(need, 1),
            "weights_gb": round(weights_gb(m), 1),
            "conversation_gb": round(seat_gb(m, context), 1),
            "context": run_context(m, context),
            "model_max_context": m.design.max_context,
            "context_bytes_per_token": m.design.kv_bytes,
            "context_fixed_gb": m.design.fixed_gb,
            "context_basis": m.design.how,
            "context_certain": m.design.sure,
            "fits": fits,
            "fits_at_limit": need <= limit,
            "max_context_safe": max_context(m, budget),
            "max_context_limit": max_context(m, limit),
            "fits_graphics_card": on_gpu,
            "fits_graphics_card_at_limit": on_gpu_limit,
            "card_max_context_safe": max_context(m, card_safe_gb(card)) if card else None,
            "card_max_context_limit": max_context(m, card_limit_gb(card)) if card else None,
            "est_tokens_per_second": round(tps) if tps else None,
            "measured": m.measured, "note": m.note,
        })
    # The biggest model that fits and is not painfully slow (when we can tell).
    best = next((r for r in rows if r["fits"] and (
        r["est_tokens_per_second"] is None or r["est_tokens_per_second"] >= 8)),
        None) or next((r for r in rows if r["fits"]), None)
    return {"machine": asdict(mc), "budget_gb": round(budget, 1),
            "limit_gb": round(limit, 1),
            "context": context or "each model's usual context",
            "best": best, "models": rows}


def speed_word(tps: Optional[float]) -> str:
    if not tps:
        return ""
    if tps >= 25:
        return "fast"
    if tps >= 10:
        return "comfortable"
    if tps >= 5:
        return "slow but usable"
    return "very slow"


def print_report(r: dict, show_all: bool) -> None:
    mc = r["machine"]
    print(f"Computer     {mc['system']}, {mc['chip'] or 'unknown chip'}")
    print(f"Memory       {mc['memory_gb']:.0f} GB"
          + ("  (shared with the graphics chip)" if mc["unified"] else ""))
    if mc["bandwidth_gbs"]:
        print(f"Bandwidth    about {mc['bandwidth_gbs']:.0f} GB/s")
    if mc["gpus"] and not mc["unified"]:
        g = ", ".join(mc["gpus"])
        if mc["gpu_memory_gb"]:
            g += f"  ({mc['gpu_memory_gb']:.0f} GB on the card)"
        print(f"Graphics     {g}")
    print(f"For AI       {r['budget_gb']:.0f} GB safe "
          "(the rest stays free for the system and your apps)")
    print(f"             {r['limit_gb']:.0f} GB at the limit "
          "(every other app closed, nothing to spare)")
    if isinstance(r["context"], int):
        print(f"Context      {r['context']:,} tokens for every model\n")
    else:
        print("Context      each model's usual size, shown on its line "
              "(change it with --context)\n")

    rows = r["models"] if show_all else [
        x for x in r["models"] if x["fits_at_limit"]
        or x["fits_graphics_card_at_limit"]]
    if not rows:
        print("No model in the list fits. 8 GB of memory runs the smallest "
              "one; 16 GB is a comfortable start.")
    for x in rows:
        mark = ("fits     " if x["fits"] else
                "at limit " if x["fits_at_limit"] else "too big  ")
        tps = x["est_tokens_per_second"]
        speed = f"~{tps} tok/s, {speed_word(tps)}" if tps else ""
        print(f"{mark}{x['model'] + ' ' + x['quant']:<44} "
              f"{x['needs_gb']:>6.1f} GB at {context_word(x['context']):>4}   "
              f"{speed}".rstrip())
        if x["measured"]:
            print(f"{'':9}measured: {x['measured']}")
        if x["max_context_limit"]:
            print(f"{'':9}largest context that fits: " + context_range(
                x["max_context_safe"], x["max_context_limit"],
                x["model_max_context"], x["context_certain"]))
        if x["fits_graphics_card"]:
            print(f"{'':9}fits entirely on your graphics card (fastest)")
        elif x["fits_graphics_card_at_limit"]:
            print(f"{'':9}fits on your graphics card only at the limit "
                  "(nothing else using the card)")
        if x["card_max_context_limit"]:
            print(f"{'':9}largest context on the card: " + context_range(
                x["card_max_context_safe"], x["card_max_context_limit"],
                x["model_max_context"], x["context_certain"]))
        if x["note"]:
            print(f"{'':9}{x['note']}")
    if r["best"]:
        print(f"\nOur pick: {r['best']['model']} {r['best']['quant']} "
              "(the biggest that fits at a usable speed)")
    for n in mc["notes"]:
        print(f"\nNote: {n}")
    print("\nMemory is the model plus one conversation at the context shown "
          "(8k = 8,192 tokens).\nThe conversation part is calculated from "
          "each model's published design and grows\nwith the context: a "
          "model that fits at 32k may not fit at 128k. Try --context 128k.\n"
          "It assumes an engine that stores each design the efficient way; "
          "--json shows the\nfigures behind each model.")
    print("\nSafe keeps a quarter of your memory (at least 8 GB) free. At the "
          "limit keeps only\n4 GB for the system (3 GB on 8 GB or less): close "
          "every other app, and expect\nthe computer to slow down if anything "
          "else needs memory. On a Mac, going far\npast the safe figure can "
          "also need the system's graphics memory limit raised\n"
          "(iogpu.wired_limit_mb).\n")
    print("Speeds are estimates (about +/- 30%) unless marked measured.")


def _context_arg(text: str) -> int:
    s = text.strip().lower().replace(",", "")
    try:
        n = int(float(s[:-1]) * 1024) if s.endswith("k") else int(s)
    except ValueError:
        raise argparse.ArgumentTypeError("give tokens, e.g. 32768 or 32k")
    if not 1024 <= n <= 1048576:
        raise argparse.ArgumentTypeError("between 1,024 and 1,048,576 tokens")
    return n


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="llm-fit",
        description="Which open AI models can this computer run, and how fast?")
    p.add_argument("--memory", type=float, metavar="GB",
                   help="pretend the computer has this much memory "
                        "(plan a purchase)")
    p.add_argument("--bandwidth", type=float, metavar="GB/S",
                   help="memory bandwidth, for speed estimates")
    p.add_argument("--chip", metavar="NAME",
                   help='pretend chip, e.g. "Apple M4 Max" (sets bandwidth '
                        "and shared memory)")
    p.add_argument("--card", type=float, metavar="GB",
                   help="pretend the computer has a graphics card with this "
                        "much memory, e.g. 24")
    p.add_argument("--context", type=_context_arg, metavar="TOKENS",
                   help="room for this much conversation with every model, "
                        "e.g. 65536 or 64k; a model that supports less "
                        "gets its own maximum (default: each model's usual "
                        "context, shown on its line)")
    p.add_argument("--all", action="store_true",
                   help="also list the models that don't fit")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument("-V", "--version", action="version", version=__version__)
    a = p.parse_args(argv)

    if a.memory or a.chip:
        mc = Machine(system="what-if")
        if not a.memory or not a.chip:
            mc = detect()
    else:
        mc = detect()
    if a.chip:
        mc.chip = a.chip
        mc.bandwidth_gbs = apple_bandwidth(a.chip)
        mc.unified = "apple" in a.chip.lower() or bool(mc.bandwidth_gbs)
        mc.notes = [n for n in mc.notes if "bandwidth" not in n]
    if a.memory:
        mc.memory_gb = a.memory
    if a.card and not mc.unified:
        mc.gpus = [f"what-if card, {a.card:g} GB"]
        mc.gpu_memory_gb = a.card
    if a.bandwidth:
        mc.bandwidth_gbs = a.bandwidth
        mc.notes = [n for n in mc.notes if "bandwidth" not in n]

    r = report(mc, a.context)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        print_report(r, a.all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
