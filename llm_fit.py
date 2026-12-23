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

__version__ = "1.2.0"


# ----------------------------------------------------------------- models
@dataclass(frozen=True)
class Model:
    name: str
    quant: str
    file_gb: float          # download size
    total_b: float          # parameters, billions
    active_b: float         # parameters used per word (= total for dense)
    context: int = 32768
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
    Model("GLM-5.3", "3-bit (UD-Q3_K_XL)", 343.0, 744, 40),
    Model("Nemotron 3 Ultra", "4-bit (UD-Q4_K_M)", 359.2, 550, 55),
    Model("Mistral Medium 3.5 128B", "4-bit (Q4_K_M)", 78.4, 128, 128,
          note="licence: companies above US$20M monthly revenue need Mistral's permission"),
    Model("gpt-oss 120B", "MXFP4", 63.4, 117, 5.1),
    Model("Qwen 4 35B-A3B", "6-bit (Q6_K)", 53.3, 35, 3, mem_gb=40.0),
    Model("Qwen 4 35B-A3B", "4-bit (Q4_K_M)", 37.3, 35, 3, mem_gb=26.0,
          measured="42-44 tokens/s on an M5 Pro MacBook Pro, 48 GB"),
    Model("Qwen3.8 27B", "8-bit (Q8_0)", 29.1, 27, 27),
    Model("Qwen3.8 27B", "5-bit (Q5_K_M)", 20.9, 27, 27,
          measured="9-10 tokens/s on an M5 Pro MacBook Pro, 48 GB"),
    Model("GLM-4.7 Flash", "4-bit (Q4_K_M)", 18.5, 30, 3),
    Model("Gemma 4 31B", "4-bit QAT (Q4_0)", 17.7, 31, 31),
    Model("Gemma 4 26B-A4B", "4-bit QAT (Q4_0)", 14.4, 25, 4),
    Model("gpt-oss 20B", "MXFP4", 12.1, 21, 3.6),
    Model("Gemma 4 12B", "4-bit QAT (Q4_0)", 7.0, 12, 12, context=16384),
    Model("Qwen3.5 9B", "4-bit (Q4_K_M)", 6.2, 9, 9, context=16384),
    Model("Qwen3.5 4B", "4-bit (Q4_K_M)", 3.0, 4, 4, context=8192),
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


def seat_gb(m: Model, context: Optional[int] = None) -> float:
    """Memory for one conversation (the context cache). An estimate, not a
    measurement. It is worked out for the model's usual context (m.context)
    and grows in step with the context: twice the context, twice the memory."""
    s = (0.6 + 0.06 * m.resident_gb) * (m.context / 32768.0)
    s = min(6.0, max(0.2, s))
    if context and context != m.context:
        s *= context / m.context
    return s


def load_gb(m: Model, context: Optional[int] = None) -> float:
    """Memory the model needs: its weights plus one conversation."""
    return weights_gb(m) + seat_gb(m, context)


# Largest contexts are not reported above this: beyond it, what the model
# itself supports matters more than memory, and this tool does not know it.
CONTEXT_CAP = 131072


def max_context(m: Model, room_gb: float) -> int:
    """The largest context (tokens, in steps of 1,024) that fits in room_gb
    next to the model. 0 = the model itself does not fit. CONTEXT_CAP = that
    much or more."""
    spare = room_gb - weights_gb(m)
    if spare <= 0:
        return 0
    tokens = spare / seat_gb(m) * m.context
    return int(min(CONTEXT_CAP, tokens // 1024 * 1024))


def context_word(tokens: int) -> str:
    return f"{tokens // 1024}k" if tokens % 1024 == 0 else f"{tokens:,}"


def context_range(safe: int, limit: int) -> str:
    def w(t: int) -> str:
        if t >= CONTEXT_CAP:
            return "128k or more"
        return context_word(t) if t >= 1024 else "none"
    if safe == limit:
        return w(safe)
    return f"{w(safe)} safe, {w(limit)} at the limit"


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
            "context": context or m.context,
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
            "context_cap": CONTEXT_CAP,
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
                x["max_context_safe"], x["max_context_limit"]))
        if x["fits_graphics_card"]:
            print(f"{'':9}fits entirely on your graphics card (fastest)")
        elif x["fits_graphics_card_at_limit"]:
            print(f"{'':9}fits on your graphics card only at the limit "
                  "(nothing else using the card)")
        if x["card_max_context_limit"]:
            print(f"{'':9}largest context on the card: " + context_range(
                x["card_max_context_safe"], x["card_max_context_limit"]))
        if x["note"]:
            print(f"{'':9}{x['note']}")
    if r["best"]:
        print(f"\nOur pick: {r['best']['model']} {r['best']['quant']} "
              "(the biggest that fits at a usable speed)")
    for n in mc["notes"]:
        print(f"\nNote: {n}")
    print("\nMemory is the model plus one conversation at the context shown "
          "(8k = 8,192 tokens).\nThe conversation part is an estimate and "
          "grows with the context: a model that fits\nat 32k may not fit at "
          "128k. Try --context 131072. Check that the model supports\nthe "
          "context you choose.")
    print("\nSafe keeps a quarter of your memory (at least 8 GB) free. At the "
          "limit keeps only\n4 GB for the system (3 GB on 8 GB or less): close "
          "every other app, and expect\nthe computer to slow down if anything "
          "else needs memory. On a Mac, going far\npast the safe figure can "
          "also need the system's graphics memory limit raised\n"
          "(iogpu.wired_limit_mb). Largest contexts stop at 128k: past that, "
          "what the\nmodel itself supports matters more than memory.\n")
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
                        "e.g. 65536 or 64k (default: each model's usual "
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
