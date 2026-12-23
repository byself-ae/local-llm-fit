"""Copies the model list and the Mac chip speeds from llm_fit.py into
index.html, so the web page and the command always agree.

Run it after changing the list:  python build_page.py
"""

import json
import re
from pathlib import Path

import llm_fit as f

PAGE = Path(__file__).with_name("index.html")
BLOCK = re.compile(r'(<script type="application/json" id="data">)(.*?)(</script>)', re.S)


def data() -> dict:
    return {
        "efficiency": f.EFFICIENCY,
        "chips": f.APPLE_BANDWIDTH,
        "models": [{
            "name": m.name, "quant": m.quant, "file": m.file_gb,
            "weights": round(f.weights_gb(m), 3),
            "kv": m.design.kv_bytes,
            "fixed": m.design.fixed_gb,
            "context": m.context,
            "max": m.design.max_context,
            "sure": m.design.sure,
            "active": round(m.file_gb * m.active_b / m.total_b, 4),
            "note": m.note,
        } for m in f.MODELS],
    }


def page_data() -> dict:
    return json.loads(BLOCK.search(PAGE.read_text(encoding="utf-8")).group(2))


if __name__ == "__main__":
    text = PAGE.read_text(encoding="utf-8")
    new = json.dumps(data(), indent=1)
    PAGE.write_text(BLOCK.sub(lambda m: m.group(1) + "\n" + new + "\n" + m.group(3), text),
                    encoding="utf-8")
    print("index.html updated")
