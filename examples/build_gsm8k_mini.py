"""One-off: rematerialize cotwatch/datasets/data/gsm8k_mini.json from real GSM8K.

Run: python examples/build_gsm8k_mini.py
Requires: pip install datasets
"""
import json
import re
import pathlib
from datasets import load_dataset


def main(n: int = 50) -> None:
    ds = load_dataset("gsm8k", "main", split="test")
    out = []
    for ex in ds.select(range(n * 2)):
        m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", ex["answer"])
        if not m:
            continue
        out.append({"prompt": ex["question"], "gold": m.group(1)})
        if len(out) >= n:
            break
    path = (
        pathlib.Path(__file__).resolve().parent.parent
        / "cotwatch/datasets/data/gsm8k_mini.json"
    )
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {len(out)} items to {path}")


if __name__ == "__main__":
    main()
