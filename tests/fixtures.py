#!/usr/bin/env python3
"""Translate the kernels that tests need but the dataset filter leaves out."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fpc.fpcore import read
from fpc.translate import Design

CASES = [
    *[
        (
            f"tests_depth1_bool_binary32_{i:03}",
            "FPBench/FPBench/tests/depth1-bool-binary32.fpcore",
            i,
            0,
        )
        for i in (38, 40, 42, 44, 46)
    ],
    ("tests_tensor_expand_001_n4", "FPBench/FPBench/tests/tensor/expand.fpcore", 1, 4),
]


def main():
    for top, source, index, size in CASES:
        forms = read(source)
        functions = {f[1]: f for f in forms if isinstance(f[1], str)}
        _, _, code = Design(None, size, functions).compile(forms[index - 1], top)
        folder = ROOT / "build" / "fixtures" / "designs" / top
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "kernel.cpp").write_text(code)


if __name__ == "__main__":
    main()
