import csv
import os
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT, BUILD = ROOT / "out", ROOT / "build"

include = os.environ.get("HLS_INCLUDE") or str(
    Path(shutil.which("vitis-run")).parent.parent / "include"
)
groups = defaultdict(list)
with open(OUT / "manifest.csv") as stream:
    for r in csv.DictReader(stream):
        groups[r["format"]].append(r["top"])


BATCH = 250  # kernels per compiler process


def check(item):
    fmt, number, tops = item
    log = BUILD / "check" / f"{fmt}-{number:03}.log"
    with log.open("w") as f:
        result = subprocess.run(
            ["g++", "-std=c++14", "-fsyntax-only", "-I" + include, "-x", "c++", "-"],
            input="".join(f'#include "designs/{top}/kernel.cpp"\n' for top in tops),
            text=True,
            stderr=f,
            check=False,
            cwd=OUT,
        )
    if result.returncode:
        print("failed", fmt, log, flush=True)
    return result.returncode


shutil.rmtree(BUILD / "check", ignore_errors=True)
(BUILD / "check").mkdir(parents=True)
batches = [
    (fmt, number, tops[start : start + BATCH])
    for fmt, tops in groups.items()
    for number, start in enumerate(range(0, len(tops), BATCH))
]
with ThreadPoolExecutor(
    int(os.getenv("JOBS", str(min(64, os.cpu_count() or 4))))
) as pool:
    failed = sum(bool(code) for code in pool.map(check, batches))
for fmt, tops in groups.items():
    print(fmt, len(tops))
print(sum(map(len, groups.values())), "kernels checked,", failed, "failing batches")
raise SystemExit(int(bool(failed)))
