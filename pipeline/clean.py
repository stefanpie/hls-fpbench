#!/usr/bin/env python3
"""Index every expression, mark repairs and duplicates, and count them.

Writes out/expressions.csv and out/stats.csv.
"""

import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpc.canonical import canonical
from fpc.fpcore import (
    alternatives,
    repository,
    save,
    sexpr,
    sources,
    text,
    unpack,
)
from fpc.measure import LOOPS, TENSORS, comparisons, heads, operations
from fpc.paths import DATASET, OUT
from fpc.translate import symbolic_sizes

FIELDS = (
    "id repository source index alternative name inputs precision operations comparisons "
    "loops tensors symbolic_sizes status note canonical_id"
)


def requires_arithmetic():
    with open(DATASET / "configs.csv") as stream:
        return any(
            r["axis"] == "filter" and r["value"] == "arithmetic" and r["enabled"] == "1"
            for r in csv.DictReader(stream)
        )


def records():
    """One record per expression, in translation order."""
    first = {}
    arithmetic_only = requires_arithmetic()
    for path, forms in sources():
        functions = {f[1]: f for f in forms if isinstance(f[1], str)}
        for i, form in enumerate(forms, 1):
            key, inputs, props, body = unpack(form)
            props = dict(props)
            status, note = "ok", text(props.get(":note", ""))
            if ":skip" in props:
                status, note = "ambiguous", text(props[":skip"])
            if not inputs:
                status = "no inputs"
            symbolic = symbolic_sizes(body, inputs)
            for alt, expr in enumerate(alternatives(form)):
                ident = f"{path}:{i}:{alt}"
                bodies = {k: v[-1] for k, v in functions.items()}
                count = operations(expr, bodies)
                verdict = status
                if verdict == "ok" and arithmetic_only and not count:
                    verdict = "no arithmetic"
                copy_of = ""
                if verdict == "ok":
                    digest = canonical(
                        props.get(":precision", "binary64"), inputs, expr, functions
                    )
                    copy_of = first.setdefault(digest, ident)
                used = heads(expr, functions)
                yield [
                    ident,
                    repository(path),
                    path,
                    i,
                    alt,
                    " ".join(text(props.get(":name", key or "")).split()),
                    len(inputs),
                    sexpr(props.get(":precision", "binary64")),
                    count,
                    comparisons(expr, functions),
                    int(bool(used & LOOPS)),
                    int(bool(used & TENSORS)),
                    int(symbolic),
                    verdict,
                    note,
                    copy_of,
                ]


def bucket(n):
    for limit, label in (
        (0, "0"),
        (5, "1-5"),
        (10, "6-10"),
        (20, "11-20"),
        (50, "21-50"),
        (100, "51-100"),
        (1000, "101-1000"),
    ):
        if n <= limit:
            return label
    return "1001+"


def summarize(rows):
    columns = FIELDS.split()
    data = [dict(zip(columns, row)) for row in rows]
    usable = [r for r in data if r["status"] == "ok"]
    unique = [r for r in usable if r["canonical_id"] == r["id"]]
    out = [
        ["total", "expressions", len(data)],
        ["total", "usable", len(usable)],
        ["total", "unique", len(unique)],
    ]
    for metric, pick, population in (
        ("status", lambda r: r["status"], data),
        ("repository (usable)", lambda r: r["repository"], usable),
        ("repository (unique)", lambda r: r["repository"], unique),
        ("precision (unique)", lambda r: r["precision"], unique),
        ("operations (unique)", lambda r: bucket(r["operations"]), unique),
        ("has loops (unique)", lambda r: r["loops"], unique),
        ("has tensors (unique)", lambda r: r["tensors"], unique),
        ("symbolic sizes (unique)", lambda r: r["symbolic_sizes"], unique),
    ):
        counts = collections.Counter(map(pick, population))
        out += [[metric, k, n] for k, n in counts.most_common()]
    return out


def main():
    sys.setrecursionlimit(12000)
    rows = list(records())
    assert len(rows) == len({r[0] for r in rows})
    OUT.mkdir(exist_ok=True)
    save(OUT / "expressions.csv", FIELDS, rows)
    summary = summarize(rows)
    save(OUT / "stats.csv", "metric group count", summary)
    for metric, group, count in summary:
        if not metric.startswith("repository"):
            print(f"{metric:26} {group!s:12} {count}")


if __name__ == "__main__":
    main()
