#!/usr/bin/env python3
"""Translate every expression in every configuration to HLS C++."""

import csv
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpc.fpcore import alternatives, save, sources, text, unpack
from fpc.paths import DATASET, OUT
from fpc.structural import fingerprint
from fpc.translate import (
    FORMATS,
    MIXED,
    Design,
    integer_candidate,
    reduction,
    symbolic_sizes,
)


def table(path):
    with open(path) as stream:
        return list(csv.DictReader(stream))


def configurations():
    """Enabled formats (None is source precision) and sizes, in priority order."""
    formats, sizes = [], []
    for row in table(DATASET / "configs.csv"):
        if row["enabled"] != "1":
            continue
        if row["axis"] == "filter":
            continue  # applied by stage 2
        if row["axis"] == "size":
            sizes.append(int(row["value"]))
            continue
        name = row["value"]
        if row["kind"] in ("integer", "index"):
            FORMATS[name] = row["c_type"]
        formats.append(None if name == "source" else name)
    return formats, sizes


def kernel_prefix(path):
    """Name the kernels of one case file."""
    owner, repo, *rest = path.with_suffix("").parts
    if "extracted" in rest:
        kind, salt = "gen", f"generated_sources/{owner}/{repo}/{path.name}"
    elif repo == "FPBench":
        name = "fp_" + path.stem if rest[-2] == "benchmarks" else "_".join(rest)
        return re.sub(r"\W", "_", name)
    elif owner == "herbie-fp":
        return re.sub(r"\W", "_", "_".join(["herbie", *rest]))
    elif "quantifind" in rest:
        return "q_" + path.stem
    else:
        kind, salt = "ext", f"imports/{path}"
    # The salt is the file's earlier location, which keeps kernel names stable.
    digest = hashlib.sha256(salt.encode()).hexdigest()[:8]
    return re.sub(r"\W", "_", f"{kind}_{repo[:15]}_{path.stem[:15]}_{digest}")


def variants(sizes, skips):
    """Yield one case per expression and array size, before choosing formats."""
    index = {
        (r["source"], int(r["index"]), int(r["alternative"])): r
        for r in table(OUT / "expressions.csv")
    }
    for path, forms in sources():
        functions = {f[1]: f for f in forms if isinstance(f[1], str)}
        prefix = kernel_prefix(path)
        for i, form in enumerate(forms, 1):
            _, inputs, props, body = unpack(form)
            props = dict(props)
            if ":skip" in props:
                skips.append([path, i, "body", text(props[":skip"])])
                continue
            if not inputs:
                skips.append([path, i, "body", "no inputs"])
                continue
            for size in sizes if symbolic_sizes(body, inputs) else [0]:
                for alt, expr in enumerate(alternatives(form)):
                    base = (
                        prefix
                        + f"_{i:03}"
                        + (f"_alt{alt}" if alt else "")
                        + (f"_n{size}" if size else "")
                    )
                    entry = index[str(path), i, alt]
                    if entry["status"] == "no arithmetic":
                        skips.append([path, i, base, "no arithmetic"])
                        continue
                    yield {
                        "path": path,
                        "index": i,
                        "alternative": alt,
                        "size": size,
                        "base": base,
                        "form": [*form[:-1], expr],
                        "inputs": inputs,
                        "functions": functions,
                        "note": text(props.get(":note", "")),
                        "canonical_id": entry["canonical_id"],
                    }


def integer_format(fmt):
    return bool(fmt and re.fullmatch(r"i\d+", fmt))


def applicable(formats, inputs, expr):
    """The formats that make sense for an expression."""
    wide = reduction(expr)
    whole = integer_candidate(expr) and not any(
        isinstance(a, list) and a[0] == "!" for a in inputs
    )
    counted = any(isinstance(a, list) and "integer" in a for a in inputs)
    for fmt in formats:
        if fmt in MIXED and not wide:
            continue
        if integer_format(fmt) and not whole:
            continue
        if fmt and fmt.startswith("index") and not counted:
            continue
        yield fmt


class Kernels:
    """The kernels kept so far, and the cases that share one of them."""

    def __init__(self):
        self.rows = []
        self.aliases = []
        self.by_code = {}  # structure id -> kernel
        self.by_expression = {}  # (canonical id, format, size) -> kernel
        self.structures = {}  # kernel -> structure id

    def add(self, row, expression, code):
        """Keep the kernel unless an earlier one matches."""
        top, digest = row[0], row[-1]
        kept = self.by_expression.get(expression)
        if kept:
            # Later expressions matching this lowering merge too.
            self.by_code.setdefault(digest, kept)
        else:
            kept = self.by_code.get(digest)
        if kept:
            self.by_expression[expression] = kept
            self.aliases.append([*row[:-1], self.structures[kept], kept])
            return
        self.by_code[digest] = self.by_expression[expression] = top
        self.structures[top] = digest
        folder = OUT / "designs" / top
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "kernel.cpp").write_text(code)
        self.rows.append(row)

    def save(self, skips):
        fields = (
            "top source index name signature adaptations "
            "format size alternative structure_id"
        )
        manifest = OUT / "manifest.csv"
        if manifest.exists():
            # Remove kernels the last run listed and this one does not.
            for top in {r["top"] for r in table(manifest)} - set(self.structures):
                folder = OUT / "designs" / top
                (folder / "kernel.cpp").unlink(missing_ok=True)
                if folder.exists():
                    folder.rmdir()
        save(manifest, fields, self.rows)
        save(OUT / "duplicates.csv", fields + " retained_top", self.aliases)
        save(OUT / "skipped.csv", "source index case reason", skips)


def translate(case, fmt, kernels, skips):
    top = case["base"] + ("_" + fmt if fmt else "")
    design = Design(fmt, case["size"], case["functions"])
    if case["note"]:
        design.notes.add(case["note"])
    try:
        title, signature, code = design.compile(case["form"], top)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AssertionError,
        ZeroDivisionError,
        OverflowError,
        AttributeError,
    ) as error:
        # An integer format simply does not apply to these.
        unsuitable = str(error) == "noninteger or large literal"
        if not (unsuitable and integer_format(fmt)):
            reason = str(error)[:120] or type(error).__name__
            skips.append([case["path"], case["index"], top, reason])
        return
    row = [
        top,
        case["path"],
        case["index"],
        title,
        signature,
        ", ".join(sorted(design.notes)),
        fmt or "source",
        case["size"],
        case["alternative"],
        fingerprint(top, signature, code),
    ]
    kernels.add(row, (case["canonical_id"], fmt, case["size"]), code)


def main():
    if not (OUT / "expressions.csv").exists():
        sys.exit("run pipeline/clean.py first")
    formats, sizes = configurations()
    kernels, skips = Kernels(), []
    for case in variants(sizes, skips):
        for fmt in applicable(formats, case["inputs"], case["form"][-1]):
            translate(case, fmt, kernels, skips)
    kernels.save(skips)
    print(len(kernels.aliases), "duplicate candidates")
    print(len(kernels.rows), "designs")


if __name__ == "__main__":
    main()
