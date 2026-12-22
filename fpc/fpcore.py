"""FPCore parsing and the ordered walk over every case in the dataset.

Cases are dataset/<owner>/<repo>/**/*.fpcore.
"""

import csv
import re

from fpc.paths import DATASET

# When the same expression occurs twice, the earlier file keeps the kernel.
# Files under these folders come first, in this order; then everything else by
# name; then cases extracted from code. Changing the order renames kernels.
PRIORITY = (
    "FPBench/FPBench/benchmarks",
    "herbie-fp/herbie",
    "FPBench/FPBench/tests",
    "billzorn/titanic/quantifind",
    "IanBriggs/fpcore-parser",
    "nasa/PRECiSA",
    "billzorn/titanic",
    "IanBriggs/megalibm",
    "yixin-09/AutoRNP",
    "JonasRegehr/growlibm",
    "PanieriLorenzo/rust-poly",
    "PRONTOLab/Poseidon",
    "cucapra/calyx-libm",
    "DavidThien/herbie-brass",
    "CAFxX/herbie",
)


def read(path):
    """Parse a case file, ignoring "# label" lines and #; datum comments."""
    source = (DATASET / path).read_text()
    source = re.sub(r"(?m)^# [^\n]*", "", source)
    source = source.replace("#;(FPCore", "SKIP_FORM (FPCore")
    source = re.sub(r"#;(?:\[[^\]]*\]|\([^)]*\)|\w+)", "", source)
    forms = parse(source)
    return [
        f
        for i, f in enumerate(forms)
        if f != "SKIP_FORM" and (not i or forms[i - 1] != "SKIP_FORM")
    ]


def repository(path):
    return "/".join(path.parts[:2])


def parse(source):
    stack = [[]]
    for token in re.findall(r';[^\n]*|"(?:\\.|[^"\\])*"|[][()]|[^\s;()[\]"]+', source):
        if token.startswith(";"):
            continue
        if token in "([":
            stack.append([])
        elif token in ")]":
            form = stack.pop()
            stack[-1].append(form)
        else:
            stack[-1].append(token)
    assert len(stack) == 1
    return stack[0]


def unpack(f):
    assert f[0] == "FPCore"
    key = None if isinstance(f[1], list) else f[1]
    inputs, *props, body = f[1 if key is None else 2 :]
    return key, inputs, list(zip(props[::2], props[1::2])), body


def text(value):
    """The contents of a quoted property value."""
    return value.strip('"')


def alternatives(form):
    """The body of a form, followed by each of its :alt rewrites."""
    _, _, props, body = unpack(form)
    return [body] + [value for key, value in props if key == ":alt"]


def sexpr(x):
    return x if isinstance(x, str) else "(" + " ".join(map(sexpr, x)) + ")"


def priority(path):
    name = str(path)
    if "extracted" in path.parts:
        return True, 0, name
    rank = next(
        (i for i, folder in enumerate(PRIORITY) if name.startswith(folder + "/")),
        len(PRIORITY),
    )
    return False, rank, name


def sources():
    """Yield (path, forms) for each case file, in priority order."""
    paths = [p.relative_to(DATASET) for p in DATASET.rglob("*.fpcore")]
    for path in sorted(paths, key=priority):
        yield path, read(path)


def save(path, head, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(head.split())
        writer.writerows(rows)
