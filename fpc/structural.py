"""Structural keys for the deterministic C++ subset the translator emits."""

import hashlib
import re

# The emitter uses in_* for arguments and v<number> for locals. Bind these
# separately so spelling cannot conflate a local with a port or two uses.
_SYMBOL = re.compile(r"\b(?:in_\w*|v[0-9]+)\b")
_GROUP = re.compile(r"TOP_(?:add|mul)\(|ap_(?:fixed|int)<[0-9,]+>|[(),]")


def canonical_calls(line):
    """Order the two children of commutative, width-narrowing helpers only."""
    if "TOP_mul(" not in line and "TOP_add(" not in line:
        return line
    # A comma in a template type or a nested call is not an argument boundary.
    stack = []
    pieces = []
    start = 0
    for match in _GROUP.finditer(line):
        token = match[0]
        if token.startswith("ap_"):
            continue
        pieces.append(line[start : match.start()])
        start = match.end()
        if token.endswith("("):
            stack.append((pieces, token, None))
            pieces = []
        elif token == "," and stack and stack[-1][1] != "(":
            parent, opening, first = stack[-1]
            assert first is None
            stack[-1] = (parent, opening, "".join(pieces).strip())
            pieces = []
        elif token == ")":
            parent, opening, first = stack.pop()
            children = "".join(pieces)
            if first is not None:
                children = ", ".join(sorted((first, children.strip())))
            parent.extend((opening, children, ")"))
            pieces = parent
        else:
            pieces.append(token)
    assert not stack
    pieces.append(line[start:])
    return "".join(pieces)


def structure(top, signature, code):
    """Key includes the concrete interface, local types, statements and helpers."""
    preamble, body = code.split("\n" + signature + " {\n", 1)
    # Header definitions are shared by every kernel using the corresponding type.
    # Fixed-width helpers may be emitted in different first-use orders.
    helpers = sorted(
        line.replace(top + "_", "TOP_")
        for line in preamble.splitlines()
        if line.startswith("static inline ")
    )
    signature = signature.replace(" " + top + "(", " TOP(", 1)
    body = (
        re.sub(r"\b" + re.escape(top) + r"_(?=(?:add|sub|neg|mul|div)\()", "TOP_", body)
        if helpers
        else body
    )
    ports = {}
    locals_ = {}

    def bind(match):
        name = match[0]
        if name.startswith("in_"):
            return ports.setdefault(name, "p" + str(len(ports)))
        return locals_.setdefault(name, "t" + str(len(locals_)))

    signature = _SYMBOL.sub(bind, signature)
    body = _SYMBOL.sub(bind, body)
    if helpers:
        body = "\n".join(canonical_calls(line) for line in body.splitlines())
    return "\n".join([signature, *helpers, body])


def fingerprint(top, signature, code):
    return hashlib.sha256(structure(top, signature, code).encode()).hexdigest()
