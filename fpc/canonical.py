"""Alpha-equivalence key for FPCore expressions.

Two expressions share a key when they differ only in the names of inputs, local
bindings or helper functions, or in the order of the two operands of a + or *.
IEEE addition and multiplication commute, so that swap leaves the result bits
unchanged. Grouping, other operand order, literal spelling, precision
annotations and array dimensions are preserved.
"""

import hashlib
import json

from fpc.fpcore import unpack

COMMUTATIVE = {"+", "*"}
BINDERS = {"let", "let*", "while", "while*", "for", "for*", "tensor", "tensor*"}


def split_input(arg):
    """Return (name, dimensions, annotations) for one FPCore argument."""
    notes = []
    while isinstance(arg, list) and arg[0] == "!":
        notes += arg[1:-1]
        arg = arg[-1]
    if isinstance(arg, list):
        return arg[0], arg[1:], notes
    return arg, [], notes


def bound_names(node, names):
    if not isinstance(node, list) or not node:
        return
    op, *args = node
    if isinstance(op, str) and op in BINDERS:
        # Every argument before the body (and a while condition) binds names.
        groups = args[1:-1] if op.startswith("while") else args[:-1]
        for group in groups:
            names.update(entry[0] for entry in group)
    for child in node:
        bound_names(child, names)


def canonical(precision, inputs, body, functions, active=()):
    names = set()
    bound_names(body, names)
    for arg in inputs:
        name, dims, _ = split_input(arg)
        names.add(name)
        names.update(d for d in dims if not d.isdigit())
    renamed = {}

    def atom(x):
        if x not in names:
            return x
        return renamed.setdefault(x, f"%{len(renamed)}")

    def shape(node):
        """Sort key for an operand: inputs by position, local names blanked."""
        if isinstance(node, list):
            return "(" + " ".join(map(shape, node)) + ")"
        if node in renamed:
            return renamed[node]
        return "?" if node in names else node

    def walk(node):
        if not isinstance(node, list):
            return atom(node)
        if not node:
            return []
        op, *args = node
        if not isinstance(op, str):
            return [walk(x) for x in node]
        if op == "!":
            return [op, *args[:-1], walk(args[-1])]
        if op in BINDERS:
            out = [op]
            for i, arg in enumerate(args):
                is_body = i == len(args) - 1
                is_test = op.startswith("while") and i == 0
                if is_body or is_test:
                    out.append(walk(arg))
                else:
                    out.append([[atom(e[0]), *map(walk, e[1:])] for e in arg])
            return out
        if op in functions and op not in active:
            _, params, props, inner = unpack(functions[op])
            op = canonical(
                dict(props).get(":precision", "binary64"),
                params,
                inner,
                functions,
                (*active, op),
            )
        if op in COMMUTATIVE and len(args) == 2:
            args = sorted(args, key=shape)
        return [op, *map(walk, args)]

    header = []
    for arg in inputs:
        name, dims, notes = split_input(arg)
        header.append([notes, atom(name), [atom(d) for d in dims]])
    text = json.dumps([precision, header, walk(body)])
    return hashlib.sha256(text.encode()).hexdigest()[:20]
