"""Size measures of an FPCore expression."""

from fpc.translate import COMPARISONS, MATH, PREDICATES

ARITHMETIC = MATH | {"+", "-", "*", "/"}
LOOPS = {"while", "while*", "for", "for*"}
TENSORS = {"tensor", "tensor*", "array"}


def operations(node, functions, active=()):
    """Static operation count. A recursive call is counted once."""
    if not isinstance(node, list) or not node:
        return 0
    op, *args = node
    op = op.removesuffix(".f64")
    if op == "!":
        return operations(args[-1], functions, active)
    if op in ("let", "let*", "while", "while*", "for", "for*", "tensor*"):
        bindings, body = args[-2:]
        n = sum(
            operations(expr, functions, active)
            for _, *items in bindings
            for expr in items
        )
        if op in ("while", "while*"):
            n += operations(args[0], functions, active)
        if op in ("for", "for*", "tensor*"):
            n += sum(operations(bound, functions, active) for _, bound in args[0])
        return n + operations(body, functions, active)
    if op == "tensor":
        return operations(args[-1], functions, active) + sum(
            operations(bound, functions, active) for _, bound in args[0]
        )
    if op == "#":
        return operations(args[0], functions, active)
    if op in functions and op not in active:
        cost = operations(functions[op], functions, (*active, op))
    elif op in ("sqr", "cube", "abs", "ln"):
        cost = 2 if op == "cube" else 1
    elif op in ARITHMETIC - PREDICATES:
        cost = max(1, len(args) - 1) if op in ("+", "*", "-", "/") else 1
    else:
        cost = 0
    return cost + sum(operations(a, functions, active) for a in args)


def comparisons(node, functions, active=()):
    """Static count of comparisons, following calls into helper definitions."""
    if not isinstance(node, list) or not node:
        return 0
    op, count = node[0], 0
    if isinstance(op, str):
        if op in COMPARISONS:
            count = max(1, len(node) - 2)
        elif op in functions and op not in active:
            count = comparisons(functions[op][-1], functions, (*active, op))
    return count + sum(comparisons(x, functions, active) for x in node)


def heads(node, functions, seen=()):
    """All operator names used, following calls into helper definitions."""
    if not isinstance(node, list) or not node:
        return set()
    found = {node[0]} if isinstance(node[0], str) else set()
    if isinstance(node[0], str) and node[0] in functions and node[0] not in seen:
        found |= heads(functions[node[0]][-1], functions, (*seen, node[0]))
    for child in node:
        found |= heads(child, functions, seen)
    return found
