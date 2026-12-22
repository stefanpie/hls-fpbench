"""Lower one FPCore form to HLS C++ using core2vivado's conventions."""

import itertools
import math
import re
import sys
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path

from fpc.canonical import split_input
from fpc.fpcore import parse, text, unpack

sys.setrecursionlimit(12000)

TYPES = {
    "binary64": "double",
    "binary32": "float",
    "integer": "long long",
}
BF16 = "ap_float<16,8>"
FP8_HEADER = Path(__file__).with_name("fp8.hpp").read_text()
FORMATS = {
    "fp64": "double",
    "fp32": "float",
    "fp16": "half",
    "bf16": BF16,
    "e4m3": "packed_fp8<4>",
    "e5m2": "packed_fp8<5>",
}
# Formats that accumulate reductions in a wider type: (input type, accumulator).
MIXED = {
    "fp16_acc32": ("half", "float"),
    "bf16_acc32": (BF16, "float"),
    "fp32_acc64": ("float", "double"),
}
FORMATS.update({name: narrow for name, (narrow, _) in MIXED.items()})
for width in (16, 32):
    for integer in (width // 4, width // 2):
        FORMATS[f"fx{width}i{integer}"] = f"ap_fixed<{width},{integer}>"
PREDICATES = {"isfinite", "isinf", "isnan", "isnormal", "signbit"}
MATH = PREDICATES | set(
    """acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh erf erfc
    exp exp2 expm1 fabs fdim floor fma fmax fmin fmod hypot lgamma log log10 log1p
    log2 logb nearbyint pow remainder rint round sin sinh sqrt tan tanh tgamma
    trunc""".split()  # noqa: SIM905
)
COMPARISONS = ("<", ">", "<=", ">=", "==", "!=")
CONSTANTS = {
    "PI": math.pi,
    "E": math.e,
    "PI_2": math.pi / 2,
    "PI_4": math.pi / 4,
    "LN2": math.log(2),
    "LN10": math.log(10),
    "SQRT2": math.sqrt(2),
    "SQRT1_2": math.sqrt(0.5),
    "M_1_PI": 1 / math.pi,
    "M_2_PI": 2 / math.pi,
    "LOG2E": math.log2(math.e),
    "LOG10E": math.log10(math.e),
}


def runtime_extents(body, inputs):
    """Find scalar arguments used directly as tensor extents."""
    if not isinstance(body, list):
        return set()
    names = set()
    if body and body[0] in ("tensor", "tensor*", "for", "for*"):
        names.update(n for _, n in body[1] if isinstance(n, str) and n in inputs)
    for child in body:
        names.update(runtime_extents(child, inputs))
    return names


def symbolic_sizes(body, inputs):
    """Whether translation has to choose array sizes for this expression."""
    return bool(runtime_extents(body, inputs)) or any(
        not d.isdigit() for a in inputs for d in split_input(a)[1]
    )


def suffix(shape):
    return "".join(f"[{n}]" for n in shape)


def strip_annotations(node):
    while isinstance(node, list) and node[0] == "!":
        node = node[-1]
    return node


def reduction(node):
    """Restrict wide accumulation to reduction outputs, never arbitrary loop counters."""
    node = strip_annotations(node)
    if not isinstance(node, list):
        return False
    op, *args = node
    if op == "tensor":
        return reduction(args[-1])
    if op in ("for", "for*"):
        _, bindings, ret = args
        if isinstance(ret, list) and ret[0] == "cast":
            ret = ret[1]
        for name, _, update in bindings:
            u = strip_annotations(update)
            if (
                name == ret
                and isinstance(u, list)
                and u[0] in ("+", "-", "fma")
                and name in u[1:]
            ):
                return True
        return False
    if op == "fma":
        return True
    return (
        op in ("+", "-")
        and len(args) >= 2
        and any(isinstance(x, list) and x[0] in ("+", "-", "*", "fma") for x in args)
    )


def integer_candidate(node):
    if not isinstance(node, list):
        return True
    if not node:
        return True
    if isinstance(node[0], list):
        return all(integer_candidate(x) for x in node)
    if node[0] in MATH or node[0] in ("/", "while", "while*", "!", "#"):
        return False
    return all(integer_candidate(x) for x in node[1:])


class Design:
    """One kernel: a number format, an array size and the helper functions."""

    def __init__(self, fmt, size, functions):
        self.lines = []
        self.depth = 1
        self.notes = set()
        self.count = 0
        self.fmt = fmt
        self.acc = MIXED[fmt][1] if fmt in MIXED else None
        self.integer_type = TYPES["integer"]
        if fmt and fmt.startswith("index"):
            self.integer_type = f"ap_int<{fmt[5:]}>"
        if self.acc:
            self.notes.add("wide accumulation and output")
        if fmt in ("e4m3", "e5m2"):
            self.notes.add("packed FP8 via float, RN-even")
        self.size = size
        self.functions = functions
        self.shapes = {}
        self.calls = set()
        self.helpers = {}
        self.constants = {}
        self.extents = set()

    # Emitting code

    def emit(self, line):
        self.lines.append("    " * self.depth + line)

    def fresh(self):
        self.count += 1
        return f"v{self.count}"

    def temp(self, value, kind="auto"):
        name = self.fresh()
        self.emit(f"{kind} {name} = {value};")
        return name

    def shorten(self, value):
        """Name a long expression so that lines stay a manageable length."""
        return self.temp(value) if len(value) > 450 else value

    @contextmanager
    def block(self, header):
        self.emit(header)
        self.depth += 1
        yield
        self.depth -= 1
        self.emit("}")

    def dimension(self, n, env):
        if isinstance(n, list) and n[0] == "#":
            n = n[1]
        if not isinstance(n, str):
            raise TypeError("dynamic dimension")
        value = env.get(n, n)
        if value in self.extents:
            return self.size
        value = self.constants.get(value, value)
        if not value.isdigit():
            raise ValueError("dynamic dimension")
        return int(value)

    @contextmanager
    def loops(self, bounds, env, runtime=False):
        """Nest one loop per (name, extent) bound; yield the inner scope."""
        local = env.copy()
        indices = []
        for k, n in bounds:
            i = self.fresh()
            local[k] = i
            indices.append(i)
            limit = str(self.dimension(n, env))
            if runtime and isinstance(n, str) and env.get(n) in self.extents:
                limit += f" && {i}<{env[n]}"
            self.emit(f"for (int {i}=0; {i}<{limit}; ++{i}) {{")
            self.depth += 1
        yield local, indices
        for _ in bounds:
            self.depth -= 1
            self.emit("}")

    def over(self, shape):
        """Loops over every element of an array of this shape."""
        return self.loops([(str(i), str(n)) for i, n in enumerate(shape)], {})

    def copy_value(self, dest, src, shape):
        if not shape:
            self.emit(f"{dest} = {src};")
            return
        with self.over(shape) as (_, ix):
            self.emit(f"{dest}{suffix(ix)} = {src}{suffix(ix)};")

    # Expressions

    def expr(self, node, env, typ):
        """Emit what the node needs and return the C++ expression for its value."""
        if isinstance(node, str):
            return self.atom(node, env, typ)
        op, *args = node
        if op == "!":
            return self.annotated(args, env, typ)
        if op == "#":
            return self.expr(args[0], env, "long long")
        if self.is_pairwise(node, env):
            (n,) = self.shapes[env["A"]]
            self.notes.add("static pairwise tree")
            return self.expr(pair_tree(n, node == PAIR), env, typ)
        if op in ("let", "let*"):
            return self.let(op, args, env, typ)
        if op == "if":
            return self.branch(args, env, typ)
        if op in ("while", "while*"):
            return self.while_loop(op, args, env, typ)
        if op in ("dim", "size"):
            dims = self.shapes[self.expr(args[0], env, typ)]
            return str(len(dims) if op == "dim" else dims[int(args[1])])
        if op == "ref":
            return self.ref(args, env, typ)
        if op == "array":
            return self.array(args, env, typ)
        if op in ("tensor", "tensor*"):
            return self.tensor(op, args, env, typ)
        if op in ("for", "for*"):
            return self.for_loop(op, args, env, typ)
        if op in self.functions:
            return self.call(op, args, env, typ)
        if op in ("and", "or", "not"):
            sep = " && " if op == "and" else " || "
            joined = sep.join(self.expr(v, env, typ) for v in args)
            return ("!" if op == "not" else "") + "(" + joined + ")"
        if op in COMPARISONS:
            values = [self.expr(a, env, typ) for a in args]
            pairs = itertools.pairwise(values)
            return "(" + " && ".join(f"{a} {op} {b}" for a, b in pairs) + ")"
        if op == "cast":
            values = [self.expr(a, env, typ) for a in args]
            return f"static_cast<{typ}>({values[0]})"
        if op.endswith(".f64"):
            self.notes.add("binary64 operator")
            return self.expr([op[:-4], *args], env, typ if self.fmt else "double")
        if op in ("sqr", "cube") and len(args) == 1:
            return self.power(op, args[0], env, typ)
        return self.arithmetic(op, args, env, typ)

    def atom(self, node, env, typ):
        """A variable or a literal."""
        if node in env:
            return env[node]
        if node in ("TRUE", "FALSE"):
            return node.lower()
        if typ == "long long":
            return str(int(node)) + "LL"
        if typ.startswith("ap_int"):
            n = Fraction(node)
            if n.denominator != 1 or abs(n) > 2**62:
                raise ValueError("noninteger or large literal")
            return f"{typ}({int(n)}LL)"
        if node in ("pi", "e"):
            self.notes.add("unbound " + node + " as " + node.upper())
            node = node.upper()
        if node == "-inf.0":
            return "(-" + self.expr("INFINITY", env, typ) + ")"
        if node in ("INFINITY", "NAN"):
            if typ.startswith("ap_fixed"):
                raise ValueError("nonfinite fixed literal")
            return f"{typ}({node})"
        if node.startswith("#x"):
            v = float(Fraction(*(int(x, 16) for x in node[2:].split("/"))))
        elif node in CONSTANTS:
            v = CONSTANTS[node]
        elif "0x" in node.lower():
            v = float.fromhex(node)
        else:
            v = float(Fraction(re.sub(r"f([+-]?[0-9]+)$", r"e\1", node)))
        if not math.isfinite(v):
            raise ValueError("nonfinite literal")
        return (
            f"{typ}({v!r})"
            if typ in ("half", "float") or typ.startswith(("ap_", "packed_fp8"))
            else repr(v)
        )

    def annotated(self, args, env, typ):
        prec = dict(zip(args[:-1:2], args[1:-1:2])).get(":precision")
        if prec == "integer" or (
            prec and (not self.fmt or self.integer_type.startswith("ap_int"))
        ):
            chosen = self.integer_type if prec == "integer" else TYPES[prec]
            if prec == "integer":
                self.notes.add(f"{prec} as {chosen}")
            typ = chosen
        return self.expr(args[-1], env, typ)

    def is_pairwise(self, node, env):
        """The recursive pairwise sum, replaced by a fixed tree of additions."""
        helper = self.functions.get("addpairs")
        summing = node == BINSUM and helper is not None and helper[-1] == PAIR
        return (node == PAIR or summing) and env.get("A") in self.shapes

    def let(self, op, args, env, typ):
        local = env.copy()
        for k, v in args[0]:
            val = self.expr(v, local if op == "let*" else env, typ)
            local[k] = val if val in self.shapes else self.temp(val)
            if isinstance(v, str) and v.isdigit():
                self.constants[local[k]] = v
        return self.expr(args[1], local, typ)

    def branch(self, args, env, typ):
        cond, yes, no = args
        test = self.expr(cond, env, typ)
        name = self.temp("0", typ)
        with self.block(f"if ({test}) {{"):
            self.emit(f"{name} = {self.expr(yes, env, typ)};")
            self.depth -= 1
            self.emit("} else {")
            self.depth += 1
            self.emit(f"{name} = {self.expr(no, env, typ)};")
        return name

    def while_loop(self, op, args, env, typ):
        local = env.copy()
        cond = args[0]
        bindings, body = args[-2:]
        sequential = op == "while*"
        for key, init, *_ in bindings:
            local[key] = self.temp(self.expr(init, local if sequential else env, typ))
        endless = cond == "TRUE"
        if endless:
            self.notes.add("iteration input")
            header = "for (unsigned step = 0; step < iterations; ++step) {"
        elif self.fmt:
            self.notes.add("per-loop limit")
            counter = self.fresh()
            header = f"for (unsigned {counter}=0; {counter}<max_steps; ++{counter}) {{"
        else:
            header = "while (true) {"
        with self.block(header):
            if not endless:
                self.emit(f"if (!({self.expr(cond, local, typ)})) break;")
            pending = []
            for key, _, update in bindings:
                value = self.expr(update, local, typ)
                if sequential:
                    self.emit(f"{local[key]} = {value};")
                else:
                    pending.append((local[key], self.temp(value)))
            for dest, value in pending:
                self.emit(f"{dest} = {value};")
        return self.expr(body, local, typ)

    def ref(self, args, env, typ):
        a = self.expr(args[0], env, typ)
        shape = self.shapes[a]
        for idx in args[1:]:
            if isinstance(idx, list) and idx[0] == "#":
                idx = idx[1]
            i = env.get(idx, idx) if isinstance(idx, str) else None
            if not i or not (i.isdigit() or re.fullmatch("v[0-9]+", i)):
                raise ValueError("dynamic index")
            if i.isdigit() and int(i) >= shape[0]:
                raise ValueError("index out of range")
            a += f"[{i}]"
            shape = shape[1:]
        if shape:
            self.shapes[a] = shape
        return a

    def array(self, args, env, typ):
        vals = [self.expr(v, env, typ) for v in args]
        a = self.fresh()
        shape = self.shapes.get(vals[0], ())
        self.shapes[a] = (len(vals), *shape)
        self.emit(f"{typ} {a}{suffix(self.shapes[a])};")
        for j, v in enumerate(vals):
            if self.shapes.get(v, ()) != shape:
                raise ValueError("ragged")
            for ix in itertools.product(*map(range, shape)):
                self.emit(f"{a}[{j}]{suffix(ix)} = {v}{suffix(ix)};")
        return a

    def tensor(self, op, args, env, typ):
        bounds, *rest, body = args
        state = env.copy()
        bindings = rest[0] if op == "tensor*" else []
        for name, init, _ in bindings:
            value = self.expr(init, state, typ)
            if value in self.shapes:
                var = self.fresh()
                shape = self.shapes[var] = self.shapes[value]
                self.emit(f"{typ} {var}{suffix(shape)};")
                self.copy_value(var, value, shape)
                state[name] = var
            else:
                state[name] = self.temp(value, typ)
        result = self.fresh()
        outer = tuple(self.dimension(n, env) for _, n in bounds)
        declaration = len(self.lines)
        indent = "    " * self.depth
        with self.loops(bounds, state) as (local, ix):
            guards = [
                f"{i} < {env[n]}"
                for i, (_, n) in zip(ix, bounds)
                if isinstance(n, str) and env.get(n) in self.extents
            ]
            guard = "if (" + " && ".join(guards) + ") {"
            with self.block(guard) if guards else nullcontext():
                # FPCore tensor* updates its state before emitting each element.
                for name, _, step in bindings:
                    value = self.expr(step, local, typ)
                    shape = self.shapes.get(state[name], ())
                    if shape != self.shapes.get(value, ()):
                        raise ValueError("changing tensor shape")
                    self.copy_value(state[name], value, shape)
                value = self.output_expr(body, local, typ)
                inner = self.shapes.get(value, ())
                self.shapes[result] = outer + inner
                init = " = {}" if guards else ""
                self.lines.insert(
                    declaration,
                    f"{indent}{self.acc or typ} {result}{suffix(outer + inner)}{init};",
                )
                self.copy_value(result + suffix(ix), value, inner)
        return result

    def for_loop(self, op, args, env, typ):
        bounds, bindings, body = args
        state = env.copy()
        result_key = (
            body[1]
            if self.acc and isinstance(body, list) and body[0] == "cast"
            else body
        )
        for k, init, _ in bindings:
            value = self.expr(init, state if op == "for*" else env, typ)
            if self.acc and k == result_key:
                state[k] = self.temp(f"{self.acc}({value})", self.acc)
            else:
                state[k] = self.temp(value, typ)
        with self.loops(bounds, state, runtime=True) as (local, _):
            pending = []
            for k, _, update in bindings:
                wide = self.acc and k == result_key
                lower = self.accumulate if wide else self.expr
                value = lower(update, local, typ)
                if op == "for*":
                    self.emit(f"{state[k]} = {value};")
                else:
                    pending.append((state[k], self.temp(value)))
            for dest, value in pending:
                self.emit(f"{dest} = {value};")
        return self.expr(result_key, state, typ)

    def call(self, op, args, env, typ):
        if op in self.calls:
            raise ValueError("recursion")
        _, params, _, body = unpack(self.functions[op])
        local = {}
        for p, v in zip(params, args, strict=True):
            val = self.expr(v, env, typ)
            if isinstance(p, list):
                p, *dims = p
                for d, n in zip(dims, self.shapes[val], strict=True):
                    local[d] = str(n)
            local[p] = val
        self.calls.add(op)
        value = self.expr(body, local, typ)
        self.calls.remove(op)
        return value

    def power(self, op, arg, env, typ):
        value = self.expr(arg, env, typ)
        if value in self.shapes:
            raise ValueError("array power")
        key = "@power"
        product = ["*", key, key]
        if op == "cube":
            product = ["*", product, key]
        return self.expr(product, {**env, key: self.temp(value)}, typ)

    def arithmetic(self, op, args, env, typ):
        """The four operators and the math library."""
        op = {"abs": "fabs", "ln": "log"}.get(op, op)
        if op == "/" and len(args) == 1:
            args = ["1", *args]
        if op in ("/", "-") and len(args) > 2:
            folded = args[0]
            for operand in args[1:]:
                folded = [op, folded, operand]
            return self.expr(folded, env, typ)
        if op not in MATH and op not in ("+", "-", "*", "/"):
            raise ValueError("operator " + op)
        values = [self.expr(a, env, typ) for a in args]
        if any(x in self.shapes for x in values):
            raise ValueError("array operand")
        fixed = typ.startswith(("ap_fixed", "ap_int"))
        small = typ == BF16 or typ.startswith("packed_fp8")
        if typ.startswith("ap_int") and op in MATH:
            raise ValueError("integer math function")
        if self.integer_type.startswith("ap_int") and typ == "double":
            values = [f"double({v})" for v in values]
        if op in MATH:
            math_type = "float" if fixed or small else typ
            values = [f"{math_type}({v})" for v in values]
            result = f"hls::{op}({', '.join(values)})"
            if fixed or small:
                self.notes.add("math via float")
            if op in PREDICATES:
                return result
        elif fixed and len(values) in (1, 2):
            return self.shorten(self.fixed_helper(op, values, typ))
        else:
            if typ in (BF16, "half") and "integer as long long" in self.notes:
                values = [f"{typ}(float({v}))" for v in values]
            if len(values) > 2 and op in ("+", "*"):
                result = values[0]
                for v in values[1:]:
                    result = f"{typ}(({result} {op} {v}))"
            elif len(values) == 1 and op == "-":
                result = "(-" + values[0] + ")"
            elif len(values) == 2:
                if typ == "double" and self.default_type == "float":
                    values = [f"double({v})" for v in values]
                result = "(" + f" {op} ".join(values) + ")"
            else:
                raise ValueError("arity " + op)
        if fixed or small or typ == "half":
            result = f"{typ}({result})"
        return self.shorten(result)

    def fixed_helper(self, op, values, typ):
        """Call a helper that narrows each fixed-point result to the format."""
        unary = len(values) == 1
        name = "neg" if unary else {"+": "add", "-": "sub", "/": "div", "*": "mul"}[op]
        function = self.top + "_" + name
        params = f"{typ} x" if unary else f"{typ} x, {typ} y"
        calculation = "-x" if unary else f"x {op} y"
        self.helpers[name] = (
            f"static inline {typ} {function}({params}) "
            f"{{ return {typ}({calculation}); }}"
        )
        return f"{function}({', '.join(values)})"

    # The whole kernel

    def accumulate(self, node, env, typ):
        """Widen additions only. Multiplications round at the input width."""
        node = strip_annotations(node)
        wide = self.acc
        if isinstance(node, list) and node[0] in ("+", "-", "fma"):
            op, *args = node
            if op == "fma":
                a, b, c = args
                product = self.expr(["*", a, b], env, typ)
                self.notes.add("split fma")
                return f"({wide}({product}) + {self.accumulate(c, env, typ)})"
            terms = [self.accumulate(x, env, typ) for x in args]
            if len(terms) == 1:
                return f"(-{terms[0]})" if op == "-" else terms[0]
            return "(" + f" {op} ".join(terms) + ")"
        return f"{wide}({self.expr(node, env, typ)})"

    def output_expr(self, node, env, typ):
        stripped = strip_annotations(node)
        if self.acc and isinstance(stripped, list) and stripped[0] in ("+", "-", "fma"):
            return self.accumulate(stripped, env, typ)
        return self.expr(node, env, typ)

    def parameters(self, inputs, body, typ):
        """Return the scope and C++ parameter list for the inputs."""
        env, params = {}, []
        extents = runtime_extents(body, inputs)
        for arg in inputs:
            kind = typ
            shape = []
            if isinstance(arg, list):
                if arg[0] == "!":
                    _, _, precision, arg = arg
                    if not self.fmt or precision == "integer":
                        kind = (
                            self.integer_type
                            if precision == "integer"
                            else TYPES[precision]
                        )
                    if precision == "integer":
                        self.notes.add("integer as " + self.integer_type)
                else:
                    arg, *dims = arg
                    for d in dims:
                        if not d.isdigit():
                            env[d] = str(self.size)
                        shape.append(int(d) if d.isdigit() else self.size)
            var = "in_" + re.sub(r"\W", "_", arg)
            if var in env.values():
                var += "_" + str(len(params))
            if arg in extents:
                kind = "unsigned"
                self.extents.add(var)
                self.notes.add(f"{arg} capped at {self.size}, zero-padded")
            env[arg] = var
            if shape:
                self.shapes[var] = tuple(shape)
            params.append(kind + " " + var + suffix(shape))
        return env, params

    def compile(self, form, top):
        """Return (title, signature, source file) for the form."""
        self.top = top
        key, inputs, props, body = unpack(form)
        props = dict(props)
        prec = props.get(":precision", "binary64")
        typ = FORMATS[self.fmt] if self.fmt else TYPES[prec]
        self.default_type = typ
        env, params = self.parameters(inputs, body, typ)
        result = self.output_expr(body, env, typ)
        typ = self.acc or typ
        if "per-loop limit" in self.notes:
            params.append("unsigned max_steps")
        if "iteration input" in self.notes:
            params.append("unsigned iterations")
        if result in self.shapes:
            shape = self.shapes[result]
            params.append(f"{typ} out{suffix(shape)}")
            self.notes.add("array output")
            with self.over(shape) as (_, ix):
                self.emit(f"out{suffix(ix)} = {result}{suffix(ix)};")
            typ = "void"
        else:
            self.emit(f"return {result};")
        signature = f"{typ} {top}({', '.join(params)})"
        title = " ".join(text(props.get(":name", key or top)).split())
        code = "\n".join(
            [
                "// " + title,
                "#include <ap_fixed.h>",
                "#include <hls_half.h>",
                "#include <hls_math.h>",
                *(["#include <ap_float.h>"] if self.default_type == BF16 else []),
                *([FP8_HEADER] if self.default_type.startswith("packed_fp8") else []),
                *self.helpers.values(),
                signature + " {",
                *self.lines,
                "}",
                "",
            ]
        )
        return title, signature, code


PAIR, BINSUM = parse("""
(tensor ([i (# (/ (+ n 1) 2))])
 (let* ([k1 (# (* i 2))] [k2 (# (+ k1 1))])
 (if (< k2 n) (! :precision binary64 (+ (ref A k1) (ref A k2))) (ref A k1))))
(while (> (size B 0) 1) ([B A (addpairs B)])
 (if (== (size B 0) 0) 0 (ref B 0)))
""")


def pair_tree(n, single_stage):
    values = [["ref", "A", str(i)] for i in range(n)]
    while len(values) > 1:
        values = [
            ["!", ":precision", "binary64", ["+", a, b]]
            for a, b in zip(values[::2], values[1::2])
        ] + (values[-1:] if len(values) % 2 else [])
        if single_stage:
            return ["array", *values]
    return values[0] if values else "0"
