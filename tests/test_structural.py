"""Regression tests for the generated-kernel equivalence relation."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpc.canonical import canonical
from fpc.fpcore import parse, unpack
from fpc.structural import fingerprint
from fpc.translate import Design


def key(body, fmt="fp32", args="x y", top="example"):
    kernel = Design(fmt, 4, {})
    form = parse(f"(FPCore ({args}) {body})")[0]
    _, sig, code = kernel.compile(form, top)
    return fingerprint(top, sig, code)


def expression_key(args, body):
    _, inputs, _, expr = unpack(parse(f"(FPCore ({args}) {body})")[0])
    return canonical("binary64", inputs, expr, {})


class ExpressionKeyTests(unittest.TestCase):
    def test_commuted_operands(self):
        for left, right in (
            (("x", "(* x 3)"), ("x", "(* 3 x)")),
            (("x", "(- (+ 1 x) x)"), ("a", "(- (+ a 1) a)")),
            (("x y", "(* (sin x) (+ y x))"), ("a b", "(* (+ a b) (sin a))")),
        ):
            self.assertEqual(expression_key(*left), expression_key(*right))

    def test_order_that_matters(self):
        for left, right in (
            ("(- x y)", "(- y x)"),
            ("(/ x y)", "(/ y x)"),
            ("(+ (+ x y) z)", "(+ x (+ y z))"),
            ("(fma x y z)", "(+ (* x y) z)"),
        ):
            self.assertNotEqual(
                expression_key("x y z", left), expression_key("x y z", right)
            )


class StructuralTests(unittest.TestCase):
    def test_rename(self):
        for fmt in ("fp32", "fx16i4", "bf16", "e4m3"):
            self.assertEqual(
                key("(let ([a (* x y)]) (+ a x))", fmt),
                key("(let ([tmp (* aa bb)]) (+ tmp aa))", fmt, "aa bb", "alternate"),
            )

    def test_ports(self):
        self.assertNotEqual(key("(- x y)"), key("(- y x)"))
        self.assertNotEqual(key("(* x y)"), key("(* x x)"))
        self.assertNotEqual(key("(* x y)"), key("(* x y)", args="x y z"))
        self.assertNotEqual(
            key("(ref x 0)", args="(x 2)"), key("(ref x 0)", args="(x 4)")
        )

    def test_structure(self):
        self.assertNotEqual(key("(* (+ x y) x)"), key("(+ (* x x) (* y x))"))
        self.assertNotEqual(key("(+ x 1)"), key("(+ x 2)"))
        self.assertNotEqual(key("(+ x y)"), key("(+ y x)"))
        self.assertNotEqual(key("(+ x y)", "fp16"), key("(+ x y)", "bf16"))
        self.assertNotEqual(key("(* x y)", "fx16i4"), key("(* x y)", "fx16i8"))
        self.assertNotEqual(key("(+ x (+ y x))"), key("(+ (+ x y) x)"))

    def test_commutative_helpers(self):
        for fmt in ("fx16i4", "fx32i16"):
            self.assertEqual(
                key("(+ (* x 2) (- y x))", fmt), key("(+ (- y x) (* 2 x))", fmt)
            )
            self.assertNotEqual(key("(/ x y)", fmt), key("(/ y x)", fmt))
            self.assertNotEqual(key("(- x y)", fmt), key("(- y x)", fmt))

    def test_state(self):
        loop = "(for ([i 4]) ([a x (+ a y)] [b y a]) b)"
        self.assertNotEqual(key(loop), key(loop.replace("for", "for*")))
        self.assertNotEqual(key(loop), key(loop.replace("4", "8")))


if __name__ == "__main__":
    unittest.main()
