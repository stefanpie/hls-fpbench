# FPCore HLS collection

Standalone FPCore benchmark cases and the HLS C++ kernels translated from them.
There are 20,847 expressions, 8,644 distinct after cleaning, and 91,584 kernels.

## Layout

| Path | Contents |
|---|---|
| `dataset/<owner>/<repo>/` | The cases from that repository, as `.fpcore` files, with its license |
| [dataset/configs.csv](dataset/configs.csv) | Number formats, array sizes and filters |
| [pipeline/](pipeline) | `clean.py` and `translate.py` |
| [fpc/](fpc) | Parser, translator and deduplication |
| [tests/](tests) | Checks and the synthesis script |
| `out/` | Generated indexes and kernels, not tracked by git |

Files in an `extracted/` folder, and Titanic's `quantifind/`, were taken from
code. A comment above each case names the file it came from.

## Run

Python 3.10 or newer is required. The commands below use
[uv](https://docs.astral.sh/uv/), which uses the version in `.python-version`. Nothing is
downloaded from the upstream projects.

```sh
uv run python pipeline/clean.py       # files -> out/expressions.csv
uv run python pipeline/translate.py   # expressions x configs -> out/
PYTHON="uv run python" bash tests/check.sh
```

The checks also need g++ and a Linux Vitis HLS install, with `vitis-run` on
PATH.

Each kernel is in `out/designs/<top>/kernel.cpp`, and `out/manifest.csv` indexes
them. `out/duplicates.csv` lists the cases that share a kernel, and
`out/skipped.csv` the ones left out and why.

`clean.py` writes `out/expressions.csv`, one row per expression, and
`out/stats.csv`.

To add a case, put an `.fpcore` file under `dataset/<owner>/<repo>/` and run both
steps. When two files hold the same expression, the order set by `PRIORITY` in
`fpc/fpcore.py` decides which one names the kernel.

## Cleaning

- Expressions with no inputs or no arithmetic are left out. Set
  `filter,arithmetic` to 0 in `configs.csv` to keep the latter.
- Expressions that differ only in names, or in the order of the two operands of
  a `+` or `*`, count once.
- Where a source used `e` or `y` without declaring it, the case file was edited.
  A `:note` marks an added input and `:skip` marks a case left out.
- Other undeclared `pi` and `e` are read as the constants, and the manifest
  adaptations column says so.

## Limits

The cases were extracted once from a snapshot of upstream projects. Converted
FPTaylor, Gappa, SMT-LIB and PVS cases drop input ranges and error models.
RTL synthesis has not been run. Some source repositories
(IanBriggs/fpcore-parser, IanBriggs/megalibm, clothildejeangoudoux/Magneto and
cucapra/calyx-libm) have no license file at their top level, so check their
terms before publishing.

## Numeric variants

| Manifest format | Arithmetic |
|---|---|
| bf16 | Vitis `ap_float<16,8>` |
| e4m3 | Packed FP8 E4M3FN |
| e5m2 | Packed FP8 E5M2 |
| fp16_acc32 | half with float sums |
| bf16_acc32 | BF16 with float sums |
| fp32_acc64 | float with double sums |
| i8, i16, i32, i64, i128 | Signed integer datapaths |
| index8 through index128 | Signed integer arguments and counters in Precimonious |

BF16 uses [AMD ap_float](https://docs.amd.com/r/en-US/ug1399-vitis-hls/Arbitrary-Precision-Floating-Point-Library-ap_float-int-W-int-E).
Subnormals can flush to zero. Math library calls use float intermediates.
Each FP8 kernel embeds [fp8.hpp](fpc/fp8.hpp) and accepts a struct with a single
8-bit bits field. Operations use float and round back to FP8 after each
arithmetic operation, with ties to even. These kernels can synthesize FP32
operators and conversion logic. E4M3FN has maximum magnitude 448 and
overflows to NaN. E5M2 has maximum magnitude 57344 and overflows to infinity.
Both support subnormals. FP32 intermediates can introduce double rounding.

Mixed variants target additive expression trees and reductions with a
recognizable accumulator, including dot products and matrix multiplication.
Products round at input precision. Terminal sums, selected loop accumulators
and output buffers use the wider type. A reduction FMA becomes a rounded
product and a wide addition, flagged in the manifest. This changes fused
rounding. Other operations can still use the input precision.

Integer variants use signed [Vitis ap_int](https://docs.amd.com/r/en-US/ug1399-vitis-hls/Using-Arbitrary-Precision-Data-Types).
The generator selects expressions without fractional constants, division,
or transcendental arithmetic for integer datapaths. Values wrap to the
selected width. Check the input domain before using these variants.
Index variants retain floating-point data and change explicitly annotated
integer arguments and counters. To use other
widths, add `i<W>` rows to dataset/configs.csv.
The default smoke suite expects the 8-bit and 128-bit examples.

## Arithmetic and interfaces

- The Python translator follows [core2vivado.rkt](dataset/FPBench/FPBench/core2vivado.rkt)
  conventions without requiring Racket. Source mode keeps supported precision
  annotations, maps integer to long long. binary80 cases are not included.
  QuantiFind templates default to binary64. The translator reads template
  strings without executing upstream Python.
- The original uniform variants use FP16, FP32, FP64 or signed ap_fixed. For example,
  fx16i4 means ap_fixed<16,4>. The four fixed-point configurations are
  `ap_fixed<16,4>`, `ap_fixed<16,8>`, `ap_fixed<32,8>` and `ap_fixed<32,16>`.
  Arithmetic helpers narrow intermediate results with
  default truncation and wraparound. Fixed variants use float HLS math
  calls for functions such as sqrt and fma, then convert back.
- Symbolic array extents use 4, 8, 16, 32 or 64 in all symbolic dimensions.
  Arrays return via an output buffer. Unconditional loops accept iterations.
  Uniform variants with conditional while loops accept max_steps per loop
  invocation and return the state reached at the limit. Original conditional
  loops retain their termination conditions.
- These are design-space candidates. Check input preconditions and ranges
  before use. Narrow formats can overflow, lose small constants, divide by
  zero, or prevent convergence. The generator does not certify numerical
  accuracy, equivalence to upstream evaluation, or hardware synthesizability.

## Tests

`tests/check.sh` runs the deduplication tests, a syntax check of every kernel
against Vitis headers on up to 64 cores (`JOBS` changes this) and host numeric
tests. Set HLS_INCLUDE if vitis-run is outside PATH.

## Synthesis

Choose an installed, licensed device and a clock period in ns. For example,

```sh
export PART=xc7z020clg400-1 CLOCK_NS=10
TOP=q_dotprod_naive_001_n4_fx16i8 vitis-run --mode hls --tcl tests/synth.tcl
```

This resets build/<top> for the selected kernel. For a batch, select rows
by format or source from manifest.csv and repeat with each top. The local
Vitis run stopped at licensing before synthesis. No RTL results are claimed.
