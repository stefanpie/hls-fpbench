#!/usr/bin/env bash
# Run every check on the translated kernels in out/.
set -eu
cd "$(dirname "$0")/.."
export HLS_INCLUDE=${HLS_INCLUDE:-$(dirname "$(command -v vitis-run)")/../include}
mkdir -p build
python=${PYTHON:-python3}
$python tests/test_structural.py
$python tests/verify.py
bash tests/smoke.sh
