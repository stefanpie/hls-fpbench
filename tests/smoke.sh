#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
include=${HLS_INCLUDE:-$(dirname "$(command -v vitis-run)")/../include}
mkdir -p build
${PYTHON:-python3} tests/fixtures.py
sed -e '/^#include/d' -e 's/hls::/std::/g' out/designs/{fp_daisy_001,fp_fptaylor_extra_001,fp_apron_002,fp_apron_003,tests_tensor_fib2_001_n4,herbie_bench_arrays_003,ext_calyx_libm_axisRotationX_f1905844_001,gen_titanic_dotprod_neumaie_738b2a3e_003_n4,gen_FPTaylor_arithmetic_55575cbd_001,gen_Dendro_GR_bssn_arithmetic_d86a3d5d_002,tests_tensor_fib_001_n8,tests_tensor_rk4_3d_010_n4,tests_tensor_newton_004,tests_tensor_sum_1d_002_n4,tests_depth1_binary32_120,tests_depth1_binary32_122}/kernel.cpp build/fixtures/designs/*/kernel.cpp > build/host.inc
fpo=${FPO_DIR:-$include/../lnx64/tools/fpo_v7_1}
export LD_LIBRARY_PATH="$fpo:${LD_LIBRARY_PATH:-}"
g++ -std=c++14 -ffp-contract=off -Ibuild -Iout -I"$include" tests/smoke.cpp -L"$fpo" -lIp_floating_point_v7_1_bitacc_cmodel -lmpfr -lgmp -o build/smoke
build/smoke
g++ -std=c++14 -ffp-contract=off -Iout -I"$include" tests/numeric_smoke.cpp -L"$fpo" -lIp_floating_point_v7_1_bitacc_cmodel -lmpfr -lgmp -o build/numeric_smoke
build/numeric_smoke
