#include "designs/q_dotprod_naive_001_n4_fx16i8/kernel.cpp"
#include "designs/fp_apron_003_fp16/kernel.cpp"
#include <cassert>
#include <cmath>
#include "host.inc"

int main() {
    assert(fp_daisy_001(3, 4) == 5);
    assert(fp_fptaylor_extra_001(2) == 2.0f / 3.0f);
    double out[2];
    fp_apron_002(1, 0, 1, out);
    assert(out[0] == 1 && out[1] == -0.01);
    assert(fp_apron_003(0.5, 0, 1) == 0.375);
    assert(fp_apron_003(0.5, 0, 0) == 0);
    double a[4][4] = {{1, 2}}, b[4][4] = {{3}, {4}}, c[4][4];
    tests_tensor_fib2_001_n4(a, b, c);
    assert(c[0][0] == 11 && c[3][3] == 0);
    assert(herbie_bench_arrays_003(a[0], b[0]) == 3);
    ap_fixed<16,8> x[] = {1, 2, 3, 4}, y[] = {4, 3, 2, 1};
    assert(q_dotprod_naive_001_n4_fx16i8(x, y) == 20);
    assert(float(fp_apron_003_fp16(half(0.5), half(0), 1)) == 0.375f);
    double fib[8], expected[] = {0,1,1,2,3,5,8,13};
    for (unsigned n : {0u, 6u, 8u, 12u}) {
        tests_tensor_fib_001_n8(n, fib);
        for (unsigned i=0; i<8; ++i) assert(fib[i] == (i<n ? expected[i] : 0));
    }
    double xyz[] = {1,1,1}, trajectory[4][3];
    tests_tensor_rk4_3d_010_n4(xyz, 0.01, 2, trajectory);
    assert(std::abs(trajectory[0][0] - 1.0125671910736112) < 1e-10);
    assert(std::abs(trajectory[1][0] - 1.0488237097089568) < 1e-10);
    assert(trajectory[2][0] == 0 && xyz[0] == 1);
    tests_tensor_expand_001_n4(a[0], c);
    assert(c[3][1] == 2);
    double roots[10];
    tests_tensor_newton_004(9, roots);
    assert(roots[0] == 3 && roots[9] == 3);
    assert(tests_tensor_sum_1d_002_n4(3) == 3);
    assert(tests_depth1_binary32_120(5) == 24);
    assert(tests_depth1_binary32_122(1) == 0);
    assert(!tests_depth1_bool_binary32_038(INFINITY));
    assert(tests_depth1_bool_binary32_040(INFINITY));
    assert(tests_depth1_bool_binary32_042(NAN));
    assert(!tests_depth1_bool_binary32_044(0));
    assert(tests_depth1_bool_binary32_046(-0.0f));
    assert(gen_Dendro_GR_bssn_arithmetic_d86a3d5d_002(2,3,4) == 7.5);
    assert(gen_FPTaylor_arithmetic_55575cbd_001(300,0,0,0,10,0.5)==5);
    double products[4]={1e16,1,-1e16,0}, units[4]={1,1,1,1};
    assert(gen_titanic_dotprod_neumaie_738b2a3e_003_n4(products,units)==1);
    assert(std::abs(ext_calyx_libm_axisRotationX_f1905844_001(1,0,1)-std::cos(1.0))<1e-14);
}
