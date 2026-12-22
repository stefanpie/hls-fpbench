#include <cassert>
#include <cmath>
#include "designs/tests_tensor_dotprod_001_n4_bf16/kernel.cpp"
#include "designs/tests_tensor_dotprod_001_n4_e4m3/kernel.cpp"
#include "designs/tests_tensor_dotprod_001_n4_e5m2/kernel.cpp"
#include "designs/tests_tensor_dotprod_001_n4_fp16_acc32/kernel.cpp"
#include "designs/tests_tensor_dotprod_001_n4_bf16_acc32/kernel.cpp"
#include "designs/tests_tensor_dotprod_001_n4_fp32_acc64/kernel.cpp"
#include "designs/tests_tensor_fib2_001_n4_bf16_acc32/kernel.cpp"
#include "designs/tests_tensor_dotprod_001_n4_i128/kernel.cpp"
#include "designs/tests_tensor_dotprod_001_n4_i8/kernel.cpp"

template<int E> void check_fp8() {
    using T = packed_fp8<E>;
    static_assert(sizeof(T) == 1, "packed representation");
    const int m=7-E, bias=(1<<(E-1))-1;
    for (int code=0; code<256; ++code) {
        T x;
        x.bits=code;
        int mag=code&127, exp=mag>>m, frac=mag&((1<<m)-1);
        if ((E==4 && mag==127) || (E==5 && mag>124)) {
            assert(std::isnan(float(x)));
            continue;
        }
        if (E==5 && mag==124) {
            assert(std::isinf(float(x)));
        } else {
            float expected=std::ldexp(float(frac+(exp ? 1<<m : 0)),(exp?exp:1)-bias-m);
            assert(float(x)==(code>=128 ? -expected : expected));
        }
        assert(T(float(x)).bits==code);
    }
    for (int i=0;i<(E==4 ? 126 : 123); ++i) {
        T a,b; a.bits=i; b.bits=i+1;
        float mid=(float(a)+float(b))/2;
        assert(T(mid).bits==i+(i&1));
        assert(T(std::nextafter(mid,0.f)).bits==i);
        assert(T(std::nextafter(mid,INFINITY)).bits==i+1);
    }
    assert(T(-0.f).bits==128);
    assert(T(INFINITY).bits==(E==4 ? 127 : 124));
    assert(std::isnan(float(T(NAN))));
}

int main() {
    check_fp8<4>();
    check_fp8<5>();
    packed_fp8<4> e4[4]={1,2,3,4};
    packed_fp8<5> e5[4]={1,2,3,4};
    assert(float(tests_tensor_dotprod_001_n4_e4m3(e4,e4))==30);
    // E5M2 rounds 3*3 to 8 and 5+8 to 12, then adds 16.
    assert(float(tests_tensor_dotprod_001_n4_e5m2(e5,e5))==28);
    // The middle unit vanishes if the running total is rounded to input precision.
    using B=ap_float<16,8>;
    B b[4]={B(256.f),B(1.f),B(-256.f),B(0.f)};
    B ones[4]={B(1.f),B(1.f),B(1.f),B(1.f)};
    assert(float(tests_tensor_dotprod_001_n4_bf16(b,ones))==0);
    assert(tests_tensor_dotprod_001_n4_bf16_acc32(b,ones)==1);
    half h[4]={2048.f,1.f,-2048.f,0.f}, ho[4]={1.f,1.f,1.f,1.f};
    assert(tests_tensor_dotprod_001_n4_fp16_acc32(h,ho)==1);
    float f[4]={16777216.f,1.f,-16777216.f,0.f}, fo[4]={1,1,1,1};
    assert(tests_tensor_dotprod_001_n4_fp32_acc64(f,fo)==1);
    B a[4][4], m[4][4];
    float result[4][4];
    for(int i=0;i<4;i++)for(int j=0;j<4;j++) {
        a[i][j]=B(j==0 ? 256.f : j==1 ? 1.f : 0.f);
        m[i][j]=B(1.f);
    }
    tests_tensor_fib2_001_n4_bf16_acc32(a,m,result);
    assert(result[0][0]==257.f);
    ap_int<128> big[4]={ap_int<128>(1)<<90,1,0,0}, two[4]={2,1,0,0};
    assert(tests_tensor_dotprod_001_n4_i128(big,two)==(ap_int<128>(1)<<91)+1);
    ap_int<8> small[4]={127,1,0,0}, one[4]={1,1,1,1};
    assert(tests_tensor_dotprod_001_n4_i8(small,one)==-128);
}
