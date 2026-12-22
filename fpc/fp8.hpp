#ifndef FPCORE_PACKED_FP8_HPP
#define FPCORE_PACKED_FP8_HPP
#include <stdint.h>
#include <string.h>

// E4M3FN or E5M2. One byte of storage. Operations use float, with
// round-to-nearest-even at each explicit conversion back to packed_fp8.
template<int E> struct packed_fp8 {
    static_assert(E == 4 || E == 5, "unsupported FP8 exponent");
    static constexpr int M = 7-E;
    static constexpr int bias = (1 << (E-1))-1;
    uint8_t bits;

    packed_fp8() : bits(0) {}
    packed_fp8(float x) {
        uint32_t word;
        memcpy(&word, &x, 4);
        unsigned sign = (word >> 24) & 128;
        unsigned exp = (word >> 23) & 255;
        unsigned frac = word & 0x7fffff;
        int field = int(exp)-127+bias;
        unsigned code;
        if (exp == 255 && frac) {
            code = 127;
        } else if (field < -M) {
            code = 0;
        } else if (field > 127 >> M) {
            code = E == 4 ? 127 : 124;
        } else {
            unsigned shift = 23-M + (field <= 0 ? 1-field : 0);
            unsigned mantissa = frac | 0x800000;
            unsigned kept = mantissa >> shift;
            unsigned residue = mantissa & ((1u << shift)-1);
            unsigned midpoint = 1u << (shift-1);
            kept += residue > midpoint || (residue == midpoint && (kept & 1));
            code = (field > 0 ? ((field-1) << M) : 0) + kept;
            const unsigned limit = E == 4 ? 127 : 124;
            if (code > limit) code = limit;
        }
        bits = uint8_t(sign | code);
    }

    operator float() const {
        unsigned code = bits & 127;
        unsigned e = code >> M;
        unsigned f = code & ((1u << M)-1);
        if (!e) {
            float mag = float(f) * (E == 4 ? 0.001953125f : 0.0000152587890625f);
            return (bits & 128) ? -mag : mag;
        }
        uint32_t word = uint32_t(bits & 128) << 24;
        if ((E == 4 && code == 127) || (E == 5 && e == 31))
            word |= f ? 0x7fc00000u : 0x7f800000u;
        else
            word |= ((e + 127 - bias) << 23) | (f << (23-M));
        float result;
        memcpy(&result, &word, 4);
        return result;
    }
};
#endif
