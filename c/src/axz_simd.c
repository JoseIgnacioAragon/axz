/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * Runtime-dispatched SIMD kernels (x86-64 AVX-512VBMI2, AVX2, and portable C99 scalar):
 *   - Deterministic 128 B/iter vector checksum (bit-identical across Scalar & AVX2)
 *   - Zero-scan, zero-fill, SIMD match-length counter
 *   - Planar Nib4 / Nib5 / Nib6 decoders (AVX-512 vpermb+vpexpandb, AVX2, Scalar)
 *   - Rep0 Kogge-Stone offset expander & Off16 zipper
 */

#include "axz_internal.h"

#if AXZ_ARCH_X86_64
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#endif

/* ------------------------------------------------------------------------- */
/* Static Lookup Tables (Initialized Once, L1d-Hot)                          */
/* ------------------------------------------------------------------------- */

const uint8_t AXZ_OVERLAP_SHUF_MASK[16][16] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
    {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0},
    {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0},
    {0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0},
};

const size_t AXZ_OVERLAP_STEP[16] = {
    16, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15,
};

static uint64_t g_expand_shuf_lo[256];
static uint64_t g_expand_shuf_hi[256];
static uint8_t  g_popcnt8[256];
static uint8_t  g_rep0_exp16_lut[256][16];

/* ------------------------------------------------------------------------- */
/* Runtime CPUID / XGETBV Detection & Table Init                             */
/* ------------------------------------------------------------------------- */

static axz_atomic_i32_t g_simd_hw       = -1;
static axz_atomic_i32_t g_simd_override = -1;
static axz_atomic_i32_t g_tables_ready  = 0;

static void axz_init_tables_once(void) {
    if (AXZ_LIKELY(axz_atomic_load_acq(&g_tables_ready) == 2)) {
        return;
    }
    int expected = 0;
    if (axz_atomic_cas_strong(&g_tables_ready, &expected, 1)) {
        for (uint32_t m = 0; m < 256u; m++) {
            uint64_t w_lo = 0, w_hi = 0;
            uint64_t idx_lo = 0, idx_hi = 8;
            uint8_t  cnt = 0;
            uint8_t  rpos = 0;
            for (uint32_t b = 0; b < 8u; b++) {
                if ((m >> b) & 1u) {
                    w_lo |= idx_lo << (b * 8u);
                    w_hi |= idx_hi << (b * 8u);
                    idx_lo++;
                    idx_hi++;
                    cnt++;
                    g_rep0_exp16_lut[m][b * 2u + 0u] = rpos;
                    g_rep0_exp16_lut[m][b * 2u + 1u] = (uint8_t)(rpos + 1u);
                    rpos = (uint8_t)(rpos + 2u);
                } else {
                    w_lo |= 0x80ull << (b * 8u);
                    w_hi |= 0x80ull << (b * 8u);
                    g_rep0_exp16_lut[m][b * 2u + 0u] = 0x80u;
                    g_rep0_exp16_lut[m][b * 2u + 1u] = 0x80u;
                }
            }
            g_expand_shuf_lo[m] = w_lo;
            g_expand_shuf_hi[m] = w_hi;
            g_popcnt8[m] = cnt;
        }
        axz_atomic_store_rel(&g_tables_ready, 2);
    } else {
        while (axz_atomic_load_acq(&g_tables_ready) != 2) {
            /* spin briefly during one-time init */
        }
    }
}

#if AXZ_ARCH_X86_64
static uint64_t axz_xgetbv0(void) {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t)edx << 32) | eax;
#endif
}

static void axz_cpuid_leaf(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, (int)leaf, (int)subleaf);
    out[0] = (uint32_t)regs[0];
    out[1] = (uint32_t)regs[1];
    out[2] = (uint32_t)regs[2];
    out[3] = (uint32_t)regs[3];
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, subleaf, a, b, c, d);
    out[0] = (uint32_t)a;
    out[1] = (uint32_t)b;
    out[2] = (uint32_t)c;
    out[3] = (uint32_t)d;
#endif
}
#endif

static axz_simd_level_t axz_detect_hw_simd(void) {
    int cached = axz_atomic_load_acq(&g_simd_hw);
    if (AXZ_LIKELY(cached >= 0)) {
        return (axz_simd_level_t)cached;
    }
    axz_init_tables_once();
    axz_simd_level_t level = AXZ_SIMD_SCALAR;
#if AXZ_ARCH_X86_64
    uint32_t r0[4] = {0, 0, 0, 0};
    axz_cpuid_leaf(0u, 0u, r0);
    if (r0[0] >= 7u) {
        uint32_t r1[4] = {0, 0, 0, 0};
        axz_cpuid_leaf(1u, 0u, r1);
        bool has_ssse3   = (r1[2] & (1u << 9)) != 0;
        bool has_osxsave = (r1[2] & (1u << 27)) != 0;
        bool has_avx     = (r1[2] & (1u << 28)) != 0;
        if (has_ssse3 && has_osxsave && has_avx) {
            uint64_t xcr0 = axz_xgetbv0();
            bool ymm_os = (xcr0 & 0x6ull) == 0x6ull;
            bool zmm_os = (xcr0 & 0xE6ull) == 0xE6ull;
            uint32_t r7[4] = {0, 0, 0, 0};
            axz_cpuid_leaf(7u, 0u, r7);
            bool has_bmi1 = (r7[1] & (1u << 3)) != 0;
            bool has_avx2 = (r7[1] & (1u << 5)) != 0;
            bool has_bmi2 = (r7[1] & (1u << 8)) != 0;
            if (ymm_os && has_avx2 && has_bmi1 && has_bmi2) {
                level = AXZ_SIMD_AVX2;
                bool has_512f      = (r7[1] & (1u << 16)) != 0;
                bool has_512bw     = (r7[1] & (1u << 30)) != 0;
                bool has_512vl     = (r7[1] & (1u << 31)) != 0;
                bool has_512vbmi   = (r7[2] & (1u << 1)) != 0;
                bool has_512vbmi2  = (r7[2] & (1u << 6)) != 0;
                bool has_512vpopc  = (r7[2] & (1u << 14)) != 0;
                if (zmm_os && has_512f && has_512bw && has_512vl &&
                    has_512vbmi && has_512vbmi2 && has_512vpopc) {
                    level = AXZ_SIMD_AVX512;
                }
            }
        }
    }
#endif
    axz_atomic_store_rel(&g_simd_hw, (int)level);
    return level;
}

axz_simd_level_t axz_active_simd(void) {
    axz_simd_level_t hw = axz_detect_hw_simd();
    int ov = axz_atomic_load_rlx(&g_simd_override);
    if (ov >= 0 && ov <= (int)hw) {
        return (axz_simd_level_t)ov;
    }
    return hw;
}

axz_simd_level_t axz_cpu_simd_level(void) {
    return axz_active_simd();
}

const char *axz_cpu_simd_name(void) {
    switch (axz_active_simd()) {
    case AXZ_SIMD_AVX512: return "AVX-512VBMI2";
    case AXZ_SIMD_AVX2:   return "AVX2";
    default:              return "Scalar";
    }
}

void axz_set_simd_override(int level) {
    axz_detect_hw_simd();
    if (level < 0) {
        axz_atomic_store_rlx(&g_simd_override, -1);
    } else {
        int hw = axz_atomic_load_acq(&g_simd_hw);
        if (level > hw) level = hw;
        axz_atomic_store_rlx(&g_simd_override, level);
    }
}

/* ------------------------------------------------------------------------- */
/* Portable Deterministic 128 B/iter Checksum (Scalar == AVX2 bit-exact)     */
/* ------------------------------------------------------------------------- */

AXZ_INLINE uint64_t axz_tail_hash64(const uint8_t *data, size_t len) {
    uint64_t c0 = 0xCBF29CE484222325ull;
    uint64_t c1 = 0x9E3779B97F4A7C15ull;
    uint64_t c2 = 0x517CC1B727220A95ull;
    uint64_t c3 = 0x2545F4914F6CDD1Dull;
    size_t i = 0;
    while (i + 32u <= len) {
        c0 = (c0 ^ axz_load_u64(data + i))       * 0x9E3779B97F4A7C15ull;
        c1 = (c1 ^ axz_load_u64(data + i + 8u))  * 0xBF58476D1CE4E5B9ull;
        c2 = (c2 ^ axz_load_u64(data + i + 16u)) * 0x94D049BB133111EBull;
        c3 = (c3 ^ axz_load_u64(data + i + 24u)) * 0xFF51AFD7ED558CCDull;
        i += 32u;
    }
    while (i + 8u <= len) {
        c0 = (c0 ^ axz_load_u64(data + i)) * 0x9E3779B97F4A7C15ull;
        c0 ^= c0 >> 29;
        i += 8u;
    }
    while (i < len) {
        c0 = (c0 ^ (uint64_t)data[i]) * 0x100000001B3ull;
        i++;
    }
    uint64_t h = (c0 ^ (c1 << 17) ^ (c1 >> 15)) * 0xFF51AFD7ED558CCDull;
    h ^= (c2 ^ (c3 << 31) ^ (c3 >> 13));
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33;
    return h;
}

AXZ_INLINE uint64_t axz_checksum_finalize(
    const uint64_t a0[4], const uint64_t a1[4],
    const uint64_t a2[4], const uint64_t a3[4],
    const uint8_t *tail_ptr, size_t tail_len, size_t total_len
) {
    uint64_t h = (uint64_t)total_len * 0x9E3779B97F4A7C15ull;
    for (int k = 0; k < 4; k++) {
        h ^= (a0[k] * 0xBF58476D1CE4E5B9ull) ^ (a1[k] * 0x94D049BB133111EBull);
        h = (h ^ (h >> 31)) * 0xFF51AFD7ED558CCDull;
        h ^= (a2[k] * 0xC4CEB9FE1A85EC53ull) ^ (a3[k] * 0x517CC1B727220A95ull);
        h = (h ^ (h >> 29)) * 0x9E3779B97F4A7C15ull;
    }
    if (tail_len > 0) {
        h ^= axz_tail_hash64(tail_ptr, tail_len);
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ull;
    h ^= h >> 33;
    return h;
}

AXZ_INLINE void axz_rot_dwords_0x39(uint64_t a[4]) {
    uint64_t lo0 = a[0], hi0 = a[1];
    a[0] = (lo0 >> 32) | ((hi0 & 0xFFFFFFFFull) << 32);
    a[1] = (hi0 >> 32) | ((lo0 & 0xFFFFFFFFull) << 32);
    uint64_t lo1 = a[2], hi1 = a[3];
    a[2] = (lo1 >> 32) | ((hi1 & 0xFFFFFFFFull) << 32);
    a[3] = (hi1 >> 32) | ((lo1 & 0xFFFFFFFFull) << 32);
}

uint64_t axz_checksum64_scalar(const uint8_t *data, size_t len) {
    if (len < 128u) {
        return axz_tail_hash64(data, len);
    }
    uint64_t a0[4] = {0xCBF29CE484222325ull, 0x94D049BB133111EBull, 0xBF58476D1CE4E5B9ull, 0x9E3779B97F4A7C15ull};
    uint64_t a1[4] = {0xC4CEB9FE1A85EC53ull, 0xFF51AFD7ED558CCDull, 0x2545F4914F6CDD1Dull, 0x517CC1B727220A95ull};
    uint64_t a2[4] = {0x8EBC6AF09C88C6E3ull, 0xE7037ED1A0B428DBull, 0xA0761D6478BD642Full, 0xD6E8FEB86659FD93ull};
    uint64_t a3[4] = {0x27D4EB2F165667C5ull, 0x9FB21C651E98DF25ull, 0x1D8E4E27C47D124Full, 0x589965CC75374CC3ull};
    const uint64_t prime = 0x9E3779B1ull;

    size_t i = 0;
    while (i + 128u <= len) {
        uint64_t v0[4], v1[4], v2[4], v3[4];
        for (int k = 0; k < 4; k++) {
            v0[k] = axz_load_u64(data + i + (size_t)k * 8u);
            v1[k] = axz_load_u64(data + i + 32u + (size_t)k * 8u);
            v2[k] = axz_load_u64(data + i + 64u + (size_t)k * 8u);
            v3[k] = axz_load_u64(data + i + 96u + (size_t)k * 8u);
        }
        axz_rot_dwords_0x39(a0);
        axz_rot_dwords_0x39(a1);
        axz_rot_dwords_0x39(a2);
        axz_rot_dwords_0x39(a3);
        for (int k = 0; k < 4; k++) {
            uint64_t m0 = (uint64_t)(uint32_t)(v0[k] ^ (v0[k] >> 32)) * prime;
            uint64_t m1 = (uint64_t)(uint32_t)(v1[k] ^ (v1[k] >> 32)) * prime;
            uint64_t m2 = (uint64_t)(uint32_t)(v2[k] ^ (v2[k] >> 32)) * prime;
            uint64_t m3 = (uint64_t)(uint32_t)(v3[k] ^ (v3[k] >> 32)) * prime;
            a0[k] += (m0 ^ v1[k]);
            a1[k] += (m1 ^ v2[k]);
            a2[k] += (m2 ^ v3[k]);
            a3[k] += (m3 ^ v0[k]);
        }
        i += 128u;
    }
    return axz_checksum_finalize(a0, a1, a2, a3, data + i, len - i, len);
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_NOINLINE
static uint64_t axz_checksum64_avx2(const uint8_t *data, size_t len) {
    if (len < 128u) {
        return axz_tail_hash64(data, len);
    }
    __m256i acc0 = _mm256_set_epi64x(
        (long long)0x9E3779B97F4A7C15ull, (long long)0xBF58476D1CE4E5B9ull,
        (long long)0x94D049BB133111EBull, (long long)0xCBF29CE484222325ull);
    __m256i acc1 = _mm256_set_epi64x(
        (long long)0x517CC1B727220A95ull, (long long)0x2545F4914F6CDD1Dull,
        (long long)0xFF51AFD7ED558CCDull, (long long)0xC4CEB9FE1A85EC53ull);
    __m256i acc2 = _mm256_set_epi64x(
        (long long)0xD6E8FEB86659FD93ull, (long long)0xA0761D6478BD642Full,
        (long long)0xE7037ED1A0B428DBull, (long long)0x8EBC6AF09C88C6E3ull);
    __m256i acc3 = _mm256_set_epi64x(
        (long long)0x589965CC75374CC3ull, (long long)0x1D8E4E27C47D124Full,
        (long long)0x9FB21C651E98DF25ull, (long long)0x27D4EB2F165667C5ull);
    __m256i prime = _mm256_set1_epi32((int)0x9E3779B1u);

    size_t i = 0;
    while (i + 128u <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(data + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(data + i + 32u));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(data + i + 64u));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(data + i + 96u));

        __m256i m0 = _mm256_mul_epu32(_mm256_xor_si256(v0, _mm256_srli_epi64(v0, 32)), prime);
        __m256i m1 = _mm256_mul_epu32(_mm256_xor_si256(v1, _mm256_srli_epi64(v1, 32)), prime);
        __m256i m2 = _mm256_mul_epu32(_mm256_xor_si256(v2, _mm256_srli_epi64(v2, 32)), prime);
        __m256i m3 = _mm256_mul_epu32(_mm256_xor_si256(v3, _mm256_srli_epi64(v3, 32)), prime);

        acc0 = _mm256_add_epi64(_mm256_shuffle_epi32(acc0, 0x39), _mm256_xor_si256(m0, v1));
        acc1 = _mm256_add_epi64(_mm256_shuffle_epi32(acc1, 0x39), _mm256_xor_si256(m1, v2));
        acc2 = _mm256_add_epi64(_mm256_shuffle_epi32(acc2, 0x39), _mm256_xor_si256(m2, v3));
        acc3 = _mm256_add_epi64(_mm256_shuffle_epi32(acc3, 0x39), _mm256_xor_si256(m3, v0));
        i += 128u;
    }

    uint64_t a0[4], a1[4], a2[4], a3[4];
    _mm256_storeu_si256((__m256i *)a0, acc0);
    _mm256_storeu_si256((__m256i *)a1, acc1);
    _mm256_storeu_si256((__m256i *)a2, acc2);
    _mm256_storeu_si256((__m256i *)a3, acc3);
    return axz_checksum_finalize(a0, a1, a2, a3, data + i, len - i, len);
}
#endif

uint64_t axz_checksum64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        return axz_checksum64_avx2(p, len);
    }
#endif
    return axz_checksum64_scalar(p, len);
}

uint32_t axz_checksum32(const void *data, size_t len) {
    uint64_t h = axz_checksum64(data, len);
    return (uint32_t)(h ^ (h >> 32));
}

/* ------------------------------------------------------------------------- */
/* Zero-Scan & Zero-Fill                                                     */
/* ------------------------------------------------------------------------- */

static bool axz_is_all_zero_scalar(const uint8_t *data, uint32_t len) {
    uint32_t i = 0;
    if (len >= 8u) {
        if (axz_load_u64(data) != 0) return false;
        i = 8u;
    }
    uint64_t acc = 0;
    while (i + 32u <= len) {
        acc |= axz_load_u64(data + i) | axz_load_u64(data + i + 8u) |
               axz_load_u64(data + i + 16u) | axz_load_u64(data + i + 24u);
        if (acc != 0) return false;
        i += 32u;
    }
    while (i + 8u <= len) {
        if (axz_load_u64(data + i) != 0) return false;
        i += 8u;
    }
    while (i < len) {
        if (data[i] != 0) return false;
        i++;
    }
    return true;
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2
static bool axz_is_all_zero_avx2(const uint8_t *data, uint32_t len) {
    uint32_t i = 0;
    if (len >= 32u) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)data);
        if (!_mm256_testz_si256(v0, v0)) return false;
        i = 32u;
    }
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    while (i + 128u <= len) {
        a0 = _mm256_or_si256(a0, _mm256_loadu_si256((const __m256i *)(data + i)));
        a1 = _mm256_or_si256(a1, _mm256_loadu_si256((const __m256i *)(data + i + 32u)));
        a2 = _mm256_or_si256(a2, _mm256_loadu_si256((const __m256i *)(data + i + 64u)));
        a3 = _mm256_or_si256(a3, _mm256_loadu_si256((const __m256i *)(data + i + 96u)));
        i += 128u;
    }
    __m256i acc = _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3));
    while (i + 32u <= len) {
        acc = _mm256_or_si256(acc, _mm256_loadu_si256((const __m256i *)(data + i)));
        i += 32u;
    }
    if (!_mm256_testz_si256(acc, acc)) return false;
    while (i < len) {
        if (data[i] != 0) return false;
        i++;
    }
    return true;
}

AXZ_TARGET_AVX512
static bool axz_is_all_zero_avx512(const uint8_t *data, uint32_t len) {
    uint32_t i = 0;
    if (len >= 64u) {
        __m512i v0 = _mm512_loadu_si512((const void *)data);
        if (_mm512_test_epi64_mask(v0, v0) != 0) return false;
        i = 64u;
    }
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    while (i + 128u <= len) {
        a0 = _mm512_or_si512(a0, _mm512_loadu_si512((const void *)(data + i)));
        a1 = _mm512_or_si512(a1, _mm512_loadu_si512((const void *)(data + i + 64u)));
        i += 128u;
    }
    __m512i acc = _mm512_or_si512(a0, a1);
    if (i + 64u <= len) {
        acc = _mm512_or_si512(acc, _mm512_loadu_si512((const void *)(data + i)));
        i += 64u;
    }
    if (_mm512_test_epi64_mask(acc, acc) != 0) return false;
    while (i < len) {
        if (data[i] != 0) return false;
        i++;
    }
    return true;
}

AXZ_TARGET_AVX2
static void axz_zero_mem_avx2(uint8_t *dst, uint32_t len) {
    __m256i z = _mm256_setzero_si256();
    uint32_t i = 0;
    while (i + 128u <= len) {
        _mm256_storeu_si256((__m256i *)(dst + i), z);
        _mm256_storeu_si256((__m256i *)(dst + i + 32u), z);
        _mm256_storeu_si256((__m256i *)(dst + i + 64u), z);
        _mm256_storeu_si256((__m256i *)(dst + i + 96u), z);
        i += 128u;
    }
    while (i + 32u <= len) {
        _mm256_storeu_si256((__m256i *)(dst + i), z);
        i += 32u;
    }
    if (i < len) memset(dst + i, 0, len - i);
}

AXZ_TARGET_AVX512
static void axz_zero_mem_avx512(uint8_t *dst, uint32_t len) {
    __m512i z = _mm512_setzero_si512();
    uint32_t i = 0;
    while (i + 128u <= len) {
        _mm512_storeu_si512((void *)(dst + i), z);
        _mm512_storeu_si512((void *)(dst + i + 64u), z);
        i += 128u;
    }
    if (i + 64u <= len) {
        _mm512_storeu_si512((void *)(dst + i), z);
        i += 64u;
    }
    if (i < len) memset(dst + i, 0, len - i);
}
#endif

bool axz_is_all_zero(const uint8_t *data, uint32_t len) {
#if AXZ_ARCH_X86_64
    axz_simd_level_t s = axz_active_simd();
    if (s == AXZ_SIMD_AVX512) return axz_is_all_zero_avx512(data, len);
    if (s == AXZ_SIMD_AVX2)   return axz_is_all_zero_avx2(data, len);
#endif
    return axz_is_all_zero_scalar(data, len);
}

void axz_zero_mem(uint8_t *dst, uint32_t len) {
#if AXZ_ARCH_X86_64
    axz_simd_level_t s = axz_active_simd();
    if (s == AXZ_SIMD_AVX512) { axz_zero_mem_avx512(dst, len); return; }
    if (s == AXZ_SIMD_AVX2)   { axz_zero_mem_avx2(dst, len); return; }
#endif
    memset(dst, 0, len);
}

/* ------------------------------------------------------------------------- */
/* Match-Length Counter                                                      */
/* ------------------------------------------------------------------------- */

static uint32_t axz_count_match_scalar(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t m = 4u;
    while (m + 8u <= max_len) {
        uint64_t diff = axz_load_u64(a + m) ^ axz_load_u64(b + m);
        if (diff != 0) return m + (axz_ctz64(diff) >> 3);
        m += 8u;
    }
    while (m < max_len && a[m] == b[m]) m++;
    return m;
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2
static uint32_t axz_count_match_avx2(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t m = 4u;
    if (m + 8u <= max_len) {
        uint64_t diff = axz_load_u64(a + 4u) ^ axz_load_u64(b + 4u);
        if (diff != 0) return 4u + (axz_ctz64(diff) >> 3);
        m = 12u;
    }
    while (m + 32u <= max_len) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(a + m));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + m));
        uint32_t eq = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(va, vb));
        uint32_t diff = ~eq;
        if (diff != 0) return m + axz_ctz32(diff);
        m += 32u;
    }
    while (m + 8u <= max_len) {
        uint64_t diff = axz_load_u64(a + m) ^ axz_load_u64(b + m);
        if (diff != 0) return m + (axz_ctz64(diff) >> 3);
        m += 8u;
    }
    while (m < max_len && a[m] == b[m]) m++;
    return m;
}

AXZ_TARGET_AVX512
static uint32_t axz_count_match_avx512(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t m = 4u;
    if (m + 8u <= max_len) {
        uint64_t diff = axz_load_u64(a + 4u) ^ axz_load_u64(b + 4u);
        if (diff != 0) return 4u + (axz_ctz64(diff) >> 3);
        m = 12u;
    }
    while (m + 64u <= max_len) {
        __m512i va = _mm512_loadu_si512((const void *)(a + m));
        __m512i vb = _mm512_loadu_si512((const void *)(b + m));
        uint64_t neq = (uint64_t)_mm512_cmpneq_epi8_mask(va, vb);
        if (neq != 0) return m + axz_ctz64(neq);
        m += 64u;
    }
    while (m + 8u <= max_len) {
        uint64_t diff = axz_load_u64(a + m) ^ axz_load_u64(b + m);
        if (diff != 0) return m + (axz_ctz64(diff) >> 3);
        m += 8u;
    }
    while (m < max_len && a[m] == b[m]) m++;
    return m;
}
#endif

uint32_t axz_count_match(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
#if AXZ_ARCH_X86_64
    axz_simd_level_t s = axz_active_simd();
    if (s == AXZ_SIMD_AVX512) return axz_count_match_avx512(a, b, max_len);
    if (s == AXZ_SIMD_AVX2)   return axz_count_match_avx2(a, b, max_len);
#endif
    return axz_count_match_scalar(a, b, max_len);
}

/* ------------------------------------------------------------------------- */
/* Nib4 / Nib5 / Nib6 Decoders (Scalar, AVX2, AVX-512VBMI2)                  */
/* ------------------------------------------------------------------------- */

static bool axz_nib4_decode_scalar(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 32ull + esc_len != (uint64_t)body_len) return false;

    const uint8_t *nib_p = body + 4u;
    const uint8_t *esc_p = nib_p + sblocks * 32u;
    const uint8_t *esc_only_end = esc_p + (esc_len - tail);
    uint8_t *out_p = dst;

    for (uint64_t b = 0; b < sblocks; b++) {
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t c = nib_p[k] & 0x0Fu;
            if (c == 15u) {
                if (AXZ_UNLIKELY(esc_p >= esc_only_end)) return false;
                out_p[k] = *esc_p++;
            } else {
                out_p[k] = lut[c];
            }
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t c = nib_p[k] >> 4;
            if (c == 15u) {
                if (AXZ_UNLIKELY(esc_p >= esc_only_end)) return false;
                out_p[32u + k] = *esc_p++;
            } else {
                out_p[32u + k] = lut[c];
            }
        }
        nib_p += 32u;
        out_p += 64u;
    }
    if (esc_p != esc_only_end) return false;
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

static bool axz_nib5_decode_scalar(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 40ull + esc_len != (uint64_t)body_len) return false;

    const uint8_t *nib_p = body + 4u;
    const uint8_t *hib_p = nib_p + sblocks * 32u;
    const uint8_t *esc_p = hib_p + sblocks * 8u;
    const uint8_t *esc_only_end = esc_p + (esc_len - tail);
    uint8_t *out_p = dst;

    for (uint64_t b = 0; b < sblocks; b++) {
        uint64_t hi64 = axz_load_u64(hib_p);
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t c = (uint8_t)((nib_p[k] & 0x0Fu) | (((hi64 >> k) & 1ull) << 4));
            if (c == 31u) {
                if (AXZ_UNLIKELY(esc_p >= esc_only_end)) return false;
                out_p[k] = *esc_p++;
            } else {
                out_p[k] = lut[c];
            }
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t c = (uint8_t)((nib_p[k] >> 4) | (((hi64 >> (32u + k)) & 1ull) << 4));
            if (c == 31u) {
                if (AXZ_UNLIKELY(esc_p >= esc_only_end)) return false;
                out_p[32u + k] = *esc_p++;
            } else {
                out_p[32u + k] = lut[c];
            }
        }
        nib_p += 32u;
        hib_p += 8u;
        out_p += 64u;
    }
    if (esc_p != esc_only_end) return false;
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

static bool axz_nib6_decode_scalar(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 48ull + esc_len != (uint64_t)body_len) return false;

    const uint8_t *nib_p = body + 4u;
    const uint8_t *b4_p  = nib_p + sblocks * 32u;
    const uint8_t *b5_p  = b4_p + sblocks * 8u;
    const uint8_t *esc_p = b5_p + sblocks * 8u;
    const uint8_t *esc_only_end = esc_p + (esc_len - tail);
    uint8_t *out_p = dst;

    for (uint64_t b = 0; b < sblocks; b++) {
        uint64_t b4 = axz_load_u64(b4_p);
        uint64_t b5 = axz_load_u64(b5_p);
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t c = (uint8_t)((nib_p[k] & 0x0Fu) | (((b4 >> k) & 1ull) << 4) | (((b5 >> k) & 1ull) << 5));
            if (c == 63u) {
                if (AXZ_UNLIKELY(esc_p >= esc_only_end)) return false;
                out_p[k] = *esc_p++;
            } else {
                out_p[k] = lut[c];
            }
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t c = (uint8_t)((nib_p[k] >> 4) | (((b4 >> (32u + k)) & 1ull) << 4) | (((b5 >> (32u + k)) & 1ull) << 5));
            if (c == 63u) {
                if (AXZ_UNLIKELY(esc_p >= esc_only_end)) return false;
                out_p[32u + k] = *esc_p++;
            } else {
                out_p[32u + k] = lut[c];
            }
        }
        nib_p += 32u;
        b4_p  += 8u;
        b5_p  += 8u;
        out_p += 64u;
    }
    if (esc_p != esc_only_end) return false;
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

#if AXZ_ARCH_X86_64

/* AXZ_NIB_BRANCHLESS: escapes are always merged with the vector path whenever a stream has any, instead of
   testing each block of 32 for escapes and patching sparse ones byte by byte. */
#ifdef AXZ_NIB_BRANCHLESS
#define AXZ_NIB_ESC_TEST(m)
#define AXZ_NIB_DENSE(esc, n) (1)
#else
#define AXZ_NIB_ESC_TEST(m) (m) != 0 &&
#define AXZ_NIB_DENSE(esc, n) ((esc) * 4ull >= (uint64_t)(n))
#endif
AXZ_TARGET_AVX2 AXZ_INLINE
bool axz_merge_esc32_avx2(
    __m256i *io_out, __m256i eq_mask, uint32_t m,
    const uint8_t **esc_p_ptr, const uint8_t *esc_only_end
) {
    const uint8_t *ep = *esc_p_ptr;
    uint32_t b0 = m & 0xFFu;
    uint32_t b1 = (m >> 8) & 0xFFu;
    uint32_t b2 = (m >> 16) & 0xFFu;
    uint32_t b3 = m >> 24;
    size_t c0 = (size_t)g_popcnt8[b0];
    size_t c1 = c0 + (size_t)g_popcnt8[b1];
    size_t c2 = c1 + (size_t)g_popcnt8[b2];
    size_t c3 = c2 + (size_t)g_popcnt8[b3];
    if (AXZ_UNLIKELY(c3 > (size_t)(esc_only_end - ep))) return false;

    /* Safe to load 8B at ep+c2 because AXZ_TAIL_PAD=64 guarantees readable slack */
    long long e0 = (long long)axz_load_u64(ep);
    long long e1 = (long long)axz_load_u64(ep + c0);
    long long e2 = (long long)axz_load_u64(ep + c1);
    long long e3 = (long long)axz_load_u64(ep + c2);
    *esc_p_ptr = ep + c3;

    __m256i esc_vec  = _mm256_set_epi64x(e3, e2, e1, e0);
    __m256i shuf_vec = _mm256_set_epi64x(
        (long long)g_expand_shuf_hi[b3], (long long)g_expand_shuf_lo[b2],
        (long long)g_expand_shuf_hi[b1], (long long)g_expand_shuf_lo[b0]);
    __m256i expanded = _mm256_shuffle_epi8(esc_vec, shuf_vec);
    *io_out = _mm256_blendv_epi8(*io_out, expanded, eq_mask);
    return true;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_nib4_decode_avx2(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 32ull + esc_len != (uint64_t)body_len) return false;

    __m256i lut256 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut));
    const uint8_t *nib_p = body + 4u;
    const uint8_t *esc_p = nib_p + sblocks * 32u;
    uint64_t esc_only    = esc_len - tail;
    const uint8_t *esc_only_end = esc_p + esc_only;

    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m256i v15    = _mm256_set1_epi8(15);
    uint8_t *out_p = dst;

    if (esc_only == 0) {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32 = _mm256_loadu_si256((const __m256i *)nib_p);
            nib_p += 32u;
            __m256i n0 = _mm256_and_si256(p32, mask0f);
            __m256i n1 = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
            _mm256_storeu_si256((__m256i *)out_p,        _mm256_shuffle_epi8(lut256, n0));
            _mm256_storeu_si256((__m256i *)(out_p + 32), _mm256_shuffle_epi8(lut256, n1));
            out_p += 64u;
        }
    } else if (AXZ_NIB_DENSE(esc_only, n)) {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32 = _mm256_loadu_si256((const __m256i *)nib_p);
            nib_p += 32u;
            __m256i n0   = _mm256_and_si256(p32, mask0f);
            __m256i n1   = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
            __m256i out0 = _mm256_shuffle_epi8(lut256, n0);
            __m256i out1 = _mm256_shuffle_epi8(lut256, n1);
            __m256i eq0  = _mm256_cmpeq_epi8(n0, v15);
            __m256i eq1  = _mm256_cmpeq_epi8(n1, v15);
            uint32_t m0  = (uint32_t)_mm256_movemask_epi8(eq0);
            uint32_t m1  = (uint32_t)_mm256_movemask_epi8(eq1);
            if (AXZ_NIB_ESC_TEST(m0) AXZ_UNLIKELY(!axz_merge_esc32_avx2(&out0, eq0, m0, &esc_p, esc_only_end))) return false;
            if (AXZ_NIB_ESC_TEST(m1) AXZ_UNLIKELY(!axz_merge_esc32_avx2(&out1, eq1, m1, &esc_p, esc_only_end))) return false;
            _mm256_storeu_si256((__m256i *)out_p,        out0);
            _mm256_storeu_si256((__m256i *)(out_p + 32), out1);
            out_p += 64u;
        }
        if (esc_p != esc_only_end) return false;
    } else {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32 = _mm256_loadu_si256((const __m256i *)nib_p);
            nib_p += 32u;
            __m256i n0 = _mm256_and_si256(p32, mask0f);
            __m256i n1 = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
            _mm256_storeu_si256((__m256i *)out_p,        _mm256_shuffle_epi8(lut256, n0));
            _mm256_storeu_si256((__m256i *)(out_p + 32), _mm256_shuffle_epi8(lut256, n1));
            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(n0, v15));
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(n1, v15));
            uint64_t esc64 = (uint64_t)m0 | ((uint64_t)m1 << 32);
            if (esc64 != 0) {
                if (AXZ_UNLIKELY((size_t)axz_popcnt64(esc64) > (size_t)(esc_only_end - esc_p))) return false;
                while (esc64 != 0) {
                    uint32_t bit = axz_ctz64(esc64);
                    out_p[bit] = *esc_p++;
                    esc64 &= esc64 - 1ull;
                }
            }
            out_p += 64u;
        }
        if (esc_p != esc_only_end) return false;
    }
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_nib5_decode_avx2(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 40ull + esc_len != (uint64_t)body_len) return false;

    __m256i lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut));
    __m256i lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut + 16)));

    const uint8_t *nib_p = body + 4u;
    const uint8_t *hib_p = nib_p + sblocks * 32u;
    const uint8_t *esc_p = hib_p + sblocks * 8u;
    uint64_t esc_only    = esc_len - tail;
    const uint8_t *esc_only_end = esc_p + esc_only;

    __m256i mask0f   = _mm256_set1_epi8(0x0F);
    __m256i v15      = _mm256_set1_epi8(15);
    __m256i byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    __m256i bit_pos  = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);

    uint8_t *out_p = dst;
    if (AXZ_NIB_DENSE(esc_only, n) && esc_only > 0) {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32 = _mm256_loadu_si256((const __m256i *)nib_p);
            nib_p += 32u;
            __m256i hb0 = _mm256_set1_epi32((int)axz_load_u32(hib_p));
            __m256i hb1 = _mm256_set1_epi32((int)axz_load_u32(hib_p + 4u));
            hib_p += 8u;

            __m256i n0   = _mm256_and_si256(p32, mask0f);
            __m256i n1   = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
            __m256i hm0  = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(hb0, byte_sel), bit_pos), bit_pos);
            __m256i hm1  = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(hb1, byte_sel), bit_pos), bit_pos);
            __m256i out0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_lo, n0), _mm256_shuffle_epi8(lut_hi, n0), hm0);
            __m256i out1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_lo, n1), _mm256_shuffle_epi8(lut_hi, n1), hm1);

            __m256i eq0 = _mm256_and_si256(_mm256_cmpeq_epi8(n0, v15), hm0);
            __m256i eq1 = _mm256_and_si256(_mm256_cmpeq_epi8(n1, v15), hm1);
            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(eq0);
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(eq1);
            if (AXZ_NIB_ESC_TEST(m0) AXZ_UNLIKELY(!axz_merge_esc32_avx2(&out0, eq0, m0, &esc_p, esc_only_end))) return false;
            if (AXZ_NIB_ESC_TEST(m1) AXZ_UNLIKELY(!axz_merge_esc32_avx2(&out1, eq1, m1, &esc_p, esc_only_end))) return false;
            _mm256_storeu_si256((__m256i *)out_p,        out0);
            _mm256_storeu_si256((__m256i *)(out_p + 32), out1);
            out_p += 64u;
        }
    } else {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32  = _mm256_loadu_si256((const __m256i *)nib_p);
            nib_p += 32u;
            __m256i hb0  = _mm256_set1_epi32((int)axz_load_u32(hib_p));
            __m256i hb1  = _mm256_set1_epi32((int)axz_load_u32(hib_p + 4u));
            uint64_t hi64 = axz_load_u64(hib_p);
            hib_p += 8u;

            __m256i n0  = _mm256_and_si256(p32, mask0f);
            __m256i n1  = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
            __m256i hm0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(hb0, byte_sel), bit_pos), bit_pos);
            __m256i hm1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(hb1, byte_sel), bit_pos), bit_pos);
            _mm256_storeu_si256((__m256i *)out_p,        _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_lo, n0), _mm256_shuffle_epi8(lut_hi, n0), hm0));
            _mm256_storeu_si256((__m256i *)(out_p + 32), _mm256_blendv_epi8(_mm256_shuffle_epi8(lut_lo, n1), _mm256_shuffle_epi8(lut_hi, n1), hm1));

            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(n0, v15));
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(n1, v15));
            uint64_t esc64 = ((uint64_t)m0 | ((uint64_t)m1 << 32)) & hi64;
            if (esc64 != 0) {
                if (AXZ_UNLIKELY((size_t)axz_popcnt64(esc64) > (size_t)(esc_only_end - esc_p))) return false;
                while (esc64 != 0) {
                    uint32_t bit = axz_ctz64(esc64);
                    out_p[bit] = *esc_p++;
                    esc64 &= esc64 - 1ull;
                }
            }
            out_p += 64u;
        }
    }
    if (esc_p != esc_only_end) return false;
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_nib6_decode_avx2(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 48ull + esc_len != (uint64_t)body_len) return false;

    __m256i lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)lut));
    __m256i lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut + 16)));
    __m256i lut2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut + 32)));
    __m256i lut3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut + 48)));

    const uint8_t *nib_p = body + 4u;
    const uint8_t *b4_p  = nib_p + sblocks * 32u;
    const uint8_t *b5_p  = b4_p + sblocks * 8u;
    const uint8_t *esc_p = b5_p + sblocks * 8u;
    uint64_t esc_only    = esc_len - tail;
    const uint8_t *esc_only_end = esc_p + esc_only;

    __m256i mask0f   = _mm256_set1_epi8(0x0F);
    __m256i v15      = _mm256_set1_epi8(15);
    __m256i byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    __m256i bit_pos  = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);

    uint8_t *out_p = dst;
    if (AXZ_NIB_DENSE(esc_only, n) && esc_only > 0) {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32 = _mm256_loadu_si256((const __m256i *)nib_p); nib_p += 32u;
            __m256i b4_0 = _mm256_set1_epi32((int)axz_load_u32(b4_p));
            __m256i b4_1 = _mm256_set1_epi32((int)axz_load_u32(b4_p + 4u)); b4_p += 8u;
            __m256i b5_0 = _mm256_set1_epi32((int)axz_load_u32(b5_p));
            __m256i b5_1 = _mm256_set1_epi32((int)axz_load_u32(b5_p + 4u)); b5_p += 8u;

            __m256i n0   = _mm256_and_si256(p32, mask0f);
            __m256i n1   = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);

            __m256i m4_0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b4_0, byte_sel), bit_pos), bit_pos);
            __m256i m5_0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b5_0, byte_sel), bit_pos), bit_pos);
            __m256i lo_0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut0, n0), _mm256_shuffle_epi8(lut1, n0), m4_0);
            __m256i hi_0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut2, n0), _mm256_shuffle_epi8(lut3, n0), m4_0);
            __m256i out0 = _mm256_blendv_epi8(lo_0, hi_0, m5_0);

            __m256i m4_1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b4_1, byte_sel), bit_pos), bit_pos);
            __m256i m5_1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b5_1, byte_sel), bit_pos), bit_pos);
            __m256i lo_1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut0, n1), _mm256_shuffle_epi8(lut1, n1), m4_1);
            __m256i hi_1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut2, n1), _mm256_shuffle_epi8(lut3, n1), m4_1);
            __m256i out1 = _mm256_blendv_epi8(lo_1, hi_1, m5_1);

            __m256i eq0 = _mm256_and_si256(_mm256_cmpeq_epi8(n0, v15), _mm256_and_si256(m4_0, m5_0));
            __m256i eq1 = _mm256_and_si256(_mm256_cmpeq_epi8(n1, v15), _mm256_and_si256(m4_1, m5_1));
            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(eq0);
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(eq1);
            if (AXZ_NIB_ESC_TEST(m0) AXZ_UNLIKELY(!axz_merge_esc32_avx2(&out0, eq0, m0, &esc_p, esc_only_end))) return false;
            if (AXZ_NIB_ESC_TEST(m1) AXZ_UNLIKELY(!axz_merge_esc32_avx2(&out1, eq1, m1, &esc_p, esc_only_end))) return false;
            _mm256_storeu_si256((__m256i *)out_p,        out0);
            _mm256_storeu_si256((__m256i *)(out_p + 32), out1);
            out_p += 64u;
        }
    } else {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32  = _mm256_loadu_si256((const __m256i *)nib_p); nib_p += 32u;
            __m256i b4_0 = _mm256_set1_epi32((int)axz_load_u32(b4_p));
            __m256i b4_1 = _mm256_set1_epi32((int)axz_load_u32(b4_p + 4u));
            uint64_t b4_64 = axz_load_u64(b4_p); b4_p += 8u;
            __m256i b5_0 = _mm256_set1_epi32((int)axz_load_u32(b5_p));
            __m256i b5_1 = _mm256_set1_epi32((int)axz_load_u32(b5_p + 4u));
            uint64_t b5_64 = axz_load_u64(b5_p); b5_p += 8u;

            __m256i n0   = _mm256_and_si256(p32, mask0f);
            __m256i n1   = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);

            __m256i m4_0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b4_0, byte_sel), bit_pos), bit_pos);
            __m256i m5_0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b5_0, byte_sel), bit_pos), bit_pos);
            __m256i lo_0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut0, n0), _mm256_shuffle_epi8(lut1, n0), m4_0);
            __m256i hi_0 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut2, n0), _mm256_shuffle_epi8(lut3, n0), m4_0);
            _mm256_storeu_si256((__m256i *)out_p, _mm256_blendv_epi8(lo_0, hi_0, m5_0));

            __m256i m4_1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b4_1, byte_sel), bit_pos), bit_pos);
            __m256i m5_1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(b5_1, byte_sel), bit_pos), bit_pos);
            __m256i lo_1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut0, n1), _mm256_shuffle_epi8(lut1, n1), m4_1);
            __m256i hi_1 = _mm256_blendv_epi8(_mm256_shuffle_epi8(lut2, n1), _mm256_shuffle_epi8(lut3, n1), m4_1);
            _mm256_storeu_si256((__m256i *)(out_p + 32), _mm256_blendv_epi8(lo_1, hi_1, m5_1));

            uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(n0, v15));
            uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(n1, v15));
            uint64_t esc64 = ((uint64_t)m0 | ((uint64_t)m1 << 32)) & b4_64 & b5_64;
            if (esc64 != 0) {
                if (AXZ_UNLIKELY((size_t)axz_popcnt64(esc64) > (size_t)(esc_only_end - esc_p))) return false;
                while (esc64 != 0) {
                    uint32_t bit = axz_ctz64(esc64);
                    out_p[bit] = *esc_p++;
                    esc64 &= esc64 - 1ull;
                }
            }
            out_p += 64u;
        }
    }
    if (esc_p != esc_only_end) return false;
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

/* AVX-512VBMI2 Native 64-Byte Nib4 / Nib5 / Nib6 Decoders (vpermb + vpexpandb) */

AXZ_TARGET_AVX512 AXZ_NOINLINE
static bool axz_nib4_decode_avx512(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 32ull + esc_len != (uint64_t)body_len) return false;

    __m512i lut64 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)lut));
    const uint8_t *nib_p = body + 4u;
    const uint8_t *esc_p = nib_p + sblocks * 32u;
    uint64_t esc_only    = esc_len - tail;
    const uint8_t *esc_only_end = esc_p + esc_only;

    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m512i v15    = _mm512_set1_epi8(15);
    uint8_t *out_p = dst;

    if (esc_only == 0) {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32 = _mm256_loadu_si256((const __m256i *)nib_p); nib_p += 32u;
            __m256i n0  = _mm256_and_si256(p32, mask0f);
            __m256i n1  = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
            __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
            _mm512_storeu_si512((void *)out_p, _mm512_shuffle_epi8(lut64, idx));
            out_p += 64u;
        }
    } else {
        for (uint64_t b = 0; b < sblocks; b++) {
            __m256i p32 = _mm256_loadu_si256((const __m256i *)nib_p); nib_p += 32u;
            __m256i n0  = _mm256_and_si256(p32, mask0f);
            __m256i n1  = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
            __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
            __m512i out = _mm512_shuffle_epi8(lut64, idx);
            __mmask64 em = _mm512_cmpeq_epi8_mask(idx, v15);
            if (em != 0) {
                size_t cnt = (size_t)axz_popcnt64((uint64_t)em);
                if (AXZ_UNLIKELY(cnt > (size_t)(esc_only_end - esc_p))) return false;
                out = _mm512_mask_expandloadu_epi8(out, em, (const void *)esc_p);
                esc_p += cnt;
            }
            _mm512_storeu_si512((void *)out_p, out);
            out_p += 64u;
        }
        if (esc_p != esc_only_end) return false;
    }
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

AXZ_TARGET_AVX512 AXZ_NOINLINE
static bool axz_nib5_decode_avx512(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 40ull + esc_len != (uint64_t)body_len) return false;

    __m512i lut64 = _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i *)lut));
    const uint8_t *nib_p = body + 4u;
    const uint8_t *hib_p = nib_p + sblocks * 32u;
    const uint8_t *esc_p = hib_p + sblocks * 8u;
    uint64_t esc_only    = esc_len - tail;
    const uint8_t *esc_only_end = esc_p + esc_only;

    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m512i v16    = _mm512_set1_epi8(16);
    __m512i v31    = _mm512_set1_epi8(31);
    uint8_t *out_p = dst;

    for (uint64_t b = 0; b < sblocks; b++) {
        __m256i p32  = _mm256_loadu_si256((const __m256i *)nib_p); nib_p += 32u;
        __mmask64 hi = (__mmask64)axz_load_u64(hib_p); hib_p += 8u;
        __m256i n0   = _mm256_and_si256(p32, mask0f);
        __m256i n1   = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
        __m512i idx  = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        idx = _mm512_mask_add_epi8(idx, hi, idx, v16);
        __m512i out  = _mm512_permutexvar_epi8(idx, lut64);
        __mmask64 em = _mm512_cmpeq_epi8_mask(idx, v31);
        if (em != 0) {
            size_t cnt = (size_t)axz_popcnt64((uint64_t)em);
            if (AXZ_UNLIKELY(cnt > (size_t)(esc_only_end - esc_p))) return false;
            out = _mm512_mask_expandloadu_epi8(out, em, (const void *)esc_p);
            esc_p += cnt;
        }
        _mm512_storeu_si512((void *)out_p, out);
        out_p += 64u;
    }
    if (esc_p != esc_only_end) return false;
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

AXZ_TARGET_AVX512 AXZ_NOINLINE
static bool axz_nib6_decode_avx512(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    if (body_len < 4u) return false;
    uint64_t sblocks = (uint64_t)(n >> 6);
    uint64_t tail    = (uint64_t)(n & 63u);
    uint64_t esc_len = (uint64_t)axz_load_u32(body);
    if (esc_len < tail || 4ull + sblocks * 48ull + esc_len != (uint64_t)body_len) return false;

    __m512i lut64 = _mm512_loadu_si512((const void *)lut);
    const uint8_t *nib_p = body + 4u;
    const uint8_t *b4_p  = nib_p + sblocks * 32u;
    const uint8_t *b5_p  = b4_p + sblocks * 8u;
    const uint8_t *esc_p = b5_p + sblocks * 8u;
    uint64_t esc_only    = esc_len - tail;
    const uint8_t *esc_only_end = esc_p + esc_only;

    __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m512i v16    = _mm512_set1_epi8(16);
    __m512i v32    = _mm512_set1_epi8(32);
    __m512i v63    = _mm512_set1_epi8(63);
    uint8_t *out_p = dst;

    for (uint64_t b = 0; b < sblocks; b++) {
        __m256i p32  = _mm256_loadu_si256((const __m256i *)nib_p); nib_p += 32u;
        __mmask64 b4 = (__mmask64)axz_load_u64(b4_p); b4_p += 8u;
        __mmask64 b5 = (__mmask64)axz_load_u64(b5_p); b5_p += 8u;
        __m256i n0   = _mm256_and_si256(p32, mask0f);
        __m256i n1   = _mm256_and_si256(_mm256_srli_epi16(p32, 4), mask0f);
        __m512i idx  = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
        idx = _mm512_mask_add_epi8(idx, b4, idx, v16);
        idx = _mm512_mask_add_epi8(idx, b5, idx, v32);
        __m512i out  = _mm512_permutexvar_epi8(idx, lut64);
        __mmask64 em = _mm512_cmpeq_epi8_mask(idx, v63);
        if (em != 0) {
            size_t cnt = (size_t)axz_popcnt64((uint64_t)em);
            if (AXZ_UNLIKELY(cnt > (size_t)(esc_only_end - esc_p))) return false;
            out = _mm512_mask_expandloadu_epi8(out, em, (const void *)esc_p);
            esc_p += cnt;
        }
        _mm512_storeu_si512((void *)out_p, out);
        out_p += 64u;
    }
    if (esc_p != esc_only_end) return false;
    if (tail > 0) memcpy(out_p, esc_only_end, (size_t)tail);
    return true;
}

#endif /* AXZ_ARCH_X86_64 */

bool axz_nib4_decode(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    axz_init_tables_once();
#if AXZ_ARCH_X86_64
    axz_simd_level_t s = axz_active_simd();
    if (s == AXZ_SIMD_AVX512) return axz_nib4_decode_avx512(lut, body, dst, n, body_len);
    if (s == AXZ_SIMD_AVX2)   return axz_nib4_decode_avx2(lut, body, dst, n, body_len);
#endif
    return axz_nib4_decode_scalar(lut, body, dst, n, body_len);
}

bool axz_nib5_decode(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    axz_init_tables_once();
#if AXZ_ARCH_X86_64
    axz_simd_level_t s = axz_active_simd();
    if (s == AXZ_SIMD_AVX512) return axz_nib5_decode_avx512(lut, body, dst, n, body_len);
    if (s == AXZ_SIMD_AVX2)   return axz_nib5_decode_avx2(lut, body, dst, n, body_len);
#endif
    return axz_nib5_decode_scalar(lut, body, dst, n, body_len);
}

bool axz_nib6_decode(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len) {
    axz_init_tables_once();
#if AXZ_ARCH_X86_64
    axz_simd_level_t s = axz_active_simd();
    if (s == AXZ_SIMD_AVX512) return axz_nib6_decode_avx512(lut, body, dst, n, body_len);
    if (s == AXZ_SIMD_AVX2)   return axz_nib6_decode_avx2(lut, body, dst, n, body_len);
#endif
    return axz_nib6_decode_scalar(lut, body, dst, n, body_len);
}

/* ------------------------------------------------------------------------- */
/* Rep0 Offset Expansion & Off16 Zipper                                      */
/* ------------------------------------------------------------------------- */

static bool axz_rep0_expand_scalar(
    const uint8_t *new_offs, const uint8_t *sp_end,
    const uint8_t *mask_bytes, uint8_t *dst, uint32_t count
) {
    const uint8_t *sp = new_offs;
    uint16_t rep0 = 1u;
    for (uint32_t i = 0; i < count; i++) {
        if ((mask_bytes[i >> 3] >> (i & 7u)) & 1u) {
            if (AXZ_UNLIKELY((size_t)(sp_end - sp) < 2u)) return false;
            rep0 = axz_load_u16(sp);
            sp += 2u;
        }
        axz_store_u16(dst + (size_t)i * 2u, rep0);
    }
    return sp == sp_end;
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_rep0_expand_avx2(
    const uint8_t *new_offs, const uint8_t *sp_end,
    const uint8_t *mask_bytes, uint8_t *dst, uint32_t count
) {
    const uint8_t *sp = new_offs;
    __m256i zero     = _mm256_setzero_si256();
    __m256i bcast_w7 = _mm256_set1_epi16(0x0F0E);
    __m256i carry    = _mm256_set1_epi16(1);

    uint32_t i = 0;
    while (i + 16u <= count && (size_t)(sp_end - sp) >= 32u) {
        uint8_t m0 = mask_bytes[i >> 3];
        uint8_t m1 = mask_bytes[(i >> 3) + 1u];
        __m128i s0 = _mm_loadu_si128((const __m128i *)sp);
        sp += (size_t)g_popcnt8[m0] * 2u;
        __m128i s1 = _mm_loadu_si128((const __m128i *)sp);
        sp += (size_t)g_popcnt8[m1] * 2u;

        __m128i v0 = _mm_shuffle_epi8(s0, _mm_loadu_si128((const __m128i *)g_rep0_exp16_lut[m0]));
        __m128i v1 = _mm_shuffle_epi8(s1, _mm_loadu_si128((const __m128i *)g_rep0_exp16_lut[m1]));
        __m256i v  = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);

        v = _mm256_blendv_epi8(v, _mm256_slli_si256(v, 2), _mm256_cmpeq_epi16(v, zero));
        v = _mm256_blendv_epi8(v, _mm256_slli_si256(v, 4), _mm256_cmpeq_epi16(v, zero));
        v = _mm256_blendv_epi8(v, _mm256_slli_si256(v, 8), _mm256_cmpeq_epi16(v, zero));
        __m256i v_l0     = _mm256_blendv_epi8(v, carry, _mm256_cmpeq_epi16(v, zero));
        __m256i w7       = _mm256_shuffle_epi8(v_l0, bcast_w7);
        __m256i lo_to_hi = _mm256_permute2x128_si256(carry, w7, 0x20);
        v = _mm256_blendv_epi8(v, lo_to_hi, _mm256_cmpeq_epi16(v, zero));
        _mm256_storeu_si256((__m256i *)(dst + (size_t)i * 2u), v);

        __m256i hi7 = _mm256_shuffle_epi8(v, bcast_w7);
        carry = _mm256_permute2x128_si256(hi7, hi7, 0x11);
        i += 16u;
    }

    uint16_t rep0 = (uint16_t)_mm256_cvtsi256_si32(carry);
    while (i < count) {
        if ((mask_bytes[i >> 3] >> (i & 7u)) & 1u) {
            if (AXZ_UNLIKELY((size_t)(sp_end - sp) < 2u)) return false;
            rep0 = axz_load_u16(sp);
            sp += 2u;
        }
        axz_store_u16(dst + (size_t)i * 2u, rep0);
        i++;
    }
    return sp == sp_end;
}
#endif

bool axz_rep0_expand(
    const uint8_t *new_offs, const uint8_t *sp_end,
    const uint8_t *mask_bytes, uint8_t *dst, uint32_t count
) {
    axz_init_tables_once();
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        return axz_rep0_expand_avx2(new_offs, sp_end, mask_bytes, dst, count);
    }
#endif
    return axz_rep0_expand_scalar(new_offs, sp_end, mask_bytes, dst, count);
}

static void axz_zip_off16_scalar(const uint8_t *off_lo, const uint8_t *off_hi, uint8_t *dst16, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        dst16[(size_t)i * 2u + 0u] = off_lo[i];
        dst16[(size_t)i * 2u + 1u] = off_hi[i];
    }
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_zip_off16_avx2(const uint8_t *off_lo, const uint8_t *off_hi, uint8_t *dst16, uint32_t n) {
    size_t i = 0;
    size_t nn = (size_t)n;
    while (i + 32u <= nn) {
        __m256i lo   = _mm256_loadu_si256((const __m256i *)(off_lo + i));
        __m256i hi   = _mm256_loadu_si256((const __m256i *)(off_hi + i));
        __m256i u_lo = _mm256_unpacklo_epi8(lo, hi);
        __m256i u_hi = _mm256_unpackhi_epi8(lo, hi);
        __m256i out0 = _mm256_permute2x128_si256(u_lo, u_hi, 0x20);
        __m256i out1 = _mm256_permute2x128_si256(u_lo, u_hi, 0x31);
        _mm256_storeu_si256((__m256i *)(dst16 + i * 2u),       out0);
        _mm256_storeu_si256((__m256i *)(dst16 + i * 2u + 32u), out1);
        i += 32u;
    }
    while (i < nn) {
        dst16[i * 2u + 0u] = off_lo[i];
        dst16[i * 2u + 1u] = off_hi[i];
        i++;
    }
}
#endif

void axz_zip_off16(const uint8_t *off_lo, const uint8_t *off_hi, uint8_t *dst16, uint32_t n) {
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        axz_zip_off16_avx2(off_lo, off_hi, dst16, n);
        return;
    }
#endif
    axz_zip_off16_scalar(off_lo, off_hi, dst16, n);
}
