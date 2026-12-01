/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * General-purpose lossless reversible pre-filters with runtime-dispatched
 * AVX2 + portable C99 scalar decode kernels.
 */

#include "axz_internal.h"

#if AXZ_ARCH_X86_64
#include <immintrin.h>
#endif

/* ------------------------------------------------------------------------- */
/* ZigZag Helpers (Defined Unsigned Wrapping Arithmetic, Zero UB)            */
/* ------------------------------------------------------------------------- */

AXZ_INLINE uint16_t axz_zz_enc16(uint16_t d) {
    return (uint16_t)((d << 1) ^ (uint16_t)(-(int16_t)(d >> 15)));
}

AXZ_INLINE uint16_t axz_zz_dec16(uint16_t z) {
    return (uint16_t)((z >> 1) ^ (uint16_t)(0u - (z & 1u)));
}

AXZ_INLINE uint32_t axz_zz_enc32(uint32_t d) {
    return (d << 1) ^ (0u - (d >> 31));
}

AXZ_INLINE uint32_t axz_zz_dec32(uint32_t z) {
    return (z >> 1) ^ (0u - (z & 1u));
}

AXZ_INLINE uint64_t axz_zz_enc64(uint64_t d) {
    return (d << 1) ^ (0ull - (d >> 63));
}

AXZ_INLINE uint64_t axz_zz_dec64(uint64_t z) {
    return (z >> 1) ^ (0ull - (z & 1ull));
}

/* ------------------------------------------------------------------------- */
/* 1. Byte-Plane Transposes (2, 4, 8, Arbitrary SoA Stride)                  */
/* ------------------------------------------------------------------------- */

static void axz_planes2_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 2u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint8_t *p0 = dst;
    uint8_t *p1 = dst + n;
    for (size_t i = 0; i < n; i++) {
        p0[i] = src[i * 2u + 0u];
        p1[i] = src[i * 2u + 1u];
    }
    size_t rem = len - n * 2u;
    if (rem > 0) memcpy(p1 + n, src + n * 2u, rem);
}

static void axz_planes2_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 2u;
    if (n == 0) { memcpy(dst, src, len); return; }
    const uint8_t *p0 = src;
    const uint8_t *p1 = src + n;
    axz_zip_off16(p0, p1, dst, (uint32_t)n);
    size_t rem = len - n * 2u;
    if (rem > 0) memcpy(dst + n * 2u, p1 + n, rem);
}

static void axz_planes4_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint8_t *p0 = dst;
    uint8_t *p1 = p0 + n;
    uint8_t *p2 = p1 + n;
    uint8_t *p3 = p2 + n;
    for (size_t i = 0; i < n; i++) {
        size_t off = i * 4u;
        p0[i] = src[off + 0u];
        p1[i] = src[off + 1u];
        p2[i] = src[off + 2u];
        p3[i] = src[off + 3u];
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(p3 + n, src + n * 4u, rem);
}

static void axz_planes4_decode_scalar(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3, uint8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        size_t off = i * 4u;
        dst[off + 0u] = p0[i];
        dst[off + 1u] = p1[i];
        dst[off + 2u] = p2[i];
        dst[off + 3u] = p3[i];
    }
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_planes4_decode_avx2(const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3, uint8_t *dst, size_t n) {
    size_t i = 0;
    while (i + 32u <= n) {
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(p0 + i));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(p1 + i));
        __m256i b2 = _mm256_loadu_si256((const __m256i *)(p2 + i));
        __m256i b3 = _mm256_loadu_si256((const __m256i *)(p3 + i));

        __m256i lo01 = _mm256_unpacklo_epi8(b0, b1);
        __m256i hi01 = _mm256_unpackhi_epi8(b0, b1);
        __m256i lo23 = _mm256_unpacklo_epi8(b2, b3);
        __m256i hi23 = _mm256_unpackhi_epi8(b2, b3);

        __m256i t0 = _mm256_unpacklo_epi16(lo01, lo23);
        __m256i t1 = _mm256_unpackhi_epi16(lo01, lo23);
        __m256i t2 = _mm256_unpacklo_epi16(hi01, hi23);
        __m256i t3 = _mm256_unpackhi_epi16(hi01, hi23);

        size_t off = i * 4u;
        _mm256_storeu_si256((__m256i *)(dst + off +  0u), _mm256_permute2x128_si256(t0, t1, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + off + 32u), _mm256_permute2x128_si256(t2, t3, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + off + 64u), _mm256_permute2x128_si256(t0, t1, 0x31));
        _mm256_storeu_si256((__m256i *)(dst + off + 96u), _mm256_permute2x128_si256(t2, t3, 0x31));
        i += 32u;
    }
    axz_planes4_decode_scalar(p0 + i, p1 + i, p2 + i, p3 + i, dst + i * 4u, n - i);
}
#endif

static void axz_planes4_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    const uint8_t *p0 = src;
    const uint8_t *p1 = p0 + n;
    const uint8_t *p2 = p1 + n;
    const uint8_t *p3 = p2 + n;
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        axz_planes4_decode_avx2(p0, p1, p2, p3, dst, n);
    } else
#endif
    {
        axz_planes4_decode_scalar(p0, p1, p2, p3, dst, n);
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(dst + n * 4u, p3 + n, rem);
}

static void axz_planes8_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 8u;
    if (n == 0) { memcpy(dst, src, len); return; }
    for (size_t i = 0; i < n; i++) {
        size_t off = i * 8u;
        for (size_t k = 0; k < 8u; k++) dst[k * n + i] = src[off + k];
    }
    size_t rem = len - n * 8u;
    if (rem > 0) memcpy(dst + n * 8u, src + n * 8u, rem);
}

static void axz_planes8_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 8u;
    if (n == 0) { memcpy(dst, src, len); return; }
    for (size_t i = 0; i < n; i++) {
        size_t off = i * 8u;
        for (size_t k = 0; k < 8u; k++) dst[off + k] = src[k * n + i];
    }
    size_t rem = len - n * 8u;
    if (rem > 0) memcpy(dst + n * 8u, src + n * 8u, rem);
}

static void axz_soa_encode(const uint8_t *src, uint8_t *dst, size_t len, uint32_t stride) {
    if (stride <= 1u || len < (size_t)stride) { memcpy(dst, src, len); return; }
    size_t st = (size_t)stride;
    size_t count = len / st;
    for (size_t i = 0; i < count; i++) {
        size_t base = i * st;
        for (size_t k = 0; k < st; k++) dst[k * count + i] = src[base + k];
    }
    size_t used = count * st;
    if (used < len) memcpy(dst + used, src + used, len - used);
}

static void axz_soa_decode(const uint8_t *src, uint8_t *dst, size_t len, uint32_t stride) {
    if (stride <= 1u || len < (size_t)stride) { memcpy(dst, src, len); return; }
    size_t st = (size_t)stride;
    size_t count = len / st;
    for (size_t i = 0; i < count; i++) {
        size_t base = i * st;
        for (size_t k = 0; k < st; k++) dst[base + k] = src[k * count + i];
    }
    size_t used = count * st;
    if (used < len) memcpy(dst + used, src + used, len - used);
}

/* ------------------------------------------------------------------------- */
/* 2. ZigZag Delta + Byte-Plane Transforms (U16, U32, U64)                   */
/* ------------------------------------------------------------------------- */

static void axz_delta_u16_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 2u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint8_t *p0 = dst;
    uint8_t *p1 = dst + n;
    uint16_t prev = 0;
    for (size_t i = 0; i < n; i++) {
        uint16_t cur = axz_load_u16(src + i * 2u);
        uint16_t zz  = axz_zz_enc16((uint16_t)(cur - prev));
        prev = cur;
        p0[i] = (uint8_t)zz;
        p1[i] = (uint8_t)(zz >> 8);
    }
    size_t rem = len - n * 2u;
    if (rem > 0) memcpy(p1 + n, src + n * 2u, rem);
}

static void axz_delta_u16_decode_scalar(const uint8_t *p0, const uint8_t *p1, uint8_t *dst, size_t n, uint16_t prev) {
    for (size_t i = 0; i < n; i++) {
        uint16_t zz = (uint16_t)p0[i] | ((uint16_t)p1[i] << 8);
        prev = (uint16_t)(prev + axz_zz_dec16(zz));
        axz_store_u16(dst + i * 2u, prev);
    }
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_INLINE
__m256i axz_zz_prefix_u16_avx2(__m256i z, __m256i *prev_vec, __m256i zero, __m256i ones, __m256i bcast7, __m256i hi_mask) {
    __m256i half = _mm256_srli_epi16(z, 1);
    __m256i mask = _mm256_sub_epi16(zero, _mm256_and_si256(z, ones));
    __m256i d    = _mm256_xor_si256(half, mask);
    __m256i w    = _mm256_add_epi16(d, _mm256_slli_si256(d, 2));
    w = _mm256_add_epi16(w, _mm256_slli_si256(w, 4));
    w = _mm256_add_epi16(w, _mm256_slli_si256(w, 8));
    __m256i lane7   = _mm256_shuffle_epi8(w, bcast7);
    __m256i swapped = _mm256_permute2x128_si256(lane7, lane7, 0x01);
    __m256i tot     = _mm256_add_epi16(lane7, swapped);
    __m256i lo_hi   = _mm256_and_si256(swapped, hi_mask);
    __m256i out     = _mm256_add_epi16(w, _mm256_add_epi16(lo_hi, *prev_vec));
    *prev_vec       = _mm256_add_epi16(*prev_vec, tot);
    return out;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_delta_u16_decode_avx2(const uint8_t *p0, const uint8_t *p1, uint8_t *dst, size_t n) {
    __m256i zero    = _mm256_setzero_si256();
    __m256i ones    = _mm256_set1_epi16(1);
    __m256i bcast7  = _mm256_set1_epi16(0x0F0E);
    __m256i hi_mask = _mm256_set_epi64x(-1, -1, 0, 0);
    __m256i prev_v  = zero;
    size_t i = 0;
    while (i + 32u <= n) {
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(p0 + i));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(p1 + i));
        __m256i lo = _mm256_unpacklo_epi8(b0, b1);
        __m256i hi = _mm256_unpackhi_epi8(b0, b1);
        __m256i o0 = axz_zz_prefix_u16_avx2(_mm256_permute2x128_si256(lo, hi, 0x20), &prev_v, zero, ones, bcast7, hi_mask);
        __m256i o1 = axz_zz_prefix_u16_avx2(_mm256_permute2x128_si256(lo, hi, 0x31), &prev_v, zero, ones, bcast7, hi_mask);
        _mm256_storeu_si256((__m256i *)(dst + i * 2u),       o0);
        _mm256_storeu_si256((__m256i *)(dst + i * 2u + 32u), o1);
        i += 32u;
    }
    uint16_t prev = (uint16_t)_mm256_cvtsi256_si32(prev_v);
    axz_delta_u16_decode_scalar(p0 + i, p1 + i, dst + i * 2u, n - i, prev);
}
#endif

static void axz_delta_u16_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 2u;
    if (n == 0) { memcpy(dst, src, len); return; }
    const uint8_t *p0 = src;
    const uint8_t *p1 = src + n;
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        axz_delta_u16_decode_avx2(p0, p1, dst, n);
    } else
#endif
    {
        axz_delta_u16_decode_scalar(p0, p1, dst, n, 0);
    }
    size_t rem = len - n * 2u;
    if (rem > 0) memcpy(dst + n * 2u, p1 + n, rem);
}

static void axz_delta_u32_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint8_t *p0 = dst;
    uint8_t *p1 = p0 + n;
    uint8_t *p2 = p1 + n;
    uint8_t *p3 = p2 + n;
    uint32_t prev = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t cur = axz_load_u32(src + i * 4u);
        uint32_t zz  = axz_zz_enc32(cur - prev);
        prev = cur;
        p0[i] = (uint8_t)zz;
        p1[i] = (uint8_t)(zz >> 8);
        p2[i] = (uint8_t)(zz >> 16);
        p3[i] = (uint8_t)(zz >> 24);
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(p3 + n, src + n * 4u, rem);
}

static void axz_delta_u32_decode_scalar(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    uint8_t *dst, size_t n, uint32_t prev
) {
    for (size_t i = 0; i < n; i++) {
        uint32_t zz = (uint32_t)p0[i] | ((uint32_t)p1[i] << 8) | ((uint32_t)p2[i] << 16) | ((uint32_t)p3[i] << 24);
        prev += axz_zz_dec32(zz);
        axz_store_u32(dst + i * 4u, prev);
    }
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_INLINE
__m256i axz_zz_prefix_u32_avx2(__m256i z, __m256i *prev_vec, __m256i zero, __m256i ones, __m256i hi_mask) {
    __m256i half = _mm256_srli_epi32(z, 1);
    __m256i mask = _mm256_sub_epi32(zero, _mm256_and_si256(z, ones));
    __m256i d    = _mm256_xor_si256(half, mask);
    __m256i w    = _mm256_add_epi32(d, _mm256_slli_si256(d, 4));
    w = _mm256_add_epi32(w, _mm256_slli_si256(w, 8));
    __m256i lane3   = _mm256_shuffle_epi32(w, 0xFF);
    __m256i swapped = _mm256_permute2x128_si256(lane3, lane3, 0x01);
    __m256i tot     = _mm256_add_epi32(lane3, swapped);
    __m256i lo_hi   = _mm256_and_si256(swapped, hi_mask);
    __m256i out     = _mm256_add_epi32(w, _mm256_add_epi32(lo_hi, *prev_vec));
    *prev_vec       = _mm256_add_epi32(*prev_vec, tot);
    return out;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_delta_u32_decode_avx2(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    uint8_t *dst, size_t n
) {
    __m256i zero    = _mm256_setzero_si256();
    __m256i ones    = _mm256_set1_epi32(1);
    __m256i hi_mask = _mm256_set_epi64x(-1, -1, 0, 0);
    __m256i prev_v  = zero;
    size_t i = 0;
    while (i + 32u <= n) {
        __m256i b0 = _mm256_loadu_si256((const __m256i *)(p0 + i));
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(p1 + i));
        __m256i b2 = _mm256_loadu_si256((const __m256i *)(p2 + i));
        __m256i b3 = _mm256_loadu_si256((const __m256i *)(p3 + i));

        __m256i lo01 = _mm256_unpacklo_epi8(b0, b1);
        __m256i hi01 = _mm256_unpackhi_epi8(b0, b1);
        __m256i lo23 = _mm256_unpacklo_epi8(b2, b3);
        __m256i hi23 = _mm256_unpackhi_epi8(b2, b3);

        __m256i t0 = _mm256_unpacklo_epi16(lo01, lo23);
        __m256i t1 = _mm256_unpackhi_epi16(lo01, lo23);
        __m256i t2 = _mm256_unpacklo_epi16(hi01, hi23);
        __m256i t3 = _mm256_unpackhi_epi16(hi01, hi23);

        __m256i o0 = axz_zz_prefix_u32_avx2(_mm256_permute2x128_si256(t0, t1, 0x20), &prev_v, zero, ones, hi_mask);
        __m256i o1 = axz_zz_prefix_u32_avx2(_mm256_permute2x128_si256(t2, t3, 0x20), &prev_v, zero, ones, hi_mask);
        __m256i o2 = axz_zz_prefix_u32_avx2(_mm256_permute2x128_si256(t0, t1, 0x31), &prev_v, zero, ones, hi_mask);
        __m256i o3 = axz_zz_prefix_u32_avx2(_mm256_permute2x128_si256(t2, t3, 0x31), &prev_v, zero, ones, hi_mask);

        size_t off = i * 4u;
        _mm256_storeu_si256((__m256i *)(dst + off +  0u), o0);
        _mm256_storeu_si256((__m256i *)(dst + off + 32u), o1);
        _mm256_storeu_si256((__m256i *)(dst + off + 64u), o2);
        _mm256_storeu_si256((__m256i *)(dst + off + 96u), o3);
        i += 32u;
    }
    uint32_t prev = (uint32_t)_mm256_cvtsi256_si32(prev_v);
    axz_delta_u32_decode_scalar(p0 + i, p1 + i, p2 + i, p3 + i, dst + i * 4u, n - i, prev);
}
#endif

static void axz_delta_u32_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    const uint8_t *p0 = src;
    const uint8_t *p1 = p0 + n;
    const uint8_t *p2 = p1 + n;
    const uint8_t *p3 = p2 + n;
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        axz_delta_u32_decode_avx2(p0, p1, p2, p3, dst, n);
    } else
#endif
    {
        axz_delta_u32_decode_scalar(p0, p1, p2, p3, dst, n, 0);
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(dst + n * 4u, p3 + n, rem);
}

static void axz_delta_u64_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 8u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint64_t prev = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t cur = axz_load_u64(src + i * 8u);
        uint64_t zz  = axz_zz_enc64(cur - prev);
        prev = cur;
        for (size_t k = 0; k < 8u; k++) dst[k * n + i] = (uint8_t)(zz >> (k * 8u));
    }
    size_t rem = len - n * 8u;
    if (rem > 0) memcpy(dst + n * 8u, src + n * 8u, rem);
}

static void axz_delta_u64_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 8u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint64_t prev = 0;
    for (size_t i = 0; i < n; i++) {
        uint64_t zz = 0;
        for (size_t k = 0; k < 8u; k++) zz |= (uint64_t)src[k * n + i] << (k * 8u);
        prev += axz_zz_dec64(zz);
        axz_store_u64(dst + i * 8u, prev);
    }
    size_t rem = len - n * 8u;
    if (rem > 0) memcpy(dst + n * 8u, src + n * 8u, rem);
}

/* ------------------------------------------------------------------------- */
/* 3. Float4 XOR + 4-Plane Transform                                         */
/* ------------------------------------------------------------------------- */

static void axz_float4_xor_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint8_t *p0 = dst;
    uint8_t *p1 = p0 + n;
    uint8_t *p2 = p1 + n;
    uint8_t *p3 = p2 + n;
    uint32_t prev = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t cur = axz_load_u32(src + i * 4u);
        uint32_t x   = cur ^ prev;
        prev = cur;
        p0[i] = (uint8_t)x;
        p1[i] = (uint8_t)(x >> 8);
        p2[i] = (uint8_t)(x >> 16);
        p3[i] = (uint8_t)(x >> 24);
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(p3 + n, src + n * 4u, rem);
}

static void axz_float4_xor_decode_scalar(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    uint8_t *dst, size_t n, uint32_t prev
) {
    for (size_t i = 0; i < n; i++) {
        uint32_t x = (uint32_t)p0[i] | ((uint32_t)p1[i] << 8) | ((uint32_t)p2[i] << 16) | ((uint32_t)p3[i] << 24);
        prev ^= x;
        axz_store_u32(dst + i * 4u, prev);
    }
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_INLINE
__m256i axz_prefix_xor_u8x32_avx2(__m256i v, __m256i *carry, __m256i bcast15, __m256i hi_mask) {
    v = _mm256_xor_si256(v, _mm256_slli_si256(v, 1));
    v = _mm256_xor_si256(v, _mm256_slli_si256(v, 2));
    v = _mm256_xor_si256(v, _mm256_slli_si256(v, 4));
    v = _mm256_xor_si256(v, _mm256_slli_si256(v, 8));
    __m256i lane15  = _mm256_shuffle_epi8(v, bcast15);
    __m256i swapped = _mm256_permute2x128_si256(lane15, lane15, 0x01);
    __m256i tot     = _mm256_xor_si256(lane15, swapped);
    __m256i lo_hi   = _mm256_and_si256(swapped, hi_mask);
    __m256i out     = _mm256_xor_si256(v, _mm256_xor_si256(lo_hi, *carry));
    *carry          = _mm256_xor_si256(*carry, tot);
    return out;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_float4_xor_decode_avx2(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    uint8_t *dst, size_t n
) {
    __m256i zero    = _mm256_setzero_si256();
    __m256i bcast15 = _mm256_set1_epi8(15);
    __m256i hi_mask = _mm256_set_epi64x(-1, -1, 0, 0);
    __m256i c0 = zero, c1 = zero, c2 = zero, c3 = zero;
    size_t i = 0;
    while (i + 32u <= n) {
        __m256i d0 = axz_prefix_xor_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p0 + i)), &c0, bcast15, hi_mask);
        __m256i d1 = axz_prefix_xor_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p1 + i)), &c1, bcast15, hi_mask);
        __m256i d2 = axz_prefix_xor_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p2 + i)), &c2, bcast15, hi_mask);
        __m256i d3 = axz_prefix_xor_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p3 + i)), &c3, bcast15, hi_mask);

        __m256i lo01 = _mm256_unpacklo_epi8(d0, d1);
        __m256i hi01 = _mm256_unpackhi_epi8(d0, d1);
        __m256i lo23 = _mm256_unpacklo_epi8(d2, d3);
        __m256i hi23 = _mm256_unpackhi_epi8(d2, d3);

        __m256i t0 = _mm256_unpacklo_epi16(lo01, lo23);
        __m256i t1 = _mm256_unpackhi_epi16(lo01, lo23);
        __m256i t2 = _mm256_unpacklo_epi16(hi01, hi23);
        __m256i t3 = _mm256_unpackhi_epi16(hi01, hi23);

        size_t off = i * 4u;
        _mm256_storeu_si256((__m256i *)(dst + off +  0u), _mm256_permute2x128_si256(t0, t1, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + off + 32u), _mm256_permute2x128_si256(t2, t3, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + off + 64u), _mm256_permute2x128_si256(t0, t1, 0x31));
        _mm256_storeu_si256((__m256i *)(dst + off + 96u), _mm256_permute2x128_si256(t2, t3, 0x31));
        i += 32u;
    }
    uint32_t prev =
        ((uint32_t)(uint8_t)_mm256_cvtsi256_si32(c0)) |
        ((uint32_t)(uint8_t)_mm256_cvtsi256_si32(c1) << 8) |
        ((uint32_t)(uint8_t)_mm256_cvtsi256_si32(c2) << 16) |
        ((uint32_t)(uint8_t)_mm256_cvtsi256_si32(c3) << 24);
    axz_float4_xor_decode_scalar(p0 + i, p1 + i, p2 + i, p3 + i, dst + i * 4u, n - i, prev);
}
#endif

static void axz_float4_xor_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    const uint8_t *p0 = src;
    const uint8_t *p1 = p0 + n;
    const uint8_t *p2 = p1 + n;
    const uint8_t *p3 = p2 + n;
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        axz_float4_xor_decode_avx2(p0, p1, p2, p3, dst, n);
    } else
#endif
    {
        axz_float4_xor_decode_scalar(p0, p1, p2, p3, dst, n, 0);
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(dst + n * 4u, p3 + n, rem);
}

/* ------------------------------------------------------------------------- */
/* 4. RGBA8 Horizontal Delta + Sub-Green + 4-Plane                           */
/* ------------------------------------------------------------------------- */

static void axz_rgba8_encode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    uint8_t *p0 = dst;
    uint8_t *p1 = p0 + n;
    uint8_t *p2 = p1 + n;
    uint8_t *p3 = p2 + n;
    uint8_t prev_rg = 0, prev_g = 0, prev_bg = 0, prev_a = 0xFFu;
    for (size_t i = 0; i < n; i++) {
        size_t off = i * 4u;
        uint8_t r = src[off + 0u], g = src[off + 1u], b = src[off + 2u], a = src[off + 3u];
        uint8_t rg = (uint8_t)(r - g);
        uint8_t bg = (uint8_t)(b - g);
        p0[i] = (uint8_t)(rg - prev_rg);
        p1[i] = (uint8_t)(g  - prev_g);
        p2[i] = (uint8_t)(bg - prev_bg);
        p3[i] = (uint8_t)(a  - prev_a);
        prev_rg = rg; prev_g = g; prev_bg = bg; prev_a = a;
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(p3 + n, src + n * 4u, rem);
}

static void axz_rgba8_decode_scalar(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    uint8_t *dst, size_t n, uint8_t rg, uint8_t g, uint8_t bg, uint8_t a
) {
    for (size_t i = 0; i < n; i++) {
        rg = (uint8_t)(rg + p0[i]);
        g  = (uint8_t)(g  + p1[i]);
        bg = (uint8_t)(bg + p2[i]);
        a  = (uint8_t)(a  + p3[i]);
        size_t off = i * 4u;
        dst[off + 0u] = (uint8_t)(rg + g);
        dst[off + 1u] = g;
        dst[off + 2u] = (uint8_t)(bg + g);
        dst[off + 3u] = a;
    }
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_INLINE
__m256i axz_prefix_sum_u8x32_avx2(__m256i v, __m256i *carry, __m256i bcast15, __m256i hi_mask) {
    v = _mm256_add_epi8(v, _mm256_slli_si256(v, 1));
    v = _mm256_add_epi8(v, _mm256_slli_si256(v, 2));
    v = _mm256_add_epi8(v, _mm256_slli_si256(v, 4));
    v = _mm256_add_epi8(v, _mm256_slli_si256(v, 8));
    __m256i lane15  = _mm256_shuffle_epi8(v, bcast15);
    __m256i swapped = _mm256_permute2x128_si256(lane15, lane15, 0x01);
    __m256i tot     = _mm256_add_epi8(lane15, swapped);
    __m256i lo_hi   = _mm256_and_si256(swapped, hi_mask);
    __m256i out     = _mm256_add_epi8(v, _mm256_add_epi8(lo_hi, *carry));
    *carry          = _mm256_add_epi8(*carry, tot);
    return out;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_rgba8_decode_avx2(
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3,
    uint8_t *dst, size_t n
) {
    __m256i bcast15 = _mm256_set1_epi8(15);
    __m256i hi_mask = _mm256_set_epi64x(-1, -1, 0, 0);
    __m256i c_rg = _mm256_setzero_si256();
    __m256i c_g  = _mm256_setzero_si256();
    __m256i c_bg = _mm256_setzero_si256();
    __m256i c_a  = _mm256_set1_epi8(-1);
    size_t i = 0;
    while (i + 32u <= n) {
        __m256i rg = axz_prefix_sum_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p0 + i)), &c_rg, bcast15, hi_mask);
        __m256i g  = axz_prefix_sum_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p1 + i)), &c_g,  bcast15, hi_mask);
        __m256i bg = axz_prefix_sum_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p2 + i)), &c_bg, bcast15, hi_mask);
        __m256i a  = axz_prefix_sum_u8x32_avx2(_mm256_loadu_si256((const __m256i *)(p3 + i)), &c_a,  bcast15, hi_mask);

        __m256i r     = _mm256_add_epi8(rg, g);
        __m256i b     = _mm256_add_epi8(bg, g);
        __m256i lo_rg = _mm256_unpacklo_epi8(r, g);
        __m256i hi_rg = _mm256_unpackhi_epi8(r, g);
        __m256i lo_ba = _mm256_unpacklo_epi8(b, a);
        __m256i hi_ba = _mm256_unpackhi_epi8(b, a);

        __m256i t0 = _mm256_unpacklo_epi16(lo_rg, lo_ba);
        __m256i t1 = _mm256_unpackhi_epi16(lo_rg, lo_ba);
        __m256i t2 = _mm256_unpacklo_epi16(hi_rg, hi_ba);
        __m256i t3 = _mm256_unpackhi_epi16(hi_rg, hi_ba);

        size_t off = i * 4u;
        _mm256_storeu_si256((__m256i *)(dst + off +  0u), _mm256_permute2x128_si256(t0, t1, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + off + 32u), _mm256_permute2x128_si256(t2, t3, 0x20));
        _mm256_storeu_si256((__m256i *)(dst + off + 64u), _mm256_permute2x128_si256(t0, t1, 0x31));
        _mm256_storeu_si256((__m256i *)(dst + off + 96u), _mm256_permute2x128_si256(t2, t3, 0x31));
        i += 32u;
    }
    axz_rgba8_decode_scalar(
        p0 + i, p1 + i, p2 + i, p3 + i, dst + i * 4u, n - i,
        (uint8_t)_mm256_cvtsi256_si32(c_rg), (uint8_t)_mm256_cvtsi256_si32(c_g),
        (uint8_t)_mm256_cvtsi256_si32(c_bg), (uint8_t)_mm256_cvtsi256_si32(c_a));
}
#endif

static void axz_rgba8_decode(const uint8_t *src, uint8_t *dst, size_t len) {
    size_t n = len / 4u;
    if (n == 0) { memcpy(dst, src, len); return; }
    const uint8_t *p0 = src;
    const uint8_t *p1 = p0 + n;
    const uint8_t *p2 = p1 + n;
    const uint8_t *p3 = p2 + n;
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        axz_rgba8_decode_avx2(p0, p1, p2, p3, dst, n);
    } else
#endif
    {
        axz_rgba8_decode_scalar(p0, p1, p2, p3, dst, n, 0, 0, 0, 0xFFu);
    }
    size_t rem = len - n * 4u;
    if (rem > 0) memcpy(dst + n * 4u, p3 + n, rem);
}

/* ------------------------------------------------------------------------- */
/* 5. Bijective x86-64 E8 CALL rel32 <-> abs32 Filter (AVX2 + scalar)        */
/* ------------------------------------------------------------------------- */

static void axz_x86_branch_encode_inplace(uint8_t *buf, size_t len, uint32_t base_addr) {
    if (len < 5u) return;
    size_t i = 0;
    while (i + 5u <= len) {
        if (buf[i] == 0xE8u) {
            uint32_t rel = axz_load_u32(buf + i + 1u);
            axz_store_u32(buf + i + 1u, rel + base_addr + (uint32_t)(i + 5u));
            i += 5u;
        } else {
            i++;
        }
    }
}

static void axz_x86_branch_decode_scalar(uint8_t *buf, size_t len, uint32_t base_addr) {
    if (len < 5u) return;
    size_t i = 0;
    while (i + 5u <= len) {
        if (buf[i] == 0xE8u) {
            uint32_t abs_v = axz_load_u32(buf + i + 1u);
            axz_store_u32(buf + i + 1u, abs_v - (base_addr + (uint32_t)(i + 5u)));
            i += 5u;
        } else {
            i++;
        }
    }
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_x86_branch_decode_avx2(uint8_t *buf, size_t len, uint32_t base_addr) {
    if (len < 5u) return;
    __m256i v_e8 = _mm256_set1_epi8((char)0xE8u);
    size_t i = 0;
    size_t limit = len - 5u;
    while (i + 64u <= limit) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(buf + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(buf + i + 32u));
        uint32_t m0 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_e8));
        uint32_t m1 = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_e8));
        uint64_t m  = (uint64_t)m0 | ((uint64_t)m1 << 32);
        if (m == 0) {
            i += 64u;
            continue;
        }
        uint64_t ov = m & ((m << 1) | (m << 2) | (m << 3) | (m << 4));
        if (AXZ_LIKELY((ov | (m >> 59)) == 0)) {
            while (m != 0) {
                uint32_t tz = axz_ctz64(m);
                m &= m - 1ull;
                size_t pos = i + (size_t)tz;
                uint32_t abs_v = axz_load_u32(buf + pos + 1u);
                axz_store_u32(buf + pos + 1u, abs_v - (base_addr + (uint32_t)(pos + 5u)));
            }
            i += 64u;
            continue;
        }
        size_t block_end = i + 64u;
        while (i < block_end && i + 5u <= len) {
            if (buf[i] == 0xE8u) {
                uint32_t abs_v = axz_load_u32(buf + i + 1u);
                axz_store_u32(buf + i + 1u, abs_v - (base_addr + (uint32_t)(i + 5u)));
                i += 5u;
            } else {
                i++;
            }
        }
    }
    while (i + 5u <= len) {
        if (buf[i] == 0xE8u) {
            uint32_t abs_v = axz_load_u32(buf + i + 1u);
            axz_store_u32(buf + i + 1u, abs_v - (base_addr + (uint32_t)(i + 5u)));
            i += 5u;
        } else {
            i++;
        }
    }
}
#endif

static void axz_x86_branch_decode_inplace(uint8_t *buf, size_t len, uint32_t base_addr) {
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        axz_x86_branch_decode_avx2(buf, len, base_addr);
        return;
    }
#endif
    axz_x86_branch_decode_scalar(buf, len, base_addr);
}

/* ------------------------------------------------------------------------- */
/* Public Transform Dispatchers                                              */
/* ------------------------------------------------------------------------- */

void axz_transform_encode(
    axz_transform_t transform,
    const uint8_t  *src,
    uint8_t        *dst,
    size_t          len,
    uint32_t        stride,
    uint32_t        base_addr
) {
    if (len == 0 || !src || !dst) return;
    switch (transform) {
    case AXZ_TRANSFORM_NONE:
        if (dst != src) memcpy(dst, src, len);
        break;
    case AXZ_TRANSFORM_PLANES_2:
        axz_planes2_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_PLANES_4:
        axz_planes4_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_PLANES_8:
        axz_planes8_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_DELTA_U16:
        axz_delta_u16_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_DELTA_U32:
        axz_delta_u32_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_DELTA_U64:
        axz_delta_u64_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_FLOAT4_XOR:
        axz_float4_xor_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_RGBA8:
        axz_rgba8_encode(src, dst, len);
        break;
    case AXZ_TRANSFORM_X86_BRANCH:
        if (dst != src) memcpy(dst, src, len);
        axz_x86_branch_encode_inplace(dst, len, base_addr);
        break;
    case AXZ_TRANSFORM_SOA:
        axz_soa_encode(src, dst, len, stride);
        break;
    default:
        if (dst != src) memcpy(dst, src, len);
        break;
    }
}

void axz_transform_decode(
    axz_transform_t transform,
    const uint8_t  *src,
    uint8_t        *dst,
    size_t          len,
    uint32_t        stride,
    uint32_t        base_addr
) {
    if (len == 0 || !src || !dst) return;
    switch (transform) {
    case AXZ_TRANSFORM_NONE:
        if (dst != src) memcpy(dst, src, len);
        break;
    case AXZ_TRANSFORM_PLANES_2:
        axz_planes2_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_PLANES_4:
        axz_planes4_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_PLANES_8:
        axz_planes8_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_DELTA_U16:
        axz_delta_u16_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_DELTA_U32:
        axz_delta_u32_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_DELTA_U64:
        axz_delta_u64_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_FLOAT4_XOR:
        axz_float4_xor_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_RGBA8:
        axz_rgba8_decode(src, dst, len);
        break;
    case AXZ_TRANSFORM_X86_BRANCH:
        if (dst != src) memcpy(dst, src, len);
        axz_x86_branch_decode_inplace(dst, len, base_addr);
        break;
    case AXZ_TRANSFORM_SOA:
        axz_soa_decode(src, dst, len, stride);
        break;
    default:
        if (dst != src) memcpy(dst, src, len);
        break;
    }
}
