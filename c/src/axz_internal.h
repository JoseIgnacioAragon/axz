/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * Internal wire format structures, portable primitives, scratch layout,
 * and SIMD dispatch declarations for AXZ.
 */

#ifndef AXZ_INTERNAL_H
#define AXZ_INTERNAL_H

#include "axz.h"
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#define AXZ_ARCH_X86_64 1
#else
#define AXZ_ARCH_X86_64 0
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define AXZ_INLINE          static __forceinline
#define AXZ_NOINLINE        __declspec(noinline)
#define AXZ_LIKELY(x)       (x)
#define AXZ_UNLIKELY(x)     (x)
#define AXZ_PACKED
#define AXZ_PACK_BEGIN      __pragma(pack(push, 1))
#define AXZ_PACK_END        __pragma(pack(pop))
#define AXZ_ALIGNED(n)      __declspec(align(n))
#define AXZ_TARGET_AVX2
#define AXZ_TARGET_AVX512
#elif defined(__GNUC__) || defined(__clang__)
#define AXZ_INLINE          static inline __attribute__((always_inline))
#define AXZ_NOINLINE        __attribute__((noinline))
#define AXZ_LIKELY(x)       __builtin_expect(!!(x), 1)
#define AXZ_UNLIKELY(x)     __builtin_expect(!!(x), 0)
#define AXZ_PACKED          __attribute__((packed))
#define AXZ_PACK_BEGIN
#define AXZ_PACK_END
#define AXZ_ALIGNED(n)      __attribute__((aligned(n)))
#if AXZ_ARCH_X86_64
#define AXZ_TARGET_AVX2     __attribute__((target("avx,avx2,ssse3,bmi,bmi2")))
#define AXZ_TARGET_AVX512   __attribute__((target("avx,avx2,ssse3,bmi,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512vpopcntdq")))
#else
#define AXZ_TARGET_AVX2
#define AXZ_TARGET_AVX512
#endif
#else
#define AXZ_INLINE          static inline
#define AXZ_NOINLINE
#define AXZ_LIKELY(x)       (x)
#define AXZ_UNLIKELY(x)     (x)
#define AXZ_PACKED
#define AXZ_PACK_BEGIN
#define AXZ_PACK_END
#define AXZ_ALIGNED(n)
#define AXZ_TARGET_AVX2
#define AXZ_TARGET_AVX512
#endif

/* Portable 32-bit atomics (C11 <stdatomic.h> on GCC/Clang, Interlocked on MSVC) */
#if defined(_MSC_VER) && !defined(__clang__)
typedef volatile long axz_atomic_i32_t;
AXZ_INLINE int axz_atomic_load_acq(axz_atomic_i32_t *a) {
    long v = *a;
    _ReadWriteBarrier();
    return (int)v;
}
AXZ_INLINE int axz_atomic_load_rlx(axz_atomic_i32_t *a) {
    return (int)(*a);
}
AXZ_INLINE void axz_atomic_store_rel(axz_atomic_i32_t *a, int v) {
    _ReadWriteBarrier();
    _InterlockedExchange(a, (long)v);
}
AXZ_INLINE void axz_atomic_store_rlx(axz_atomic_i32_t *a, int v) {
    _InterlockedExchange(a, (long)v);
}
AXZ_INLINE bool axz_atomic_cas_strong(axz_atomic_i32_t *a, int *expected, int desired) {
    long exp = (long)(*expected);
    long prev = _InterlockedCompareExchange(a, (long)desired, exp);
    if (prev == exp) return true;
    *expected = (int)prev;
    return false;
}
#else
#include <stdatomic.h>
typedef _Atomic int axz_atomic_i32_t;
AXZ_INLINE int axz_atomic_load_acq(axz_atomic_i32_t *a) {
    return atomic_load_explicit(a, memory_order_acquire);
}
AXZ_INLINE int axz_atomic_load_rlx(axz_atomic_i32_t *a) {
    return atomic_load_explicit(a, memory_order_relaxed);
}
AXZ_INLINE void axz_atomic_store_rel(axz_atomic_i32_t *a, int v) {
    atomic_store_explicit(a, v, memory_order_release);
}
AXZ_INLINE void axz_atomic_store_rlx(axz_atomic_i32_t *a, int v) {
    atomic_store_explicit(a, v, memory_order_relaxed);
}
AXZ_INLINE bool axz_atomic_cas_strong(axz_atomic_i32_t *a, int *expected, int desired) {
    return atomic_compare_exchange_strong_explicit(
        a, expected, desired, memory_order_acq_rel, memory_order_acquire);
}
#endif

/* Wire Magic & Core Constants */
#define AXZ_MAGIC                0x315A5841u /* "AXZ1" */
#define AXZ_PACKET_MAGIC         0x5041u     /* "AP"   */
#define AXZ_DICT_MAGIC           0x445A5841u /* "AXZD" */
#define AXZ_DICT_VERSION         1u

#define AXZ_CACHE_LINE           64u
#define AXZ_MIN_REMAIN           16u
#define AXZ_TURBO_MIN_MATCH      6u
#define AXZ_TURBO_HASH_BITS      14u
#define AXZ_TURBO_HASH_SIZE      (1u << AXZ_TURBO_HASH_BITS)
#ifdef AXZ_EXP_WINDOW
/* Low distance bits kept in the 16-bit code of a mid or far distance. The two top code ranges of
   (1 << AXZ_FAR_SHIFT) values each mark far (+2 bytes) and mid (+1 byte) distances. */
#ifndef AXZ_FAR_SHIFT
#define AXZ_FAR_SHIFT            11u
#endif
#define AXZ_FAR_MASK             ((1u << AXZ_FAR_SHIFT) - 1u)
#define AXZ_PEAK_NEAR_LIMIT      (0x10000u - (1u << AXZ_FAR_SHIFT))
#define AXZ_WINDOW_MAX           (2u * AXZ_CHUNK_SIZE)
#else
#define AXZ_PEAK_NEAR_LIMIT      0xFC00u     /* 64,512 direct u16 offsets */
#define AXZ_FAR_MASK             0x03FFu
#define AXZ_FAR_SHIFT            10u
#define AXZ_WINDOW_MAX           AXZ_CHUNK_SIZE
#endif
extern _Thread_local uint32_t axz_exp_hist;
extern _Thread_local uint32_t axz_exp_strip_off;   /* bytes of this strip before the current chunk */
extern _Thread_local bool     axz_exp_ld_ok;       /* the strip is contiguous in memory behind the chunk */
extern _Thread_local uint32_t axz_exp_strip_len;   /* raw bytes in this strip */
extern _Thread_local bool     axz_exp_ld_reset;    /* set at the start of a strip: its long-distance table is stale */
/* Largest long-distance table, as log2 of its entry count. The table is sized to the strip up to this. */
#ifndef AXZ_LD_BITS
#define AXZ_LD_BITS 22u
#endif
#define AXZ_PEAK_HASH_BITS       14u
#define AXZ_PEAK_HASH_SIZE       (1u << AXZ_PEAK_HASH_BITS)
#define AXZ_PEAK_POS_MASK        0x3FFFFu    /* 18 bits = 0..262,143 */
#define AXZ_HC_HASH_BITS         16u
#define AXZ_HC_HASH_SIZE         (1u << AXZ_HC_HASH_BITS)

#define AXZ_MASK4                0x00000000FFFFFFFFull
#define AXZ_MASK5                0x000000FFFFFFFFFFull
#define AXZ_MASK6                0x0000FFFFFFFFFFFFull
#define AXZ_MASK8                0xFFFFFFFFFFFFFFFFull

/* Archive Header Flags (bits 0..7 of flags) */
#define AXZ_HDR_FLAG_STRIDED         (1u << 0)
#define AXZ_HDR_FLAG_HAS_DICT        (1u << 1)
#define AXZ_HDR_FLAG_HAS_META        (1u << 2)
#define AXZ_HDR_FLAG_HAS_CHECKSUM    (1u << 3)
#define AXZ_HDR_FLAG_PER_CHUNK_XFORM (1u << 4)

/* Packet Header Flags */
#define AXZ_PKT_FLAG_HAS_DICT        (1u << 0)
#define AXZ_PKT_FLAG_HAS_CHECKSUM    (1u << 5)

/* Peak Chunk Flags */
#define AXZ_PEAK_FLAG_COLD_EXT       (1u << 0)
#define AXZ_PEAK_FLAG_STATIC_DICT    (1u << 1)
#define AXZ_PEAK_FLAG_TOK_STATIC_LUT (1u << 2)
#define AXZ_PEAK_FLAG_LIT_STATIC_LUT (1u << 3)
#define AXZ_PEAK_FLAG_MIN_DIST32    (1u << 6)   /* every match distance in the chunk is >= 32 */
#define AXZ_PEAK_FLAG_BIGFAR        (1u << 7)   /* three distance classes: near, mid (+1 byte), far (+2 bytes) */
#define AXZ_BIGFAR_NEAR_LIMIT        (0x10000u - (2u << AXZ_FAR_SHIFT))   /* codes below this are direct distances in a BIGFAR chunk */
#define AXZ_PEAK_MIN_MATCH_SHIFT     4u
#define AXZ_PEAK_MIN_MATCH_MASK      0x30u

typedef enum axz_chunk_mode {
    AXZ_CHUNK_RAW        = 1,
    AXZ_CHUNK_ZERO       = 2,
    AXZ_CHUNK_TURBO      = 5,
    AXZ_CHUNK_PEAK       = 7,
    AXZ_CHUNK_PEAK_SMALL = 8,
    AXZ_CHUNK_PEAK_TINY  = 9,
} axz_chunk_mode_t;

typedef enum axz_stream_mode {
    AXZ_STREAM_RAW  = 0,
    AXZ_STREAM_NIB4 = 1,
    AXZ_STREAM_NIB5 = 2,
    AXZ_STREAM_NIB6 = 3,
    AXZ_STREAM_REP0 = 4,
    AXZ_STREAM_REP0N = 5,   /* REP0 with new distances under 256 stored in one byte */
} axz_stream_mode_t;

/* 48-byte AXZ Archive Header */
typedef struct axz_wire_header {
    uint32_t magic;
    uint32_t flags;
    uint64_t raw_size;
    uint32_t chunk_size;
    uint32_t chunk_count;
    uint32_t strip_count;
    uint32_t transform_stride;
    uint64_t dict_id;
    uint64_t user_meta;
} axz_wire_header_t;

/* 24-byte Strip Descriptor */
typedef struct axz_strip_desc {
    uint64_t strip_offset;
    uint32_t strip_size;
    uint32_t chunk_count;
    uint32_t strip_crc;
    uint32_t hdr_dir_crc;
} axz_strip_desc_t;

/* 12-byte Per-Chunk Entry inside a Strip */
typedef struct axz_local_entry {
    uint32_t payload_offset;
    uint32_t comp_and_mode;
    uint32_t raw_size;
} axz_local_entry_t;

/* 8-byte Micro-Packet Header */
AXZ_PACK_BEGIN
typedef struct AXZ_PACKED axz_packet_header {
    uint16_t magic;
    uint8_t  flags;
    uint8_t  mode;
    uint32_t raw_size;
} axz_packet_header_t;
AXZ_PACK_END

/* 32-byte Peak Chunk Header */
typedef struct axz_peak_header {
    uint32_t tok_raw_len;
    uint32_t tok_comp_len;
    uint32_t off_hi_comp;
    uint32_t lit_raw_len;
    uint32_t lit_comp_len;
    uint32_t ext_l_len;
    uint32_t ext_m_len;
    uint8_t  tok_mode;
    uint8_t  off_hi_mode;
    uint8_t  lit_mode;
    uint8_t  flags;
} axz_peak_header_t;

/* 18-byte Compact Peak Header (all lengths <= 65535) */
AXZ_PACK_BEGIN
typedef struct AXZ_PACKED axz_peak_small_header {
    uint16_t tok_raw_len;
    uint16_t tok_comp_len;
    uint16_t off_hi_comp;
    uint16_t lit_raw_len;
    uint16_t lit_comp_len;
    uint16_t ext_l_len;
    uint16_t ext_m_len;
    uint8_t  tok_mode;
    uint8_t  off_hi_mode;
    uint8_t  lit_mode;
    uint8_t  flags;
} axz_peak_small_header_t;
AXZ_PACK_END

/* 7-byte Tiny Peak Header (all streams Raw, ext <= 255) */
AXZ_PACK_BEGIN
typedef struct AXZ_PACKED axz_peak_tiny_header {
    uint16_t tok_raw_len;
    uint16_t lit_raw_len;
    uint8_t  ext_l_len;
    uint8_t  ext_m_len;
    uint8_t  flags;
} axz_peak_tiny_header_t;
AXZ_PACK_END

/* 20-byte Turbo Chunk Header */
typedef struct axz_turbo_header {
    uint32_t tokens_len;
    uint32_t offsets_len;
    uint32_t literals_len;
    uint32_t ext_l_len;
    uint32_t ext_m_len;
} axz_turbo_header_t;

/* 32-byte .axzdict File Header */
typedef struct axz_dict_file_header {
    uint32_t magic;
    uint32_t version;
    uint64_t id;
    uint32_t dict_len;
    uint32_t anchor_count;
    uint32_t flags;
    uint32_t checksum;
} axz_dict_file_header_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(axz_wire_header_t) == 48, "axz_wire_header_t must be 48 bytes");
_Static_assert(sizeof(axz_strip_desc_t) == 24, "axz_strip_desc_t must be 24 bytes");
_Static_assert(sizeof(axz_local_entry_t) == 12, "axz_local_entry_t must be 12 bytes");
_Static_assert(sizeof(axz_packet_header_t) == 8, "axz_packet_header_t must be 8 bytes");
_Static_assert(sizeof(axz_peak_header_t) == 32, "axz_peak_header_t must be 32 bytes");
_Static_assert(sizeof(axz_peak_small_header_t) == 18, "axz_peak_small_header_t must be 18 bytes");
_Static_assert(sizeof(axz_peak_tiny_header_t) == 7, "axz_peak_tiny_header_t must be 7 bytes");
_Static_assert(sizeof(axz_turbo_header_t) == 20, "axz_turbo_header_t must be 20 bytes");
_Static_assert(sizeof(axz_dict_file_header_t) == 32, "axz_dict_file_header_t must be 32 bytes");
#endif

/* ------------------------------------------------------------------------- */
/* Portable Unaligned Little-Endian Load/Store & Bit Helpers                 */
/* ------------------------------------------------------------------------- */

AXZ_INLINE uint16_t axz_load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

AXZ_INLINE void axz_store_u16(uint8_t *p, uint16_t v) {
    memcpy(p, &v, sizeof(v));
}

AXZ_INLINE uint32_t axz_load_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

AXZ_INLINE void axz_store_u32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, sizeof(v));
}

AXZ_INLINE uint64_t axz_load_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

AXZ_INLINE void axz_store_u64(uint8_t *p, uint64_t v) {
    memcpy(p, &v, sizeof(v));
}

AXZ_INLINE uint32_t axz_ctz32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctz(x);
#elif defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (uint32_t)idx;
#else
    uint32_t n = 0;
    while ((x & 1u) == 0u) { x >>= 1; n++; }
    return n;
#endif
}

AXZ_INLINE uint32_t axz_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (uint32_t)idx;
#else
    uint32_t n = 0;
    while ((x & 1ull) == 0ull) { x >>= 1; n++; }
    return n;
#endif
}

AXZ_INLINE uint32_t axz_popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    return (uint32_t)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full) * 0x0101010101010101ull) >> 56);
#endif
}

AXZ_INLINE uint32_t axz_pack_hdr_flags(uint32_t base_flags, axz_transform_t xform) {
    return (base_flags & 0xFFu) | (((uint32_t)xform & 0xFFu) << 8);
}

AXZ_INLINE uint32_t axz_entry_pack(uint32_t comp_size, axz_chunk_mode_t mode) {
    return (comp_size & 0x0FFFFFFFu) | ((uint32_t)mode << 28);
}

/* ------------------------------------------------------------------------- */
/* Per-Lane Reusable Scratch Memory (Odd Cache-Line Staggered)               */
/* ------------------------------------------------------------------------- */

typedef struct axz_lane_scratch {
    uint8_t  *slab;
    size_t    slab_size;

    uint64_t *ht64;          /* 16384 * 2 u64 (256 KiB) */
    uint32_t *hc_head;       /* 65536 u32 (256 KiB, lazy-allocated for levels 4..5) */
    uint32_t *hc_prev;       /* 262144 u32 (1 MiB, lazy-allocated for levels 4..5) */
    uint32_t *dp_price;      /* 262145 u32 (1 MiB, lazy-allocated for level 5 DP) */
    uint32_t *dp_mlen;       /* 262145 u32 (1 MiB, lazy-allocated for level 5 DP) */
    uint32_t *dp_moff;       /* 262145 u32 (1 MiB, lazy-allocated for level 5 DP) */
    uint32_t *dp_rep0;       /* 262145 u32 (1 MiB, lazy-allocated for level 5 DP) */
    uint32_t *ld_tab;        /* long-distance candidates: last strip position per 8-byte hash (lazy) */
    uint32_t  ld_bits;       /* log2 of the entries in use for the current strip */
    uint32_t  ld_cap_bits;   /* log2 of the entries allocated */
    uint32_t *mm3_tab;       /* last position per 3-byte hash, level 5 with 3-byte matches (lazy) */
    uint8_t  *work;          /* 256 KiB + 256 B (dict+chunk workspace) */
    uint8_t  *xform_tile;    /* 256 KiB + 128 B (per-chunk transform tile) */
    uint8_t  *tokens;
    uint8_t  *offsets;
    uint8_t  *off_lo;
    uint8_t  *off_hi;
    uint8_t  *literals;
    uint8_t  *tmp_tok;
    uint8_t  *tmp_offh;
    uint8_t  *tmp_lit;
    uint8_t  *tmp_esc;
    uint8_t  *ext_l;
    uint8_t  *ext_m;
    uint8_t  *ext_off;

    /* Decode scratch buffers (staggered) */
    uint8_t  *dec_tok;       /* 64 KiB + 128 B */
    uint8_t  *dec_off_hi;    /* 64 KiB + 128 B */
    uint8_t  *dec_off16;     /* 128 KiB + 128 B */
    uint8_t  *dec_lit;       /* 256 KiB + 128 B */
    uint8_t  *dec_pad;       /* 256 KiB + 256 B (padded copy for unpadded/tiny src) */

    /* Cached dict prefix in work[] to skip 8 KiB memcpy on repeated dict calls */
    uint64_t  cached_dict_id;
    uint32_t  cached_dict_len;

    /* Reusable strip staging buffer (grown on demand) */
    uint8_t  *strip_buf;
    size_t    strip_cap;
    uint64_t *dedup_keys;
    uint32_t *dedup_vals;
    uint32_t  dedup_cap;
} axz_lane_scratch_t;

bool axz_lane_scratch_init(axz_lane_scratch_t *s);
bool axz_lane_scratch_ensure_hc(axz_lane_scratch_t *s);
bool axz_lane_scratch_ensure_dp(axz_lane_scratch_t *s);
bool axz_lane_scratch_ensure_ld(axz_lane_scratch_t *s, uint32_t anchors);
bool axz_lane_scratch_ensure_mm3(axz_lane_scratch_t *s);
#define AXZ_MM3_HASH_BITS 15u
bool axz_lane_scratch_ensure_strip(axz_lane_scratch_t *s, size_t need_bytes, uint32_t need_dedup_cap);
void axz_lane_scratch_free(axz_lane_scratch_t *s);
uint8_t *axz_lane_dict_prepare(axz_lane_scratch_t *s, const axz_dict_t *dict);

/* ------------------------------------------------------------------------- */
/* SIMD Dispatch Functions (axz_simd.c)                                      */
/* ------------------------------------------------------------------------- */

extern const uint8_t  AXZ_OVERLAP_SHUF_MASK[16][16];
extern const size_t   AXZ_OVERLAP_STEP[16];

axz_simd_level_t axz_active_simd(void);

uint64_t axz_checksum64_scalar(const uint8_t *data, size_t len);
bool     axz_is_all_zero(const uint8_t *data, uint32_t len);
void     axz_zero_mem(uint8_t *dst, uint32_t len);
uint32_t axz_count_match(const uint8_t *a, const uint8_t *b, uint32_t max_len);

bool axz_nib4_decode(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len);
bool axz_nib5_decode(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len);
bool axz_nib6_decode(const uint8_t *lut, const uint8_t *body, uint8_t *dst, uint32_t n, uint32_t body_len);
bool axz_rep0_expand(const uint8_t *new_offs, const uint8_t *sp_end, const uint8_t *mask_bytes, uint8_t *dst, uint32_t count);
void axz_zip_off16(const uint8_t *off_lo, const uint8_t *off_hi, uint8_t *dst16, uint32_t n);

/* ------------------------------------------------------------------------- */
/* Chunk Codec Functions (axz_codec.c)                                       */
/* ------------------------------------------------------------------------- */

uint32_t axz_compress_chunk(
    int                 level,
    bool                is_packet,
    const uint8_t      *src,
    uint32_t            src_len,
    uint8_t            *dst,
    axz_lane_scratch_t *sc,
    const axz_dict_t   *dict,
    axz_chunk_mode_t   *out_mode
);

bool axz_decompress_chunk_safe(
    const uint8_t      *src_base,
    size_t              src_total_len,
    size_t              chunk_off,
    uint32_t            comp_size,
    uint8_t            *dst,
    uint32_t            raw_size,
    axz_chunk_mode_t    mode,
    axz_lane_scratch_t *sc,
    const axz_dict_t   *dict
);

void axz_build_static_lut_maps(axz_static_lut_t *lut);
void axz_peak_hash6_tag(uint64_t v, uint32_t *out_bucket, uint32_t *out_tag);

/* ------------------------------------------------------------------------- */
/* Archive Header Checksum Helper                                            */
/* ------------------------------------------------------------------------- */

uint32_t axz_header_dir_checksum(const uint8_t *src, uint32_t strip_count);

#endif /* AXZ_INTERNAL_H */
