/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * AXZ: High-throughput SIMD-native lossless compression codec.
 *
 * Features:
 *   - Planar LZ + pure-SIMD Nib4/Nib5/Nib6 entropy + Rep0 offset coding
 *   - Compression levels 1..5 (raw LZ -> DoD-3 -> DoD-6 -> hash chain -> DP optimal parser)
 *   - Runtime-dispatched x86-64 AVX-512VBMI2 / AVX2 + portable C11 scalar fallback
 *   - Multi-lane strip archives with intra-strip deduplication & deterministic SIMD checksums
 *   - Low-overhead micro-packet frames (AP) for 64 B - 248 KiB RPC/network/KV payloads
 *   - L1d-hot 8 KiB static dictionaries with pre-hashed anchors & zero-header static LUTs
 *   - Per-chunk reversible SIMD pre-filters (planar, delta, float XOR, RGBA8, x86 branch, SoA)
 *   - Clean-room Gear-hash FastCDC content-defined chunker
 *   - 100% wire-compatible with the native Odin implementation (`odin/axz`)
 */

#ifndef AXZ_H
#define AXZ_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(AXZ_SHARED)
#  if defined(AXZ_BUILD_SHARED)
#    define AXZ_API __declspec(dllexport)
#  else
#    define AXZ_API __declspec(dllimport)
#  endif
#elif (defined(__GNUC__) || defined(__clang__)) && defined(AXZ_SHARED) && defined(AXZ_BUILD_SHARED)
#  define AXZ_API __attribute__((visibility("default")))
#else
#  define AXZ_API
#endif

#define AXZ_VERSION_MAJOR 1
#define AXZ_VERSION_MINOR 0
#define AXZ_VERSION_PATCH 0

#define AXZ_CHUNK_SIZE            (256u * 1024u)
#define AXZ_STATIC_DICT_SIZE      8192u
#define AXZ_STATIC_DICT_MAX_CHUNK (AXZ_CHUNK_SIZE - AXZ_STATIC_DICT_SIZE)
#define AXZ_STATIC_DICT_ANCHORS   2048u
#define AXZ_MAX_STRIPS            64u
#define AXZ_TAIL_PAD              64u

#define AXZ_THREADS_AUTO          0xFFFFFFFFu

#define AXZ_LEVEL_MIN             1
#define AXZ_LEVEL_DEFAULT         3
#define AXZ_LEVEL_MAX             5

typedef enum axz_status {
    AXZ_OK                 = 0,
    AXZ_ERR_INVALID_ARG    = -1,
    AXZ_ERR_DST_TOO_SMALL  = -2,
    AXZ_ERR_CORRUPT        = -3,
    AXZ_ERR_CHECKSUM       = -4,
    AXZ_ERR_DICT_MISMATCH  = -5,
    AXZ_ERR_UNSUPPORTED    = -6,
    AXZ_ERR_OOM            = -7,
} axz_status_t;

typedef enum axz_transform {
    AXZ_TRANSFORM_NONE       = 0,  /* No pre-filter */
    AXZ_TRANSFORM_PLANES_2   = 1,  /* 2-byte planar transpose (u16/i16/f16/bf16) */
    AXZ_TRANSFORM_PLANES_4   = 2,  /* 4-byte SIMD planar transpose (f32/u32/i32) */
    AXZ_TRANSFORM_PLANES_8   = 3,  /* 8-byte planar transpose (f64/u64/i64) */
    AXZ_TRANSFORM_DELTA_U16  = 4,  /* ZigZag delta + 2-byte planes (SIMD Kogge-Stone decode) */
    AXZ_TRANSFORM_DELTA_U32  = 5,  /* ZigZag delta + 4-byte planes (SIMD Kogge-Stone decode) */
    AXZ_TRANSFORM_DELTA_U64  = 6,  /* ZigZag delta + 8-byte planes */
    AXZ_TRANSFORM_FLOAT4_XOR = 7,  /* 32-bit XOR delta + 4-byte SIMD planes (f32 waveforms/tensors) */
    AXZ_TRANSFORM_RGBA8      = 8,  /* Horizontal delta + Sub-Green (R-G, G, B-G, A) + 4 planes */
    AXZ_TRANSFORM_X86_BRANCH = 9,  /* Bijective x86-64 E8 CALL rel32 <-> abs32 filter */
    AXZ_TRANSFORM_SOA        = 10, /* Arbitrary-stride byte-plane transpose (transform_stride) */
} axz_transform_t;

typedef enum axz_simd_level {
    AXZ_SIMD_SCALAR = 0,
    AXZ_SIMD_AVX2   = 1,
    AXZ_SIMD_AVX512 = 2,
} axz_simd_level_t;

/* Pre-computed Top-63 static symbol LUT for zero-header Nib4/Nib5/Nib6 coding. */
typedef struct axz_static_lut {
    uint8_t decode_lut[64];
    uint8_t encode_map4[256];
    uint8_t encode_map5[256];
    uint8_t encode_map6[256];
} axz_static_lut_t;

/* Pre-hashed 6-byte dictionary anchor for O(1) encoder seeding. */
typedef struct axz_dict_anchor {
    uint16_t bucket;
    uint16_t pos;
    uint8_t  tag;
    uint8_t  pad[3];
} axz_dict_anchor_t;

/* 8 KiB L1d-hot static dictionary (trained offline or at startup, shared across threads). */
typedef struct axz_dict {
    uint64_t          id;
    uint32_t          len;
    uint32_t          anchor_count;
    bool              has_lut;
    uint8_t           data[AXZ_STATIC_DICT_SIZE];
    axz_dict_anchor_t anchors[AXZ_STATIC_DICT_ANCHORS];
    axz_static_lut_t  lut;
} axz_dict_t;

typedef struct axz_options {
    int               level;            /* 1..5 (0 = AXZ_LEVEL_DEFAULT = 3) */
    axz_transform_t   transform;
    uint32_t          transform_stride; /* Used when transform == AXZ_TRANSFORM_SOA */
    uint32_t          threads;          /* 0 or 1 = single-thread; >1 = N threads; AXZ_THREADS_AUTO = auto */
    bool              dedup;            /* Intra-strip chunk deduplication (default: true) */
    bool              checksum;         /* Emit & verify 32-bit SIMD strip/header checksums (default: true) */
    uint64_t          user_meta;        /* Optional 64-bit metadata tag stored in archive header */
    const axz_dict_t *dict;             /* Optional external static dictionary */
} axz_options_t;

typedef struct axz_info {
    uint64_t        raw_size;
    uint32_t        chunk_size;
    uint32_t        chunk_count;
    uint32_t        strip_count;
    axz_transform_t transform;
    uint32_t        transform_stride;
    uint64_t        dict_id;
    uint64_t        user_meta;
    bool            has_checksum;
    bool            per_chunk_transform;
} axz_info_t;

/* Reusable compression/decompression context (owns persistent scratch arenas & worker pool). */
typedef struct axz_ctx axz_ctx_t;

/* ------------------------------------------------------------------------- */
/* Version, Diagnostics & CPU Dispatch                                       */
/* ------------------------------------------------------------------------- */

AXZ_API const char      *axz_version_string(void);
AXZ_API const char      *axz_status_string(axz_status_t status);
AXZ_API axz_simd_level_t axz_cpu_simd_level(void);
AXZ_API const char      *axz_cpu_simd_name(void);
/* Override active SIMD backend (clamped to hardware capability; -1 resets to auto). */
AXZ_API void             axz_set_simd_override(int level);
AXZ_API uint32_t         axz_hardware_threads(void);

static inline axz_options_t axz_options_default(void) {
    axz_options_t o;
    o.level            = AXZ_LEVEL_DEFAULT;
    o.transform        = AXZ_TRANSFORM_NONE;
    o.transform_stride = 0;
    o.threads          = 1;
    o.dedup            = true;
    o.checksum         = true;
    o.user_meta        = 0;
    o.dict             = NULL;
    return o;
}

/* ------------------------------------------------------------------------- */
/* Reusable Context Lifecycle                                                */
/* ------------------------------------------------------------------------- */

/* max_threads == 0 or 1 creates a single-threaded context; AXZ_THREADS_AUTO uses all cores. */
AXZ_API axz_ctx_t *axz_ctx_create(uint32_t max_threads);
AXZ_API void       axz_ctx_destroy(axz_ctx_t *ctx);

/* ------------------------------------------------------------------------- */
/* AXZ Multi-Strip Archive API                                               */
/* ------------------------------------------------------------------------- */

AXZ_API size_t       axz_compress_bound(size_t raw_size, uint32_t max_strips);
AXZ_API bool         axz_is_archive(const void *src, size_t src_size);
AXZ_API axz_status_t axz_inspect(const void *src, size_t src_size, axz_info_t *out_info);
/* Exact wire byte length of the leading AXZ frame (enables concatenated multi-frame streaming). */
AXZ_API axz_status_t axz_frame_compressed_size(const void *src, size_t src_size, size_t *out_frame_size);

AXZ_API axz_status_t axz_ctx_compress(
    axz_ctx_t           *ctx,
    const void          *src,
    size_t               src_size,
    void                *dst,
    size_t               dst_cap,
    size_t              *out_size,
    const axz_options_t *opts
);

AXZ_API axz_status_t axz_ctx_decompress(
    axz_ctx_t        *ctx,
    const void       *src,
    size_t            src_size,
    void             *dst,
    size_t            dst_cap,
    size_t           *out_size,
    const axz_dict_t *dict,
    uint32_t          threads
);

/* Convenience one-shot archive helpers (allocate temporary context internally). */
AXZ_API axz_status_t axz_compress(
    const void          *src,
    size_t               src_size,
    void                *dst,
    size_t               dst_cap,
    size_t              *out_size,
    const axz_options_t *opts
);

AXZ_API axz_status_t axz_decompress(
    const void       *src,
    size_t            src_size,
    void             *dst,
    size_t            dst_cap,
    size_t           *out_size,
    const axz_dict_t *dict,
    uint32_t          threads
);

/* ------------------------------------------------------------------------- */
/* AXZ Micro-Packet API (8-byte header, 0..248 KiB single-chunk frames)      */
/* ------------------------------------------------------------------------- */

AXZ_API size_t       axz_packet_compress_bound(size_t raw_size);
AXZ_API bool         axz_is_packet(const void *src, size_t src_size);
AXZ_API axz_status_t axz_packet_uncompressed_size(const void *src, size_t src_size, size_t *out_raw_size);

AXZ_API axz_status_t axz_ctx_packet_compress(
    axz_ctx_t           *ctx,
    const void          *src,
    size_t               src_size,
    void                *dst,
    size_t               dst_cap,
    size_t              *out_size,
    const axz_options_t *opts
);

AXZ_API axz_status_t axz_ctx_packet_decompress(
    axz_ctx_t        *ctx,
    const void       *src,
    size_t            src_size,
    void             *dst,
    size_t            dst_cap,
    size_t           *out_size,
    const axz_dict_t *dict,
    uint32_t          transform_stride
);

AXZ_API axz_status_t axz_packet_compress(
    const void          *src,
    size_t               src_size,
    void                *dst,
    size_t               dst_cap,
    size_t              *out_size,
    const axz_options_t *opts
);

AXZ_API axz_status_t axz_packet_decompress(
    const void       *src,
    size_t            src_size,
    void             *dst,
    size_t            dst_cap,
    size_t           *out_size,
    const axz_dict_t *dict,
    uint32_t          transform_stride
);

/* ------------------------------------------------------------------------- */
/* Static Dictionary Training & Portable .axzdict Serialization              */
/* ------------------------------------------------------------------------- */

AXZ_API axz_status_t axz_dict_train(
    const uint8_t *const *samples,
    const size_t         *sample_sizes,
    size_t                sample_count,
    uint32_t              target_size, /* clamped to 256..AXZ_STATIC_DICT_SIZE */
    axz_dict_t           *out_dict
);

AXZ_API size_t       axz_dict_serialize_bound(const axz_dict_t *dict);
AXZ_API axz_status_t axz_dict_serialize(const axz_dict_t *dict, void *dst, size_t dst_cap, size_t *out_size);
AXZ_API axz_status_t axz_dict_deserialize(const void *src, size_t src_size, axz_dict_t *out_dict);

/* ------------------------------------------------------------------------- */
/* Standalone Utilities: Checksum, Reversible Transforms & FastCDC           */
/* ------------------------------------------------------------------------- */

AXZ_API uint64_t axz_checksum64(const void *data, size_t len);
AXZ_API uint32_t axz_checksum32(const void *data, size_t len);

AXZ_API void axz_transform_encode(
    axz_transform_t transform,
    const uint8_t  *src,
    uint8_t        *dst,
    size_t          len,
    uint32_t        stride,
    uint32_t        base_addr
);

AXZ_API void axz_transform_decode(
    axz_transform_t transform,
    const uint8_t  *src,
    uint8_t        *dst,
    size_t          len,
    uint32_t        stride,
    uint32_t        base_addr
);

/* Content-defined chunk boundary finder (Gear rolling hash; 32 KiB min / 64 KiB avg / 128 KiB max). */
AXZ_API uint32_t axz_fastcdc_cut(const uint8_t *src, size_t avail);

#ifdef __cplusplus
}
#endif

#endif /* AXZ_H */
