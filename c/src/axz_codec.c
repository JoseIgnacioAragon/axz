/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * AXZ core chunk codecs:
 *   - Level 1: Raw-stream planar LZ (maximum speed)
 *   - Level 2: Peak DoD-3 + 1-step lazy + SIMD Nib4/5/6 + Rep0
 *   - Level 3: Peak DoD-6 + 2-step lazy + interior inserts + SIMD Nib4/5/6 + Rep0
 *   - Level 4: 16-bit hash chain (depth 24) + cost-aware 2-step lazy + Nib/Rep0
 *   - Level 5: Forward DP optimal parser (depth 48, min_match=4, Nib-aware cost)
 *   - Peak & Turbo decoders (AVX2 hot loops + portable scalar fallback)
 *   - Static dictionary trainer & .axzdict binary serializer
 */

#include "axz_internal.h"

#if AXZ_ARCH_X86_64
#include <immintrin.h>
#endif

/* ------------------------------------------------------------------------- */
/* Hash & Length Helpers                                                     */
/* ------------------------------------------------------------------------- */

AXZ_INLINE uint64_t axz_min_match_mask(uint32_t mm) {
    if (mm == 4u) return AXZ_MASK4;
    if (mm == 5u) return AXZ_MASK5;
    if (mm == 8u) return AXZ_MASK8;
    return AXZ_MASK6;
}

_Thread_local uint32_t axz_exp_hist = 0;
_Thread_local uint32_t axz_exp_strip_off = 0;
_Thread_local bool     axz_exp_ld_ok = false;
_Thread_local uint32_t axz_exp_strip_len = 0;
_Thread_local bool     axz_exp_ld_reset = false;
#ifdef AXZ_DBG_STATS
unsigned long long axz_dbg_tok, axz_dbg_lit, axz_dbg_far;
unsigned long long axz_dbg_c[16];
#endif

void axz_peak_hash6_tag(uint64_t v, uint32_t *out_bucket, uint32_t *out_tag) {
    uint64_t mul = (v & AXZ_MASK6) * 0x9E3779B97F4A7C15ull;
    *out_bucket = (uint32_t)(mul >> (64u - AXZ_PEAK_HASH_BITS));
    *out_tag    = (uint32_t)((mul >> (64u - AXZ_PEAK_HASH_BITS - 3u)) & 7u);
}

AXZ_INLINE void axz_peak_hash_tag_n(uint64_t v, uint64_t mask, uint32_t *out_bucket, uint32_t *out_tag) {
    uint64_t mul = (v & mask) * 0x9E3779B97F4A7C15ull;
    *out_bucket = (uint32_t)(mul >> (64u - AXZ_PEAK_HASH_BITS));
    *out_tag    = (uint32_t)((mul >> (64u - AXZ_PEAK_HASH_BITS - 3u)) & 7u);
}

AXZ_INLINE uint32_t axz_hc_hash(uint64_t v, uint64_t mask) {
    return (uint32_t)(((v & mask) * 0x9E3779B97F4A7C15ull) >> (64u - AXZ_HC_HASH_BITS));
}

AXZ_INLINE uint32_t axz_turbo_hash6(uint64_t v) {
    return (uint32_t)(((v & AXZ_MASK6) * 0x9E3779B97F4A7C15ull) >> (64u - AXZ_TURBO_HASH_BITS));
}

AXZ_NOINLINE
static void axz_emit_extra_len_slow(uint8_t *ext, uint32_t *ext_len, uint32_t val) {
    uint32_t p = *ext_len;
    while (val >= 255u) {
        ext[p++] = 255u;
        val -= 255u;
    }
    ext[p++] = (uint8_t)val;
    *ext_len = p;
}

AXZ_INLINE void axz_emit_extra_len(uint8_t *ext, uint32_t *ext_len, uint32_t val) {
    if (AXZ_LIKELY(val < 255u)) {
        ext[(*ext_len)++] = (uint8_t)val;
        return;
    }
    axz_emit_extra_len_slow(ext, ext_len, val);
}

AXZ_INLINE void axz_tail_copy_small(uint8_t *dst, const uint8_t *src, size_t n) {
    if (n <= 16u) {
        size_t i = 0;
        while (i + 8u <= n) { axz_store_u64(dst + i, axz_load_u64(src + i)); i += 8u; }
        if (i + 4u <= n)    { axz_store_u32(dst + i, axz_load_u32(src + i)); i += 4u; }
        while (i < n)       { dst[i] = src[i]; i++; }
        return;
    }
    memcpy(dst, src, n);
}

/* ------------------------------------------------------------------------- */
/* Planar Nib4 / Nib5 / Nib6 Stream Encoders + Rep0 Offset Encoder           */
/* ------------------------------------------------------------------------- */

static void axz_peak_top63(const uint8_t *src, uint32_t n, uint8_t top_syms[63], uint32_t *h15, uint32_t *h31, uint32_t *h63) {
    uint32_t f[4][272];
    memset(f, 0, sizeof(f));
    uint32_t i = 0;
    while (i + 4u <= n) {
        f[0][src[i + 0u]]++;
        f[1][src[i + 1u]]++;
        f[2][src[i + 2u]]++;
        f[3][src[i + 3u]]++;
        i += 4u;
    }
    while (i < n) { f[0][src[i++]]++; }

    uint32_t freqs[256];
    for (uint32_t s = 0; s < 256u; s++) {
        freqs[s] = f[0][s] + f[1][s] + f[2][s] + f[3][s];
    }

    uint8_t used[256];
    memset(used, 0, sizeof(used));
    uint32_t c15 = 0, c31 = 0, c63 = 0;
    for (uint32_t k = 0; k < 63u; k++) {
        uint32_t best_s = 0, best_c = 0;
        for (uint32_t s = 0; s < 256u; s++) {
            if (!used[s] && freqs[s] > best_c) {
                best_c = freqs[s];
                best_s = s;
            }
        }
        used[best_s] = 1u;
        top_syms[k] = (uint8_t)best_s;
        if (k < 15u) c15 += best_c;
        if (k < 31u) c31 += best_c;
        c63 += best_c;
    }
    *h15 = c15; *h31 = c31; *h63 = c63;
}

static uint32_t axz_nib4_encode_body(const uint8_t *src, uint32_t n, const uint8_t map_tbl[256], uint8_t *dst, uint8_t *esc_scratch) {
    uint32_t sblocks = n >> 6;
    uint8_t *nib_p = dst + 4u;
    uint8_t *esc_p = esc_scratch;
    for (uint32_t b = 0; b < sblocks; b++) {
        const uint8_t *base = src + ((size_t)b << 6);
        uint8_t c_lo[32], c_hi[32];
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t v = base[k];
            uint8_t c = map_tbl[v];
            c_lo[k] = c;
            *esc_p = v;
            esc_p += (c == 15u);
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t v = base[32u + k];
            uint8_t c = map_tbl[v];
            c_hi[k] = c;
            *esc_p = v;
            esc_p += (c == 15u);
        }
        for (uint32_t k = 0; k < 32u; k++) {
            nib_p[k] = (uint8_t)(c_lo[k] | (c_hi[k] << 4));
        }
        nib_p += 32u;
    }
    uint32_t tail = n & 63u;
    if (tail > 0) {
        memcpy(esc_p, src + ((size_t)sblocks << 6), tail);
        esc_p += tail;
    }
    uint32_t esc_len = (uint32_t)(esc_p - esc_scratch);
    axz_store_u32(dst, esc_len);
    if (esc_len > 0) memcpy(nib_p, esc_scratch, esc_len);
    return 4u + sblocks * 32u + esc_len;
}

static uint32_t axz_nib5_encode_body(const uint8_t *src, uint32_t n, const uint8_t map_tbl[256], uint8_t *dst, uint8_t *esc_scratch) {
    uint32_t sblocks = n >> 6;
    uint8_t *nib_p = dst + 4u;
    uint8_t *hib_p = nib_p + (size_t)sblocks * 32u;
    uint8_t *esc_p = esc_scratch;
    for (uint32_t b = 0; b < sblocks; b++) {
        const uint8_t *base = src + ((size_t)b << 6);
        uint8_t c_lo[32], c_hi[32];
        uint32_t hi0 = 0, hi1 = 0;
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t v = base[k];
            uint8_t c = map_tbl[v];
            c_lo[k] = c & 0x0Fu;
            hi0 |= (uint32_t)(c >> 4) << k;
            *esc_p = v;
            esc_p += (c == 31u);
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t v = base[32u + k];
            uint8_t c = map_tbl[v];
            c_hi[k] = c & 0x0Fu;
            hi1 |= (uint32_t)(c >> 4) << k;
            *esc_p = v;
            esc_p += (c == 31u);
        }
        for (uint32_t k = 0; k < 32u; k++) {
            nib_p[k] = (uint8_t)(c_lo[k] | (c_hi[k] << 4));
        }
        axz_store_u64(hib_p, (uint64_t)hi0 | ((uint64_t)hi1 << 32));
        nib_p += 32u;
        hib_p += 8u;
    }
    uint32_t tail = n & 63u;
    if (tail > 0) {
        memcpy(esc_p, src + ((size_t)sblocks << 6), tail);
        esc_p += tail;
    }
    uint32_t esc_len = (uint32_t)(esc_p - esc_scratch);
    axz_store_u32(dst, esc_len);
    if (esc_len > 0) memcpy(hib_p, esc_scratch, esc_len);
    return 4u + sblocks * 40u + esc_len;
}

static uint32_t axz_nib6_encode_body(const uint8_t *src, uint32_t n, const uint8_t map_tbl[256], uint8_t *dst, uint8_t *esc_scratch) {
    uint32_t sblocks = n >> 6;
    uint8_t *nib_p = dst + 4u;
    uint8_t *b4_p  = nib_p + (size_t)sblocks * 32u;
    uint8_t *b5_p  = b4_p  + (size_t)sblocks * 8u;
    uint8_t *esc_p = esc_scratch;
    for (uint32_t b = 0; b < sblocks; b++) {
        const uint8_t *base = src + ((size_t)b << 6);
        uint8_t c_lo[32], c_hi[32];
        uint32_t b4_0 = 0, b4_1 = 0, b5_0 = 0, b5_1 = 0;
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t v = base[k];
            uint8_t c = map_tbl[v];
            c_lo[k] = c & 0x0Fu;
            b4_0 |= (uint32_t)((c >> 4) & 1u) << k;
            b5_0 |= (uint32_t)((c >> 5) & 1u) << k;
            *esc_p = v;
            esc_p += (c == 63u);
        }
        for (uint32_t k = 0; k < 32u; k++) {
            uint8_t v = base[32u + k];
            uint8_t c = map_tbl[v];
            c_hi[k] = c & 0x0Fu;
            b4_1 |= (uint32_t)((c >> 4) & 1u) << k;
            b5_1 |= (uint32_t)((c >> 5) & 1u) << k;
            *esc_p = v;
            esc_p += (c == 63u);
        }
        for (uint32_t k = 0; k < 32u; k++) {
            nib_p[k] = (uint8_t)(c_lo[k] | (c_hi[k] << 4));
        }
        axz_store_u64(b4_p, (uint64_t)b4_0 | ((uint64_t)b4_1 << 32));
        axz_store_u64(b5_p, (uint64_t)b5_0 | ((uint64_t)b5_1 << 32));
        nib_p += 32u;
        b4_p  += 8u;
        b5_p  += 8u;
    }
    uint32_t tail = n & 63u;
    if (tail > 0) {
        memcpy(esc_p, src + ((size_t)sblocks << 6), tail);
        esc_p += tail;
    }
    uint32_t esc_len = (uint32_t)(esc_p - esc_scratch);
    axz_store_u32(dst, esc_len);
    if (esc_len > 0) memcpy(b5_p, esc_scratch, esc_len);
    return 4u + sblocks * 48u + esc_len;
}

static axz_stream_mode_t axz_peak_encode_stream(
    const uint8_t *src, uint32_t n, uint8_t *dst, uint8_t *esc_scratch,
    uint32_t roi_shift, bool allow_nib6, const axz_static_lut_t *static_lut,
    uint32_t *out_comp_len, bool *out_used_static
) {
#ifdef AXZ_EXP_NONIB
    return AXZ_STREAM_RAW;
#endif

    *out_comp_len = n;
    *out_used_static = false;
    if (n < 64u) return AXZ_STREAM_RAW;

    uint32_t sblocks  = n >> 6;
    uint32_t tail     = n & 63u;
    uint32_t roi_cap  = n - (n >> roi_shift);
    uint32_t best_est = roi_cap;
    axz_stream_mode_t pick = AXZ_STREAM_RAW;
    bool pick_static = false;

    if (static_lut != NULL && n <= 4096u) {
        uint32_t h4 = 0, h5 = 0, h6 = 0;
        for (uint32_t i = 0; i < n; i++) {
            uint8_t b = src[i];
            if (static_lut->encode_map4[b] != 15u) h4++;
            if (static_lut->encode_map5[b] != 31u) h5++;
            if (static_lut->encode_map6[b] != 63u) h6++;
        }
        uint32_t se4 = 4u + sblocks * 32u + (n - h4) + tail;
        uint32_t se5 = 4u + sblocks * 40u + (n - h5) + tail;
        uint32_t se6 = allow_nib6 ? (4u + sblocks * 48u + (n - h6) + tail) : 0xFFFFFFFFu;
        uint32_t step = n >> 5;
        if (se4 < best_est) { best_est = se4; pick = AXZ_STREAM_NIB4; pick_static = true; }
        if (se5 + (pick == AXZ_STREAM_NIB4 ? step : 0u) < best_est) { best_est = se5; pick = AXZ_STREAM_NIB5; pick_static = true; }
        if (allow_nib6 && se6 + (pick != AXZ_STREAM_RAW ? step : 0u) < best_est) { best_est = se6; pick = AXZ_STREAM_NIB6; pick_static = true; }
    }

    uint8_t top_syms[63];
    if (n >= 256u) {
        uint32_t h15, h31, h63;
        axz_peak_top63(src, n, top_syms, &h15, &h31, &h63);
        uint32_t est4 = 20u + sblocks * 32u + (n - h15) + tail;
        uint32_t est5 = 36u + sblocks * 40u + (n - h31) + tail;
        uint32_t est6 = 68u + sblocks * 48u + (n - h63) + tail;
        uint32_t step = n >> 5;
        if (est4 < best_est) { best_est = est4; pick = AXZ_STREAM_NIB4; pick_static = false; }
        if (est5 + (pick == AXZ_STREAM_NIB4 ? step : 0u) < best_est) { best_est = est5; pick = AXZ_STREAM_NIB5; pick_static = false; }
        if (allow_nib6 && est6 + (pick != AXZ_STREAM_RAW ? step : 0u) < best_est) { best_est = est6; pick = AXZ_STREAM_NIB6; pick_static = false; }
    }

    if (pick == AXZ_STREAM_RAW) return AXZ_STREAM_RAW;

    uint32_t sz = 0;
    if (pick_static) {
        if (pick == AXZ_STREAM_NIB4) sz = axz_nib4_encode_body(src, n, static_lut->encode_map4, dst, esc_scratch);
        else if (pick == AXZ_STREAM_NIB5) sz = axz_nib5_encode_body(src, n, static_lut->encode_map5, dst, esc_scratch);
        else sz = axz_nib6_encode_body(src, n, static_lut->encode_map6, dst, esc_scratch);
        if (sz < roi_cap) {
            *out_comp_len = sz;
            *out_used_static = true;
            return pick;
        }
        return AXZ_STREAM_RAW;
    }

    uint8_t map_tbl[256];
    if (pick == AXZ_STREAM_NIB4) {
        memset(map_tbl, 15, 256);
        for (uint32_t k = 0; k < 15u; k++) { dst[k] = top_syms[k]; map_tbl[top_syms[k]] = (uint8_t)k; }
        dst[15] = 0;
        sz = 16u + axz_nib4_encode_body(src, n, map_tbl, dst + 16u, esc_scratch);
    } else if (pick == AXZ_STREAM_NIB5) {
        memset(map_tbl, 31, 256);
        for (uint32_t k = 0; k < 31u; k++) { dst[k] = top_syms[k]; map_tbl[top_syms[k]] = (uint8_t)k; }
        dst[31] = 0;
        sz = 32u + axz_nib5_encode_body(src, n, map_tbl, dst + 32u, esc_scratch);
    } else {
        memset(map_tbl, 63, 256);
        for (uint32_t k = 0; k < 63u; k++) { dst[k] = top_syms[k]; map_tbl[top_syms[k]] = (uint8_t)k; }
        dst[63] = 0;
        sz = 64u + axz_nib6_encode_body(src, n, map_tbl, dst + 64u, esc_scratch);
    }
    if (sz < roi_cap) {
        *out_comp_len = sz;
        *out_used_static = false;
        return pick;
    }
    return AXZ_STREAM_RAW;
}

static void axz_peak_encode_rep0(const uint8_t *offsets, uint32_t tok_cnt, uint8_t *dst, uint32_t *out_new_cnt, uint32_t *out_total) {
    uint32_t mask_bytes = (tok_cnt + 7u) >> 3;
    memset(dst, 0, mask_bytes);
    uint8_t *out_offs = dst + mask_bytes;
    uint16_t prev_o = 1u;
    uint32_t nc = 0;
    for (uint32_t k = 0; k < tok_cnt; k++) {
        uint16_t o = axz_load_u16(offsets + (size_t)k * 2u);
        if (o >= (uint16_t)AXZ_PEAK_NEAR_LIMIT) {
            dst[k >> 3] |= (uint8_t)(1u << (k & 7u));
            axz_store_u16(out_offs + (size_t)nc * 2u, o);
            nc++;
            prev_o = 0;
        } else if (o != prev_o) {
            dst[k >> 3] |= (uint8_t)(1u << (k & 7u));
            axz_store_u16(out_offs + (size_t)nc * 2u, o);
            nc++;
            prev_o = o;
        }
    }
    *out_new_cnt = nc;
    *out_total   = mask_bytes + nc * 2u;
}

/* ------------------------------------------------------------------------- */
/* Peak Chunk Finalizer (Shared Across All Peak Levels Including Ultra)      */
/* ------------------------------------------------------------------------- */

typedef struct axz_peak_cfg {
    uint32_t min_match;
    uint32_t short_near;
    uint32_t lazy_cap;
    uint32_t tok_roi_shift;
    uint32_t off_hi_roi_shift;
    uint32_t lit_roi_shift;
    bool     is_max;
    bool     allow_nib6_meta;
    bool     skip_random_guard;
    uint8_t  extra_flags;
} axz_peak_cfg_t;

static axz_peak_cfg_t axz_peak_config_for_level(int level, bool is_packet) {
    axz_peak_cfg_t c;
    c.extra_flags       = 0;
    c.min_match         = is_packet ? 5u : 6u;
    c.short_near        = is_packet ? 16384u : 8192u;
    c.lazy_cap          = 32u;
    c.tok_roi_shift     = is_packet ? 5u : 4u;
    c.off_hi_roi_shift  = is_packet ? 4u : 3u;
    c.lit_roi_shift     = is_packet ? 5u : 4u;
    c.is_max            = false;
    c.allow_nib6_meta   = true;
    c.skip_random_guard = is_packet;
    if (level == 3) {
        c.is_max   = true;
        c.lazy_cap = 48u;
    } else if (level == 4) {
        c.is_max           = true;
        c.short_near       = 16384u;
        c.lazy_cap         = 96u;
        c.tok_roi_shift    = 6u;
        c.off_hi_roi_shift = 5u;
        c.lit_roi_shift    = 6u;
    } else if (level >= 5) {
        c.is_max           = true;
        c.min_match        = 4u;
        c.short_near       = 16384u;
        c.lazy_cap         = 128u;
        c.tok_roi_shift    = 7u;
        c.off_hi_roi_shift = 6u;
        c.lit_roi_shift    = 7u;
    }
    return c;
}

static uint32_t axz_peak_finalize(
    const uint8_t *src_in, uint32_t src_len, uint8_t *dst,
    axz_lane_scratch_t *sc, const axz_peak_cfg_t *cfg,
    const axz_dict_t *dict, bool use_dict,
    uint32_t tok_raw_len, uint32_t lit_raw_len,
    uint32_t ext_l_len, uint32_t ext_m_len, uint32_t ext_off_len,
    axz_chunk_mode_t *out_mode
) {
#ifdef AXZ_DBG_STATS
    axz_dbg_tok += tok_raw_len; axz_dbg_lit += lit_raw_len; axz_dbg_far += ext_off_len;
#endif
    /* Fast-skip random / incompressible chunks */
    if (!cfg->skip_random_guard && !use_dict && tok_raw_len <= 16u && lit_raw_len >= 512u) {
        uint64_t seen[4] = {0, 0, 0, 0};
        for (uint32_t k = 0; k < 256u; k++) {
            uint8_t b = sc->literals[k];
            seen[b >> 6] |= 1ull << (b & 63u);
        }
        uint32_t uniq = axz_popcnt64(seen[0]) + axz_popcnt64(seen[1]) +
                        axz_popcnt64(seen[2]) + axz_popcnt64(seen[3]);
        if (uniq >= 112u) {
            memcpy(dst, src_in, src_len);
            *out_mode = AXZ_CHUNK_RAW;
            return src_len;
        }
    }

    const axz_static_lut_t *static_lut = (dict != NULL && dict->has_lut) ? &dict->lut : NULL;

    /* 1. Tokens Nib4/5/6 */
    axz_stream_mode_t tok_mode = AXZ_STREAM_RAW;
    uint32_t tok_comp_len = tok_raw_len;
    const uint8_t *tok_src = sc->tokens;
    bool tok_static = false;
    if (tok_raw_len >= 256u) {
        uint32_t tsz = 0; bool tstat = false;
        axz_stream_mode_t tm = axz_peak_encode_stream(
            sc->tokens, tok_raw_len, sc->tmp_tok, sc->tmp_esc,
            cfg->tok_roi_shift, cfg->allow_nib6_meta, NULL, &tsz, &tstat);
        if (tm != AXZ_STREAM_RAW) {
            tok_mode = tm; tok_comp_len = tsz; tok_src = sc->tmp_tok; tok_static = tstat;
        }
    }

    /* 2. Offset high-byte Nib4/5/6 */
    axz_stream_mode_t off_hi_mode = AXZ_STREAM_RAW;
    uint32_t off_hi_comp = 0;
    if (tok_raw_len >= 256u) {
        uint32_t osz = 0; bool ostat = false;
        axz_stream_mode_t om = axz_peak_encode_stream(
            sc->off_hi, tok_raw_len, sc->tmp_offh, sc->tmp_esc,
            cfg->off_hi_roi_shift, cfg->allow_nib6_meta, NULL, &osz, &ostat);
        if (om != AXZ_STREAM_RAW) {
            off_hi_mode = om; off_hi_comp = osz;
        }
    }
    uint32_t off_total_len = (off_hi_mode != AXZ_STREAM_RAW) ? (tok_raw_len + off_hi_comp) : (tok_raw_len * 2u);

    /* 3. Literals Nib4/5/6 (supports zero-header static LUT on small streams) */
    axz_stream_mode_t lit_mode = AXZ_STREAM_RAW;
    uint32_t lit_comp_len = lit_raw_len;
    const uint8_t *lit_src = sc->literals;
    bool lit_static = false;
    uint32_t lit_min = (static_lut != NULL) ? 64u : 512u;
    if (lit_raw_len >= lit_min) {
        uint32_t lsz = 0; bool lstat = false;
        axz_stream_mode_t lm = axz_peak_encode_stream(
            sc->literals, lit_raw_len, sc->tmp_lit, sc->tmp_esc,
            cfg->lit_roi_shift, true, static_lut, &lsz, &lstat);
        if (lm != AXZ_STREAM_RAW) {
            lit_mode = lm; lit_comp_len = lsz; lit_src = sc->tmp_lit; lit_static = lstat;
        }
    }

#ifdef AXZ_EXP_OFF8
    uint32_t off8_nw = 0;
#ifndef AXZ_OFF8_GAIN_SHIFT
#define AXZ_OFF8_GAIN_SHIFT 4u          /* used only when it removes at least 1/16 of the offset bytes */
#endif
#endif
    /* 4. 1-bit Rep0 on offsets (stored in sc->tmp_esc) */
    if (tok_raw_len >= 64u) {
        uint32_t rep_new_cnt = 0, rep_bytes = 0;
        axz_peak_encode_rep0(sc->offsets, tok_raw_len, sc->tmp_esc, &rep_new_cnt, &rep_bytes);
        uint32_t raw_off_bytes = tok_raw_len * 2u;
        if (rep_bytes + (raw_off_bytes >> 4) <= raw_off_bytes) {
            if (off_hi_mode == AXZ_STREAM_RAW || rep_bytes <= off_total_len + (off_total_len >> 5)) {
                off_hi_mode   = AXZ_STREAM_REP0;
                off_hi_comp   = rep_new_cnt;
                off_total_len = rep_bytes;
            }
        }
#ifdef AXZ_EXP_OFF8
        {
            /* Same repeat mask, but a new distance under 256 takes one byte: a width mask, the low bytes
               of all new distances, then the high bytes of the wide ones. */
            uint32_t mask_bytes = (tok_raw_len + 7u) >> 3;
            const uint8_t *no = sc->tmp_esc + mask_bytes;
            uint32_t nw = 0;
            for (uint32_t k = 0; k < rep_new_cnt; k++) nw += axz_load_u16(no + (size_t)k * 2u) >= 256u;
            uint32_t nbytes = mask_bytes + 4u + ((rep_new_cnt + 7u) >> 3) + rep_new_cnt + nw;
            if (nbytes + (off_total_len >> AXZ_OFF8_GAIN_SHIFT) < off_total_len) {
                off_hi_mode   = AXZ_STREAM_REP0N;
                off_hi_comp   = rep_new_cnt;
                off_total_len = nbytes;
                off8_nw       = nw;
            }
        }
#endif
    }

    /* Revert marginal Nib/Rep0 if Peak_Tiny (7B header) beats Peak_Small (18B header) */
    if (tok_raw_len <= 65535u && lit_raw_len <= 65535u && ext_l_len <= 255u && ext_m_len <= 255u) {
        if (tok_mode != AXZ_STREAM_RAW || off_hi_mode != AXZ_STREAM_RAW || lit_mode != AXZ_STREAM_RAW) {
            uint32_t raw_tiny = (uint32_t)sizeof(axz_peak_tiny_header_t) +
                                tok_raw_len + tok_raw_len * 2u + lit_raw_len + ext_l_len + ext_m_len + ext_off_len;
            uint32_t cur_hdr = (tok_comp_len <= 65535u && off_hi_comp <= 65535u && lit_comp_len <= 65535u)
                               ? (uint32_t)sizeof(axz_peak_small_header_t) : (uint32_t)sizeof(axz_peak_header_t);
            uint32_t cur_tot = cur_hdr + tok_comp_len + off_total_len + lit_comp_len + ext_l_len + ext_m_len + ext_off_len;
            if (raw_tiny <= cur_tot) {
                tok_mode = AXZ_STREAM_RAW; tok_comp_len = tok_raw_len; tok_src = sc->tokens; tok_static = false;
                off_hi_mode = AXZ_STREAM_RAW; off_hi_comp = 0; off_total_len = tok_raw_len * 2u;
                lit_mode = AXZ_STREAM_RAW; lit_comp_len = lit_raw_len; lit_src = sc->literals; lit_static = false;
            }
        }
    }

    axz_chunk_mode_t mode = AXZ_CHUNK_PEAK;
    uint32_t hdr_size = (uint32_t)sizeof(axz_peak_header_t);
    if (tok_mode == AXZ_STREAM_RAW && off_hi_mode == AXZ_STREAM_RAW && lit_mode == AXZ_STREAM_RAW &&
        tok_raw_len <= 65535u && lit_raw_len <= 65535u && ext_l_len <= 255u && ext_m_len <= 255u) {
        mode = AXZ_CHUNK_PEAK_TINY;
        hdr_size = (uint32_t)sizeof(axz_peak_tiny_header_t);
    } else if (tok_raw_len <= 65535u && tok_comp_len <= 65535u && off_hi_comp <= 65535u &&
               lit_raw_len <= 65535u && lit_comp_len <= 65535u && ext_l_len <= 65535u && ext_m_len <= 65535u) {
        mode = AXZ_CHUNK_PEAK_SMALL;
        hdr_size = (uint32_t)sizeof(axz_peak_small_header_t);
    }

    uint32_t total_size = hdr_size + tok_comp_len + off_total_len + lit_comp_len + ext_l_len + ext_m_len + ext_off_len;
    if (total_size >= src_len) {
        memcpy(dst, src_in, src_len);
        *out_mode = AXZ_CHUNK_RAW;
        return src_len;
    }

    uint8_t flags = 0;
    if ((ext_l_len + ext_m_len) * 8u < tok_raw_len) flags |= AXZ_PEAK_FLAG_COLD_EXT;
    flags |= cfg->extra_flags;
    if (use_dict)   flags |= AXZ_PEAK_FLAG_STATIC_DICT;
    if (tok_static) flags |= AXZ_PEAK_FLAG_TOK_STATIC_LUT;
    if (lit_static) flags |= AXZ_PEAK_FLAG_LIT_STATIC_LUT;
    if (cfg->min_match == 4u)      flags |= (uint8_t)(1u << AXZ_PEAK_MIN_MATCH_SHIFT);
    else if (cfg->min_match == 5u) flags |= (uint8_t)(2u << AXZ_PEAK_MIN_MATCH_SHIFT);
#ifdef AXZ_EXP_WINDOW
    else if (cfg->min_match == 3u) flags |= (uint8_t)(3u << AXZ_PEAK_MIN_MATCH_SHIFT);
#else
    else if (cfg->min_match == 8u) flags |= (uint8_t)(3u << AXZ_PEAK_MIN_MATCH_SHIFT);
#endif

    if (mode == AXZ_CHUNK_PEAK_TINY) {
        axz_peak_tiny_header_t th;
        th.tok_raw_len = (uint16_t)tok_raw_len;
        th.lit_raw_len = (uint16_t)lit_raw_len;
        th.ext_l_len   = (uint8_t)ext_l_len;
        th.ext_m_len   = (uint8_t)ext_m_len;
        th.flags       = flags;
        memcpy(dst, &th, sizeof(th));
    } else if (mode == AXZ_CHUNK_PEAK_SMALL) {
        axz_peak_small_header_t sh;
        sh.tok_raw_len  = (uint16_t)tok_raw_len;
        sh.tok_comp_len = (uint16_t)tok_comp_len;
        sh.off_hi_comp  = (uint16_t)off_hi_comp;
        sh.lit_raw_len  = (uint16_t)lit_raw_len;
        sh.lit_comp_len = (uint16_t)lit_comp_len;
        sh.ext_l_len    = (uint16_t)ext_l_len;
        sh.ext_m_len    = (uint16_t)ext_m_len;
        sh.tok_mode     = (uint8_t)tok_mode;
        sh.off_hi_mode  = (uint8_t)off_hi_mode;
        sh.lit_mode     = (uint8_t)lit_mode;
        sh.flags        = flags;
        memcpy(dst, &sh, sizeof(sh));
    } else {
        axz_peak_header_t ph;
        ph.tok_raw_len  = tok_raw_len;
        ph.tok_comp_len = tok_comp_len;
        ph.off_hi_comp  = off_hi_comp;
        ph.lit_raw_len  = lit_raw_len;
        ph.lit_comp_len = lit_comp_len;
        ph.ext_l_len    = ext_l_len;
        ph.ext_m_len    = ext_m_len;
        ph.tok_mode     = (uint8_t)tok_mode;
        ph.off_hi_mode  = (uint8_t)off_hi_mode;
        ph.lit_mode     = (uint8_t)lit_mode;
        ph.flags        = flags;
        memcpy(dst, &ph, sizeof(ph));
    }

    uint32_t p = hdr_size;
    if (tok_comp_len > 0) { memcpy(dst + p, tok_src, tok_comp_len); p += tok_comp_len; }
    if (off_hi_mode == AXZ_STREAM_RAW) {
        if (tok_raw_len > 0) { memcpy(dst + p, sc->offsets, tok_raw_len * 2u); p += tok_raw_len * 2u; }
    } else if (off_hi_mode == AXZ_STREAM_REP0) {
        memcpy(dst + p, sc->tmp_esc, off_total_len); p += off_total_len;
#ifdef AXZ_EXP_OFF8
    } else if (off_hi_mode == AXZ_STREAM_REP0N) {
        uint32_t mask_bytes = (tok_raw_len + 7u) >> 3, nc = off_hi_comp, wb = (nc + 7u) >> 3;
        const uint8_t *no = sc->tmp_esc + mask_bytes;
        uint8_t *o = dst + p;
        memcpy(o, sc->tmp_esc, mask_bytes); o += mask_bytes;
        axz_store_u32(o, off8_nw); o += 4u;
        uint8_t *wm = o; memset(wm, 0, wb); o += wb;
        uint8_t *lo = o, *hi = o + nc;
        for (uint32_t k = 0; k < nc; k++) {
            uint16_t v = axz_load_u16(no + (size_t)k * 2u);
            lo[k] = (uint8_t)v;
            if (v >= 256u) { wm[k >> 3] |= (uint8_t)(1u << (k & 7u)); *hi++ = (uint8_t)(v >> 8); }
        }
        p += off_total_len;
#endif
    } else {
        memcpy(dst + p, sc->off_lo, tok_raw_len); p += tok_raw_len;
        memcpy(dst + p, sc->tmp_offh, off_hi_comp); p += off_hi_comp;
    }
    if (lit_comp_len > 0) { memcpy(dst + p, lit_src, lit_comp_len); p += lit_comp_len; }
    if (ext_l_len > 0)    { memcpy(dst + p, sc->ext_l, ext_l_len); p += ext_l_len; }
    if (ext_m_len > 0)    { memcpy(dst + p, sc->ext_m, ext_m_len); p += ext_m_len; }
    if (ext_off_len > 0)  { memcpy(dst + p, sc->ext_off, ext_off_len); p += ext_off_len; }
    *out_mode = mode;
    return p;
}

/* ------------------------------------------------------------------------- */
/* Peak DoD-3 / DoD-6 Compressor                                             */
/* ------------------------------------------------------------------------- */

AXZ_INLINE bool axz_peak_accept(uint32_t mlen, uint32_t moff, uint32_t min_match, uint32_t short_near) {
    if (mlen >= 10u) return true;
    if (mlen >= min_match + 1u) return moff < AXZ_PEAK_NEAR_LIMIT;
    return mlen == min_match && moff < short_near;
}

AXZ_INLINE int32_t axz_peak_score(uint32_t mlen, uint32_t moff) {
    return (int32_t)mlen - (moff >= AXZ_PEAK_NEAR_LIMIT ? 1 : 0);
}

AXZ_INLINE void axz_peak_ins3(const uint8_t *src, uint32_t pos, uint64_t *ht, uint64_t mask) {
    uint32_t h, tag;
    axz_peak_hash_tag_n(axz_load_u64(src + pos), mask, &h, &tag);
    ht[h] = ((ht[h] << 21) | (uint64_t)pos | ((uint64_t)tag << 18)) & 0x7FFFFFFFFFFFFFFFull;
}

AXZ_INLINE void axz_peak_ins6(const uint8_t *src, uint32_t pos, uint64_t *ht, uint64_t mask) {
    uint32_t h, tag;
    axz_peak_hash_tag_n(axz_load_u64(src + pos), mask, &h, &tag);
    uint32_t b = h * 2u;
    uint64_t w0 = ht[b];
    uint64_t w1 = ht[b + 1u];
    ht[b]      = ((w0 << 21) | (uint64_t)pos | ((uint64_t)tag << 18)) & 0x7FFFFFFFFFFFFFFFull;
    ht[b + 1u] = ((w1 << 21) | ((w0 >> 42) & 0x1FFFFFull)) & 0x7FFFFFFFFFFFFFFFull;
}

AXZ_INLINE void axz_peak_probe3(
    const uint8_t *src, uint32_t src_len, uint32_t pos, uint64_t cur8,
    uint64_t *ht, uint32_t min_match, uint32_t short_near, uint64_t mask,
    uint32_t *out_bl, uint32_t *out_bo
) {
    uint32_t h, tag;
    axz_peak_hash_tag_n(cur8, mask, &h, &tag);
    uint64_t entry = ht[h];
    ht[h] = ((entry << 21) | (uint64_t)pos | ((uint64_t)tag << 18)) & 0x7FFFFFFFFFFFFFFFull;
    int32_t best_sc = -1;
    uint32_t bl = 0, bo = 0;

    for (uint32_t k = 0; k < 3u; k++) {
        uint32_t e = (uint32_t)(entry >> (k * 21u));
        if (((e >> 18) & 7u) == tag) {
            uint32_t c = e & AXZ_PEAK_POS_MASK;
            if (c < pos && ((axz_load_u64(src + c) ^ cur8) & mask) == 0) {
                uint32_t m = axz_count_match(src + pos, src + c, src_len - pos);
                uint32_t o = pos - c;
                if (axz_peak_accept(m, o, min_match, short_near)) {
                    int32_t sc = axz_peak_score(m, o);
                    if (sc > best_sc || (sc == best_sc && o < bo)) {
                        best_sc = sc; bl = m; bo = o;
                    }
                }
            }
        }
    }
    *out_bl = bl; *out_bo = bo;
}

AXZ_INLINE void axz_peak_probe6(
    const uint8_t *src, uint32_t src_len, uint32_t pos, uint64_t cur8,
    uint64_t *ht, uint32_t min_match, uint32_t short_near, uint64_t mask,
    uint32_t *out_bl, uint32_t *out_bo
) {
    uint32_t h, tag;
    axz_peak_hash_tag_n(cur8, mask, &h, &tag);
    uint32_t b = h * 2u;
    uint64_t w0 = ht[b];
    uint64_t w1 = ht[b + 1u];
    ht[b]      = ((w0 << 21) | (uint64_t)pos | ((uint64_t)tag << 18)) & 0x7FFFFFFFFFFFFFFFull;
    ht[b + 1u] = ((w1 << 21) | ((w0 >> 42) & 0x1FFFFFull)) & 0x7FFFFFFFFFFFFFFFull;
    int32_t best_sc = -1;
    uint32_t bl = 0, bo = 0;

    for (uint32_t k = 0; k < 3u; k++) {
        uint32_t e = (uint32_t)(w0 >> (k * 21u));
        if (((e >> 18) & 7u) == tag) {
            uint32_t c = e & AXZ_PEAK_POS_MASK;
            if (c < pos && ((axz_load_u64(src + c) ^ cur8) & mask) == 0) {
                uint32_t m = axz_count_match(src + pos, src + c, src_len - pos);
                uint32_t o = pos - c;
                if (axz_peak_accept(m, o, min_match, short_near)) {
                    int32_t sc = axz_peak_score(m, o);
                    if (sc > best_sc || (sc == best_sc && o < bo)) { best_sc = sc; bl = m; bo = o; }
                }
            }
        }
    }
    for (uint32_t k = 0; k < 3u; k++) {
        uint32_t e = (uint32_t)(w1 >> (k * 21u));
        if (((e >> 18) & 7u) == tag) {
            uint32_t c = e & AXZ_PEAK_POS_MASK;
            if (c < pos && ((axz_load_u64(src + c) ^ cur8) & mask) == 0) {
                uint32_t m = axz_count_match(src + pos, src + c, src_len - pos);
                uint32_t o = pos - c;
                if (axz_peak_accept(m, o, min_match, short_near)) {
                    int32_t sc = axz_peak_score(m, o);
                    if (sc > best_sc || (sc == best_sc && o < bo)) { best_sc = sc; bl = m; bo = o; }
                }
            }
        }
    }
    *out_bl = bl; *out_bo = bo;
}

static void axz_peak_seed_dict(const uint8_t *work, uint64_t *ht, const axz_dict_t *dict, bool is_max, uint32_t min_match) {
    if (min_match == 6u) {
        uint32_t count = dict->anchor_count < AXZ_STATIC_DICT_ANCHORS ? dict->anchor_count : AXZ_STATIC_DICT_ANCHORS;
        for (uint32_t i = 0; i < count; i++) {
            const axz_dict_anchor_t *a = &dict->anchors[i];
            uint64_t slot = (uint64_t)a->pos | ((uint64_t)(a->tag & 7u) << 18);
            if (is_max) {
                uint32_t b = (uint32_t)a->bucket * 2u;
                uint64_t w0 = ht[b];
                uint64_t w1 = ht[b + 1u];
                ht[b]      = ((w0 << 21) | slot) & 0x7FFFFFFFFFFFFFFFull;
                ht[b + 1u] = ((w1 << 21) | ((w0 >> 42) & 0x1FFFFFull)) & 0x7FFFFFFFFFFFFFFFull;
            } else {
                uint32_t h = (uint32_t)a->bucket;
                ht[h] = ((ht[h] << 21) | slot) & 0x7FFFFFFFFFFFFFFFull;
            }
        }
    } else {
        uint64_t mask = axz_min_match_mask(min_match);
        uint32_t limit = dict->len > 8u ? dict->len - 8u : 0u;
        for (uint32_t pos = 0; pos < limit; pos += 2u) {
            if (is_max) axz_peak_ins6(work, pos, ht, mask);
            else        axz_peak_ins3(work, pos, ht, mask);
        }
    }
}

static uint32_t axz_compress_chunk_peak(
    const uint8_t *src_in, uint32_t src_len, uint8_t *dst,
    axz_lane_scratch_t *sc, int level, bool is_packet, const axz_dict_t *dict,
    axz_chunk_mode_t *out_mode
) {
    if (axz_is_all_zero(src_in, src_len)) {
        *out_mode = AXZ_CHUNK_ZERO;
        return 0;
    }
    axz_peak_cfg_t cfg = axz_peak_config_for_level(level, is_packet);
    uint32_t min_len = (dict != NULL && dict->len > 0) ? 24u : 32u;
    if (src_len < min_len) {
        memcpy(dst, src_in, src_len);
        *out_mode = AXZ_CHUNK_RAW;
        return src_len;
    }

    uint64_t *ht = sc->ht64;
    uint64_t mask = axz_min_match_mask(cfg.min_match);
    bool use_dict = (dict != NULL && dict->len > 0 && dict->len <= AXZ_STATIC_DICT_SIZE &&
                     dict->len + src_len <= AXZ_CHUNK_SIZE);

    memset(ht, 0, (cfg.is_max ? AXZ_PEAK_HASH_SIZE * 2u : AXZ_PEAK_HASH_SIZE) * sizeof(uint64_t));

    const uint8_t *src = src_in;
    uint32_t dict_prefix = 0;
    uint32_t total_len   = src_len;
    if (use_dict) {
        uint8_t *work = axz_lane_dict_prepare(sc, dict);
        dict_prefix = dict->len;
        memcpy(work + dict_prefix, src_in, src_len);
        axz_peak_seed_dict(work, ht, dict, cfg.is_max, cfg.min_match);
        src = work;
        total_len = dict_prefix + src_len;
    }

    uint8_t *tok_p     = sc->tokens;
    uint8_t *off_p     = sc->offsets;
    uint8_t *olo_p     = sc->off_lo;
    uint8_t *ohi_p     = sc->off_hi;
    uint8_t *lit_p     = sc->literals;
    uint8_t *ext_off_p = sc->ext_off;
    uint32_t ext_l_len = 0, ext_m_len = 0;
    uint32_t rep0 = 1u;

    uint32_t ip          = use_dict ? dict_prefix : 1u;
    uint32_t anchor      = dict_prefix;
    uint32_t match_limit = total_len - AXZ_MIN_REMAIN;

    if (!use_dict) {
        if (cfg.is_max) axz_peak_ins6(src, 0, ht, mask);
        else            axz_peak_ins3(src, 0, ht, mask);
    }

    uint32_t step_acc = 1u << 6;
    while (ip < match_limit) {
        uint64_t cur8 = axz_load_u64(src + ip);
        uint32_t match_len = 0, match_off = 0;
        if (cfg.is_max) axz_peak_probe6(src, total_len, ip, cur8, ht, cfg.min_match, cfg.short_near, mask, &match_len, &match_off);
        else            axz_peak_probe3(src, total_len, ip, cur8, ht, cfg.min_match, cfg.short_near, mask, &match_len, &match_off);

        if (rep0 > 0 && rep0 <= ip && ((axz_load_u64(src + ip - rep0) ^ cur8) & mask) == 0) {
            uint32_t rm = axz_count_match(src + ip, src + ip - rep0, total_len - ip);
            if (rm >= cfg.min_match && (match_len < cfg.min_match || (int32_t)rm + 2 > axz_peak_score(match_len, match_off))) {
                match_len = rm;
                match_off = rep0;
            }
        }

        if (match_len < cfg.min_match) {
            ip += step_acc >> 6;
            step_acc++;
            continue;
        }

        if (match_len < cfg.lazy_cap && ip + 1u < match_limit) {
            uint32_t ip1 = ip + 1u;
            uint32_t l1 = 0, o1 = 0;
            if (cfg.is_max) axz_peak_probe6(src, total_len, ip1, axz_load_u64(src + ip1), ht, cfg.min_match, cfg.short_near, mask, &l1, &o1);
            else            axz_peak_probe3(src, total_len, ip1, axz_load_u64(src + ip1), ht, cfg.min_match, cfg.short_near, mask, &l1, &o1);
            if (l1 >= cfg.min_match && axz_peak_score(l1, o1) >= axz_peak_score(match_len, match_off) + 2) {
                ip = ip1; match_len = l1; match_off = o1;
                if (cfg.is_max && match_len < cfg.lazy_cap && ip + 1u < match_limit) {
                    uint32_t ip2 = ip + 1u;
                    uint32_t l2 = 0, o2 = 0;
                    axz_peak_probe6(src, total_len, ip2, axz_load_u64(src + ip2), ht, cfg.min_match, cfg.short_near, mask, &l2, &o2);
                    if (l2 >= cfg.min_match && axz_peak_score(l2, o2) >= axz_peak_score(match_len, match_off) + 2) {
                        ip = ip2; match_len = l2; match_off = o2;
                    }
                }
            }
        }

        step_acc = 1u << 6;
        uint32_t cur_lits = ip - anchor;
        if (cur_lits > 0) {
            memcpy(lit_p, src + anchor, cur_lits);
            lit_p += cur_lits;
        }

        uint32_t lit_code = cur_lits < 15u ? cur_lits : 15u;
        uint32_t m_excess = match_len - cfg.min_match;
        uint32_t m_code   = m_excess < 15u ? m_excess : 15u;
        *tok_p++ = (uint8_t)((lit_code << 4) | m_code);
        if (cur_lits >= 15u) axz_emit_extra_len(sc->ext_l, &ext_l_len, cur_lits - 15u);
        if (m_excess >= 15u) axz_emit_extra_len(sc->ext_m, &ext_m_len, m_excess - 15u);

        uint16_t off16;
        if (match_off < AXZ_PEAK_NEAR_LIMIT) {
            off16 = (uint16_t)match_off;
            rep0  = match_off;
        } else {
            off16 = (uint16_t)(AXZ_PEAK_NEAR_LIMIT | (match_off & AXZ_FAR_MASK));
            *ext_off_p++ = (uint8_t)(match_off >> AXZ_FAR_SHIFT);
            rep0 = 0;
        }
        axz_store_u16(off_p, off16); off_p += 2u;
        *olo_p++ = (uint8_t)(off16 & 0xFFu);
        *ohi_p++ = (uint8_t)(off16 >> 8);

        uint32_t old_ip = ip;
        ip += match_len;
        anchor = ip;
        if (ip < match_limit) {
            if (cfg.is_max) {
                if (old_ip + 1u < ip - 2u) axz_peak_ins6(src, old_ip + 1u, ht, mask);
                if (old_ip + 2u < ip - 2u) axz_peak_ins6(src, old_ip + 2u, ht, mask);
                if (ip - 3u > old_ip + 2u) axz_peak_ins6(src, ip - 3u, ht, mask);
                axz_peak_ins6(src, ip - 2u, ht, mask);
            } else {
                axz_peak_ins3(src, ip - 2u, ht, mask);
            }
        }
    }

    uint32_t tail_lits = total_len - anchor;
    if (tail_lits > 0) {
        memcpy(lit_p, src + anchor, tail_lits);
        lit_p += tail_lits;
    }

    return axz_peak_finalize(
        src_in, src_len, dst, sc, &cfg, dict, use_dict,
        (uint32_t)(tok_p - sc->tokens), (uint32_t)(lit_p - sc->literals),
        ext_l_len, ext_m_len, (uint32_t)(ext_off_p - sc->ext_off), out_mode);
}

/* ------------------------------------------------------------------------- */
/* Level 4: 16-bit Hash Chain (Depth 24) + Cost-Aware 2-Step Lazy            */
/* Emits standard AXZ Peak chunks so decode uses the same SIMD path.         */
/* ------------------------------------------------------------------------- */

#define AXZ_HC_NIL       0xFFFFFFFFu
#define AXZ_HC_MAX_CHAIN 24u

AXZ_INLINE void axz_hc_insert(const uint8_t *src, uint32_t pos, uint32_t *head, uint32_t *prev, uint64_t mask) {
    uint32_t h = axz_hc_hash(axz_load_u64(src + pos), mask);
    prev[pos] = head[h];
    head[h]   = pos;
}

AXZ_INLINE void axz_hc_probe(
    const uint8_t *src, uint32_t total_len, uint32_t pos, uint64_t cur8,
    uint32_t *head, uint32_t *prev, uint32_t rep0, uint32_t min_match, uint64_t mask,
    uint32_t *out_bl, uint32_t *out_bo
) {
    uint32_t h = axz_hc_hash(cur8, mask);
    uint32_t c = head[h];
    prev[pos]  = c;
    head[h]    = pos;

    uint32_t bl = 0, bo = 0;
    int32_t best_sc = -1;

    if (rep0 > 0 && rep0 <= pos && ((axz_load_u64(src + pos - rep0) ^ cur8) & mask) == 0) {
        uint32_t rm = axz_count_match(src + pos, src + pos - rep0, total_len - pos);
        if (rm >= min_match) {
            bl = rm; bo = rep0;
            best_sc = (int32_t)rm + 2;
        }
    }

    uint32_t steps = 0;
    uint32_t max_len = total_len - pos;
    while (c != AXZ_HC_NIL && steps < AXZ_HC_MAX_CHAIN) {
        steps++;
        uint32_t o = pos - c;
        if (o >= AXZ_WINDOW_MAX) break;
        if (((axz_load_u64(src + c) ^ cur8) & mask) == 0) {
            if (bl < min_match || (bl < max_len && src[c + bl] == src[pos + bl])) {
                uint32_t m = axz_count_match(src + pos, src + c, max_len);
                if (axz_peak_accept(m, o, min_match, 16384u)) {
                    int32_t sc = (int32_t)m - (o >= AXZ_PEAK_NEAR_LIMIT ? 2 : 0) + (o == rep0 ? 2 : 0);
                    if (sc > best_sc || (sc == best_sc && o < bo)) {
                        best_sc = sc; bl = m; bo = o;
                        if (bl >= 128u) break;
                    }
                }
            }
        }
        c = prev[c];
    }
    *out_bl = bl; *out_bo = bo;
}

static uint32_t axz_compress_chunk_hc(
    const uint8_t *src_in, uint32_t src_len, uint8_t *dst,
    axz_lane_scratch_t *sc, bool is_packet, const axz_dict_t *dict, axz_chunk_mode_t *out_mode
) {
    if (axz_is_all_zero(src_in, src_len)) {
        *out_mode = AXZ_CHUNK_ZERO;
        return 0;
    }
    uint32_t min_len = (dict != NULL && dict->len > 0) ? 24u : 32u;
    if (src_len < min_len) {
        memcpy(dst, src_in, src_len);
        *out_mode = AXZ_CHUNK_RAW;
        return src_len;
    }
    if (!axz_lane_scratch_ensure_hc(sc)) {
        return axz_compress_chunk_peak(src_in, src_len, dst, sc, 3, is_packet, dict, out_mode);
    }

    axz_peak_cfg_t cfg = axz_peak_config_for_level(4, is_packet);
    uint32_t min_m = cfg.min_match;
    uint64_t mask  = axz_min_match_mask(min_m);
    uint32_t *head = sc->hc_head;
    uint32_t *prev = sc->hc_prev;
    memset(head, 0xFF, AXZ_HC_HASH_SIZE * sizeof(uint32_t));

    bool use_dict = (dict != NULL && dict->len > 0 && dict->len <= AXZ_STATIC_DICT_SIZE &&
                     dict->len + src_len <= AXZ_CHUNK_SIZE);
    const uint8_t *src = src_in;
    uint32_t dict_prefix = 0;
    uint32_t total_len   = src_len;
    if (use_dict) {
        uint8_t *work = axz_lane_dict_prepare(sc, dict);
        dict_prefix = dict->len;
        memcpy(work + dict_prefix, src_in, src_len);
        uint32_t dlim = dict_prefix > 8u ? dict_prefix - 8u : 0u;
        for (uint32_t p = 0; p < dlim; p++) {
            axz_hc_insert(work, p, head, prev, mask);
        }
        src = work;
        total_len = dict_prefix + src_len;
    }

#ifdef AXZ_EXP_WINDOW
    if (!use_dict && !is_packet && axz_exp_hist > 0) {
        uint32_t hist = axz_exp_hist;
        src = src_in - hist;
        dict_prefix = hist;
        total_len = hist + src_len;
        for (uint32_t p = 0; p < hist; p++) {
            axz_hc_insert(src, p, head, prev, mask);
        }
    }
#endif

    uint8_t *tok_p     = sc->tokens;
    uint8_t *off_p     = sc->offsets;
    uint8_t *olo_p     = sc->off_lo;
    uint8_t *ohi_p     = sc->off_hi;
    uint8_t *lit_p     = sc->literals;
    uint8_t *ext_off_p = sc->ext_off;
    uint32_t ext_l_len = 0, ext_m_len = 0;
    uint32_t rep0 = 1u;

    uint32_t ip          = (dict_prefix > 0) ? dict_prefix : 1u;
    uint32_t anchor      = dict_prefix;
    uint32_t match_limit = total_len - AXZ_MIN_REMAIN;
    if (dict_prefix == 0) axz_hc_insert(src, 0, head, prev, mask);

    while (ip < match_limit) {
        uint32_t match_len = 0, match_off = 0;
        axz_hc_probe(src, total_len, ip, axz_load_u64(src + ip), head, prev, rep0, min_m, mask, &match_len, &match_off);
        if (match_len < min_m) {
            uint32_t miss = ip - anchor;
            ip += 1u + (miss >> 7);
            continue;
        }

        if (match_len < cfg.lazy_cap && ip + 1u < match_limit) {
            uint32_t l1 = 0, o1 = 0;
            axz_hc_probe(src, total_len, ip + 1u, axz_load_u64(src + ip + 1u), head, prev, rep0, min_m, mask, &l1, &o1);
            int32_t s0 = (int32_t)match_len - (match_off >= AXZ_PEAK_NEAR_LIMIT ? 2 : 0) + (match_off == rep0 ? 2 : 0);
            int32_t s1 = (int32_t)l1 - (o1 >= AXZ_PEAK_NEAR_LIMIT ? 2 : 0) + (o1 == rep0 ? 2 : 0);
            if (l1 >= min_m && s1 >= s0 + 2) {
                ip++; match_len = l1; match_off = o1; s0 = s1;
                if (match_len < cfg.lazy_cap && ip + 1u < match_limit) {
                    uint32_t l2 = 0, o2 = 0;
                    axz_hc_probe(src, total_len, ip + 1u, axz_load_u64(src + ip + 1u), head, prev, rep0, min_m, mask, &l2, &o2);
                    int32_t s2 = (int32_t)l2 - (o2 >= AXZ_PEAK_NEAR_LIMIT ? 2 : 0) + (o2 == rep0 ? 2 : 0);
                    if (l2 >= min_m && s2 >= s0 + 2) {
                        ip++; match_len = l2; match_off = o2;
                    }
                }
            }
        }

        uint32_t cur_lits = ip - anchor;
        if (cur_lits > 0) {
            memcpy(lit_p, src + anchor, cur_lits);
            lit_p += cur_lits;
        }

        uint32_t lit_code = cur_lits < 15u ? cur_lits : 15u;
        uint32_t m_excess = match_len - min_m;
        uint32_t m_code   = m_excess < 15u ? m_excess : 15u;
        *tok_p++ = (uint8_t)((lit_code << 4) | m_code);
        if (cur_lits >= 15u) axz_emit_extra_len(sc->ext_l, &ext_l_len, cur_lits - 15u);
        if (m_excess >= 15u) axz_emit_extra_len(sc->ext_m, &ext_m_len, m_excess - 15u);

        uint16_t off16;
        if (match_off < AXZ_PEAK_NEAR_LIMIT) {
            off16 = (uint16_t)match_off;
            rep0  = match_off;
        } else {
            off16 = (uint16_t)(AXZ_PEAK_NEAR_LIMIT | (match_off & AXZ_FAR_MASK));
            *ext_off_p++ = (uint8_t)(match_off >> AXZ_FAR_SHIFT);
            rep0 = 0;
        }
        axz_store_u16(off_p, off16); off_p += 2u;
        *olo_p++ = (uint8_t)(off16 & 0xFFu);
        *ohi_p++ = (uint8_t)(off16 >> 8);

        uint32_t next_ip = ip + match_len;
        uint32_t ins_end = next_ip < match_limit ? next_ip : match_limit;
        if (match_len <= 64u) {
            for (uint32_t p = ip + 1u; p < ins_end; p++) axz_hc_insert(src, p, head, prev, mask);
        } else {
            for (uint32_t p = ip + 1u; p < ip + 16u && p < ins_end; p++) axz_hc_insert(src, p, head, prev, mask);
            uint32_t tail_s = ins_end > 16u ? ins_end - 16u : ip + 1u;
            if (tail_s < ip + 16u) tail_s = ip + 16u;
            for (uint32_t p = tail_s; p < ins_end; p++) axz_hc_insert(src, p, head, prev, mask);
        }
        ip = next_ip;
        anchor = ip;
    }

    uint32_t tail_lits = total_len - anchor;
    if (tail_lits > 0) {
        memcpy(lit_p, src + anchor, tail_lits);
        lit_p += tail_lits;
    }

    return axz_peak_finalize(
        src_in, src_len, dst, sc, &cfg, dict, use_dict,
        (uint32_t)(tok_p - sc->tokens), (uint32_t)(lit_p - sc->literals),
        ext_l_len, ext_m_len, (uint32_t)(ext_off_p - sc->ext_off), out_mode);
}

/* ------------------------------------------------------------------------- */
/* Level 5: Forward DP Optimal Parser (Depth 48, min_match=4, Nib Cost)      */
/* Emits standard AXZ Peak chunks so decode uses the same SIMD path.         */
/* ------------------------------------------------------------------------- */

#ifndef AXZ_DP_MAX_CHAIN
#define AXZ_DP_MAX_CHAIN 32u
#endif
#define AXZ_DP_RELAX_CAP 32u
#define AXZ_DP_SKIP_LEN  128u
#define AXZ_DP_INF       0x3FFFFFFFu
/* Shortest match the level-5 parser emits. With AXZ_EXP_MM3 a 3-byte match is allowed at the repeat
   distance, or at a distance below AXZ_MM3_NEAR where it still costs less than three literals. */
#ifdef AXZ_EXP_MM3
#define AXZ_DP_MM 3u
#else
#define AXZ_DP_MM 4u
#endif
#ifndef AXZ_MM3_NEAR
#define AXZ_MM3_NEAR 256u
#endif

AXZ_INLINE uint32_t axz_dp_match_cost(uint32_t mlen, uint32_t moff, uint32_t cur_rep0) {
    uint32_t cost;
    if (moff == cur_rep0) {
        cost = 18u; /* ~1 B token + 1 bit Rep0 mask */
    } else if (moff < 256u) {
        cost = 38u; /* ~1 B token + off_lo + zero off_hi */
#ifdef AXZ_EXP_BIGFAR
    } else if (moff < AXZ_BIGFAR_NEAR_LIMIT) {
        cost = 44u;
    } else if (moff < (1u << (AXZ_FAR_SHIFT + 8u))) {
        cost = 60u;
    } else {
        cost = 76u; /* token + off16 + 2 distance bytes */
    }
#else
    } else if (moff < AXZ_PEAK_NEAR_LIMIT) {
        cost = 44u; /* ~1 B token + 2 B near offset */
    } else {
        cost = 60u; /* ~1 B token + 2 B off16 + 1 B ext_off */
    }
#endif
    uint32_t exc = mlen - AXZ_DP_MM;
    if (exc >= 15u) {
        cost += 16u * (1u + (exc - 15u) / 255u);
    }
#ifdef AXZ_DP_SEQ_COST
    cost += AXZ_DP_SEQ_COST; /* decode-time price of emitting one more sequence */
#endif
    return cost;
}

static bool axz_dp_looks_incompressible(const uint8_t *src, uint32_t len) {
    if (len < 4096u) return false;
    uint32_t probe_ht[2048];
    memset(probe_ht, 0xFF, sizeof(probe_ht));
    uint32_t hits = 0;
    uint32_t lim = len - 8u;
    for (uint32_t p = 0; p < lim; p += 8u) {
        uint32_t v = axz_load_u32(src + p);
        uint32_t h = (v * 2654435761u) >> 21;
        uint32_t prev_p = probe_ht[h];
        probe_ht[h] = p;
        if (prev_p != AXZ_HC_NIL && axz_load_u32(src + prev_p) == v) {
            hits++;
        }
    }
    return hits * 64u < (len >> 3);
}

static uint32_t axz_compress_chunk_dp(
    const uint8_t *src_in, uint32_t src_len, uint8_t *dst,
    axz_lane_scratch_t *sc, bool is_packet, const axz_dict_t *dict, axz_chunk_mode_t *out_mode
) {
    if (axz_is_all_zero(src_in, src_len)) {
        *out_mode = AXZ_CHUNK_ZERO;
        return 0;
    }
    uint32_t min_len = (dict != NULL && dict->len > 0) ? 24u : 32u;
    if (src_len < min_len) {
        memcpy(dst, src_in, src_len);
        *out_mode = AXZ_CHUNK_RAW;
        return src_len;
    }
    bool use_dict = (dict != NULL && dict->len > 0 && dict->len <= AXZ_STATIC_DICT_SIZE &&
                     dict->len + src_len <= AXZ_CHUNK_SIZE);
    if (!use_dict && !is_packet && axz_dp_looks_incompressible(src_in, src_len)) {
        return axz_compress_chunk_hc(src_in, src_len, dst, sc, is_packet, dict, out_mode);
    }
    if (!axz_lane_scratch_ensure_dp(sc)) {
        return axz_compress_chunk_hc(src_in, src_len, dst, sc, is_packet, dict, out_mode);
    }

    axz_peak_cfg_t cfg = axz_peak_config_for_level(5, is_packet);
#ifdef AXZ_EXP_MM3
    if (!axz_lane_scratch_ensure_mm3(sc)) {
        return axz_compress_chunk_hc(src_in, src_len, dst, sc, is_packet, dict, out_mode);
    }
    uint32_t *mm3 = sc->mm3_tab;
    memset(mm3, 0xFF, ((size_t)1u << AXZ_MM3_HASH_BITS) * sizeof(uint32_t));
    cfg.min_match = 3u;
#define AXZ_MM3_HASH(v4) ((((v4) & 0xFFFFFFu) * 2654435761u) >> (32u - AXZ_MM3_HASH_BITS))
#endif
#if defined(AXZ_EXP_MINDIST)
    if (AXZ_EXP_MINDIST >= 32u && !is_packet) cfg.extra_flags |= (uint8_t)AXZ_PEAK_FLAG_MIN_DIST32;
#endif
    uint32_t *head     = sc->hc_head;
    uint32_t *prev     = sc->hc_prev;
    uint32_t *dp_price = sc->dp_price;
    uint32_t *dp_mlen  = sc->dp_mlen;
    uint32_t *dp_moff  = sc->dp_moff;
    uint32_t *dp_rep0  = sc->dp_rep0;
    memset(head, 0xFF, AXZ_HC_HASH_SIZE * sizeof(uint32_t));

    const uint8_t *src = src_in;
    uint32_t dict_prefix = 0;
    uint32_t total_len   = src_len;
    if (use_dict) {
        uint8_t *work = axz_lane_dict_prepare(sc, dict);
        dict_prefix = dict->len;
        memcpy(work + dict_prefix, src_in, src_len);
        uint32_t dlim = dict_prefix > 4u ? dict_prefix - 4u : 0u;
        for (uint32_t p = 0; p < dlim; p++) {
            axz_hc_insert(work, p, head, prev, AXZ_MASK4);
        }
        src = work;
        total_len = dict_prefix + src_len;
    }

#ifdef AXZ_EXP_WINDOW
    if (!use_dict && !is_packet && axz_exp_hist > 0) {
        uint32_t hist = axz_exp_hist;
        src = src_in - hist;
        dict_prefix = hist;
        total_len = hist + src_len;
        for (uint32_t p = 0; p < hist; p++) {
            axz_hc_insert(src, p, head, prev, AXZ_MASK4);
        }
#ifdef AXZ_EXP_MM3
        for (uint32_t p = hist > AXZ_MM3_NEAR ? hist - AXZ_MM3_NEAR : 0u; p < hist; p++) {
            mm3[AXZ_MM3_HASH(axz_load_u32(src + p))] = p;
        }
#endif
    }
#endif

#ifdef AXZ_EXP_LONGWIN
    /* Long-distance candidates: one table per strip holding the last position of each 8-byte hash.
       Positions are absolute within the strip; abs0 is the strip position of src[0]. */
#ifndef AXZ_LD_SAMPLE
#define AXZ_LD_SAMPLE 8u                /* one position in this many is an anchor (power of two) */
#endif
#ifndef AXZ_LD_MIN
#define AXZ_LD_MIN 8u
#endif
    uint32_t *ld = NULL;
    uint32_t abs0 = 0, ld_shift = 0;
    if (!use_dict && !is_packet && axz_exp_ld_ok && axz_exp_strip_off >= dict_prefix) {
        if (axz_exp_ld_reset) {
            /* first parsed chunk of a strip: size the table to the strip's anchor count and clear it */
            axz_exp_ld_reset = false;
            if (axz_lane_scratch_ensure_ld(sc, axz_exp_strip_len / AXZ_LD_SAMPLE)) {
                memset(sc->ld_tab, 0xFF, ((size_t)1u << sc->ld_bits) * sizeof(uint32_t));
            }
        }
        if (sc->ld_tab != NULL && sc->ld_bits != 0u) {
            ld = sc->ld_tab;
            ld_shift = 64u - sc->ld_bits;
            abs0 = axz_exp_strip_off - dict_prefix;
        }
    }
#define AXZ_LD_HASH(v8) ((uint32_t)(((v8) * 0x9E3779B97F4A7C15ull) >> ld_shift))
#define AXZ_LD_SAMPLED(v8) ((((uint32_t)(((v8) * 0x9E3779B97F4A7C15ull) >> 24)) & (AXZ_LD_SAMPLE - 1u)) == 0u)
    uint32_t ld_last_o = 0, ld_last_end = 0;
#endif

    /* Chunk-adaptive literal cost table (1/16-byte units, 1 byte = 16) */
    uint8_t top_syms[63];
    uint32_t h15 = 0, h31 = 0, h63 = 0;
    axz_peak_top63(src + dict_prefix, src_len, top_syms, &h15, &h31, &h63);
    uint32_t lit_cost[256];
    for (uint32_t i = 0; i < 256u; i++) lit_cost[i] = 16u;
    if (h63 * 2u > src_len) {
        uint32_t c15 = (h15 * 4u > src_len * 3u) ? 8u : 9u;
        for (uint32_t i = 0; i < 15u; i++)  lit_cost[top_syms[i]] = c15;
        for (uint32_t i = 15u; i < 31u; i++) lit_cost[top_syms[i]] = 11u;
        for (uint32_t i = 31u; i < 63u; i++) lit_cost[top_syms[i]] = 13u;
    }

    /* Initialize forward DP states */
    for (uint32_t i = dict_prefix + 1u; i <= total_len; i++) {
        dp_price[i] = AXZ_DP_INF;
    }
    dp_price[dict_prefix] = 0u;
    dp_mlen[dict_prefix]  = 0u;
    dp_moff[dict_prefix]  = 0u;
    dp_rep0[dict_prefix]  = 1u;

    uint32_t match_limit = total_len - AXZ_MIN_REMAIN;

    for (uint32_t pos = dict_prefix; pos < total_len; pos++) {
        uint32_t cur_p = dp_price[pos];
        if (cur_p == AXZ_DP_INF) continue;
        uint32_t cur_rep0 = dp_rep0[pos];

        /* 1. Literal transition pos -> pos + 1 */
        uint32_t lp = cur_p + lit_cost[src[pos]];
        if (lp < dp_price[pos + 1u]) {
            dp_price[pos + 1u] = lp;
            dp_mlen[pos + 1u]  = 0u;
            dp_moff[pos + 1u]  = 0u;
            dp_rep0[pos + 1u]  = cur_rep0;
        }

        if (pos >= match_limit) continue;

        /* 2. Hash chain probe + match relaxations */
        uint64_t cur8 = axz_load_u64(src + pos);
        uint32_t cur4 = (uint32_t)cur8;
        uint32_t h    = axz_hc_hash(cur8, AXZ_MASK4);
        uint32_t c    = head[h];
        prev[pos]     = c;
        head[h]       = pos;

        uint32_t max_len = total_len - pos;
        uint32_t best_len = 3u;
        uint32_t best_off = 0u;

        /* Check Rep0 first */
#ifndef AXZ_EXP_MINDIST
#define AXZ_EXP_MINDIST 1u
#endif
#ifndef AXZ_EXP_MAXDIST
#define AXZ_EXP_MAXDIST 0xFFFFFFFFu
#endif
#ifdef AXZ_EXP_MM3
        {
            /* nearest earlier position with the same three bytes */
            uint32_t h3 = AXZ_MM3_HASH(cur4);
            uint32_t c3 = mm3[h3];
            mm3[h3] = pos;
            if (c3 != AXZ_HC_NIL) {
                uint32_t o3 = pos - c3;
                if (o3 >= AXZ_EXP_MINDIST && o3 < AXZ_MM3_NEAR && o3 != cur_rep0 &&
                    ((axz_load_u32(src + c3) ^ cur4) & 0xFFFFFFu) == 0u) {
                    uint32_t mp = cur_p + axz_dp_match_cost(3u, o3, cur_rep0);
                    if (mp < dp_price[pos + 3u]) {
                        dp_price[pos + 3u] = mp;
                        dp_mlen[pos + 3u]  = 3u;
                        dp_moff[pos + 3u]  = o3;
                        dp_rep0[pos + 3u]  = o3;
                    }
                }
            }
        }
        if (cur_rep0 >= AXZ_EXP_MINDIST && cur_rep0 <= pos &&
            ((axz_load_u32(src + pos - cur_rep0) ^ cur4) & 0xFFFFFFu) == 0u) {
            /* axz_count_match takes the first four bytes as already equal */
            uint32_t rm = (axz_load_u32(src + pos - cur_rep0) == cur4)
                          ? axz_count_match(src + pos, src + pos - cur_rep0, max_len) : 3u;
#else
        if (cur_rep0 >= AXZ_EXP_MINDIST && cur_rep0 <= pos && axz_load_u32(src + pos - cur_rep0) == cur4) {
            uint32_t rm = axz_count_match(src + pos, src + pos - cur_rep0, max_len);
#endif
            uint32_t cap = rm < AXZ_DP_RELAX_CAP ? rm : AXZ_DP_RELAX_CAP;
            for (uint32_t k = AXZ_DP_MM; k <= cap; k++) {
                uint32_t mp = cur_p + axz_dp_match_cost(k, cur_rep0, cur_rep0);
                if (mp < dp_price[pos + k]) {
                    dp_price[pos + k] = mp;
                    dp_mlen[pos + k]  = k;
                    dp_moff[pos + k]  = cur_rep0;
                    dp_rep0[pos + k]  = cur_rep0;
                }
            }
            if (rm > AXZ_DP_RELAX_CAP) {
                uint32_t mp = cur_p + axz_dp_match_cost(rm, cur_rep0, cur_rep0);
                if (mp < dp_price[pos + rm]) {
                    dp_price[pos + rm] = mp;
                    dp_mlen[pos + rm]  = rm;
                    dp_moff[pos + rm]  = cur_rep0;
                    dp_rep0[pos + rm]  = cur_rep0;
                }
            }
            best_len = rm;
            best_off = cur_rep0;
        }

        /* Walk hash chain newest-to-oldest (so first hit for each length has smallest offset) */
        uint32_t steps = 0;
        while (c != AXZ_HC_NIL && steps < AXZ_DP_MAX_CHAIN && best_len < AXZ_DP_SKIP_LEN) {
            steps++;
            uint32_t o = pos - c;
            if (o >= AXZ_WINDOW_MAX) break;
            if (o >= AXZ_EXP_MINDIST && o <= AXZ_EXP_MAXDIST && axz_load_u32(src + c) == cur4 &&
                (best_len < 4u || (best_len < max_len && src[c + best_len] == src[pos + best_len]))) {
                uint32_t m = axz_count_match(src + pos, src + c, max_len);
                if (m > best_len) {
#ifdef AXZ_EXP_BIGFAR
                    uint32_t nrep = (o < AXZ_BIGFAR_NEAR_LIMIT) ? o : 0u;
#else
                    uint32_t nrep = (o < AXZ_PEAK_NEAR_LIMIT) ? o : 0u;
#endif
                    uint32_t cap = m < AXZ_DP_RELAX_CAP ? m : AXZ_DP_RELAX_CAP;
                    for (uint32_t k = best_len + 1u; k <= cap; k++) {
                        uint32_t mp = cur_p + axz_dp_match_cost(k, o, cur_rep0);
                        if (mp < dp_price[pos + k]) {
                            dp_price[pos + k] = mp;
                            dp_mlen[pos + k]  = k;
                            dp_moff[pos + k]  = o;
                            dp_rep0[pos + k]  = nrep;
                        }
                    }
                    if (m > AXZ_DP_RELAX_CAP) {
                        uint32_t mp = cur_p + axz_dp_match_cost(m, o, cur_rep0);
                        if (mp < dp_price[pos + m]) {
                            dp_price[pos + m] = mp;
                            dp_mlen[pos + m]  = m;
                            dp_moff[pos + m]  = o;
                            dp_rep0[pos + m]  = nrep;
                        }
                    }
                    best_len = m;
                    best_off = o;
                }
            }
            c = prev[c];
        }

#ifdef AXZ_EXP_LONGWIN
        if (ld && AXZ_LD_SAMPLED(cur8)) {
            /* Only anchors enter the table: positions whose 8 bytes hash to a fixed pattern. Both copies of
               a repeat pick the same anchors, so the table reaches AXZ_LD_SAMPLE times further back for
               its size. An anchor can sit anywhere inside the repeat, hence the walk back below. */
            uint32_t h2   = AXZ_LD_HASH(cur8);
            uint32_t cand = ld[h2];
            uint32_t apos = abs0 + pos;
            ld[h2] = apos;
            if (cand != AXZ_HC_NIL && cand < apos) {
                uint32_t o = apos - cand;
                /* only distances that reach behind the local buffer; the chain covers the rest */
                if (o > pos && o < (1u << (AXZ_FAR_SHIFT + 16u)) && axz_load_u64(src + pos - o) == cur8 &&
                    !(o == ld_last_o && pos < ld_last_end)) {
                    uint32_t fwd = axz_count_match(src + pos, src + pos - o, max_len);
                    uint32_t back = 0, back_max = pos - dict_prefix;
                    if (back_max > cand) back_max = cand;                /* the source stays inside the strip */
                    const uint8_t *cp = src + pos, *sp = src + pos - o;
                    while (back < back_max && *(cp - back - 1) == *(sp - back - 1)) back++;
                    while (back > 0 && dp_price[pos - back] == AXZ_DP_INF) back--;
                    uint32_t q = pos - back, m = back + fwd;
                    ld_last_o = o; ld_last_end = pos + fwd;
                    /* a far source costs a cache miss at decode time, so it has to pay for itself in length */
                    if (m >= AXZ_LD_MIN && (back > 0 || m > best_len)) {
                        uint32_t qp = dp_price[q], qrep = dp_rep0[q];
                        uint32_t k0 = back + 1u > AXZ_LD_MIN ? back + 1u : AXZ_LD_MIN;   /* targets after pos only */
                        if (back == 0 && k0 < best_len + 1u) k0 = best_len + 1u;
                        uint32_t cap = m < k0 + AXZ_DP_RELAX_CAP ? m : k0 + AXZ_DP_RELAX_CAP;
                        for (uint32_t k = k0; k <= cap; k++) {
                            uint32_t mp = qp + axz_dp_match_cost(k, o, qrep);
                            if (mp < dp_price[q + k]) {
                                dp_price[q + k] = mp; dp_mlen[q + k] = k; dp_moff[q + k] = o; dp_rep0[q + k] = 0u;
                            }
                        }
                        if (m > cap) {
                            uint32_t mp = qp + axz_dp_match_cost(m, o, qrep);
                            if (mp < dp_price[q + m]) {
                                dp_price[q + m] = mp; dp_mlen[q + m] = m; dp_moff[q + m] = o; dp_rep0[q + m] = 0u;
                            }
                        }
                        if (fwd > best_len) { best_len = fwd; best_off = o; }
                    }
                }
            }
        }
#endif

        /* Fast-skip long matches (>= AXZ_DP_SKIP_LEN) to keep repetitive inputs fast */
        if (best_len >= AXZ_DP_SKIP_LEN && best_off > 0u) {
            uint32_t end_p = pos + best_len;
            uint32_t ins_end = end_p < match_limit ? end_p : match_limit;
            for (uint32_t p = pos + 1u; p < pos + 16u && p < ins_end; p++) {
                axz_hc_insert(src, p, head, prev, AXZ_MASK4);
            }
            uint32_t tail_s = ins_end > 16u ? ins_end - 16u : pos + 1u;
            if (tail_s < pos + 16u) tail_s = pos + 16u;
            for (uint32_t p = tail_s; p < ins_end; p++) {
                axz_hc_insert(src, p, head, prev, AXZ_MASK4);
            }
#ifdef AXZ_EXP_LONGWIN
            if (ld) {
                /* keep the long-distance table dense enough across skipped spans */
                for (uint32_t p = pos + 1u; p < ins_end; p++) {
                    uint64_t v8 = axz_load_u64(src + p);
                    if (AXZ_LD_SAMPLED(v8)) ld[AXZ_LD_HASH(v8)] = abs0 + p;
                }
            }
#endif
            /* Only skip ahead if no intermediate position already holds a cheaper path */
            pos = end_p - 1u;
        }
    }

    /* Backward trace: reuse dp_price[] to collect matched endpoints in reverse order */
    uint32_t n_seq = 0;
    uint32_t cur = total_len;
    while (cur > dict_prefix) {
        uint32_t ml = dp_mlen[cur];
        if (ml == 0u) {
            cur--;
        } else {
            dp_price[n_seq++] = cur;
            cur -= ml;
        }
    }

    /* Emit tokens/offsets/literals in forward order */
    uint8_t *tok_p     = sc->tokens;
    uint8_t *off_p     = sc->offsets;
    uint8_t *olo_p     = sc->off_lo;
    uint8_t *ohi_p     = sc->off_hi;
    uint8_t *lit_p     = sc->literals;
    uint8_t *ext_off_p = sc->ext_off;
#ifdef AXZ_EXP_BIGFAR
    uint8_t *ext_b_p   = sc->tmp_offh;      /* second distance plane, free until finalize */
#endif
    uint32_t ext_l_len = 0, ext_m_len = 0;
    uint32_t anchor    = dict_prefix;

    for (uint32_t idx = n_seq; idx > 0u; idx--) {
        uint32_t end_p     = dp_price[idx - 1u];
        uint32_t match_len = dp_mlen[end_p];
        uint32_t match_off = dp_moff[end_p];
        uint32_t ip        = end_p - match_len;
#ifdef AXZ_EXP_MATCHCAP
        /* Split a long match into pieces of at most AXZ_EXP_MATCHCAP bytes at the same distance. */
        uint32_t full_end = end_p;
        uint32_t piece_ip = ip;
      axz_next_piece:
        ip = piece_ip;
        match_len = full_end - piece_ip;
        if (match_len > AXZ_EXP_MATCHCAP) {
            match_len = AXZ_EXP_MATCHCAP;
            if (full_end - piece_ip - match_len < 4u) match_len = full_end - piece_ip - 4u;
        }
        end_p = ip + match_len;
        piece_ip = end_p;
#endif

        uint32_t cur_lits = ip - anchor;
        if (cur_lits > 0u) {
            memcpy(lit_p, src + anchor, cur_lits);
            lit_p += cur_lits;
        }

#ifdef AXZ_DBG_STATS
        axz_dbg_c[0]++; if (match_off < 16u) axz_dbg_c[1]++; else if (match_off < 32u) axz_dbg_c[2]++;
        if (match_len > 32u) axz_dbg_c[3+0]++; /* reuse slot 3 */
        if (match_len > 32u) axz_dbg_c[9] += (match_len - 1u) / 32u;
        if (cur_lits >= 7u) axz_dbg_c[10]++;
        if (cur_lits >= 15u) axz_dbg_c[11] += 1u + (cur_lits - 15u) / 255u;
        if (match_len - AXZ_DP_MM >= 15u) axz_dbg_c[12] += 1u + (match_len - AXZ_DP_MM - 15u) / 255u;
        if (cur_lits >= 7u) axz_dbg_c[13] += 1u + (cur_lits - 7u) / 255u;
        if (cur_lits > 32u || match_len > 32u) axz_dbg_c[3]++;
        if (cur_lits >= 15u) axz_dbg_c[4]++; if (match_len - AXZ_DP_MM >= 15u) axz_dbg_c[5]++;
        if (match_len <= 8u) axz_dbg_c[6]++; if (cur_lits == 0u) axz_dbg_c[7]++;
        if (match_off >= AXZ_PEAK_NEAR_LIMIT) axz_dbg_c[8]++;
#endif
        uint32_t lit_code = cur_lits < 15u ? cur_lits : 15u;
        uint32_t m_excess = match_len - AXZ_DP_MM;
        uint32_t m_code   = m_excess < 15u ? m_excess : 15u;
        *tok_p++ = (uint8_t)((lit_code << 4) | m_code);
        if (cur_lits >= 15u) axz_emit_extra_len(sc->ext_l, &ext_l_len, cur_lits - 15u);
        if (m_excess >= 15u) axz_emit_extra_len(sc->ext_m, &ext_m_len, m_excess - 15u);

        uint16_t off16;
#ifdef AXZ_EXP_BIGFAR
        if (match_off < AXZ_BIGFAR_NEAR_LIMIT) {
            off16 = (uint16_t)match_off;
        } else if (match_off < (1u << (AXZ_FAR_SHIFT + 8u))) {
            off16 = (uint16_t)(AXZ_BIGFAR_NEAR_LIMIT | (match_off & AXZ_FAR_MASK));
            *ext_off_p++ = (uint8_t)(match_off >> AXZ_FAR_SHIFT);
        } else {
            off16 = (uint16_t)(AXZ_PEAK_NEAR_LIMIT | (match_off & AXZ_FAR_MASK));
            *ext_off_p++ = (uint8_t)(match_off >> AXZ_FAR_SHIFT);
            *ext_b_p++   = (uint8_t)(match_off >> (AXZ_FAR_SHIFT + 8u));
        }
#else
        if (match_off < AXZ_PEAK_NEAR_LIMIT) {
            off16 = (uint16_t)match_off;
        } else {
            off16 = (uint16_t)(AXZ_PEAK_NEAR_LIMIT | (match_off & AXZ_FAR_MASK));
            *ext_off_p++ = (uint8_t)(match_off >> AXZ_FAR_SHIFT);
        }
#endif
        axz_store_u16(off_p, off16); off_p += 2u;
        *olo_p++ = (uint8_t)(off16 & 0xFFu);
        *ohi_p++ = (uint8_t)(off16 >> 8);

        anchor = end_p;
#ifdef AXZ_EXP_MATCHCAP
        if (piece_ip < full_end) goto axz_next_piece;
#endif
    }

    uint32_t tail_lits = total_len - anchor;
    if (tail_lits > 0u) {
        memcpy(lit_p, src + anchor, tail_lits);
        lit_p += tail_lits;
    }

#ifdef AXZ_EXP_BIGFAR
    {
        /* ext region becomes [u32 nA][plane A][plane B]; empty when there is no mid or far distance */
        uint32_t na = (uint32_t)(ext_off_p - sc->ext_off);
        uint32_t nb = (uint32_t)(ext_b_p - sc->tmp_offh);
        if (na > 0u) {
            memmove(sc->ext_off + 4u, sc->ext_off, na);
            axz_store_u32(sc->ext_off, na);
            memcpy(sc->ext_off + 4u + na, sc->tmp_offh, nb);
            ext_off_p = sc->ext_off + 4u + na + nb;
        }
        cfg.extra_flags |= (uint8_t)AXZ_PEAK_FLAG_BIGFAR;
    }
#endif
    return axz_peak_finalize(
        src_in, src_len, dst, sc, &cfg, dict, use_dict,
        (uint32_t)(tok_p - sc->tokens), (uint32_t)(lit_p - sc->literals),
        ext_l_len, ext_m_len, (uint32_t)(ext_off_p - sc->ext_off), out_mode);
}

/* ------------------------------------------------------------------------- */
/* AXZ_LEVEL_TURBO Compressor                                                */
/* ------------------------------------------------------------------------- */

AXZ_INLINE bool axz_turbo_accept(uint32_t mlen, uint32_t moff) {
    if (mlen >= 10u) return true;
    if (mlen >= 7u)  return moff < 32768u;
    return mlen == 6u && moff < 8192u;
}

static uint32_t axz_compress_chunk_turbo(
    const uint8_t *src, uint32_t src_len, uint8_t *dst,
    axz_lane_scratch_t *sc, axz_chunk_mode_t *out_mode
) {
    if (axz_is_all_zero(src, src_len)) { *out_mode = AXZ_CHUNK_ZERO; return 0; }
    if (src_len < 32u) { memcpy(dst, src, src_len); *out_mode = AXZ_CHUNK_RAW; return src_len; }

    uint64_t *ht = sc->ht64;
    memset(ht, 0, AXZ_TURBO_HASH_SIZE * sizeof(uint64_t));

    uint8_t *tok_p     = sc->tokens;
    uint8_t *off_p     = sc->offsets;
    uint8_t *lit_p     = sc->literals;
    uint8_t *ext_off_p = sc->ext_off;
    uint32_t ext_l_len = 0, ext_m_len = 0;

    uint32_t ip = 1u, anchor = 0u;
    uint32_t match_limit = src_len - AXZ_MIN_REMAIN;
    ht[axz_turbo_hash6(axz_load_u64(src))] = 0;
    uint32_t step_acc = 1u << 6;

    while (ip < match_limit) {
        uint64_t cur8 = axz_load_u64(src + ip);
        uint32_t h = axz_turbo_hash6(cur8);
        uint64_t entry = ht[h];
        ht[h] = (entry << 32) | (uint64_t)ip;
        uint32_t s0 = (uint32_t)entry;
        uint32_t s1 = (uint32_t)(entry >> 32);
        uint32_t match_len = 0, match_off = 0;

        if (s0 < ip && ((axz_load_u64(src + s0) ^ cur8) & AXZ_MASK6) == 0) {
            uint32_t m0 = axz_count_match(src + ip, src + s0, src_len - ip);
            uint32_t o0 = ip - s0;
            if (axz_turbo_accept(m0, o0)) { match_len = m0; match_off = o0; }
        }
        if (s1 != s0 && s1 < ip && ((axz_load_u64(src + s1) ^ cur8) & AXZ_MASK6) == 0) {
            uint32_t m1 = axz_count_match(src + ip, src + s1, src_len - ip);
            uint32_t o1 = ip - s1;
            if (axz_turbo_accept(m1, o1) && m1 > match_len) { match_len = m1; match_off = o1; }
        }

        if (match_len < AXZ_TURBO_MIN_MATCH) {
            ip += step_acc >> 6;
            step_acc++;
            continue;
        }

        if (match_len < 32u && ip + 1u < match_limit) {
            uint32_t ip1 = ip + 1u;
            uint64_t next8 = axz_load_u64(src + ip1);
            uint32_t h1 = axz_turbo_hash6(next8);
            uint64_t e1 = ht[h1];
            ht[h1] = (e1 << 32) | (uint64_t)ip1;
            uint32_t c0 = (uint32_t)e1, c1 = (uint32_t)(e1 >> 32);
            uint32_t b1_len = 0, b1_off = 0;
            if (c0 < ip1 && ((axz_load_u64(src + c0) ^ next8) & AXZ_MASK6) == 0) {
                uint32_t m0 = axz_count_match(src + ip1, src + c0, src_len - ip1);
                uint32_t o0 = ip1 - c0;
                if (axz_turbo_accept(m0, o0)) { b1_len = m0; b1_off = o0; }
            }
            if (c1 != c0 && c1 < ip1 && ((axz_load_u64(src + c1) ^ next8) & AXZ_MASK6) == 0) {
                uint32_t m1 = axz_count_match(src + ip1, src + c1, src_len - ip1);
                uint32_t o1 = ip1 - c1;
                if (axz_turbo_accept(m1, o1) && m1 > b1_len) { b1_len = m1; b1_off = o1; }
            }
            uint32_t extra_pen = (b1_off >= 32768u && match_off < 32768u) ? 1u : 0u;
            if (b1_len >= match_len + 2u + extra_pen) { ip = ip1; match_len = b1_len; match_off = b1_off; }
        }

        step_acc = 1u << 6;
        uint32_t cur_lits = ip - anchor;
        if (cur_lits > 0) { memcpy(lit_p, src + anchor, cur_lits); lit_p += cur_lits; }

        uint32_t lit_code = cur_lits < 15u ? cur_lits : 15u;
        uint32_t m_excess = match_len - AXZ_TURBO_MIN_MATCH;
        uint32_t m_code   = m_excess < 15u ? m_excess : 15u;
        *tok_p++ = (uint8_t)((lit_code << 4) | m_code);
        if (cur_lits >= 15u) axz_emit_extra_len(sc->ext_l, &ext_l_len, cur_lits - 15u);
        if (m_excess >= 15u) axz_emit_extra_len(sc->ext_m, &ext_m_len, m_excess - 15u);

        if (match_off < 32768u) {
            axz_store_u16(off_p, (uint16_t)match_off);
        } else {
            axz_store_u16(off_p, (uint16_t)((match_off & 0x7FFFu) | 0x8000u));
            *ext_off_p++ = (uint8_t)(match_off >> 15);
        }
        off_p += 2u;

        ip += match_len;
        anchor = ip;
        if (ip < match_limit) {
            uint32_t p2 = ip - 2u;
            uint32_t h2 = axz_turbo_hash6(axz_load_u64(src + p2));
            ht[h2] = (ht[h2] << 32) | (uint64_t)p2;
        }
    }

    uint32_t tail_lits = src_len - anchor;
    if (tail_lits > 0) { memcpy(lit_p, src + anchor, tail_lits); lit_p += tail_lits; }

    uint32_t tok_len     = (uint32_t)(tok_p - sc->tokens);
    uint32_t off_len     = (uint32_t)(off_p - sc->offsets);
    uint32_t lit_len     = (uint32_t)(lit_p - sc->literals);
    uint32_t ext_off_len = (uint32_t)(ext_off_p - sc->ext_off);

    uint32_t total_size = (uint32_t)sizeof(axz_turbo_header_t) + tok_len + off_len + lit_len + ext_l_len + ext_m_len + ext_off_len;
    if (total_size >= src_len) {
        memcpy(dst, src, src_len);
        *out_mode = AXZ_CHUNK_RAW;
        return src_len;
    }

    axz_turbo_header_t hdr;
    hdr.tokens_len   = tok_len;
    hdr.offsets_len  = off_len;
    hdr.literals_len = lit_len;
    hdr.ext_l_len    = ext_l_len;
    hdr.ext_m_len    = ext_m_len;
    memcpy(dst, &hdr, sizeof(hdr));

    uint32_t p = (uint32_t)sizeof(hdr);
    if (tok_len > 0)     { memcpy(dst + p, sc->tokens, tok_len); p += tok_len; }
    if (off_len > 0)     { memcpy(dst + p, sc->offsets, off_len); p += off_len; }
    if (lit_len > 0)     { memcpy(dst + p, sc->literals, lit_len); p += lit_len; }
    if (ext_l_len > 0)   { memcpy(dst + p, sc->ext_l, ext_l_len); p += ext_l_len; }
    if (ext_m_len > 0)   { memcpy(dst + p, sc->ext_m, ext_m_len); p += ext_m_len; }
    if (ext_off_len > 0) { memcpy(dst + p, sc->ext_off, ext_off_len); p += ext_off_len; }
    *out_mode = AXZ_CHUNK_TURBO;
    return p;
}

uint32_t axz_compress_chunk(
    int level, bool is_packet, const uint8_t *src, uint32_t src_len, uint8_t *dst,
    axz_lane_scratch_t *sc, const axz_dict_t *dict, axz_chunk_mode_t *out_mode
) {
    if (level <= 1) {
        return axz_compress_chunk_turbo(src, src_len, dst, sc, out_mode);
    }
    if (level == 4) {
        return axz_compress_chunk_hc(src, src_len, dst, sc, is_packet, dict, out_mode);
    }
    if (level >= 5) {
        return axz_compress_chunk_dp(src, src_len, dst, sc, is_packet, dict, out_mode);
    }
    return axz_compress_chunk_peak(src, src_len, dst, sc, level, is_packet, dict, out_mode);
}

/* ------------------------------------------------------------------------- */
/* Peak & Turbo Decoders (AVX2 Hot Loops + Portable Scalar Fallback + Tail)  */
/* ------------------------------------------------------------------------- */

typedef struct axz_peak_bounds {
    const uint8_t *tok_end;
    const uint8_t *lit_end;
    const uint8_t *ext_l_end;
    const uint8_t *ext_m_end;
    const uint8_t *ext_off_end;
    const uint8_t *dst_base;
} axz_peak_bounds_t;

AXZ_NOINLINE
static bool axz_peak_tail(
    const uint8_t *tp, const uint8_t *tok_end,
    const uint8_t *ofp, const uint8_t *lp, const uint8_t *lit_end,
    const uint8_t *el, const uint8_t *ext_l_end,
    const uint8_t *em, const uint8_t *ext_m_end,
    const uint8_t *eo, const uint8_t *ext_off_end,
    const uint8_t *dst_base, uint8_t *o, uint8_t *op_end,
    bool has_pending, size_t pend_l, size_t pend_m, size_t pend_off,
    size_t min_match
) {
    if (o > op_end || lp > lit_end || el > ext_l_end || em > ext_m_end || eo > ext_off_end) {
        return false;
    }
    if (has_pending) {
        if (pend_l > (size_t)(op_end - o) || pend_l > (size_t)(lit_end - lp)) return false;
        if (pend_l > 0) { axz_tail_copy_small(o, lp, pend_l); o += pend_l; lp += pend_l; }
        if (pend_m > (size_t)(op_end - o) || pend_off == 0 || pend_off > (size_t)(o - dst_base)) return false;
        const uint8_t *msrc = o - pend_off;
        if (pend_off >= pend_m) axz_tail_copy_small(o, msrc, pend_m);
        else { for (size_t k = 0; k < pend_m; k++) o[k] = msrc[k]; }
        o += pend_m;
    }
    while (tp < tok_end) {
        size_t tok = *tp++;
        size_t l_len = tok >> 4;
        if (l_len == 15u) {
            for (;;) {
                if (el >= ext_l_end) return false;
                uint8_t b = *el++;
                l_len += b;
                if (b != 255u) break;
            }
        }
        size_t m_code = tok & 15u;
        size_t m_len  = m_code + min_match;
        if (m_code == 15u) {
            for (;;) {
                if (em >= ext_m_end) return false;
                uint8_t b = *em++;
                m_len += b;
                if (b != 255u) break;
            }
        }
        size_t off = axz_load_u16(ofp); ofp += 2u;
        if (off >= AXZ_PEAK_NEAR_LIMIT) {
            if (eo >= ext_off_end) return false;
            size_t hi = *eo++;
            off = (off & AXZ_FAR_MASK) | (hi << AXZ_FAR_SHIFT);
        }
        if (l_len > (size_t)(op_end - o) || l_len > (size_t)(lit_end - lp)) return false;
        if (l_len > 0) { axz_tail_copy_small(o, lp, l_len); o += l_len; lp += l_len; }
        if (m_len > (size_t)(op_end - o) || off == 0 || off > (size_t)(o - dst_base)) return false;
        const uint8_t *msrc = o - off;
        if (off >= m_len) axz_tail_copy_small(o, msrc, m_len);
        else { for (size_t k = 0; k < m_len; k++) o[k] = msrc[k]; }
        o += m_len;
    }
    size_t tail_rem = (size_t)(op_end - o);
    if (tail_rem != (size_t)(lit_end - lp) || el != ext_l_end || em != ext_m_end || eo != ext_off_end) {
        return false;
    }
    if (tail_rem > 0) axz_tail_copy_small(o, lp, tail_rem);
    return true;
}

#if AXZ_ARCH_X86_64

AXZ_TARGET_AVX2 AXZ_INLINE
void axz_wild_copy_16_from16(uint8_t *dst, const uint8_t *src, size_t len) {
    size_t off = 16u;
    while (off < len) {
        _mm_storeu_si128((__m128i *)(dst + off), _mm_loadu_si128((const __m128i *)(src + off)));
        off += 16u;
    }
}

AXZ_TARGET_AVX2 AXZ_INLINE
void axz_wild_copy_32_from32(uint8_t *dst, const uint8_t *src, size_t len) {
    size_t off = 32u;
    while (off < len) {
        _mm256_storeu_si256((__m256i *)(dst + off), _mm256_loadu_si256((const __m256i *)(src + off)));
        off += 32u;
    }
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static void axz_copy_overlap_long_avx2(uint8_t *op, const uint8_t *msrc, size_t off, size_t m_len) {
    __m128i v = _mm_loadu_si128((const __m128i *)msrc);
    __m128i m = _mm_loadu_si128((const __m128i *)AXZ_OVERLAP_SHUF_MASK[off]);
    __m128i pat128 = _mm_shuffle_epi8(v, m);
    size_t step = AXZ_OVERLAP_STEP[off];
    if (AXZ_LIKELY(step == 16u)) {
        __m256i pat256 = _mm256_broadcastsi128_si256(pat128);
        size_t k = 0;
        while (k + 128u <= m_len) {
            _mm256_storeu_si256((__m256i *)(op + k +  0u), pat256);
            _mm256_storeu_si256((__m256i *)(op + k + 32u), pat256);
            _mm256_storeu_si256((__m256i *)(op + k + 64u), pat256);
            _mm256_storeu_si256((__m256i *)(op + k + 96u), pat256);
            k += 128u;
        }
        while (k < m_len) {
            _mm256_storeu_si256((__m256i *)(op + k), pat256);
            k += 32u;
        }
        return;
    }
    _mm_storeu_si128((__m128i *)op, pat128);
    size_t k = step;
    while (k < m_len) {
        _mm_storeu_si128((__m128i *)(op + k), pat128);
        k += step;
    }
}

AXZ_TARGET_AVX2 AXZ_INLINE
void axz_copy_overlap_fast_avx2(uint8_t *op, const uint8_t *msrc, size_t off, size_t m_len) {
    if (AXZ_LIKELY(m_len <= 16u)) {
        __m128i v = _mm_loadu_si128((const __m128i *)msrc);
        __m128i m = _mm_loadu_si128((const __m128i *)AXZ_OVERLAP_SHUF_MASK[off]);
        _mm_storeu_si128((__m128i *)op, _mm_shuffle_epi8(v, m));
    } else {
        axz_copy_overlap_long_avx2(op, msrc, off, m_len);
    }
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_peak_loop_branchless_avx2(
    const uint8_t *tok_p, const uint8_t *off_p, const uint8_t *lit_p,
    const uint8_t *ext_l, const uint8_t *ext_m, const uint8_t *ext_off,
    uint8_t *dst, const axz_peak_bounds_t *b, uint32_t raw_size, uint32_t fast_margin,
    size_t min_match, bool has_far
) {
    uint8_t *op          = dst;
    uint8_t *op_fast_end = (raw_size > fast_margin) ? (dst + raw_size - fast_margin) : dst;
    const uint8_t *dst_base = b->dst_base;

    bool has_pending = false;
    size_t pend_l = 0, pend_m = 0, pend_off = 0;

    while (tok_p < b->tok_end && op < op_fast_end) {
        if (AXZ_UNLIKELY(lit_p > b->lit_end || ext_l > b->ext_l_end || ext_m > b->ext_m_end || ext_off > b->ext_off_end)) {
            return false;
        }
        size_t rem_tok  = (size_t)(b->tok_end - tok_p);
        size_t lit_safe = (size_t)(b->lit_end - lit_p) >> 5;
        size_t el_safe  = (size_t)(b->ext_l_end - ext_l) + 32u;
        size_t em_safe  = (size_t)(b->ext_m_end - ext_m) + 32u;
        size_t batch    = lit_safe < el_safe ? lit_safe : el_safe;
        if (em_safe < batch) batch = em_safe;
        if (has_far) {
            size_t eo_safe = (size_t)(b->ext_off_end - ext_off) + 32u;
            if (eo_safe < batch) batch = eo_safe;
        }
        if (batch == 0) batch = 1u;
        if (rem_tok < batch) batch = rem_tok;
        const uint8_t *tok_batch_end = tok_p + batch;

        while (tok_p < tok_batch_end && op < op_fast_end) {
            size_t tok = *tok_p++;
            size_t off = axz_load_u16(off_p); off_p += 2u;
            size_t l_len  = tok >> 4;
            size_t m_code = tok & 15u;

#ifdef AXZ_OPT_MASKSEL
            /* Unconditional loads plus masks: a ternary around a load compiles to a branch. */
            size_t el0 = ext_l[0];
            size_t em0 = ext_m[0];
            size_t is_le = (l_len == 15u);
            l_len += el0 & (0u - is_le);
            ext_l += is_le;

            size_t is_me = (m_code == 15u);
            size_t m_len = m_code + min_match + (em0 & (0u - is_me));
            ext_m += is_me;

            if (has_far) {
                size_t eo0 = ext_off[0];
                size_t is_far = (off >= AXZ_PEAK_NEAR_LIMIT);
                size_t far_off = (off & AXZ_FAR_MASK) | (eo0 << AXZ_FAR_SHIFT);
                off ^= (off ^ far_off) & (0u - is_far);
                ext_off += is_far;
            }
#else
            size_t is_le = (l_len == 15u);
            l_len += is_le ? (size_t)ext_l[0] : 0u;
            ext_l += is_le;

            size_t is_me = (m_code == 15u);
            size_t m_len = m_code + min_match + (is_me ? (size_t)ext_m[0] : 0u);
            ext_m += is_me;

            if (has_far) {
                size_t is_far = (off >= AXZ_PEAK_NEAR_LIMIT);
                size_t far_off = (off & AXZ_FAR_MASK) | ((size_t)ext_off[0] << AXZ_FAR_SHIFT);
                off = is_far ? far_off : off;
                ext_off += is_far;
            }
#endif

            if (AXZ_UNLIKELY((l_len | m_len) > 32u)) {
                if (AXZ_UNLIKELY(lit_p > b->lit_end || ext_l > b->ext_l_end || ext_m > b->ext_m_end || ext_off > b->ext_off_end)) {
                    return false;
                }
                bool rebatch = (l_len > 32u);
                if (l_len == 15u + 255u) {
                    rebatch = true;
                    for (;;) {
                        if (AXZ_UNLIKELY(ext_l >= b->ext_l_end)) return false;
                        uint8_t eb = *ext_l++; l_len += eb; if (eb != 255u) break;
                    }
                }
                if (m_len == min_match + 15u + 255u) {
                    rebatch = true;
                    for (;;) {
                        if (AXZ_UNLIKELY(ext_m >= b->ext_m_end)) return false;
                        uint8_t eb = *ext_m++; m_len += eb; if (eb != 255u) break;
                    }
                }
                if (AXZ_UNLIKELY(l_len > (size_t)(b->lit_end - lit_p))) return false;
                if (AXZ_UNLIKELY(l_len + m_len > (size_t)(op_fast_end - op))) {
                    has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break;
                }
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
                if (l_len > 32u) axz_wild_copy_32_from32(op, lit_p, l_len);
                op += l_len; lit_p += l_len;
                if (AXZ_UNLIKELY(off == 0 || off > (size_t)(op - dst_base))) return false;
                const uint8_t *msrc = op - off;
                if (off >= 32u) {
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                    if (m_len > 32u) axz_wild_copy_32_from32(op, msrc, m_len);
                } else if (off >= 16u) {
                    _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)msrc));
                    if (m_len > 16u) axz_wild_copy_16_from16(op, msrc, m_len);
                } else {
                    axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
                }
                op += m_len;
                if (rebatch) break;
                continue;
            }

            _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
            op += l_len; lit_p += l_len;
            if (AXZ_UNLIKELY(off == 0 || off > (size_t)(op - dst_base))) return false;
            const uint8_t *msrc = op - off;
            if (AXZ_LIKELY(off >= 32u)) {
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
            } else if (off >= 16u) {
                _mm_storeu_si128((__m128i *)op,        _mm_loadu_si128((const __m128i *)msrc));
                _mm_storeu_si128((__m128i *)(op + 16), _mm_loadu_si128((const __m128i *)(msrc + 16)));
            } else {
                axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
            }
            op += m_len;
        }
        if (has_pending) break;
    }

    uint8_t *op_end = dst + raw_size;
    if (op > op_end || lit_p > b->lit_end) return false;
    if (has_pending || tok_p < b->tok_end) {
        return axz_peak_tail(
            tok_p, b->tok_end, off_p, lit_p, b->lit_end,
            ext_l, b->ext_l_end, ext_m, b->ext_m_end, ext_off, b->ext_off_end,
            dst_base, op, op_end, has_pending, pend_l, pend_m, pend_off, min_match);
    }
    size_t tail_rem = (size_t)(op_end - op);
    if (tail_rem != (size_t)(b->lit_end - lit_p) ||
        ext_l != b->ext_l_end || ext_m != b->ext_m_end || ext_off != b->ext_off_end) {
        return false;
    }
    if (tail_rem > 0) axz_tail_copy_small(op, lit_p, tail_rem);
    return true;
}


#ifdef AXZ_OPT_LEAN
/* Lean fast loop: one loop condition, hoisted far handling, mask selects on unconditional loads. */
AXZ_TARGET_AVX2 static inline __attribute__((always_inline))
bool axz_peak_loop_lean_impl(
    const uint8_t *tok_p, const uint8_t *off_p, const uint8_t *lit_p,
    const uint8_t *ext_l, const uint8_t *ext_m, const uint8_t *ext_off,
    uint8_t *dst, const axz_peak_bounds_t *b, uint32_t raw_size, uint32_t fast_margin,
    const size_t min_match, const bool has_far
) {
    uint8_t *op          = dst;
    uint8_t *op_fast_end = (raw_size > fast_margin) ? (dst + raw_size - fast_margin) : dst;
    const uint8_t *dst_base    = b->dst_base;
    const uint8_t *tok_end     = b->tok_end;
    const uint8_t *lit_end     = b->lit_end;
    const uint8_t *ext_l_end   = b->ext_l_end;
    const uint8_t *ext_m_end   = b->ext_m_end;
    const uint8_t *ext_off_end = b->ext_off_end;

    bool has_pending = false;
    size_t pend_l = 0, pend_m = 0, pend_off = 0;

    while (tok_p < tok_end && op < op_fast_end) {
        if (AXZ_UNLIKELY(lit_p > lit_end || ext_l > ext_l_end || ext_m > ext_m_end || ext_off > ext_off_end)) {
            return false;
        }
#ifdef AXZ_OPT_WIDE64
        size_t batch = (size_t)(lit_end - lit_p) >> 6;
#else
        size_t batch = (size_t)(lit_end - lit_p) >> 5;
#endif
        size_t lim   = (size_t)(ext_l_end - ext_l) + 32u;
        if (lim < batch) batch = lim;
        lim = (size_t)(ext_m_end - ext_m) + 32u;
        if (lim < batch) batch = lim;
        if (has_far) {
            lim = (size_t)(ext_off_end - ext_off) + 32u;
            if (lim < batch) batch = lim;
        }
#ifdef AXZ_OPT_WIDE64
        lim = (size_t)(op_fast_end - op) >> 7; /* a fast sequence writes at most 128 bytes */
#else
        lim = (size_t)(op_fast_end - op) >> 6; /* a fast sequence writes at most 64 bytes */
#endif
        if (lim < batch) batch = lim;
        if (batch == 0) batch = 1u;
        lim = (size_t)(tok_end - tok_p);
        if (lim < batch) batch = lim;
        const uint8_t *tok_batch_end = tok_p + batch;

        do {
            size_t tok = *tok_p++;
            size_t off = axz_load_u16(off_p); off_p += 2u;
            size_t el0 = ext_l[0];
            size_t em0 = ext_m[0];
            size_t l_len  = tok >> 4;
            size_t m_code = tok & 15u;
            size_t is_le  = (tok + 16u) >> 8;
            size_t is_me  = (m_code + 1u) >> 4;
            l_len += el0 & (0u - is_le);
            ext_l += is_le;
            size_t m_len = m_code + min_match + (em0 & (0u - is_me));
            ext_m += is_me;

            if (has_far) {
#ifdef AXZ_OPT_FAR_BRANCH
                if (AXZ_UNLIKELY(off >= AXZ_PEAK_NEAR_LIMIT)) {
                    off = (off & AXZ_FAR_MASK) | ((size_t)(*ext_off++) << AXZ_FAR_SHIFT);
                }
#else
                size_t eo0     = ext_off[0];
                size_t is_far  = (off + (0x10000u - AXZ_PEAK_NEAR_LIMIT)) >> 16;
                size_t far_off = (off & AXZ_FAR_MASK) | (eo0 << AXZ_FAR_SHIFT);
                off ^= (off ^ far_off) & (0u - is_far);
                ext_off += is_far;
#endif
            }

#ifdef AXZ_OPT_WIDE64
            if (AXZ_UNLIKELY(((l_len | m_len) > 64u) | ((off < 32u) & (m_len > 32u)))) {
#else
            if (AXZ_UNLIKELY((l_len | m_len) > 32u)) {
#endif
                if (AXZ_UNLIKELY(lit_p > lit_end || ext_l > ext_l_end || ext_m > ext_m_end || ext_off > ext_off_end)) {
                    return false;
                }
                if (l_len == 15u + 255u) {
                    for (;;) {
                        if (AXZ_UNLIKELY(ext_l >= ext_l_end)) return false;
                        uint8_t eb = *ext_l++; l_len += eb; if (eb != 255u) break;
                    }
                }
                if (m_len == min_match + 15u + 255u) {
                    for (;;) {
                        if (AXZ_UNLIKELY(ext_m >= ext_m_end)) return false;
                        uint8_t eb = *ext_m++; m_len += eb; if (eb != 255u) break;
                    }
                }
                if (AXZ_UNLIKELY(l_len > (size_t)(lit_end - lit_p))) return false;
                if (AXZ_UNLIKELY(l_len + m_len > (size_t)(op_fast_end - op))) {
                    has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break;
                }
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
                if (l_len > 32u) axz_wild_copy_32_from32(op, lit_p, l_len);
                op += l_len; lit_p += l_len;
                if (AXZ_UNLIKELY((off - 1u) >= (size_t)(op - dst_base))) return false;
                const uint8_t *msrc = op - off;
                if (off >= 32u) {
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                    if (m_len > 32u) axz_wild_copy_32_from32(op, msrc, m_len);
                } else if (off >= 16u) {
                    _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)msrc));
                    if (m_len > 16u) axz_wild_copy_16_from16(op, msrc, m_len);
                } else {
                    axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
                }
                op += m_len;
                break; /* output advanced by an unbounded amount: recompute the batch */
            }

            _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
#ifdef AXZ_OPT_WIDE64
            _mm256_storeu_si256((__m256i *)(op + 32), _mm256_loadu_si256((const __m256i *)(lit_p + 32)));
#endif
            op += l_len; lit_p += l_len;
            if (AXZ_UNLIKELY((off - 1u) >= (size_t)(op - dst_base))) return false;
            const uint8_t *msrc = op - off;
#ifdef AXZ_OPT_COPY16X2
            if (AXZ_LIKELY(off >= 16u)) {
                _mm_storeu_si128((__m128i *)op,        _mm_loadu_si128((const __m128i *)msrc));
                _mm_storeu_si128((__m128i *)(op + 16), _mm_loadu_si128((const __m128i *)(msrc + 16)));
            } else {
                axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
            }
#else
            if (AXZ_LIKELY(off >= 32u)) {
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
#ifdef AXZ_OPT_WIDE64
                _mm256_storeu_si256((__m256i *)(op + 32), _mm256_loadu_si256((const __m256i *)(msrc + 32)));
#endif
            } else if (off >= 16u) {
                _mm_storeu_si128((__m128i *)op,        _mm_loadu_si128((const __m128i *)msrc));
                _mm_storeu_si128((__m128i *)(op + 16), _mm_loadu_si128((const __m128i *)(msrc + 16)));
            } else {
                axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
            }
#endif
            op += m_len;
        } while (tok_p < tok_batch_end);
        if (has_pending) break;
    }

    uint8_t *op_end = dst + raw_size;
    if (op > op_end || lit_p > lit_end) return false;
    if (has_pending || tok_p < tok_end) {
        return axz_peak_tail(
            tok_p, tok_end, off_p, lit_p, lit_end,
            ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end,
            dst_base, op, op_end, has_pending, pend_l, pend_m, pend_off, min_match);
    }
    size_t tail_rem = (size_t)(op_end - op);
    if (tail_rem != (size_t)(lit_end - lit_p) ||
        ext_l != ext_l_end || ext_m != ext_m_end || ext_off != ext_off_end) {
        return false;
    }
    if (tail_rem > 0) axz_tail_copy_small(op, lit_p, tail_rem);
    return true;
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_peak_loop_lean_far_avx2(
    const uint8_t *tok_p, const uint8_t *off_p, const uint8_t *lit_p,
    const uint8_t *ext_l, const uint8_t *ext_m, const uint8_t *ext_off,
    uint8_t *dst, const axz_peak_bounds_t *b, uint32_t raw_size, uint32_t fast_margin, size_t min_match
) {
    return axz_peak_loop_lean_impl(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, dst, b, raw_size, fast_margin, min_match, true);
}

AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_peak_loop_lean_near_avx2(
    const uint8_t *tok_p, const uint8_t *off_p, const uint8_t *lit_p,
    const uint8_t *ext_l, const uint8_t *ext_m, const uint8_t *ext_off,
    uint8_t *dst, const axz_peak_bounds_t *b, uint32_t raw_size, uint32_t fast_margin, size_t min_match
) {
    return axz_peak_loop_lean_impl(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, dst, b, raw_size, fast_margin, min_match, false);
}

#ifdef AXZ_OPT_MM_SPEC
#define AXZ_LEAN_SPEC(name, mm, far) \
AXZ_TARGET_AVX2 AXZ_NOINLINE \
static bool name( \
    const uint8_t *tok_p, const uint8_t *off_p, const uint8_t *lit_p, \
    const uint8_t *ext_l, const uint8_t *ext_m, const uint8_t *ext_off, \
    uint8_t *dst, const axz_peak_bounds_t *b, uint32_t raw_size, uint32_t fast_margin \
) { \
    return axz_peak_loop_lean_impl(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, dst, b, raw_size, fast_margin, mm, far); \
}
AXZ_LEAN_SPEC(axz_peak_loop_lean_far4_avx2, 4u, true)
AXZ_LEAN_SPEC(axz_peak_loop_lean_near4_avx2, 4u, false)
AXZ_LEAN_SPEC(axz_peak_loop_lean_far6_avx2, 6u, true)
AXZ_LEAN_SPEC(axz_peak_loop_lean_near6_avx2, 6u, false)
#endif
#endif /* AXZ_OPT_LEAN */


#ifdef AXZ_OPT_RESOLVE
/* ------------------------------------------------------------------------- */
/* Two-phase PEAK decode.                                                    */
/* Phase 1 (resolve): tokens, length extensions and far-offset bytes are     */
/* turned into fixed-width arrays 32 sequences at a time, and every match    */
/* distance is validated against the running output position in SIMD.        */
/* Phase 2 (copy): one literal copy and one match copy per sequence.         */
/* The wire format is unchanged.                                             */
/* ------------------------------------------------------------------------- */
#define AXZ_RS_BLOCK   1024u            /* sequences resolved per block (multiple of 32) */
#ifndef AXZ_RS_PF_FIXED
#define AXZ_RS_PF_FIXED 4              /* far entries per group fetched without a loop branch */
#endif
#define AXZ_RS_BIG     255u             /* marker in len arrays: real value is in the side list */
#define AXZ_RS_EXT_MAX 224u             /* an extension byte >= this sends its group to the scalar path */
#ifdef AXZ_RS_MATCH64
#define AXZ_RS_MARGIN  96u
#else
#define AXZ_RS_MARGIN  64u              /* fast copies stop this far before the end of the chunk */
#endif

typedef struct axz_rs_state {
    const uint8_t *tok, *tok_end;
    const uint8_t *off;                 /* u16 per token */
    const uint8_t *ext_l, *ext_l_end;
    const uint8_t *ext_m, *ext_m_end;
    const uint8_t *ext_off, *ext_off_end;
    uint32_t pos;                       /* output position after the sequences resolved so far */
    uint32_t lit_used;                  /* literal bytes consumed by the sequences resolved so far */
    uint32_t hist;                      /* readable bytes before the chunk */
    uint32_t raw_size, lit_cnt;
    uint32_t min_match;
    uint32_t min_dist;                  /* 32 when the chunk promises it, else 1 */
    const uint8_t *ext_b, *ext_b_end;   /* BIGFAR: second plane, one byte per far code */
    const uint8_t *dst;                 /* start of the chunk's output, for prefetching far sources */
    uint32_t near_limit;                /* first code that is not a direct distance */
    bool bigfar;
} axz_rs_state_t;

/* Exact scalar resolve of one sequence. Handles extension chains and far offsets with full checks. */
AXZ_INLINE bool axz_rs_one(axz_rs_state_t *st, uint8_t *L, uint8_t *M, uint32_t *O, uint32_t *big, uint32_t *nbig) {
    uint32_t tok = *st->tok++;
    uint32_t l = tok >> 4;
    if (l == 15u) {
        for (;;) {
            if (st->ext_l >= st->ext_l_end) return false;
            uint32_t b = *st->ext_l++; l += b;
            if (b != 255u) break;
            if (l > st->raw_size) return false;
        }
    }
    uint32_t mc = tok & 15u;
    uint32_t m = mc + st->min_match;
    if (mc == 15u) {
        for (;;) {
            if (st->ext_m >= st->ext_m_end) return false;
            uint32_t b = *st->ext_m++; m += b;
            if (b != 255u) break;
            if (m > st->raw_size) return false;
        }
    }
    uint32_t o = axz_load_u16(st->off); st->off += 2u;
    if (o >= st->near_limit) {
        uint32_t code = o;
        if (st->ext_off >= st->ext_off_end) return false;
        o = (code & AXZ_FAR_MASK) | ((uint32_t)(*st->ext_off++) << AXZ_FAR_SHIFT);
        if (st->bigfar && code >= AXZ_PEAK_NEAR_LIMIT) {
            if (st->ext_b >= st->ext_b_end) return false;
            o |= (uint32_t)(*st->ext_b++) << (AXZ_FAR_SHIFT + 8u);
        }
    }
    if (l > st->raw_size - st->pos) return false;
    uint32_t p_lit = st->pos + l;
    if (m > st->raw_size - p_lit) return false;
    if (o < st->min_dist || o > p_lit + st->hist) return false;
    if (l > st->lit_cnt - st->lit_used) return false;
    st->lit_used += l;
    st->pos = p_lit + m;
    if (l >= AXZ_RS_BIG) { big[(*nbig)++] = l; *L = (uint8_t)AXZ_RS_BIG; } else { *L = (uint8_t)l; }
    if (m >= AXZ_RS_BIG) { big[(*nbig)++] = m; *M = (uint8_t)AXZ_RS_BIG; } else { *M = (uint8_t)m; }
    *O = o;
    return true;
}

/* Portable decode of a PEAK chunk through the same exact resolver. Used when AVX2 is not active. */
static bool axz_peak_decode_resolved_scalar(
    const uint8_t *tok_p, uint32_t tok_cnt, const uint8_t *off_p,
    const uint8_t *lit_p, uint32_t lit_cnt,
    const uint8_t *ext_l, const uint8_t *ext_l_end,
    const uint8_t *ext_m, const uint8_t *ext_m_end,
    const uint8_t *ext_off, const uint8_t *ext_off_end,
    uint8_t *dst, const uint8_t *dst_base, uint32_t raw_size, uint32_t min_match, bool has_far,
    bool min32, bool bigfar
) {
    axz_rs_state_t st;
    st.tok = tok_p; st.tok_end = tok_p + tok_cnt; st.off = off_p;
    st.ext_l = ext_l; st.ext_l_end = ext_l_end;
    st.ext_m = ext_m; st.ext_m_end = ext_m_end;
    st.ext_off = ext_off; st.ext_off_end = ext_off_end;
    st.pos = 0; st.lit_used = 0; st.hist = (uint32_t)(dst - dst_base);
    st.raw_size = raw_size; st.lit_cnt = lit_cnt; st.min_match = min_match;
    st.min_dist = min32 ? 32u : 1u;
    st.bigfar = bigfar;
    st.dst = dst;
    st.near_limit = bigfar ? AXZ_BIGFAR_NEAR_LIMIT : AXZ_PEAK_NEAR_LIMIT;
    st.ext_b = ext_off_end; st.ext_b_end = ext_off_end;
    if (bigfar && has_far) {
        if ((size_t)(ext_off_end - ext_off) < 4u) return false;
        uint32_t na = axz_load_u32(ext_off);
        if ((size_t)na > (size_t)(ext_off_end - ext_off) - 4u) return false;
        st.ext_off = ext_off + 4u; st.ext_off_end = st.ext_off + na;
        st.ext_b = st.ext_off_end; st.ext_b_end = ext_off_end;
    }
    uint8_t *op = dst;
    const uint8_t *lit = lit_p;
    while (st.tok < st.tok_end) {
        uint8_t l8, m8; uint32_t o, big[2], nbig = 0;
        if (!axz_rs_one(&st, &l8, &m8, &o, big, &nbig)) return false;
        uint32_t bi = 0;
        size_t l = l8, m = m8;
        if (l == AXZ_RS_BIG) l = big[bi++];
        if (m == AXZ_RS_BIG) m = big[bi++];
        memcpy(op, lit, l);
        op += l; lit += l;
        const uint8_t *msrc = op - o;
        if (o >= m) memcpy(op, msrc, m);
        else { for (size_t k = 0; k < m; k++) op[k] = msrc[k]; }
        op += m;
    }
    if (st.ext_l != st.ext_l_end || st.ext_m != st.ext_m_end || st.ext_off != st.ext_off_end || st.ext_b != st.ext_b_end) return false;
    uint32_t tail = raw_size - st.pos;
    if (tail != lit_cnt - st.lit_used) return false;
    if (tail > 0) memcpy(op, lit, tail);
    return true;
}

/* Byte shuffle controls for axz_rs_expand32: for mask byte k, lane j takes source byte
   popcount(k below bit j) when bit j is set and is zeroed otherwise. The _hi table adds 8 to every index,
   for the upper half of a 128-bit lane. */
static const uint64_t axz_rs_shuf_lo[256] = {
    0x8080808080808080ull, 0x8080808080808000ull, 0x8080808080800080ull, 0x8080808080800100ull,
    0x8080808080008080ull, 0x8080808080018000ull, 0x8080808080010080ull, 0x8080808080020100ull,
    0x8080808000808080ull, 0x8080808001808000ull, 0x8080808001800080ull, 0x8080808002800100ull,
    0x8080808001008080ull, 0x8080808002018000ull, 0x8080808002010080ull, 0x8080808003020100ull,
    0x8080800080808080ull, 0x8080800180808000ull, 0x8080800180800080ull, 0x8080800280800100ull,
    0x8080800180008080ull, 0x8080800280018000ull, 0x8080800280010080ull, 0x8080800380020100ull,
    0x8080800100808080ull, 0x8080800201808000ull, 0x8080800201800080ull, 0x8080800302800100ull,
    0x8080800201008080ull, 0x8080800302018000ull, 0x8080800302010080ull, 0x8080800403020100ull,
    0x8080008080808080ull, 0x8080018080808000ull, 0x8080018080800080ull, 0x8080028080800100ull,
    0x8080018080008080ull, 0x8080028080018000ull, 0x8080028080010080ull, 0x8080038080020100ull,
    0x8080018000808080ull, 0x8080028001808000ull, 0x8080028001800080ull, 0x8080038002800100ull,
    0x8080028001008080ull, 0x8080038002018000ull, 0x8080038002010080ull, 0x8080048003020100ull,
    0x8080010080808080ull, 0x8080020180808000ull, 0x8080020180800080ull, 0x8080030280800100ull,
    0x8080020180008080ull, 0x8080030280018000ull, 0x8080030280010080ull, 0x8080040380020100ull,
    0x8080020100808080ull, 0x8080030201808000ull, 0x8080030201800080ull, 0x8080040302800100ull,
    0x8080030201008080ull, 0x8080040302018000ull, 0x8080040302010080ull, 0x8080050403020100ull,
    0x8000808080808080ull, 0x8001808080808000ull, 0x8001808080800080ull, 0x8002808080800100ull,
    0x8001808080008080ull, 0x8002808080018000ull, 0x8002808080010080ull, 0x8003808080020100ull,
    0x8001808000808080ull, 0x8002808001808000ull, 0x8002808001800080ull, 0x8003808002800100ull,
    0x8002808001008080ull, 0x8003808002018000ull, 0x8003808002010080ull, 0x8004808003020100ull,
    0x8001800080808080ull, 0x8002800180808000ull, 0x8002800180800080ull, 0x8003800280800100ull,
    0x8002800180008080ull, 0x8003800280018000ull, 0x8003800280010080ull, 0x8004800380020100ull,
    0x8002800100808080ull, 0x8003800201808000ull, 0x8003800201800080ull, 0x8004800302800100ull,
    0x8003800201008080ull, 0x8004800302018000ull, 0x8004800302010080ull, 0x8005800403020100ull,
    0x8001008080808080ull, 0x8002018080808000ull, 0x8002018080800080ull, 0x8003028080800100ull,
    0x8002018080008080ull, 0x8003028080018000ull, 0x8003028080010080ull, 0x8004038080020100ull,
    0x8002018000808080ull, 0x8003028001808000ull, 0x8003028001800080ull, 0x8004038002800100ull,
    0x8003028001008080ull, 0x8004038002018000ull, 0x8004038002010080ull, 0x8005048003020100ull,
    0x8002010080808080ull, 0x8003020180808000ull, 0x8003020180800080ull, 0x8004030280800100ull,
    0x8003020180008080ull, 0x8004030280018000ull, 0x8004030280010080ull, 0x8005040380020100ull,
    0x8003020100808080ull, 0x8004030201808000ull, 0x8004030201800080ull, 0x8005040302800100ull,
    0x8004030201008080ull, 0x8005040302018000ull, 0x8005040302010080ull, 0x8006050403020100ull,
    0x0080808080808080ull, 0x0180808080808000ull, 0x0180808080800080ull, 0x0280808080800100ull,
    0x0180808080008080ull, 0x0280808080018000ull, 0x0280808080010080ull, 0x0380808080020100ull,
    0x0180808000808080ull, 0x0280808001808000ull, 0x0280808001800080ull, 0x0380808002800100ull,
    0x0280808001008080ull, 0x0380808002018000ull, 0x0380808002010080ull, 0x0480808003020100ull,
    0x0180800080808080ull, 0x0280800180808000ull, 0x0280800180800080ull, 0x0380800280800100ull,
    0x0280800180008080ull, 0x0380800280018000ull, 0x0380800280010080ull, 0x0480800380020100ull,
    0x0280800100808080ull, 0x0380800201808000ull, 0x0380800201800080ull, 0x0480800302800100ull,
    0x0380800201008080ull, 0x0480800302018000ull, 0x0480800302010080ull, 0x0580800403020100ull,
    0x0180008080808080ull, 0x0280018080808000ull, 0x0280018080800080ull, 0x0380028080800100ull,
    0x0280018080008080ull, 0x0380028080018000ull, 0x0380028080010080ull, 0x0480038080020100ull,
    0x0280018000808080ull, 0x0380028001808000ull, 0x0380028001800080ull, 0x0480038002800100ull,
    0x0380028001008080ull, 0x0480038002018000ull, 0x0480038002010080ull, 0x0580048003020100ull,
    0x0280010080808080ull, 0x0380020180808000ull, 0x0380020180800080ull, 0x0480030280800100ull,
    0x0380020180008080ull, 0x0480030280018000ull, 0x0480030280010080ull, 0x0580040380020100ull,
    0x0380020100808080ull, 0x0480030201808000ull, 0x0480030201800080ull, 0x0580040302800100ull,
    0x0480030201008080ull, 0x0580040302018000ull, 0x0580040302010080ull, 0x0680050403020100ull,
    0x0100808080808080ull, 0x0201808080808000ull, 0x0201808080800080ull, 0x0302808080800100ull,
    0x0201808080008080ull, 0x0302808080018000ull, 0x0302808080010080ull, 0x0403808080020100ull,
    0x0201808000808080ull, 0x0302808001808000ull, 0x0302808001800080ull, 0x0403808002800100ull,
    0x0302808001008080ull, 0x0403808002018000ull, 0x0403808002010080ull, 0x0504808003020100ull,
    0x0201800080808080ull, 0x0302800180808000ull, 0x0302800180800080ull, 0x0403800280800100ull,
    0x0302800180008080ull, 0x0403800280018000ull, 0x0403800280010080ull, 0x0504800380020100ull,
    0x0302800100808080ull, 0x0403800201808000ull, 0x0403800201800080ull, 0x0504800302800100ull,
    0x0403800201008080ull, 0x0504800302018000ull, 0x0504800302010080ull, 0x0605800403020100ull,
    0x0201008080808080ull, 0x0302018080808000ull, 0x0302018080800080ull, 0x0403028080800100ull,
    0x0302018080008080ull, 0x0403028080018000ull, 0x0403028080010080ull, 0x0504038080020100ull,
    0x0302018000808080ull, 0x0403028001808000ull, 0x0403028001800080ull, 0x0504038002800100ull,
    0x0403028001008080ull, 0x0504038002018000ull, 0x0504038002010080ull, 0x0605048003020100ull,
    0x0302010080808080ull, 0x0403020180808000ull, 0x0403020180800080ull, 0x0504030280800100ull,
    0x0403020180008080ull, 0x0504030280018000ull, 0x0504030280010080ull, 0x0605040380020100ull,
    0x0403020100808080ull, 0x0504030201808000ull, 0x0504030201800080ull, 0x0605040302800100ull,
    0x0504030201008080ull, 0x0605040302018000ull, 0x0605040302010080ull, 0x0706050403020100ull
};
static const uint64_t axz_rs_shuf_hi[256] = {
    0x8080808080808080ull, 0x8080808080808008ull, 0x8080808080800880ull, 0x8080808080800908ull,
    0x8080808080088080ull, 0x8080808080098008ull, 0x8080808080090880ull, 0x80808080800A0908ull,
    0x8080808008808080ull, 0x8080808009808008ull, 0x8080808009800880ull, 0x808080800A800908ull,
    0x8080808009088080ull, 0x808080800A098008ull, 0x808080800A090880ull, 0x808080800B0A0908ull,
    0x8080800880808080ull, 0x8080800980808008ull, 0x8080800980800880ull, 0x8080800A80800908ull,
    0x8080800980088080ull, 0x8080800A80098008ull, 0x8080800A80090880ull, 0x8080800B800A0908ull,
    0x8080800908808080ull, 0x8080800A09808008ull, 0x8080800A09800880ull, 0x8080800B0A800908ull,
    0x8080800A09088080ull, 0x8080800B0A098008ull, 0x8080800B0A090880ull, 0x8080800C0B0A0908ull,
    0x8080088080808080ull, 0x8080098080808008ull, 0x8080098080800880ull, 0x80800A8080800908ull,
    0x8080098080088080ull, 0x80800A8080098008ull, 0x80800A8080090880ull, 0x80800B80800A0908ull,
    0x8080098008808080ull, 0x80800A8009808008ull, 0x80800A8009800880ull, 0x80800B800A800908ull,
    0x80800A8009088080ull, 0x80800B800A098008ull, 0x80800B800A090880ull, 0x80800C800B0A0908ull,
    0x8080090880808080ull, 0x80800A0980808008ull, 0x80800A0980800880ull, 0x80800B0A80800908ull,
    0x80800A0980088080ull, 0x80800B0A80098008ull, 0x80800B0A80090880ull, 0x80800C0B800A0908ull,
    0x80800A0908808080ull, 0x80800B0A09808008ull, 0x80800B0A09800880ull, 0x80800C0B0A800908ull,
    0x80800B0A09088080ull, 0x80800C0B0A098008ull, 0x80800C0B0A090880ull, 0x80800D0C0B0A0908ull,
    0x8008808080808080ull, 0x8009808080808008ull, 0x8009808080800880ull, 0x800A808080800908ull,
    0x8009808080088080ull, 0x800A808080098008ull, 0x800A808080090880ull, 0x800B8080800A0908ull,
    0x8009808008808080ull, 0x800A808009808008ull, 0x800A808009800880ull, 0x800B80800A800908ull,
    0x800A808009088080ull, 0x800B80800A098008ull, 0x800B80800A090880ull, 0x800C80800B0A0908ull,
    0x8009800880808080ull, 0x800A800980808008ull, 0x800A800980800880ull, 0x800B800A80800908ull,
    0x800A800980088080ull, 0x800B800A80098008ull, 0x800B800A80090880ull, 0x800C800B800A0908ull,
    0x800A800908808080ull, 0x800B800A09808008ull, 0x800B800A09800880ull, 0x800C800B0A800908ull,
    0x800B800A09088080ull, 0x800C800B0A098008ull, 0x800C800B0A090880ull, 0x800D800C0B0A0908ull,
    0x8009088080808080ull, 0x800A098080808008ull, 0x800A098080800880ull, 0x800B0A8080800908ull,
    0x800A098080088080ull, 0x800B0A8080098008ull, 0x800B0A8080090880ull, 0x800C0B80800A0908ull,
    0x800A098008808080ull, 0x800B0A8009808008ull, 0x800B0A8009800880ull, 0x800C0B800A800908ull,
    0x800B0A8009088080ull, 0x800C0B800A098008ull, 0x800C0B800A090880ull, 0x800D0C800B0A0908ull,
    0x800A090880808080ull, 0x800B0A0980808008ull, 0x800B0A0980800880ull, 0x800C0B0A80800908ull,
    0x800B0A0980088080ull, 0x800C0B0A80098008ull, 0x800C0B0A80090880ull, 0x800D0C0B800A0908ull,
    0x800B0A0908808080ull, 0x800C0B0A09808008ull, 0x800C0B0A09800880ull, 0x800D0C0B0A800908ull,
    0x800C0B0A09088080ull, 0x800D0C0B0A098008ull, 0x800D0C0B0A090880ull, 0x800E0D0C0B0A0908ull,
    0x0880808080808080ull, 0x0980808080808008ull, 0x0980808080800880ull, 0x0A80808080800908ull,
    0x0980808080088080ull, 0x0A80808080098008ull, 0x0A80808080090880ull, 0x0B808080800A0908ull,
    0x0980808008808080ull, 0x0A80808009808008ull, 0x0A80808009800880ull, 0x0B8080800A800908ull,
    0x0A80808009088080ull, 0x0B8080800A098008ull, 0x0B8080800A090880ull, 0x0C8080800B0A0908ull,
    0x0980800880808080ull, 0x0A80800980808008ull, 0x0A80800980800880ull, 0x0B80800A80800908ull,
    0x0A80800980088080ull, 0x0B80800A80098008ull, 0x0B80800A80090880ull, 0x0C80800B800A0908ull,
    0x0A80800908808080ull, 0x0B80800A09808008ull, 0x0B80800A09800880ull, 0x0C80800B0A800908ull,
    0x0B80800A09088080ull, 0x0C80800B0A098008ull, 0x0C80800B0A090880ull, 0x0D80800C0B0A0908ull,
    0x0980088080808080ull, 0x0A80098080808008ull, 0x0A80098080800880ull, 0x0B800A8080800908ull,
    0x0A80098080088080ull, 0x0B800A8080098008ull, 0x0B800A8080090880ull, 0x0C800B80800A0908ull,
    0x0A80098008808080ull, 0x0B800A8009808008ull, 0x0B800A8009800880ull, 0x0C800B800A800908ull,
    0x0B800A8009088080ull, 0x0C800B800A098008ull, 0x0C800B800A090880ull, 0x0D800C800B0A0908ull,
    0x0A80090880808080ull, 0x0B800A0980808008ull, 0x0B800A0980800880ull, 0x0C800B0A80800908ull,
    0x0B800A0980088080ull, 0x0C800B0A80098008ull, 0x0C800B0A80090880ull, 0x0D800C0B800A0908ull,
    0x0B800A0908808080ull, 0x0C800B0A09808008ull, 0x0C800B0A09800880ull, 0x0D800C0B0A800908ull,
    0x0C800B0A09088080ull, 0x0D800C0B0A098008ull, 0x0D800C0B0A090880ull, 0x0E800D0C0B0A0908ull,
    0x0908808080808080ull, 0x0A09808080808008ull, 0x0A09808080800880ull, 0x0B0A808080800908ull,
    0x0A09808080088080ull, 0x0B0A808080098008ull, 0x0B0A808080090880ull, 0x0C0B8080800A0908ull,
    0x0A09808008808080ull, 0x0B0A808009808008ull, 0x0B0A808009800880ull, 0x0C0B80800A800908ull,
    0x0B0A808009088080ull, 0x0C0B80800A098008ull, 0x0C0B80800A090880ull, 0x0D0C80800B0A0908ull,
    0x0A09800880808080ull, 0x0B0A800980808008ull, 0x0B0A800980800880ull, 0x0C0B800A80800908ull,
    0x0B0A800980088080ull, 0x0C0B800A80098008ull, 0x0C0B800A80090880ull, 0x0D0C800B800A0908ull,
    0x0B0A800908808080ull, 0x0C0B800A09808008ull, 0x0C0B800A09800880ull, 0x0D0C800B0A800908ull,
    0x0C0B800A09088080ull, 0x0D0C800B0A098008ull, 0x0D0C800B0A090880ull, 0x0E0D800C0B0A0908ull,
    0x0A09088080808080ull, 0x0B0A098080808008ull, 0x0B0A098080800880ull, 0x0C0B0A8080800908ull,
    0x0B0A098080088080ull, 0x0C0B0A8080098008ull, 0x0C0B0A8080090880ull, 0x0D0C0B80800A0908ull,
    0x0B0A098008808080ull, 0x0C0B0A8009808008ull, 0x0C0B0A8009800880ull, 0x0D0C0B800A800908ull,
    0x0C0B0A8009088080ull, 0x0D0C0B800A098008ull, 0x0D0C0B800A090880ull, 0x0E0D0C800B0A0908ull,
    0x0B0A090880808080ull, 0x0C0B0A0980808008ull, 0x0C0B0A0980800880ull, 0x0D0C0B0A80800908ull,
    0x0C0B0A0980088080ull, 0x0D0C0B0A80098008ull, 0x0D0C0B0A80090880ull, 0x0E0D0C0B800A0908ull,
    0x0C0B0A0908808080ull, 0x0D0C0B0A09808008ull, 0x0D0C0B0A09800880ull, 0x0E0D0C0B0A800908ull,
    0x0D0C0B0A09088080ull, 0x0E0D0C0B0A098008ull, 0x0E0D0C0B0A090880ull, 0x0F0E0D0C0B0A0908ull
};
/* Place the next popcount(mask) bytes of *pp at the set bit positions of mask (32 lanes), zero elsewhere. */
AXZ_TARGET_AVX2 AXZ_INLINE
__m256i axz_rs_expand32(const uint8_t **pp, uint32_t mask) {
    const uint8_t *p = *pp;
    uint32_t k0 = mask & 0xFFu, k1 = (mask >> 8) & 0xFFu, k2 = (mask >> 16) & 0xFFu, k3 = mask >> 24;
    size_t c0 = (size_t)_mm_popcnt_u32(k0);
    size_t c1 = c0 + (size_t)_mm_popcnt_u32(k1);
    size_t c2 = c1 + (size_t)_mm_popcnt_u32(k2);
    uint64_t e0, e1, e2, e3;
    memcpy(&e0, p, 8); memcpy(&e1, p + c0, 8); memcpy(&e2, p + c1, 8); memcpy(&e3, p + c2, 8);
    *pp = p + c2 + (size_t)_mm_popcnt_u32(k3);
    __m256i in = _mm256_set_epi64x((long long)e3, (long long)e2, (long long)e1, (long long)e0);
    __m256i sh = _mm256_set_epi64x((long long)axz_rs_shuf_hi[k3], (long long)axz_rs_shuf_lo[k2],
                                   (long long)axz_rs_shuf_hi[k1], (long long)axz_rs_shuf_lo[k0]);
    return _mm256_shuffle_epi8(in, sh);
}

/* Resolve 32 sequences with SIMD. Returns 1 on success, 0 if the group must take the exact scalar path
   (nothing consumed). Distances are checked against the output position BEFORE the group, which is a
   sufficient condition; a group that fails it is re-checked exactly by the scalar path. */
AXZ_TARGET_AVX2 AXZ_INLINE
int axz_rs_group32(axz_rs_state_t *st, uint8_t *L, uint8_t *M, uint32_t *O, const bool has_far, const bool bigfar) {
    const __m256i nib = _mm256_set1_epi8(0x0F);
    __m256i T  = _mm256_loadu_si256((const __m256i *)st->tok);
    __m256i Ln = _mm256_and_si256(_mm256_srli_epi16(T, 4), nib);
    __m256i Mn = _mm256_and_si256(T, nib);
    uint32_t mle = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(Ln, nib));
    uint32_t mme = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(Mn, nib));

    const uint8_t *el = st->ext_l, *em = st->ext_m, *eo = st->ext_off;
    if ((size_t)(st->ext_l_end - el) < (size_t)_mm_popcnt_u32(mle)) return 0;
    if ((size_t)(st->ext_m_end - em) < (size_t)_mm_popcnt_u32(mme)) return 0;
    __m256i EL = axz_rs_expand32(&el, mle);
    __m256i EM = axz_rs_expand32(&em, mme);
    __m256i emax = _mm256_max_epu8(EL, EM);
    const __m256i lim = _mm256_set1_epi8((char)AXZ_RS_EXT_MAX);
    if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(emax, lim), emax)) != 0) return 0;

    __m256i L8 = _mm256_add_epi8(Ln, EL);
    __m256i M8 = _mm256_add_epi8(_mm256_add_epi8(Mn, _mm256_set1_epi8((char)st->min_match)), EM);

    /* group totals: literal budget and output size */
    const __m256i zero = _mm256_setzero_si256();
    __m256i sl = _mm256_sad_epu8(L8, zero), sm = _mm256_sad_epu8(M8, zero);
    __m128i sl2 = _mm_add_epi64(_mm256_castsi256_si128(sl), _mm256_extracti128_si256(sl, 1));
    __m128i sm2 = _mm_add_epi64(_mm256_castsi256_si128(sm), _mm256_extracti128_si256(sm, 1));
    uint32_t lsum = (uint32_t)(_mm_cvtsi128_si64(sl2) + _mm_extract_epi64(sl2, 1));
    uint32_t msum = (uint32_t)(_mm_cvtsi128_si64(sm2) + _mm_extract_epi64(sm2, 1));
    if (lsum > st->lit_cnt - st->lit_used) return 0;
    if (lsum + msum > st->raw_size - st->pos) return 0;

    /* distances */
    __m256i OA = _mm256_loadu_si256((const __m256i *)st->off);
    __m256i OB = _mm256_loadu_si256((const __m256i *)(st->off + 32));
    const uint32_t bound = st->pos + st->hist;                 /* readable bytes before this group */
    const uint32_t near_limit = bigfar ? AXZ_BIGFAR_NEAR_LIMIT : AXZ_PEAK_NEAR_LIMIT;
    const __m256i nl = _mm256_set1_epi16((short)near_limit);
    __m256i fa = _mm256_cmpeq_epi16(_mm256_max_epu16(OA, nl), OA);
    __m256i fb = _mm256_cmpeq_epi16(_mm256_max_epu16(OB, nl), OB);
    uint32_t mfar = (uint32_t)_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(fa, fb), 0xD8));
    if (!has_far && mfar != 0) return 0;
    {
        /* near codes must be 1..bound; far codes are checked one by one below */
        const __m256i bv = _mm256_set1_epi16((short)(bound < 0xFFFFu ? bound : 0xFFFFu));
        __m256i oka = _mm256_or_si256(_mm256_cmpeq_epi16(_mm256_max_epu16(OA, bv), bv), fa);
        __m256i okb = _mm256_or_si256(_mm256_cmpeq_epi16(_mm256_max_epu16(OB, bv), bv), fb);
        /* every code must be >= min_dist (1 or 32); far codes are far above both */
        const __m256i mdv = _mm256_set1_epi16((short)st->min_dist);
        __m256i lowa = _mm256_cmpeq_epi16(_mm256_max_epu16(OA, mdv), OA);
        __m256i lowb = _mm256_cmpeq_epi16(_mm256_max_epu16(OB, mdv), OB);
        if (_mm256_movemask_epi8(_mm256_and_si256(_mm256_and_si256(oka, okb), _mm256_and_si256(lowa, lowb))) != -1) return 0;
    }
    if (mfar == 0) {
        _mm256_storeu_si256((__m256i *)(O +  0), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(OA)));
        _mm256_storeu_si256((__m256i *)(O +  8), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(OA, 1)));
        _mm256_storeu_si256((__m256i *)(O + 16), _mm256_cvtepu16_epi32(_mm256_castsi256_si128(OB)));
        _mm256_storeu_si256((__m256i *)(O + 24), _mm256_cvtepu16_epi32(_mm256_extracti128_si256(OB, 1)));
    } else {
        /* far codes: spread the far bytes to their lanes, rebuild 32-bit distances, check them against bound */
        if ((size_t)(st->ext_off_end - eo) < (size_t)_mm_popcnt_u32(mfar)) return 0;
        __m256i EX = axz_rs_expand32(&eo, mfar);
        __m256i EXB = _mm256_setzero_si256();
        const uint8_t *eb = st->ext_b;
        uint32_t mb = 0;
        if (bigfar) {
            const __m256i nl2 = _mm256_set1_epi16((short)AXZ_PEAK_NEAR_LIMIT);
            __m256i ga = _mm256_cmpeq_epi16(_mm256_max_epu16(OA, nl2), OA);
            __m256i gb = _mm256_cmpeq_epi16(_mm256_max_epu16(OB, nl2), OB);
            mb = (uint32_t)_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(ga, gb), 0xD8));
            if (mb != 0) {   /* far codes are rare: most groups skip the second plane entirely */
                if ((size_t)(st->ext_b_end - eb) < (size_t)_mm_popcnt_u32(mb)) return 0;
                EXB = axz_rs_expand32(&eb, mb);
            }
        }
        const __m256i nlm1  = _mm256_set1_epi32((int)near_limit - 1);
        const __m256i fmask = _mm256_set1_epi32((int)AXZ_FAR_MASK);
        const __m256i bnd   = _mm256_set1_epi32((int)bound);
        __m128i ex_lo = _mm256_castsi256_si128(EX), ex_hi = _mm256_extracti128_si256(EX, 1);
        __m256i o0 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(OA));
        __m256i o1 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(OA, 1));
        __m256i o2 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(OB));
        __m256i o3 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(OB, 1));
        __m256i x0 = _mm256_cvtepu8_epi32(ex_lo);
        __m256i x1 = _mm256_cvtepu8_epi32(_mm_srli_si128(ex_lo, 8));
        __m256i x2 = _mm256_cvtepu8_epi32(ex_hi);
        __m256i x3 = _mm256_cvtepu8_epi32(_mm_srli_si128(ex_hi, 8));
        if (bigfar && mb != 0) {
            __m128i eb_lo = _mm256_castsi256_si128(EXB), eb_hi = _mm256_extracti128_si256(EXB, 1);
            x0 = _mm256_or_si256(x0, _mm256_slli_epi32(_mm256_cvtepu8_epi32(eb_lo), 8));
            x1 = _mm256_or_si256(x1, _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(eb_lo, 8)), 8));
            x2 = _mm256_or_si256(x2, _mm256_slli_epi32(_mm256_cvtepu8_epi32(eb_hi), 8));
            x3 = _mm256_or_si256(x3, _mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(eb_hi, 8)), 8));
        }
        __m256i bad = _mm256_setzero_si256();
#define AXZ_RS_FAR(o, x) do { \
            __m256i isf = _mm256_cmpgt_epi32(o, nlm1); \
            __m256i far = _mm256_or_si256(_mm256_and_si256(o, fmask), _mm256_slli_epi32(x, (int)AXZ_FAR_SHIFT)); \
            o = _mm256_blendv_epi8(o, far, isf); \
            bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi32(o, bnd), _mm256_cmpeq_epi32(o, zero))); \
        } while (0)
        AXZ_RS_FAR(o0, x0); AXZ_RS_FAR(o1, x1); AXZ_RS_FAR(o2, x2); AXZ_RS_FAR(o3, x3);
#undef AXZ_RS_FAR
        if (_mm256_movemask_epi8(bad) != 0) return 0;
        _mm256_storeu_si256((__m256i *)(O +  0), o0);
        _mm256_storeu_si256((__m256i *)(O +  8), o1);
        _mm256_storeu_si256((__m256i *)(O + 16), o2);
        _mm256_storeu_si256((__m256i *)(O + 24), o3);
#ifdef AXZ_RS_PREFETCH
        if (bigfar && mb != 0) {
            /* Fetch far sources (512 KiB or more back) a block before the copy loop needs them.
               The start of match k is base + (l0+m0 + ... + lk+mk) - mk, from a vector prefix sum. */
            const __m128i w7 = _mm_set1_epi16(0x0F0E);
            __m256i s0 = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(L8)),
                                          _mm256_cvtepu8_epi16(_mm256_castsi256_si128(M8)));
            __m256i s1 = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(L8, 1)),
                                          _mm256_cvtepu8_epi16(_mm256_extracti128_si256(M8, 1)));
#define AXZ_RS_PFX(x) do { \
                x = _mm256_add_epi16(x, _mm256_slli_si256(x, 2)); \
                x = _mm256_add_epi16(x, _mm256_slli_si256(x, 4)); \
                x = _mm256_add_epi16(x, _mm256_slli_si256(x, 8)); \
                x = _mm256_add_epi16(x, _mm256_inserti128_si256(_mm256_setzero_si256(), \
                        _mm_shuffle_epi8(_mm256_castsi256_si128(x), w7), 1)); \
            } while (0)
            AXZ_RS_PFX(s0); AXZ_RS_PFX(s1);
#undef AXZ_RS_PFX
            s1 = _mm256_add_epi16(s1, _mm256_broadcastsi128_si256(_mm_shuffle_epi8(_mm256_extracti128_si256(s0, 1), w7)));
            uint16_t pre[33]; uint8_t mm[33]; uint32_t oo[33];
            _mm256_storeu_si256((__m256i *)pre, s0);
            _mm256_storeu_si256((__m256i *)(pre + 16), s1);
            _mm256_storeu_si256((__m256i *)mm, M8);
            _mm256_storeu_si256((__m256i *)(oo +  0), o0);
            _mm256_storeu_si256((__m256i *)(oo +  8), o1);
            _mm256_storeu_si256((__m256i *)(oo + 16), o2);
            _mm256_storeu_si256((__m256i *)(oo + 24), o3);
            pre[32] = 0; mm[32] = 0; oo[32] = 0;       /* index 32 = "no more far entries": fetches the output position */
            const uint8_t *base = st->dst + st->pos;
            uint32_t fm = mb;
            for (int j = 0; j < AXZ_RS_PF_FIXED; j++) {
                uint32_t k = (uint32_t)_tzcnt_u32(fm);
                fm = _blsr_u32(fm);
                const uint8_t *a = base + pre[k] - mm[k] - oo[k];
                _mm_prefetch((const char *)a, _MM_HINT_T0);
                _mm_prefetch((const char *)(a + 31), _MM_HINT_T0);
            }
            while (fm != 0) {
                uint32_t k = (uint32_t)_tzcnt_u32(fm);
                fm = _blsr_u32(fm);
                const uint8_t *a = base + pre[k] - mm[k] - oo[k];
                _mm_prefetch((const char *)a, _MM_HINT_T0);
                _mm_prefetch((const char *)(a + 31), _MM_HINT_T0);
            }
        }
#endif
        st->ext_b = eb;
    }

    _mm256_storeu_si256((__m256i *)L, L8);
    _mm256_storeu_si256((__m256i *)M, M8);
    st->tok += 32; st->off += 64;
    st->ext_l = el; st->ext_m = em; st->ext_off = eo;
    st->lit_used += lsum;
    st->pos += lsum + msum;
    return 1;
}

AXZ_TARGET_AVX2 AXZ_INLINE
bool axz_peak_decode_resolved_impl(
    const uint8_t *tok_p, uint32_t tok_cnt, const uint8_t *off_p,
    const uint8_t *lit_p, uint32_t lit_cnt,
    const uint8_t *ext_l, const uint8_t *ext_l_end,
    const uint8_t *ext_m, const uint8_t *ext_m_end,
    const uint8_t *ext_off, const uint8_t *ext_off_end,
    uint8_t *dst, const uint8_t *dst_base, uint32_t raw_size, uint32_t min_match, const bool has_far,
    const bool min32, const bool bigfar
) {
    axz_rs_state_t st;
    st.tok = tok_p; st.tok_end = tok_p + tok_cnt; st.off = off_p;
    st.ext_l = ext_l; st.ext_l_end = ext_l_end;
    st.ext_m = ext_m; st.ext_m_end = ext_m_end;
    st.ext_off = ext_off; st.ext_off_end = ext_off_end;
    st.pos = 0; st.lit_used = 0; st.hist = (uint32_t)(dst - dst_base);
    st.raw_size = raw_size; st.lit_cnt = lit_cnt; st.min_match = min_match;
    st.min_dist = min32 ? 32u : 1u;
    st.bigfar = bigfar;
    st.dst = dst;
    st.near_limit = bigfar ? AXZ_BIGFAR_NEAR_LIMIT : AXZ_PEAK_NEAR_LIMIT;
    st.ext_b = ext_off_end; st.ext_b_end = ext_off_end;
    if (bigfar && has_far) {
        /* [u32 nA][plane A: nA bytes][plane B: the rest] */
        if ((size_t)(ext_off_end - ext_off) < 4u) return false;
        uint32_t na = axz_load_u32(ext_off);
        if ((size_t)na > (size_t)(ext_off_end - ext_off) - 4u) return false;
        st.ext_off = ext_off + 4u; st.ext_off_end = st.ext_off + na;
        st.ext_b = st.ext_off_end; st.ext_b_end = ext_off_end;
    }

    uint8_t  L[AXZ_RS_BLOCK + 32], M[AXZ_RS_BLOCK + 32];
    uint32_t O[AXZ_RS_BLOCK + 32];
    uint32_t big[2u * AXZ_RS_BLOCK + 2u];

    uint8_t *op = dst;
    const uint8_t *lit = lit_p;
    const uint32_t fast_limit = raw_size > AXZ_RS_MARGIN ? raw_size - AXZ_RS_MARGIN : 0u;

    while (st.tok < st.tok_end) {
        /* ---- phase 1: resolve up to AXZ_RS_BLOCK sequences ---- */
        uint32_t n = 0, nbig = 0;
        uint32_t pos0 = st.pos;
        while (n < AXZ_RS_BLOCK && st.tok < st.tok_end) {
            if ((size_t)(st.tok_end - st.tok) >= 32u) {
                int r = axz_rs_group32(&st, L + n, M + n, O + n, has_far, bigfar);
#ifdef AXZ_DBG_STATS
                axz_dbg_c[14 + (r > 0)]++;
#endif
                if (r > 0) { n += 32u; continue; }
                for (uint32_t k = 0; k < 32u; k++) {
                    if (!axz_rs_one(&st, L + n, M + n, O + n, big, &nbig)) return false;
                    n++;
                }
            } else {
                if (!axz_rs_one(&st, L + n, M + n, O + n, big, &nbig)) return false;
                n++;
            }
        }

        /* ---- phase 2: copies. Sequences that end at or before fast_limit may over-write by 32 bytes. ---- */
        uint32_t i = 0, bi = 0;
        uint32_t pos = pos0;
        uint32_t nf = 0;                 /* leading sequences that may use over-writing copies */
        if (st.pos <= fast_limit) {
            nf = n; pos = st.pos;
        } else {
            uint32_t sb = 0;
            while (nf < n) {
                uint32_t l = L[nf], m = M[nf], b2 = sb;
                if (l == AXZ_RS_BIG) l = big[b2++];
                if (m == AXZ_RS_BIG) m = big[b2++];
                if (pos + l + m > fast_limit) break;
                pos += l + m; sb = b2; nf++;
            }
        }
#ifdef AXZ_RS_MEASURE_RESOLVE_ONLY
        if (1) { op = dst + st.pos; lit = lit_p + st.lit_used; continue; }
#endif
        {
            for (; i < nf; i++) {
                size_t l = L[i], m = M[i], o = O[i];
#ifdef AXZ_RS_LIT16
                _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)lit));
                if (AXZ_UNLIKELY((l > 16u) | (m > 32u))) {
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit));
#elif defined(AXZ_RS_MATCH64)
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit));
                if (AXZ_UNLIKELY((l > 32u) | (m > 64u) | (!min32 & (o < 32u)))) {
#else
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit));
                if (AXZ_UNLIKELY((l | m) > 32u)) {
#endif
                    if (l == AXZ_RS_BIG) l = big[bi++];
                    if (m == AXZ_RS_BIG) m = big[bi++];
                    if (l > 32u) axz_wild_copy_32_from32(op, lit, l);
                    op += l; lit += l;
                    const uint8_t *msrc = op - o;
                    if (min32 || o >= 32u) {
                        _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                        _mm256_storeu_si256((__m256i *)(op + 32), _mm256_loadu_si256((const __m256i *)(msrc + 32)));
                        if (m > 64u) axz_wild_copy_32_from32(op + 32, msrc + 32, m - 32u);
                    } else if (o >= 16u) {
                        _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)msrc));
                        if (m > 16u) axz_wild_copy_16_from16(op, msrc, m);
                    } else {
                        axz_copy_overlap_fast_avx2(op, msrc, o, m);
                    }
                    op += m;
                    continue;
                }
                op += l; lit += l;
#ifdef AXZ_RS_MEASURE_NODEP
                const uint8_t *msrc = dst_base + (o & 4095u);   /* measurement only: no store-to-load dependency */
#else
                const uint8_t *msrc = op - o;
#endif
#ifdef AXZ_RS_MATCH64
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                _mm256_storeu_si256((__m256i *)(op + 32), _mm256_loadu_si256((const __m256i *)(msrc + 32)));
#else
                if (min32 || AXZ_LIKELY(o >= 32u)) {
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                } else if (o >= 16u) {
                    _mm_storeu_si128((__m128i *)op,        _mm_loadu_si128((const __m128i *)msrc));
                    _mm_storeu_si128((__m128i *)(op + 16), _mm_loadu_si128((const __m128i *)(msrc + 16)));
                } else {
                    axz_copy_overlap_fast_avx2(op, msrc, o, m);
                }
#endif
                op += m;
            }
        }
        {
            /* exact copies: end of chunk, or a block holding very long lengths */
            for (; i < n; i++) {
                size_t l = L[i], m = M[i], o = O[i];
                if (l == AXZ_RS_BIG) l = big[bi++];
                if (m == AXZ_RS_BIG) m = big[bi++];
                bool wild = (pos + l + m <= fast_limit);
                if (wild && l <= 32u) {
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit));
                } else {
                    memcpy(op, lit, l);
                }
                op += l; lit += l;
                const uint8_t *msrc = op - o;
                if (o >= m) {
                    memcpy(op, msrc, m);
                } else if (wild && o >= 32u) {
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                    if (m > 32u) axz_wild_copy_32_from32(op, msrc, m);
                } else {
                    for (size_t k = 0; k < m; k++) op[k] = msrc[k];
                }
                op += m;
                pos += (uint32_t)(l + m);
            }
        }
    }

    if (st.ext_l != st.ext_l_end || st.ext_m != st.ext_m_end || st.ext_off != st.ext_off_end || st.ext_b != st.ext_b_end) return false;
    uint32_t tail = raw_size - st.pos;
    if (tail != lit_cnt - st.lit_used) return false;
    if ((size_t)(op - dst) != st.pos) return false;
    if (tail > 0) memcpy(op, lit, tail);
    return true;
}
#define AXZ_RS_WRAP(name, min32, bigfar) \
AXZ_TARGET_AVX2 AXZ_NOINLINE \
static bool name( \
    const uint8_t *tok_p, uint32_t tok_cnt, const uint8_t *off_p, const uint8_t *lit_p, uint32_t lit_cnt, \
    const uint8_t *ext_l, const uint8_t *ext_l_end, const uint8_t *ext_m, const uint8_t *ext_m_end, \
    const uint8_t *ext_off, const uint8_t *ext_off_end, \
    uint8_t *dst, const uint8_t *dst_base, uint32_t raw_size, uint32_t min_match, bool has_far \
) { \
    return axz_peak_decode_resolved_impl(tok_p, tok_cnt, off_p, lit_p, lit_cnt, ext_l, ext_l_end, ext_m, ext_m_end, \
        ext_off, ext_off_end, dst, dst_base, raw_size, min_match, has_far, min32, bigfar); \
}
AXZ_RS_WRAP(axz_peak_decode_resolved_avx2, false, false)
AXZ_RS_WRAP(axz_peak_decode_resolved_min32_avx2, true, false)
AXZ_RS_WRAP(axz_peak_decode_resolved_bf_avx2, false, true)
AXZ_RS_WRAP(axz_peak_decode_resolved_min32_bf_avx2, true, true)
#undef AXZ_RS_WRAP
#endif /* AXZ_OPT_RESOLVE */

/* Rebuild 16-bit distances from the low bytes of all of them and the high bytes of the wide ones. */
#if defined(AXZ_OPT_RESOLVE) && AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_off8_widen_avx2(const uint8_t *wm, const uint8_t *lo, const uint8_t *hi, uint32_t nw, uint8_t *dst16, uint32_t nc) {
    const uint8_t *hp = hi, *hend = hi + nw;
    uint32_t i = 0;
    for (; i + 32u <= nc; i += 32u) {
        uint32_t m = axz_load_u32(wm + (i >> 3));
        if ((size_t)(hend - hp) < (size_t)_mm_popcnt_u32(m)) return false;
        __m256i H = axz_rs_expand32(&hp, m);
        __m256i V = _mm256_loadu_si256((const __m256i *)(lo + i));
        __m256i a = _mm256_unpacklo_epi8(V, H), b = _mm256_unpackhi_epi8(V, H);
        _mm256_storeu_si256((__m256i *)(dst16 + (size_t)i * 2u),       _mm256_permute2x128_si256(a, b, 0x20));
        _mm256_storeu_si256((__m256i *)(dst16 + (size_t)i * 2u + 32u), _mm256_permute2x128_si256(a, b, 0x31));
    }
    for (; i < nc; i++) {
        uint32_t v = lo[i];
        if ((wm[i >> 3] >> (i & 7u)) & 1u) { if (hp == hend) return false; v |= (uint32_t)(*hp++) << 8; }
        axz_store_u16(dst16 + (size_t)i * 2u, (uint16_t)v);
    }
    return hp == hend;
}
#endif
static bool axz_off8_widen(const uint8_t *wm, const uint8_t *lo, const uint8_t *hi, uint32_t nw, uint8_t *dst16, uint32_t nc) {
#if defined(AXZ_OPT_RESOLVE) && AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) return axz_off8_widen_avx2(wm, lo, hi, nw, dst16, nc);
#endif
    const uint8_t *hp = hi, *hend = hi + nw;
    for (uint32_t i = 0; i < nc; i++) {
        uint32_t v = lo[i];
        if ((wm[i >> 3] >> (i & 7u)) & 1u) { if (hp == hend) return false; v |= (uint32_t)(*hp++) << 8; }
        axz_store_u16(dst16 + (size_t)i * 2u, (uint16_t)v);
    }
    return hp == hend;
}


AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_peak_loop_cold_ext_avx2(
    const uint8_t *tok_p, const uint8_t *off_p, const uint8_t *lit_p,
    const uint8_t *ext_l, const uint8_t *ext_m, const uint8_t *ext_off,
    uint8_t *dst, const axz_peak_bounds_t *b, uint32_t raw_size, uint32_t fast_margin,
    size_t min_match, bool cold_far
) {
    uint8_t *op          = dst;
    uint8_t *op_fast_end = (raw_size > fast_margin) ? (dst + raw_size - fast_margin) : dst;
    const uint8_t *dst_base = b->dst_base;
    bool has_pending = false;
    size_t pend_l = 0, pend_m = 0, pend_off = 0;

    if (cold_far) {
        const uint8_t *safe64k = dst_base + 65535u;
        if (safe64k > op_fast_end) safe64k = op_fast_end;

        while (tok_p < b->tok_end && op < op_fast_end) {
            if (AXZ_UNLIKELY(lit_p > b->lit_end)) return false;
            size_t rem_tok  = (size_t)(b->tok_end - tok_p);
            size_t lit_safe = (size_t)(b->lit_end - lit_p) >> 4;
            size_t batch    = lit_safe > 0 ? lit_safe : 1u;
            if (rem_tok < batch) batch = rem_tok;
            const uint8_t *tok_batch_end = tok_p + batch;

            if (op >= safe64k) {
                /* Phase B (op >= dst_base + 65535): 32 <= off < 64512 is always in-bounds */
                while (tok_p < tok_batch_end && op < op_fast_end) {
                    size_t tok = *tok_p++;
                    size_t off = axz_load_u16(off_p); off_p += 2u;
                    size_t l_len  = tok >> 4;
                    size_t m_code = tok & 15u;

                    if (AXZ_UNLIKELY((l_len == 15u) | (m_code == 15u) | ((off - 32u) >= (AXZ_PEAK_NEAR_LIMIT - 32u)))) {
                        if (AXZ_UNLIKELY(lit_p > b->lit_end)) return false;
                        if (off >= AXZ_PEAK_NEAR_LIMIT) {
                            if (AXZ_UNLIKELY(ext_off >= b->ext_off_end)) return false;
                            off = (off & AXZ_FAR_MASK) | ((size_t)(*ext_off++) << AXZ_FAR_SHIFT);
                        }
                        if (l_len == 15u) {
                            for (;;) {
                                if (AXZ_UNLIKELY(ext_l >= b->ext_l_end)) return false;
                                uint8_t eb = *ext_l++; l_len += eb; if (eb != 255u) break;
                            }
                        }
                        size_t m_len = m_code + min_match;
                        if (m_code == 15u) {
                            for (;;) {
                                if (AXZ_UNLIKELY(ext_m >= b->ext_m_end)) return false;
                                uint8_t eb = *ext_m++; m_len += eb; if (eb != 255u) break;
                            }
                        }
                        if (AXZ_UNLIKELY(l_len > (size_t)(b->lit_end - lit_p))) return false;
                        if (AXZ_UNLIKELY(l_len + m_len > (size_t)(op_fast_end - op))) {
                            has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break;
                        }
                        _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
                        if (l_len > 32u) axz_wild_copy_32_from32(op, lit_p, l_len);
                        op += l_len; lit_p += l_len;
                        if (AXZ_UNLIKELY(off == 0 || off > (size_t)(op - dst_base))) return false;
                        const uint8_t *msrc = op - off;
                        if (off >= 32u) {
                            _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                            if (m_len > 32u) axz_wild_copy_32_from32(op, msrc, m_len);
                        } else if (off >= 16u) {
                            _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)msrc));
                            if (m_len > 16u) axz_wild_copy_16_from16(op, msrc, m_len);
                        } else {
                            axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
                        }
                        op += m_len;
                        if (l_len > 16u) break;
                        continue;
                    }
                    _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)lit_p));
                    op += l_len; lit_p += l_len;
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)(op - off)));
                    op += m_code + min_match;
                }
            } else {
                while (tok_p < tok_batch_end && op < safe64k) {
                    size_t tok = *tok_p++;
                    size_t off = axz_load_u16(off_p); off_p += 2u;
                    size_t l_len  = tok >> 4;
                    size_t m_code = tok & 15u;

                    if (AXZ_UNLIKELY((l_len == 15u) | (m_code == 15u) | ((off - 32u) >= (AXZ_PEAK_NEAR_LIMIT - 32u)))) {
                        if (AXZ_UNLIKELY(lit_p > b->lit_end)) return false;
                        if (off >= AXZ_PEAK_NEAR_LIMIT) {
                            if (AXZ_UNLIKELY(ext_off >= b->ext_off_end)) return false;
                            off = (off & AXZ_FAR_MASK) | ((size_t)(*ext_off++) << AXZ_FAR_SHIFT);
                        }
                        if (l_len == 15u) {
                            for (;;) {
                                if (AXZ_UNLIKELY(ext_l >= b->ext_l_end)) return false;
                                uint8_t eb = *ext_l++; l_len += eb; if (eb != 255u) break;
                            }
                        }
                        size_t m_len = m_code + min_match;
                        if (m_code == 15u) {
                            for (;;) {
                                if (AXZ_UNLIKELY(ext_m >= b->ext_m_end)) return false;
                                uint8_t eb = *ext_m++; m_len += eb; if (eb != 255u) break;
                            }
                        }
                        if (AXZ_UNLIKELY(l_len > (size_t)(b->lit_end - lit_p))) return false;
                        if (AXZ_UNLIKELY(l_len + m_len > (size_t)(op_fast_end - op))) {
                            has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break;
                        }
                        _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
                        if (l_len > 32u) axz_wild_copy_32_from32(op, lit_p, l_len);
                        op += l_len; lit_p += l_len;
                        if (AXZ_UNLIKELY(off == 0 || off > (size_t)(op - dst_base))) return false;
                        const uint8_t *msrc = op - off;
                        if (off >= 32u) {
                            _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                            if (m_len > 32u) axz_wild_copy_32_from32(op, msrc, m_len);
                        } else if (off >= 16u) {
                            _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)msrc));
                            if (m_len > 16u) axz_wild_copy_16_from16(op, msrc, m_len);
                        } else {
                            axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
                        }
                        op += m_len;
                        if (l_len > 16u) break;
                        continue;
                    }
                    _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)lit_p));
                    op += l_len; lit_p += l_len;
                    if (AXZ_UNLIKELY(off > (size_t)(op - dst_base))) return false;
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)(op - off)));
                    op += m_code + min_match;
                }
            }
            if (has_pending) break;
        }
    } else {
        while (tok_p < b->tok_end && op < op_fast_end) {
            if (AXZ_UNLIKELY(lit_p > b->lit_end || ext_off > b->ext_off_end)) return false;
            size_t rem_tok  = (size_t)(b->tok_end - tok_p);
            size_t lit_safe = (size_t)(b->lit_end - lit_p) >> 4;
            size_t eo_safe  = (size_t)(b->ext_off_end - ext_off) + 32u;
            size_t batch    = lit_safe < eo_safe ? lit_safe : eo_safe;
            if (batch == 0) batch = 1u;
            if (rem_tok < batch) batch = rem_tok;
            const uint8_t *tok_batch_end = tok_p + batch;

            while (tok_p < tok_batch_end && op < op_fast_end) {
                size_t tok = *tok_p++;
                size_t off = axz_load_u16(off_p); off_p += 2u;
                size_t l_len  = tok >> 4;
                size_t m_code = tok & 15u;

                size_t is_far  = (off >= AXZ_PEAK_NEAR_LIMIT);
                size_t far_off = (off & AXZ_FAR_MASK) | ((size_t)ext_off[0] << AXZ_FAR_SHIFT);
                off = is_far ? far_off : off;
                ext_off += is_far;

                if (AXZ_UNLIKELY((l_len == 15u) | (m_code == 15u) | (off < 32u))) {
                    if (AXZ_UNLIKELY(lit_p > b->lit_end || ext_off > b->ext_off_end)) return false;
                    if (l_len == 15u) {
                        for (;;) {
                            if (AXZ_UNLIKELY(ext_l >= b->ext_l_end)) return false;
                            uint8_t eb = *ext_l++; l_len += eb; if (eb != 255u) break;
                        }
                    }
                    size_t m_len = m_code + min_match;
                    if (m_code == 15u) {
                        for (;;) {
                            if (AXZ_UNLIKELY(ext_m >= b->ext_m_end)) return false;
                            uint8_t eb = *ext_m++; m_len += eb; if (eb != 255u) break;
                        }
                    }
                    if (AXZ_UNLIKELY(l_len > (size_t)(b->lit_end - lit_p))) return false;
                    if (AXZ_UNLIKELY(l_len + m_len > (size_t)(op_fast_end - op))) {
                        has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break;
                    }
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
                    if (l_len > 32u) axz_wild_copy_32_from32(op, lit_p, l_len);
                    op += l_len; lit_p += l_len;
                    if (AXZ_UNLIKELY(off == 0 || off > (size_t)(op - dst_base))) return false;
                    const uint8_t *msrc = op - off;
                    if (off >= 32u) {
                        _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                        if (m_len > 32u) axz_wild_copy_32_from32(op, msrc, m_len);
                    } else if (off >= 16u) {
                        _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)msrc));
                        if (m_len > 16u) axz_wild_copy_16_from16(op, msrc, m_len);
                    } else {
                        axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
                    }
                    op += m_len;
                    if (l_len > 16u) break;
                    continue;
                }
                _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)lit_p));
                op += l_len; lit_p += l_len;
                if (AXZ_UNLIKELY(off > (size_t)(op - dst_base))) return false;
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)(op - off)));
                op += m_code + min_match;
            }
            if (has_pending) break;
        }
    }

    uint8_t *op_end = dst + raw_size;
    if (op > op_end || lit_p > b->lit_end) return false;
    if (has_pending || tok_p < b->tok_end) {
        return axz_peak_tail(
            tok_p, b->tok_end, off_p, lit_p, b->lit_end,
            ext_l, b->ext_l_end, ext_m, b->ext_m_end, ext_off, b->ext_off_end,
            dst_base, op, op_end, has_pending, pend_l, pend_m, pend_off, min_match);
    }
    size_t tail_rem = (size_t)(op_end - op);
    if (tail_rem != (size_t)(b->lit_end - lit_p) ||
        ext_l != b->ext_l_end || ext_m != b->ext_m_end || ext_off != b->ext_off_end) {
        return false;
    }
    if (tail_rem > 0) axz_tail_copy_small(op, lit_p, tail_rem);
    return true;
}

#endif /* AXZ_ARCH_X86_64 */

static bool axz_peak_decode_stream(
    axz_stream_mode_t mode, const uint8_t *src, uint8_t *dst,
    uint32_t raw_len, uint32_t comp_len, bool use_static_lut,
    const axz_static_lut_t *static_lut, const uint8_t **out_ptr
) {
    switch (mode) {
    case AXZ_STREAM_RAW:
        if (comp_len != raw_len) return false;
        *out_ptr = src;
        return true;
    case AXZ_STREAM_NIB4:
        if (use_static_lut) {
            if (!axz_nib4_decode(static_lut->decode_lut, src, dst, raw_len, comp_len)) return false;
        } else {
            if (comp_len < 16u || !axz_nib4_decode(src, src + 16u, dst, raw_len, comp_len - 16u)) return false;
        }
        *out_ptr = dst;
        return true;
    case AXZ_STREAM_NIB5:
        if (use_static_lut) {
            if (!axz_nib5_decode(static_lut->decode_lut, src, dst, raw_len, comp_len)) return false;
        } else {
            if (comp_len < 32u || !axz_nib5_decode(src, src + 32u, dst, raw_len, comp_len - 32u)) return false;
        }
        *out_ptr = dst;
        return true;
    case AXZ_STREAM_NIB6:
        if (use_static_lut) {
            if (!axz_nib6_decode(static_lut->decode_lut, src, dst, raw_len, comp_len)) return false;
        } else {
            if (comp_len < 64u || !axz_nib6_decode(src, src + 64u, dst, raw_len, comp_len - 64u)) return false;
        }
        *out_ptr = dst;
        return true;
    default:
        return false;
    }
}

static bool axz_decompress_peak_chunk(
    const uint8_t *src, uint32_t comp_size, uint8_t *dst, uint32_t raw_size,
    axz_chunk_mode_t mode, axz_lane_scratch_t *sc, const axz_dict_t *dict
) {
    if (raw_size == 0 || raw_size > AXZ_CHUNK_SIZE) return false;
    axz_peak_header_t hdr;
    uint32_t hdr_size = 0;

    if (mode == AXZ_CHUNK_PEAK) {
        if (comp_size < sizeof(axz_peak_header_t)) return false;
        memcpy(&hdr, src, sizeof(hdr));
        hdr_size = (uint32_t)sizeof(hdr);
    } else if (mode == AXZ_CHUNK_PEAK_SMALL) {
        if (comp_size < sizeof(axz_peak_small_header_t)) return false;
        axz_peak_small_header_t sh;
        memcpy(&sh, src, sizeof(sh));
        hdr.tok_raw_len  = sh.tok_raw_len;
        hdr.tok_comp_len = sh.tok_comp_len;
        hdr.off_hi_comp  = sh.off_hi_comp;
        hdr.lit_raw_len  = sh.lit_raw_len;
        hdr.lit_comp_len = sh.lit_comp_len;
        hdr.ext_l_len    = sh.ext_l_len;
        hdr.ext_m_len    = sh.ext_m_len;
        hdr.tok_mode     = sh.tok_mode;
        hdr.off_hi_mode  = sh.off_hi_mode;
        hdr.lit_mode     = sh.lit_mode;
        hdr.flags        = sh.flags;
        hdr_size = (uint32_t)sizeof(sh);
    } else if (mode == AXZ_CHUNK_PEAK_TINY) {
        if (comp_size < sizeof(axz_peak_tiny_header_t)) return false;
        axz_peak_tiny_header_t th;
        memcpy(&th, src, sizeof(th));
        hdr.tok_raw_len  = th.tok_raw_len;
        hdr.tok_comp_len = th.tok_raw_len;
        hdr.off_hi_comp  = 0;
        hdr.lit_raw_len  = th.lit_raw_len;
        hdr.lit_comp_len = th.lit_raw_len;
        hdr.ext_l_len    = th.ext_l_len;
        hdr.ext_m_len    = th.ext_m_len;
        hdr.tok_mode     = 0;
        hdr.off_hi_mode  = 0;
        hdr.lit_mode     = 0;
        hdr.flags        = th.flags;
        hdr_size = (uint32_t)sizeof(th);
    } else {
        return false;
    }

    if (hdr.tok_mode > AXZ_STREAM_NIB6 || hdr.lit_mode > AXZ_STREAM_NIB6 || hdr.off_hi_mode > AXZ_STREAM_REP0N) {
        return false;
    }
    if (hdr.tok_raw_len > raw_size / 4u || hdr.lit_raw_len > raw_size) return false;

    axz_stream_mode_t tok_mode    = (axz_stream_mode_t)hdr.tok_mode;
    axz_stream_mode_t off_hi_mode = (axz_stream_mode_t)hdr.off_hi_mode;
    axz_stream_mode_t lit_mode    = (axz_stream_mode_t)hdr.lit_mode;

    if (tok_mode == AXZ_STREAM_RAW && hdr.tok_comp_len != hdr.tok_raw_len) return false;
    if (lit_mode == AXZ_STREAM_RAW && hdr.lit_comp_len != hdr.lit_raw_len) return false;

    uint64_t off_total = 0;
    uint32_t off8_nw = 0;
    if (off_hi_mode == AXZ_STREAM_RAW) {
        off_total = (uint64_t)hdr.tok_raw_len * 2ull;
    } else if (off_hi_mode == AXZ_STREAM_REP0) {
        if (hdr.off_hi_comp > hdr.tok_raw_len) return false;
        off_total = (((uint64_t)hdr.tok_raw_len + 7ull) >> 3) + (uint64_t)hdr.off_hi_comp * 2ull;
    } else if (off_hi_mode == AXZ_STREAM_REP0N) {
        if (hdr.off_hi_comp > hdr.tok_raw_len) return false;
        uint64_t nw_at = (uint64_t)hdr_size + hdr.tok_comp_len + (((uint64_t)hdr.tok_raw_len + 7ull) >> 3);
        if (nw_at + 4ull > (uint64_t)comp_size) return false;
        off8_nw = axz_load_u32(src + nw_at);
        if (off8_nw > hdr.off_hi_comp) return false;
        off_total = (((uint64_t)hdr.tok_raw_len + 7ull) >> 3) + 4ull + (((uint64_t)hdr.off_hi_comp + 7ull) >> 3) +
                    (uint64_t)hdr.off_hi_comp + (uint64_t)off8_nw;
    } else {
        off_total = (uint64_t)hdr.tok_raw_len + (uint64_t)hdr.off_hi_comp;
    }

    uint64_t min_bytes = (uint64_t)hdr_size + hdr.tok_comp_len + off_total +
                         hdr.lit_comp_len + hdr.ext_l_len + hdr.ext_m_len;
    if (min_bytes > (uint64_t)comp_size) return false;

    bool use_dict   = (hdr.flags & AXZ_PEAK_FLAG_STATIC_DICT) != 0;
    bool tok_static = (hdr.flags & AXZ_PEAK_FLAG_TOK_STATIC_LUT) != 0;
    bool lit_static = (hdr.flags & AXZ_PEAK_FLAG_LIT_STATIC_LUT) != 0;
    if (use_dict && (dict == NULL || dict->len == 0 || (uint64_t)dict->len + raw_size > AXZ_CHUNK_SIZE)) {
        return false;
    }
    if ((tok_static || lit_static) && (dict == NULL || !dict->has_lut)) {
        return false;
    }

    const uint8_t *p = src + hdr_size;
    const uint8_t *tok_in = p; p += hdr.tok_comp_len;

    const uint8_t *off_p = NULL;
    if (off_hi_mode == AXZ_STREAM_RAW) {
        off_p = p;
        p += (size_t)hdr.tok_raw_len * 2u;
    } else if (off_hi_mode == AXZ_STREAM_REP0) {
        uint32_t mask_bytes = (hdr.tok_raw_len + 7u) >> 3;
        const uint8_t *mask_p = p; p += mask_bytes;
        const uint8_t *new_offs = p; p += (size_t)hdr.off_hi_comp * 2u;
        if (!axz_rep0_expand(new_offs, p, mask_p, sc->dec_off16, hdr.tok_raw_len)) return false;
        off_p = sc->dec_off16;
    } else if (off_hi_mode == AXZ_STREAM_REP0N) {
        uint32_t mask_bytes = (hdr.tok_raw_len + 7u) >> 3, nc = hdr.off_hi_comp;
        const uint8_t *mask_p = p; p += mask_bytes + 4u;
        const uint8_t *wm = p; p += (nc + 7u) >> 3;
        const uint8_t *lo = p; p += nc;
        const uint8_t *hi = p; p += off8_nw;
        /* The widened distances sit at the end of the buffer the repeat expansion fills from the start.
           The expansion reads entry r while writing entry i with r >= i, and loads before it stores. */
        uint8_t *new16 = sc->dec_off16 + (size_t)(hdr.tok_raw_len - nc) * 2u;
        if (!axz_off8_widen(wm, lo, hi, off8_nw, new16, nc)) return false;
        if (!axz_rep0_expand(new16, new16 + (size_t)nc * 2u, mask_p, sc->dec_off16, hdr.tok_raw_len)) return false;
        off_p = sc->dec_off16;
    } else {
        const uint8_t *off_lo_in = p; p += hdr.tok_raw_len;
        const uint8_t *off_hi_in = p; p += hdr.off_hi_comp;
        const uint8_t *hi_dec = NULL;
        if (!axz_peak_decode_stream(off_hi_mode, off_hi_in, sc->dec_off_hi, hdr.tok_raw_len, hdr.off_hi_comp, false, NULL, &hi_dec)) {
            return false;
        }
        axz_zip_off16(off_lo_in, hi_dec, sc->dec_off16, hdr.tok_raw_len);
        off_p = sc->dec_off16;
    }

    const uint8_t *lit_in      = p; p += hdr.lit_comp_len;
    const uint8_t *ext_l       = p; p += hdr.ext_l_len;
    const uint8_t *ext_l_end   = p;
    const uint8_t *ext_m       = p; p += hdr.ext_m_len;
    const uint8_t *ext_m_end   = p;
    const uint8_t *ext_off     = p;
    const uint8_t *ext_off_end = src + comp_size;

    const axz_static_lut_t *static_lut = (dict != NULL && dict->has_lut) ? &dict->lut : NULL;

    const uint8_t *tok_p = tok_in;
    if (tok_mode != AXZ_STREAM_RAW) {
        if (!axz_peak_decode_stream(tok_mode, tok_in, sc->dec_tok, hdr.tok_raw_len, hdr.tok_comp_len, tok_static, static_lut, &tok_p)) {
            return false;
        }
    }

    const uint8_t *lit_p = lit_in;
    if (lit_mode != AXZ_STREAM_RAW) {
        if (!axz_peak_decode_stream(lit_mode, lit_in, sc->dec_lit, hdr.lit_raw_len, hdr.lit_comp_len, lit_static, static_lut, &lit_p)) {
            return false;
        }
    }

    uint8_t *dst_base   = dst;
    uint8_t *decode_dst = dst;
    if (use_dict) {
        uint8_t *work = axz_lane_dict_prepare(sc, dict);
        dst_base   = work;
        decode_dst = work + dict->len;
    }
#ifdef AXZ_EXP_WINDOW
    if (!use_dict) dst_base = dst - axz_exp_hist;
#endif

    size_t min_match = 6u;
    uint8_t mm_code = (hdr.flags & AXZ_PEAK_MIN_MATCH_MASK) >> AXZ_PEAK_MIN_MATCH_SHIFT;
    if (mm_code == 1u) min_match = 4u;
    else if (mm_code == 2u) min_match = 5u;
#ifdef AXZ_EXP_WINDOW
    else if (mm_code == 3u) min_match = 3u;
#else
    else if (mm_code == 3u) min_match = 8u;
#endif

    axz_peak_bounds_t bounds;
    bounds.tok_end     = tok_p + hdr.tok_raw_len;
    bounds.lit_end     = lit_p + hdr.lit_raw_len;
    bounds.ext_l_end   = ext_l_end;
    bounds.ext_m_end   = ext_m_end;
    bounds.ext_off_end = ext_off_end;
    bounds.dst_base    = dst_base;

    bool dec_ok = false;
#ifdef AXZ_OPT_RESOLVE
    if (hdr.flags & AXZ_PEAK_FLAG_BIGFAR) {
        if (use_dict) return false;
        if (axz_active_simd() < AXZ_SIMD_AVX2) {
            /* streams are complete at this point; has_far is "any distance bytes present" */
            return axz_peak_decode_resolved_scalar(
                tok_p, hdr.tok_raw_len, off_p, lit_p, hdr.lit_raw_len,
                ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end,
                decode_dst, dst_base, raw_size, (uint32_t)min_match, ext_off != ext_off_end,
                (hdr.flags & AXZ_PEAK_FLAG_MIN_DIST32) != 0, true);
        }
    }
#else
    if (hdr.flags & AXZ_PEAK_FLAG_BIGFAR) return false;
#endif
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        bool cold = (hdr.flags & AXZ_PEAK_FLAG_COLD_EXT) != 0;
#if defined(AXZ_FORCE_COLD)
        cold = true;
#elif defined(AXZ_FORCE_BL)
        cold = false;
#endif
        uint64_t ext_off_len = (uint64_t)comp_size - min_bytes;
        bool has_far  = ext_off_len > 0;
        bool cold_far = ext_off_len * 16ull <= (uint64_t)hdr.tok_raw_len;
        uint32_t margin = use_dict ? 0u : (cold ? 48u : 96u);
#ifdef AXZ_OPT_RESOLVE
        if (!use_dict) {
            typedef bool (*axz_rs_fn)(const uint8_t *, uint32_t, const uint8_t *, const uint8_t *, uint32_t,
                                      const uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *,
                                      const uint8_t *, const uint8_t *, uint8_t *, const uint8_t *, uint32_t, uint32_t, bool);
            const bool f_min32 = (hdr.flags & AXZ_PEAK_FLAG_MIN_DIST32) != 0;
            const bool f_big   = (hdr.flags & AXZ_PEAK_FLAG_BIGFAR) != 0;
            axz_rs_fn fn = f_big ? (f_min32 ? axz_peak_decode_resolved_min32_bf_avx2 : axz_peak_decode_resolved_bf_avx2)
                                 : (f_min32 ? axz_peak_decode_resolved_min32_avx2 : axz_peak_decode_resolved_avx2);
            dec_ok = fn(tok_p, hdr.tok_raw_len, off_p, lit_p, hdr.lit_raw_len,
                        ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end,
                        decode_dst, dst_base, raw_size, (uint32_t)min_match, has_far);
        } else
#endif
#ifdef AXZ_OPT_LEAN
        if (!use_dict && (!cold || AXZ_OPT_LEAN >= 2)) {
#ifdef AXZ_OPT_WIDE64
            uint32_t lm = 160u;
#else
            uint32_t lm = 96u;
#endif
#ifdef AXZ_OPT_MM_SPEC
            if (min_match == 4u) {
                dec_ok = has_far
                    ? axz_peak_loop_lean_far4_avx2(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, lm)
                    : axz_peak_loop_lean_near4_avx2(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, lm);
            } else if (min_match == 6u) {
                dec_ok = has_far
                    ? axz_peak_loop_lean_far6_avx2(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, lm)
                    : axz_peak_loop_lean_near6_avx2(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, lm);
            } else
#endif
            dec_ok = has_far
                ? axz_peak_loop_lean_far_avx2(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, lm, min_match)
                : axz_peak_loop_lean_near_avx2(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, lm, min_match);
        } else
#endif
        if (cold) {
            dec_ok = axz_peak_loop_cold_ext_avx2(
                tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst,
                &bounds, raw_size, margin, min_match, cold_far);
        } else {
            dec_ok = axz_peak_loop_branchless_avx2(
                tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst,
                &bounds, raw_size, margin, min_match, has_far);
        }
    } else
#endif
    {
        dec_ok = axz_peak_tail(
            tok_p, bounds.tok_end, off_p, lit_p, bounds.lit_end,
            ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end,
            dst_base, decode_dst, decode_dst + raw_size, false, 0, 0, 0, min_match);
    }

    if (!dec_ok) return false;
    if (use_dict) memcpy(dst, decode_dst, raw_size);
    return true;
}

/* Turbo Decoder */

AXZ_NOINLINE
static bool axz_turbo_tail(
    const uint8_t *tp, const uint8_t *tok_end,
    const uint8_t *ofp, const uint8_t *lp, const uint8_t *lit_end,
    const uint8_t *el, const uint8_t *ext_l_end,
    const uint8_t *em, const uint8_t *ext_m_end,
    const uint8_t *eo, const uint8_t *ext_off_end,
    const uint8_t *dst_base, uint8_t *o, uint8_t *op_end,
    bool has_pending, size_t pend_l, size_t pend_m, size_t pend_off
) {
    if (o > op_end || lp > lit_end || el > ext_l_end || em > ext_m_end || eo > ext_off_end) return false;
    if (has_pending) {
        if (pend_l > (size_t)(op_end - o) || pend_l > (size_t)(lit_end - lp)) return false;
        if (pend_l > 0) { memcpy(o, lp, pend_l); o += pend_l; lp += pend_l; }
        if (pend_m > (size_t)(op_end - o) || pend_off == 0 || pend_off > (size_t)(o - dst_base)) return false;
        const uint8_t *msrc = o - pend_off;
        if (pend_off >= pend_m) memcpy(o, msrc, pend_m);
        else { for (size_t k = 0; k < pend_m; k++) o[k] = msrc[k]; }
        o += pend_m;
    }
    while (tp < tok_end) {
        size_t tok = *tp++;
        size_t l_len = tok >> 4;
        if (l_len == 15u) {
            for (;;) {
                if (el >= ext_l_end) return false;
                uint8_t b = *el++; l_len += b; if (b != 255u) break;
            }
        }
        size_t m_code = tok & 15u;
        size_t m_len  = m_code + AXZ_TURBO_MIN_MATCH;
        if (m_code == 15u) {
            for (;;) {
                if (em >= ext_m_end) return false;
                uint8_t b = *em++; m_len += b; if (b != 255u) break;
            }
        }
        size_t off16 = axz_load_u16(ofp); ofp += 2u;
        size_t off   = off16;
        if (off16 >= 32768u) {
            if (eo >= ext_off_end) return false;
            off = (off16 & 0x7FFFu) | ((size_t)(*eo++) << 15);
        }
        if (l_len > (size_t)(op_end - o) || l_len > (size_t)(lit_end - lp)) return false;
        if (l_len > 0) { memcpy(o, lp, l_len); o += l_len; lp += l_len; }
        if (m_len > (size_t)(op_end - o) || off == 0 || off > (size_t)(o - dst_base)) return false;
        const uint8_t *msrc = o - off;
        if (off >= m_len) memcpy(o, msrc, m_len);
        else { for (size_t k = 0; k < m_len; k++) o[k] = msrc[k]; }
        o += m_len;
    }
    size_t tail_rem = (size_t)(op_end - o);
    if (tail_rem != (size_t)(lit_end - lp) || el != ext_l_end || em != ext_m_end || eo != ext_off_end) return false;
    if (tail_rem > 0) memcpy(o, lp, tail_rem);
    return true;
}

#if AXZ_ARCH_X86_64
AXZ_TARGET_AVX2 AXZ_NOINLINE
static bool axz_decompress_turbo_avx2(
    const uint8_t *tok_p, const uint8_t *tok_end,
    const uint8_t *off_p, const uint8_t *lit_p, const uint8_t *lit_end,
    const uint8_t *ext_l, const uint8_t *ext_l_end,
    const uint8_t *ext_m, const uint8_t *ext_m_end,
    const uint8_t *ext_off, const uint8_t *ext_off_end,
    uint8_t *dst, uint32_t raw_size
) {
    uint8_t *op          = dst;
    uint8_t *op_fast_end = raw_size > 96u ? (dst + raw_size - 96u) : dst;
    uint8_t *safe32k     = (dst + 32768u < op_fast_end) ? (dst + 32768u) : op_fast_end;
    bool has_pending = false;
    size_t pend_l = 0, pend_m = 0, pend_off = 0;

    while (tok_p < tok_end && op < op_fast_end) {
        if (AXZ_UNLIKELY(lit_p > lit_end || ext_l > ext_l_end || ext_m > ext_m_end || ext_off > ext_off_end)) return false;
        size_t rem_tok  = (size_t)(tok_end - tok_p);
        size_t lit_safe = (size_t)(lit_end - lit_p) >> 5;
        size_t el_safe  = (size_t)(ext_l_end - ext_l) + 32u;
        size_t em_safe  = (size_t)(ext_m_end - ext_m) + 32u;
        size_t batch    = lit_safe < el_safe ? lit_safe : el_safe;
        if (em_safe < batch) batch = em_safe;
        if (batch == 0) batch = 1u;
        if (rem_tok < batch) batch = rem_tok;
        const uint8_t *tok_batch_end = tok_p + batch;
        uint8_t *phase_end = (op >= safe32k) ? op_fast_end : safe32k;
        bool in_phase_b    = (op >= safe32k);

        while (tok_p < tok_batch_end && op < phase_end) {
            size_t tok = *tok_p++;
            size_t off = axz_load_u16(off_p); off_p += 2u;
            size_t l_len  = tok >> 4;
            size_t m_code = tok & 15u;

            size_t is_le = (l_len == 15u);
            l_len += is_le ? (size_t)ext_l[0] : 0u; ext_l += is_le;
            size_t is_me = (m_code == 15u);
            size_t m_len = m_code + AXZ_TURBO_MIN_MATCH + (is_me ? (size_t)ext_m[0] : 0u); ext_m += is_me;

            if (AXZ_UNLIKELY(((l_len | m_len) > 32u) | (off >= 32768u))) {
                if (AXZ_UNLIKELY(lit_p > lit_end || ext_l > ext_l_end || ext_m > ext_m_end)) return false;
                bool rebatch = (l_len > 32u);
                if (off >= 32768u) {
                    if (AXZ_UNLIKELY(ext_off >= ext_off_end)) return false;
                    off = (off & 0x7FFFu) | ((size_t)(*ext_off++) << 15);
                }
                if (l_len == 15u + 255u) {
                    rebatch = true;
                    for (;;) {
                        if (AXZ_UNLIKELY(ext_l >= ext_l_end)) return false;
                        uint8_t b = *ext_l++; l_len += b; if (b != 255u) break;
                    }
                }
                if (m_len == AXZ_TURBO_MIN_MATCH + 15u + 255u) {
                    rebatch = true;
                    for (;;) {
                        if (AXZ_UNLIKELY(ext_m >= ext_m_end)) return false;
                        uint8_t b = *ext_m++; m_len += b; if (b != 255u) break;
                    }
                }
                if (AXZ_UNLIKELY(l_len > (size_t)(lit_end - lit_p))) return false;
                if (AXZ_UNLIKELY(l_len + m_len > (size_t)(op_fast_end - op))) {
                    has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break;
                }
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
                if (l_len > 32u) axz_wild_copy_32_from32(op, lit_p, l_len);
                op += l_len; lit_p += l_len;
                if (AXZ_UNLIKELY(off == 0 || off > (size_t)(op - dst))) return false;
                const uint8_t *msrc = op - off;
                if (off >= 32u) {
                    _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
                    if (m_len > 32u) axz_wild_copy_32_from32(op, msrc, m_len);
                } else if (off >= 16u) {
                    _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)msrc));
                    if (m_len > 16u) axz_wild_copy_16_from16(op, msrc, m_len);
                } else {
                    axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
                }
                op += m_len;
                if (rebatch) break;
                continue;
            }
            _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)lit_p));
            op += l_len; lit_p += l_len;
            if (!in_phase_b && AXZ_UNLIKELY(off > (size_t)(op - dst))) return false;
            const uint8_t *msrc = op - off;
            if (AXZ_LIKELY(off >= 32u)) {
                _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)msrc));
            } else if (off >= 16u) {
                _mm_storeu_si128((__m128i *)op,        _mm_loadu_si128((const __m128i *)msrc));
                _mm_storeu_si128((__m128i *)(op + 16), _mm_loadu_si128((const __m128i *)(msrc + 16)));
            } else {
                if (AXZ_UNLIKELY(off == 0)) return false;
                axz_copy_overlap_fast_avx2(op, msrc, off, m_len);
            }
            op += m_len;
        }
        if (has_pending) break;
    }

    uint8_t *op_end = dst + raw_size;
    if (op > op_end || lit_p > lit_end) return false;
    if (has_pending || tok_p < tok_end) {
        return axz_turbo_tail(
            tok_p, tok_end, off_p, lit_p, lit_end,
            ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end,
            dst, op, op_end, has_pending, pend_l, pend_m, pend_off);
    }
    size_t tail_rem = (size_t)(op_end - op);
    if (tail_rem != (size_t)(lit_end - lit_p) ||
        ext_l != ext_l_end || ext_m != ext_m_end || ext_off != ext_off_end) {
        return false;
    }
    if (tail_rem > 0) memcpy(op, lit_p, tail_rem);
    return true;
}
#endif

static bool axz_decompress_turbo_chunk(const uint8_t *src, uint32_t comp_size, uint8_t *dst, uint32_t raw_size) {
    if (raw_size == 0 || raw_size > AXZ_CHUNK_SIZE || comp_size < sizeof(axz_turbo_header_t)) return false;
    axz_turbo_header_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if ((uint64_t)hdr.offsets_len != (uint64_t)hdr.tokens_len * 2ull ||
        hdr.tokens_len > raw_size / AXZ_TURBO_MIN_MATCH || hdr.literals_len > raw_size) {
        return false;
    }
    uint64_t min_bytes = (uint64_t)sizeof(hdr) + hdr.tokens_len + hdr.offsets_len +
                         hdr.literals_len + hdr.ext_l_len + hdr.ext_m_len;
    if (min_bytes > (uint64_t)comp_size) return false;

    const uint8_t *tok_p       = src + sizeof(hdr);
    const uint8_t *tok_end     = tok_p + hdr.tokens_len;
    const uint8_t *off_p       = tok_end;
    const uint8_t *lit_p       = off_p + hdr.offsets_len;
    const uint8_t *lit_end     = lit_p + hdr.literals_len;
    const uint8_t *ext_l       = lit_end;
    const uint8_t *ext_l_end   = ext_l + hdr.ext_l_len;
    const uint8_t *ext_m       = ext_l_end;
    const uint8_t *ext_m_end   = ext_m + hdr.ext_m_len;
    const uint8_t *ext_off     = ext_m_end;
    const uint8_t *ext_off_end = src + comp_size;

#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        return axz_decompress_turbo_avx2(
            tok_p, tok_end, off_p, lit_p, lit_end,
            ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst, raw_size);
    }
#endif
    return axz_turbo_tail(
        tok_p, tok_end, off_p, lit_p, lit_end,
        ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end,
        dst, dst, dst + raw_size, false, 0, 0, 0);
}

static bool axz_decompress_chunk_inner(
    const uint8_t *src, uint32_t comp_size, uint8_t *dst, uint32_t raw_size,
    axz_chunk_mode_t mode, axz_lane_scratch_t *sc, const axz_dict_t *dict
) {
    switch (mode) {
    case AXZ_CHUNK_ZERO:
        if (comp_size != 0) return false;
        axz_zero_mem(dst, raw_size);
        return true;
    case AXZ_CHUNK_RAW:
        if (comp_size != raw_size) return false;
        if (raw_size > 0) memcpy(dst, src, raw_size);
        return true;
    case AXZ_CHUNK_PEAK:
    case AXZ_CHUNK_PEAK_SMALL:
    case AXZ_CHUNK_PEAK_TINY:
        return axz_decompress_peak_chunk(src, comp_size, dst, raw_size, mode, sc, dict);
    case AXZ_CHUNK_TURBO:
        return axz_decompress_turbo_chunk(src, comp_size, dst, raw_size);
    default:
        return false;
    }
}

bool axz_decompress_chunk_safe(
    const uint8_t *src_base, size_t src_total_len, size_t chunk_off, uint32_t comp_size,
    uint8_t *dst, uint32_t raw_size, axz_chunk_mode_t mode,
    axz_lane_scratch_t *sc, const axz_dict_t *dict
) {
    if (chunk_off > src_total_len || (size_t)comp_size > src_total_len - chunk_off) return false;
    if (AXZ_LIKELY(mode == AXZ_CHUNK_RAW || mode == AXZ_CHUNK_ZERO ||
                   chunk_off + (size_t)comp_size + AXZ_TAIL_PAD <= src_total_len)) {
        return axz_decompress_chunk_inner(src_base + chunk_off, comp_size, dst, raw_size, mode, sc, dict);
    }
    if (comp_size > AXZ_CHUNK_SIZE) return false;
    if (comp_size > 0) memcpy(sc->dec_pad, src_base + chunk_off, comp_size);
    memset(sc->dec_pad + comp_size, 0, AXZ_TAIL_PAD);
    return axz_decompress_chunk_inner(sc->dec_pad, comp_size, dst, raw_size, mode, sc, dict);
}

/* ------------------------------------------------------------------------- */
/* Static Dictionary Trainer & .axzdict Portable Serializer                  */
/* ------------------------------------------------------------------------- */

void axz_build_static_lut_maps(axz_static_lut_t *lut) {
    memset(lut->encode_map4, 15, 256);
    memset(lut->encode_map5, 31, 256);
    memset(lut->encode_map6, 63, 256);
    for (uint32_t k = 0; k < 15u; k++) lut->encode_map4[lut->decode_lut[k]] = (uint8_t)k;
    for (uint32_t k = 0; k < 31u; k++) lut->encode_map5[lut->decode_lut[k]] = (uint8_t)k;
    for (uint32_t k = 0; k < 63u; k++) lut->encode_map6[lut->decode_lut[k]] = (uint8_t)k;
}

typedef struct axz_dict_cand {
    uint64_t hash;
    uint32_t sample_idx;
    uint32_t offset;
    uint32_t count;
} axz_dict_cand_t;

axz_status_t axz_dict_train(
    const uint8_t *const *samples, const size_t *sample_sizes, size_t sample_count,
    uint32_t target_size, axz_dict_t *out_dict
) {
    if (!samples || !sample_sizes || sample_count == 0 || !out_dict) return AXZ_ERR_INVALID_ARG;
    if (target_size < 256u) target_size = 256u;
    if (target_size > AXZ_STATIC_DICT_SIZE) target_size = AXZ_STATIC_DICT_SIZE;

    memset(out_dict, 0, sizeof(*out_dict));

    /* 1. Count byte frequencies across samples for Static LUT */
    uint64_t freqs[256];
    memset(freqs, 0, sizeof(freqs));
    size_t total_sampled = 0;
    for (size_t si = 0; si < sample_count; si++) {
        if (!samples[si] || sample_sizes[si] == 0) continue;
        size_t lim = sample_sizes[si] > 65536u ? 65536u : sample_sizes[si];
        for (size_t i = 0; i < lim; i++) freqs[samples[si][i]]++;
        total_sampled += lim;
    }
    if (total_sampled == 0) return AXZ_ERR_INVALID_ARG;

    /* 2. Hash 32-byte substrings into a fixed 16384-slot open-addressed table */
    enum { TAB_SIZE = 16384, SEG_LEN = 32 };
    axz_dict_cand_t *tab = (axz_dict_cand_t *)calloc(TAB_SIZE, sizeof(axz_dict_cand_t));
    if (!tab) return AXZ_ERR_OOM;

    for (size_t si = 0; si < sample_count; si++) {
        const uint8_t *s = samples[si];
        size_t slen = sample_sizes[si];
        if (!s || slen < SEG_LEN) continue;
        size_t lim = slen > 65536u ? 65536u : slen;
        size_t step = lim > 4096u ? 4u : 2u;
        for (size_t pos = 0; pos + SEG_LEN <= lim; pos += step) {
            uint64_t h = axz_checksum64(s + pos, SEG_LEN);
            if (h == 0) h = 1u;
            uint32_t slot = (uint32_t)(h & (TAB_SIZE - 1u));
            for (uint32_t probe = 0; probe < 16u; probe++) {
                uint32_t idx = (slot + probe) & (TAB_SIZE - 1u);
                if (tab[idx].hash == 0) {
                    tab[idx].hash       = h;
                    tab[idx].sample_idx = (uint32_t)si;
                    tab[idx].offset     = (uint32_t)pos;
                    tab[idx].count      = 1u;
                    break;
                }
                if (tab[idx].hash == h) {
                    tab[idx].count++;
                    break;
                }
            }
        }
    }

    /* 3. Greedily pick highest-frequency unique 32-byte segments into out_dict->data */
    uint32_t out_pos = 0;
    while (out_pos + SEG_LEN <= target_size) {
        int32_t best = -1;
        uint32_t best_c = 1u;
        for (uint32_t i = 0; i < TAB_SIZE; i++) {
            if (tab[i].count > best_c) {
                best_c = tab[i].count;
                best = (int32_t)i;
            }
        }
        if (best < 0) break;
        const uint8_t *seg = samples[tab[best].sample_idx] + tab[best].offset;
        memcpy(out_dict->data + out_pos, seg, SEG_LEN);
        out_pos += SEG_LEN;
        tab[best].count = 0;
    }
    free(tab);

    /* Fill remaining space with sample slices if corpus had few exact 32B repeats */
    for (size_t si = 0; si < sample_count && out_pos < target_size; si++) {
        if (!samples[si] || sample_sizes[si] == 0) continue;
        size_t take = target_size - out_pos;
        if (take > sample_sizes[si]) take = sample_sizes[si];
        memcpy(out_dict->data + out_pos, samples[si], take);
        out_pos += (uint32_t)take;
    }
    out_dict->len = out_pos;

    /* 4. Build Top-63 Static LUT */
    uint8_t used[256];
    memset(used, 0, sizeof(used));
    for (uint32_t k = 0; k < 63u; k++) {
        uint32_t best_s = 0;
        uint64_t best_c = 0;
        for (uint32_t s = 0; s < 256u; s++) {
            if (!used[s] && freqs[s] > best_c) { best_c = freqs[s]; best_s = s; }
        }
        used[best_s] = 1u;
        out_dict->lut.decode_lut[k] = (uint8_t)best_s;
    }
    out_dict->lut.decode_lut[63] = 0;
    axz_build_static_lut_maps(&out_dict->lut);
    out_dict->has_lut = true;

    /* 5. Pre-hash up to AXZ_STATIC_DICT_ANCHORS 6-byte anchors */
    uint32_t a_cnt = 0;
    if (out_dict->len >= 8u) {
        uint32_t lim  = out_dict->len - 8u;
        uint32_t step = (lim / AXZ_STATIC_DICT_ANCHORS) + 1u;
        if (step < 2u) step = 2u;
        for (uint32_t pos = 0; pos < lim && a_cnt < AXZ_STATIC_DICT_ANCHORS; pos += step) {
            uint32_t bucket, tag;
            axz_peak_hash6_tag(axz_load_u64(out_dict->data + pos), &bucket, &tag);
            out_dict->anchors[a_cnt].bucket = (uint16_t)bucket;
            out_dict->anchors[a_cnt].pos    = (uint16_t)pos;
            out_dict->anchors[a_cnt].tag    = (uint8_t)tag;
            a_cnt++;
        }
    }
    out_dict->anchor_count = a_cnt;

    /* 6. Deterministic 64-bit ID (hash of dict bytes + LUT) */
    uint64_t id = axz_checksum64(out_dict->data, out_dict->len) ^
                  (axz_checksum64(out_dict->lut.decode_lut, 64u) * 0x9E3779B97F4A7C15ull);
    out_dict->id = (id == 0) ? 1ull : id;
    return AXZ_OK;
}

size_t axz_dict_serialize_bound(const axz_dict_t *dict) {
    if (!dict) return 0;
    uint32_t dlen = dict->len <= AXZ_STATIC_DICT_SIZE ? dict->len : AXZ_STATIC_DICT_SIZE;
    uint32_t acnt = dict->anchor_count <= AXZ_STATIC_DICT_ANCHORS ? dict->anchor_count : AXZ_STATIC_DICT_ANCHORS;
    return sizeof(axz_dict_file_header_t) + dlen + acnt * sizeof(axz_dict_anchor_t) + (dict->has_lut ? 64u : 0u);
}

axz_status_t axz_dict_serialize(const axz_dict_t *dict, void *dst, size_t dst_cap, size_t *out_size) {
    if (!dict || !dst || !out_size || dict->len == 0 || dict->len > AXZ_STATIC_DICT_SIZE ||
        dict->anchor_count > AXZ_STATIC_DICT_ANCHORS) {
        return AXZ_ERR_INVALID_ARG;
    }
    size_t need = axz_dict_serialize_bound(dict);
    if (dst_cap < need) return AXZ_ERR_DST_TOO_SMALL;

    uint8_t *p = (uint8_t *)dst;
    axz_dict_file_header_t hdr;
    hdr.magic        = AXZ_DICT_MAGIC;
    hdr.version      = AXZ_DICT_VERSION;
    hdr.id           = dict->id;
    hdr.dict_len     = dict->len;
    hdr.anchor_count = dict->anchor_count;
    hdr.flags        = dict->has_lut ? 1u : 0u;
    hdr.checksum     = 0;
    memcpy(p, &hdr, sizeof(hdr));
    size_t off = sizeof(hdr);
    memcpy(p + off, dict->data, dict->len);
    off += dict->len;
    if (dict->anchor_count > 0) {
        memcpy(p + off, dict->anchors, dict->anchor_count * sizeof(axz_dict_anchor_t));
        off += dict->anchor_count * sizeof(axz_dict_anchor_t);
    }
    if (dict->has_lut) {
        memcpy(p + off, dict->lut.decode_lut, 64u);
        off += 64u;
    }
    uint32_t crc = axz_checksum32(p, off);
    axz_store_u32(p + 28u, crc);
    *out_size = off;
    return AXZ_OK;
}

axz_status_t axz_dict_deserialize(const void *src, size_t src_size, axz_dict_t *out_dict) {
    if (!src || !out_dict || src_size < sizeof(axz_dict_file_header_t)) return AXZ_ERR_CORRUPT;
    const uint8_t *p = (const uint8_t *)src;
    axz_dict_file_header_t hdr;
    memcpy(&hdr, p, sizeof(hdr));
    if (hdr.magic != AXZ_DICT_MAGIC || hdr.version != AXZ_DICT_VERSION) return AXZ_ERR_CORRUPT;
    if (hdr.dict_len == 0 || hdr.dict_len > AXZ_STATIC_DICT_SIZE || hdr.anchor_count > AXZ_STATIC_DICT_ANCHORS) {
        return AXZ_ERR_CORRUPT;
    }
    bool has_lut = (hdr.flags & 1u) != 0;
    size_t expected = sizeof(hdr) + hdr.dict_len + hdr.anchor_count * sizeof(axz_dict_anchor_t) + (has_lut ? 64u : 0u);
    if (src_size != expected) return AXZ_ERR_CORRUPT;

    /* Verify checksum with checksum field zeroed */
    uint8_t *tmp = (uint8_t *)malloc(expected);
    if (!tmp) return AXZ_ERR_OOM;
    memcpy(tmp, p, expected);
    axz_store_u32(tmp + 28u, 0);
    uint32_t got = axz_checksum32(tmp, expected);
    free(tmp);
    if (got != hdr.checksum) return AXZ_ERR_CHECKSUM;

    memset(out_dict, 0, sizeof(*out_dict));
    out_dict->id           = hdr.id;
    out_dict->len          = hdr.dict_len;
    out_dict->anchor_count = hdr.anchor_count;
    out_dict->has_lut      = has_lut;

    size_t off = sizeof(hdr);
    memcpy(out_dict->data, p + off, hdr.dict_len);
    off += hdr.dict_len;
    if (hdr.anchor_count > 0) {
        memcpy(out_dict->anchors, p + off, hdr.anchor_count * sizeof(axz_dict_anchor_t));
        off += hdr.anchor_count * sizeof(axz_dict_anchor_t);
        for (uint32_t i = 0; i < hdr.anchor_count; i++) {
            if (out_dict->anchors[i].bucket >= AXZ_PEAK_HASH_SIZE || out_dict->anchors[i].pos >= hdr.dict_len) {
                return AXZ_ERR_CORRUPT;
            }
        }
    }
    if (has_lut) {
        memcpy(out_dict->lut.decode_lut, p + off, 64u);
        axz_build_static_lut_maps(&out_dict->lut);
    }
    return AXZ_OK;
}
