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
} axz_peak_cfg_t;

static axz_peak_cfg_t axz_peak_config_for_level(int level, bool is_packet) {
    axz_peak_cfg_t c;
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
    if (use_dict)   flags |= AXZ_PEAK_FLAG_STATIC_DICT;
    if (tok_static) flags |= AXZ_PEAK_FLAG_TOK_STATIC_LUT;
    if (lit_static) flags |= AXZ_PEAK_FLAG_LIT_STATIC_LUT;
    if (cfg->min_match == 4u)      flags |= (uint8_t)(1u << AXZ_PEAK_MIN_MATCH_SHIFT);
    else if (cfg->min_match == 5u) flags |= (uint8_t)(2u << AXZ_PEAK_MIN_MATCH_SHIFT);
    else if (cfg->min_match == 8u) flags |= (uint8_t)(3u << AXZ_PEAK_MIN_MATCH_SHIFT);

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
            off16 = (uint16_t)(AXZ_PEAK_NEAR_LIMIT | (match_off & 0x03FFu));
            *ext_off_p++ = (uint8_t)(match_off >> 10);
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
        if (o >= AXZ_CHUNK_SIZE) break;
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
    if (!use_dict) axz_hc_insert(src, 0, head, prev, mask);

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
            off16 = (uint16_t)(AXZ_PEAK_NEAR_LIMIT | (match_off & 0x03FFu));
            *ext_off_p++ = (uint8_t)(match_off >> 10);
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

#define AXZ_DP_MAX_CHAIN 32u
#define AXZ_DP_RELAX_CAP 32u
#define AXZ_DP_SKIP_LEN  128u
#define AXZ_DP_INF       0x3FFFFFFFu

AXZ_INLINE uint32_t axz_dp_match_cost(uint32_t mlen, uint32_t moff, uint32_t cur_rep0) {
    uint32_t cost;
    if (moff == cur_rep0) {
        cost = 18u; /* ~1 B token + 1 bit Rep0 mask */
    } else if (moff < 256u) {
        cost = 38u; /* ~1 B token + off_lo + zero off_hi */
    } else if (moff < AXZ_PEAK_NEAR_LIMIT) {
        cost = 44u; /* ~1 B token + 2 B near offset */
    } else {
        cost = 60u; /* ~1 B token + 2 B off16 + 1 B ext_off */
    }
    uint32_t exc = mlen - 4u;
    if (exc >= 15u) {
        cost += 16u * (1u + (exc - 15u) / 255u);
    }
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
        if (cur_rep0 > 0 && cur_rep0 <= pos && axz_load_u32(src + pos - cur_rep0) == cur4) {
            uint32_t rm = axz_count_match(src + pos, src + pos - cur_rep0, max_len);
            uint32_t cap = rm < AXZ_DP_RELAX_CAP ? rm : AXZ_DP_RELAX_CAP;
            for (uint32_t k = 4u; k <= cap; k++) {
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
            if (o >= AXZ_CHUNK_SIZE) break;
            if (axz_load_u32(src + c) == cur4 &&
                (best_len < 4u || (best_len < max_len && src[c + best_len] == src[pos + best_len]))) {
                uint32_t m = axz_count_match(src + pos, src + c, max_len);
                if (m > best_len) {
                    uint32_t nrep = (o < AXZ_PEAK_NEAR_LIMIT) ? o : 0u;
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
    uint32_t ext_l_len = 0, ext_m_len = 0;
    uint32_t anchor    = dict_prefix;

    for (uint32_t idx = n_seq; idx > 0u; idx--) {
        uint32_t end_p     = dp_price[idx - 1u];
        uint32_t match_len = dp_mlen[end_p];
        uint32_t match_off = dp_moff[end_p];
        uint32_t ip        = end_p - match_len;

        uint32_t cur_lits = ip - anchor;
        if (cur_lits > 0u) {
            memcpy(lit_p, src + anchor, cur_lits);
            lit_p += cur_lits;
        }

        uint32_t lit_code = cur_lits < 15u ? cur_lits : 15u;
        uint32_t m_excess = match_len - 4u;
        uint32_t m_code   = m_excess < 15u ? m_excess : 15u;
        *tok_p++ = (uint8_t)((lit_code << 4) | m_code);
        if (cur_lits >= 15u) axz_emit_extra_len(sc->ext_l, &ext_l_len, cur_lits - 15u);
        if (m_excess >= 15u) axz_emit_extra_len(sc->ext_m, &ext_m_len, m_excess - 15u);

        uint16_t off16;
        if (match_off < AXZ_PEAK_NEAR_LIMIT) {
            off16 = (uint16_t)match_off;
        } else {
            off16 = (uint16_t)(AXZ_PEAK_NEAR_LIMIT | (match_off & 0x03FFu));
            *ext_off_p++ = (uint8_t)(match_off >> 10);
        }
        axz_store_u16(off_p, off16); off_p += 2u;
        *olo_p++ = (uint8_t)(off16 & 0xFFu);
        *ohi_p++ = (uint8_t)(off16 >> 8);

        anchor = end_p;
    }

    uint32_t tail_lits = total_len - anchor;
    if (tail_lits > 0u) {
        memcpy(lit_p, src + anchor, tail_lits);
        lit_p += tail_lits;
    }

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
            off = (off & 0x03FFu) | (hi << 10);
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

            size_t is_le = (l_len == 15u);
            l_len += is_le ? (size_t)ext_l[0] : 0u;
            ext_l += is_le;

            size_t is_me = (m_code == 15u);
            size_t m_len = m_code + min_match + (is_me ? (size_t)ext_m[0] : 0u);
            ext_m += is_me;

            if (has_far) {
                size_t is_far = (off >= AXZ_PEAK_NEAR_LIMIT);
                size_t far_off = (off & 0x03FFu) | ((size_t)ext_off[0] << 10);
                off = is_far ? far_off : off;
                ext_off += is_far;
            }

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
                            off = (off & 0x03FFu) | ((size_t)(*ext_off++) << 10);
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
                            off = (off & 0x03FFu) | ((size_t)(*ext_off++) << 10);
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
                size_t far_off = (off & 0x03FFu) | ((size_t)ext_off[0] << 10);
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

    if (hdr.tok_mode > AXZ_STREAM_NIB6 || hdr.lit_mode > AXZ_STREAM_NIB6 || hdr.off_hi_mode > AXZ_STREAM_REP0) {
        return false;
    }
    if (hdr.tok_raw_len > raw_size / 4u || hdr.lit_raw_len > raw_size) return false;

    axz_stream_mode_t tok_mode    = (axz_stream_mode_t)hdr.tok_mode;
    axz_stream_mode_t off_hi_mode = (axz_stream_mode_t)hdr.off_hi_mode;
    axz_stream_mode_t lit_mode    = (axz_stream_mode_t)hdr.lit_mode;

    if (tok_mode == AXZ_STREAM_RAW && hdr.tok_comp_len != hdr.tok_raw_len) return false;
    if (lit_mode == AXZ_STREAM_RAW && hdr.lit_comp_len != hdr.lit_raw_len) return false;

    uint64_t off_total = 0;
    if (off_hi_mode == AXZ_STREAM_RAW) {
        off_total = (uint64_t)hdr.tok_raw_len * 2ull;
    } else if (off_hi_mode == AXZ_STREAM_REP0) {
        if (hdr.off_hi_comp > hdr.tok_raw_len) return false;
        off_total = (((uint64_t)hdr.tok_raw_len + 7ull) >> 3) + (uint64_t)hdr.off_hi_comp * 2ull;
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

    size_t min_match = 6u;
    uint8_t mm_code = (hdr.flags & AXZ_PEAK_MIN_MATCH_MASK) >> AXZ_PEAK_MIN_MATCH_SHIFT;
    if (mm_code == 1u) min_match = 4u;
    else if (mm_code == 2u) min_match = 5u;
    else if (mm_code == 3u) min_match = 8u;

    axz_peak_bounds_t bounds;
    bounds.tok_end     = tok_p + hdr.tok_raw_len;
    bounds.lit_end     = lit_p + hdr.lit_raw_len;
    bounds.ext_l_end   = ext_l_end;
    bounds.ext_m_end   = ext_m_end;
    bounds.ext_off_end = ext_off_end;
    bounds.dst_base    = dst_base;

    bool dec_ok = false;
#if AXZ_ARCH_X86_64
    if (axz_active_simd() >= AXZ_SIMD_AVX2) {
        bool cold = (hdr.flags & AXZ_PEAK_FLAG_COLD_EXT) != 0;
        uint64_t ext_off_len = (uint64_t)comp_size - min_bytes;
        bool has_far  = ext_off_len > 0;
        bool cold_far = ext_off_len * 16ull <= (uint64_t)hdr.tok_raw_len;
        uint32_t margin = use_dict ? 0u : (cold ? 48u : 96u);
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
