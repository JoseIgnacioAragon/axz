/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * AXZ multi-strip parallel archive engine, reusable worker context,
 * micro-packet framing, and Gear-hash FastCDC chunker.
 */

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <unistd.h>
#endif

#include "axz_internal.h"

/* ------------------------------------------------------------------------- */
/* Version, Status & Hardware Thread Count                                   */
/* ------------------------------------------------------------------------- */

const char *axz_version_string(void) {
    return "1.0.0";
}

const char *axz_status_string(axz_status_t status) {
    switch (status) {
    case AXZ_OK:                return "ok";
    case AXZ_ERR_INVALID_ARG:   return "invalid argument";
    case AXZ_ERR_DST_TOO_SMALL: return "destination buffer too small";
    case AXZ_ERR_CORRUPT:       return "corrupt or malformed stream";
    case AXZ_ERR_CHECKSUM:      return "checksum mismatch";
    case AXZ_ERR_DICT_MISMATCH: return "static dictionary missing or id mismatch";
    case AXZ_ERR_UNSUPPORTED:   return "unsupported format feature";
    case AXZ_ERR_OOM:           return "out of memory";
    default:                    return "unknown error";
    }
}

uint32_t axz_hardware_threads(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    DWORD n = si.dwNumberOfProcessors;
    if (n < 1u) return 1u;
    if (n > AXZ_MAX_STRIPS) return AXZ_MAX_STRIPS;
    return (uint32_t)n;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1) return 1u;
    if (n > (long)AXZ_MAX_STRIPS) return AXZ_MAX_STRIPS;
    return (uint32_t)n;
#endif
}

/* ------------------------------------------------------------------------- */
/* Aligned Allocation & Per-Lane Staggered Scratch                           */
/* ------------------------------------------------------------------------- */

static void *axz_aligned_alloc64(size_t size) {
    size_t sz = (size + 63u) & ~(size_t)63u;
    if (sz == 0) sz = 64u;
#if defined(_WIN32)
    return _aligned_malloc(sz, 64u);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, 64u, sz) != 0) return NULL;
    return ptr;
#endif
}

static void axz_aligned_free(void *ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

static size_t axz_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

bool axz_lane_scratch_init(axz_lane_scratch_t *s) {
    memset(s, 0, sizeof(*s));
    const size_t cs = AXZ_CHUNK_SIZE;
    /* Odd cache-line staggering avoids L1d Set 0 aliasing across parallel streams */
    size_t off = 0;
    size_t o_ht64      = off; off = axz_align_up(off + (size_t)AXZ_PEAK_HASH_SIZE * 2u * sizeof(uint64_t) + 64u, 64u);
    size_t o_work      = off; off = axz_align_up(off + cs + 320u, 64u);
    size_t o_xform     = off; off = axz_align_up(off + cs + 192u, 64u);
    size_t o_tokens    = off; off = axz_align_up(off + cs / 4u + 192u, 64u);
    size_t o_offsets   = off; off = axz_align_up(off + cs / 2u + 320u, 64u);
    size_t o_off_lo    = off; off = axz_align_up(off + cs / 4u + 448u, 64u);
    size_t o_off_hi    = off; off = axz_align_up(off + cs / 4u + 576u, 64u);
    size_t o_literals  = off; off = axz_align_up(off + cs + 704u, 64u);
    size_t o_tmp_tok   = off; off = axz_align_up(off + cs / 4u + 512u, 64u);
    size_t o_tmp_offh  = off; off = axz_align_up(off + cs / 4u + 512u, 64u);
    size_t o_tmp_lit   = off; off = axz_align_up(off + cs + 512u, 64u);
    size_t o_tmp_esc   = off; off = axz_align_up(off + cs + 512u, 64u);
    size_t o_ext_l     = off; off = axz_align_up(off + cs / 4u + 256u, 64u);
    size_t o_ext_m     = off; off = axz_align_up(off + cs / 4u + 384u, 64u);
    size_t o_ext_off   = off; off = axz_align_up(off + cs / 2u + 1024u, 64u);   /* room for two distance planes */
    size_t o_dec_tok   = off; off = axz_align_up(off + cs / 4u + 192u, 64u);
    size_t o_dec_offh  = off; off = axz_align_up(off + cs / 4u + 320u, 64u);
    size_t o_dec_off16 = off; off = axz_align_up(off + cs / 2u + 448u, 64u);
    size_t o_dec_lit   = off; off = axz_align_up(off + cs + 576u, 64u);
    size_t o_dec_pad   = off; off = axz_align_up(off + cs + 320u, 64u);

    uint8_t *slab = (uint8_t *)axz_aligned_alloc64(off);
    if (!slab) return false;
    s->slab       = slab;
    s->slab_size  = off;
    s->ht64       = (uint64_t *)(slab + o_ht64);
    s->work       = slab + o_work;
    s->xform_tile = slab + o_xform;
    s->tokens     = slab + o_tokens;
    s->offsets    = slab + o_offsets;
    s->off_lo     = slab + o_off_lo;
    s->off_hi     = slab + o_off_hi;
    s->literals   = slab + o_literals;
    s->tmp_tok    = slab + o_tmp_tok;
    s->tmp_offh   = slab + o_tmp_offh;
    s->tmp_lit    = slab + o_tmp_lit;
    s->tmp_esc    = slab + o_tmp_esc;
    s->ext_l      = slab + o_ext_l;
    s->ext_m      = slab + o_ext_m;
    s->ext_off    = slab + o_ext_off;
    s->dec_tok    = slab + o_dec_tok;
    s->dec_off_hi = slab + o_dec_offh;
    s->dec_off16  = slab + o_dec_off16;
    s->dec_lit    = slab + o_dec_lit;
    s->dec_pad    = slab + o_dec_pad;
    return true;
}

bool axz_lane_scratch_ensure_hc(axz_lane_scratch_t *s) {
    if (s->hc_head && s->hc_prev) return true;
    if (!s->hc_head) {
        s->hc_head = (uint32_t *)axz_aligned_alloc64((size_t)AXZ_HC_HASH_SIZE * sizeof(uint32_t));
        if (!s->hc_head) return false;
    }
    if (!s->hc_prev) {
        s->hc_prev = (uint32_t *)axz_aligned_alloc64((size_t)AXZ_WINDOW_MAX * sizeof(uint32_t));
        if (!s->hc_prev) return false;
    }
    return true;
}

bool axz_lane_scratch_ensure_ld(axz_lane_scratch_t *s, uint32_t anchors) {
    uint32_t bits = 16u;
    while (bits < AXZ_LD_BITS && (1u << bits) < anchors) bits++;
    if (s->ld_tab == NULL || s->ld_cap_bits < bits) {
        axz_aligned_free(s->ld_tab);
        s->ld_tab = (uint32_t *)axz_aligned_alloc64(((size_t)1u << bits) * sizeof(uint32_t));
        s->ld_cap_bits = s->ld_tab ? bits : 0u;
        if (s->ld_tab == NULL) { s->ld_bits = 0u; return false; }
    }
    s->ld_bits = bits;
    return true;
}

bool axz_lane_scratch_ensure_mm3(axz_lane_scratch_t *s) {
    if (s->mm3_tab) return true;
    s->mm3_tab = (uint32_t *)axz_aligned_alloc64(((size_t)1u << AXZ_MM3_HASH_BITS) * sizeof(uint32_t));
    return s->mm3_tab != NULL;
}

bool axz_lane_scratch_ensure_dp(axz_lane_scratch_t *s) {
    if (!axz_lane_scratch_ensure_hc(s)) return false;
    if (s->dp_price && s->dp_mlen && s->dp_moff && s->dp_rep0) return true;
    size_t n = (size_t)AXZ_WINDOW_MAX + 1u;
    if (!s->dp_price) {
        s->dp_price = (uint32_t *)axz_aligned_alloc64(n * sizeof(uint32_t));
        if (!s->dp_price) return false;
    }
    if (!s->dp_mlen) {
        s->dp_mlen = (uint32_t *)axz_aligned_alloc64(n * sizeof(uint32_t));
        if (!s->dp_mlen) return false;
    }
    if (!s->dp_moff) {
        s->dp_moff = (uint32_t *)axz_aligned_alloc64(n * sizeof(uint32_t));
        if (!s->dp_moff) return false;
    }
    if (!s->dp_rep0) {
        s->dp_rep0 = (uint32_t *)axz_aligned_alloc64(n * sizeof(uint32_t));
        if (!s->dp_rep0) return false;
    }
    return true;
}

bool axz_lane_scratch_ensure_strip(axz_lane_scratch_t *s, size_t need_bytes, uint32_t need_dedup_cap) {
    if (need_bytes > s->strip_cap) {
        axz_aligned_free(s->strip_buf);
        s->strip_buf = (uint8_t *)axz_aligned_alloc64(need_bytes);
        if (!s->strip_buf) { s->strip_cap = 0; return false; }
        s->strip_cap = need_bytes;
    }
    if (need_dedup_cap > s->dedup_cap) {
        axz_aligned_free(s->dedup_keys);
        axz_aligned_free(s->dedup_vals);
        s->dedup_keys = (uint64_t *)axz_aligned_alloc64((size_t)need_dedup_cap * sizeof(uint64_t));
        s->dedup_vals = (uint32_t *)axz_aligned_alloc64((size_t)need_dedup_cap * sizeof(uint32_t));
        if (!s->dedup_keys || !s->dedup_vals) {
            axz_aligned_free(s->dedup_keys); axz_aligned_free(s->dedup_vals);
            s->dedup_keys = NULL; s->dedup_vals = NULL; s->dedup_cap = 0;
            return false;
        }
        s->dedup_cap = need_dedup_cap;
    }
    return true;
}

void axz_lane_scratch_free(axz_lane_scratch_t *s) {
    axz_aligned_free(s->slab);
    axz_aligned_free(s->hc_head);
    axz_aligned_free(s->hc_prev);
    axz_aligned_free(s->dp_price);
    axz_aligned_free(s->dp_mlen);
    axz_aligned_free(s->dp_moff);
    axz_aligned_free(s->dp_rep0);
    axz_aligned_free(s->ld_tab);
    axz_aligned_free(s->mm3_tab);
    axz_aligned_free(s->strip_buf);
    axz_aligned_free(s->dedup_keys);
    axz_aligned_free(s->dedup_vals);
    memset(s, 0, sizeof(*s));
}

uint8_t *axz_lane_dict_prepare(axz_lane_scratch_t *s, const axz_dict_t *dict) {
    if (s->cached_dict_id != dict->id || s->cached_dict_len != dict->len) {
        memcpy(s->work, dict->data, dict->len);
        s->cached_dict_id  = dict->id;
        s->cached_dict_len = dict->len;
    }
    return s->work;
}

/* ------------------------------------------------------------------------- */
/* Reusable Persistent Worker Pool (`axz_ctx_t`)                             */
/* ------------------------------------------------------------------------- */

typedef void (*axz_job_fn)(void *arg, uint32_t lane_idx, uint32_t lane_cnt, axz_lane_scratch_t *sc);

struct axz_ctx {
    uint32_t            max_threads;
    axz_lane_scratch_t *lanes;
#if defined(_WIN32)
    HANDLE             *workers;
    CRITICAL_SECTION    mu;
    CONDITION_VARIABLE  cv_start;
    CONDITION_VARIABLE  cv_done;
#else
    pthread_t          *workers;
    pthread_mutex_t     mu;
    pthread_cond_t      cv_start;
    pthread_cond_t      cv_done;
#endif
    uint64_t            generation;
    uint32_t            active_lanes;
    uint32_t            done_workers;
    bool                shutdown;
    axz_job_fn          job_fn;
    void               *job_arg;
};

typedef struct axz_worker_arg {
    axz_ctx_t *ctx;
    uint32_t   lane_idx;
} axz_worker_arg_t;

#if defined(_WIN32)
static DWORD WINAPI axz_worker_main(LPVOID p) {
#else
static void *axz_worker_main(void *p) {
#endif
    axz_worker_arg_t *wa = (axz_worker_arg_t *)p;
    axz_ctx_t *ctx = wa->ctx;
    uint32_t li = wa->lane_idx;
    free(wa);

    uint64_t seen_gen = 0;
    for (;;) {
#if defined(_WIN32)
        EnterCriticalSection(&ctx->mu);
        while (!ctx->shutdown && ctx->generation == seen_gen) {
            SleepConditionVariableCS(&ctx->cv_start, &ctx->mu, INFINITE);
        }
        if (ctx->shutdown) {
            LeaveCriticalSection(&ctx->mu);
            break;
        }
        seen_gen        = ctx->generation;
        uint32_t active = ctx->active_lanes;
        axz_job_fn fn   = ctx->job_fn;
        void *arg       = ctx->job_arg;
        LeaveCriticalSection(&ctx->mu);
#else
        pthread_mutex_lock(&ctx->mu);
        while (!ctx->shutdown && ctx->generation == seen_gen) {
            pthread_cond_wait(&ctx->cv_start, &ctx->mu);
        }
        if (ctx->shutdown) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        seen_gen        = ctx->generation;
        uint32_t active = ctx->active_lanes;
        axz_job_fn fn   = ctx->job_fn;
        void *arg       = ctx->job_arg;
        pthread_mutex_unlock(&ctx->mu);
#endif

        if (li < active) {
            fn(arg, li, active, &ctx->lanes[li]);
        }

#if defined(_WIN32)
        EnterCriticalSection(&ctx->mu);
        ctx->done_workers++;
        if (ctx->done_workers == ctx->max_threads - 1u) {
            WakeConditionVariable(&ctx->cv_done);
        }
        LeaveCriticalSection(&ctx->mu);
#else
        pthread_mutex_lock(&ctx->mu);
        ctx->done_workers++;
        if (ctx->done_workers == ctx->max_threads - 1u) {
            pthread_cond_signal(&ctx->cv_done);
        }
        pthread_mutex_unlock(&ctx->mu);
#endif
    }
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

axz_ctx_t *axz_ctx_create(uint32_t max_threads) {
    if (max_threads == AXZ_THREADS_AUTO) max_threads = axz_hardware_threads();
    if (max_threads < 1u) max_threads = 1u;
    if (max_threads > AXZ_MAX_STRIPS) max_threads = AXZ_MAX_STRIPS;

    axz_ctx_t *ctx = (axz_ctx_t *)calloc(1u, sizeof(axz_ctx_t));
    if (!ctx) return NULL;
    ctx->max_threads = max_threads;
    ctx->lanes = (axz_lane_scratch_t *)calloc(max_threads, sizeof(axz_lane_scratch_t));
    if (!ctx->lanes) { free(ctx); return NULL; }

    for (uint32_t i = 0; i < max_threads; i++) {
        if (!axz_lane_scratch_init(&ctx->lanes[i])) {
            for (uint32_t j = 0; j < i; j++) axz_lane_scratch_free(&ctx->lanes[j]);
            free(ctx->lanes);
            free(ctx);
            return NULL;
        }
    }

    if (max_threads > 1u) {
#if defined(_WIN32)
        InitializeCriticalSection(&ctx->mu);
        InitializeConditionVariable(&ctx->cv_start);
        InitializeConditionVariable(&ctx->cv_done);
        ctx->workers = (HANDLE *)calloc(max_threads - 1u, sizeof(HANDLE));
#else
        pthread_mutex_init(&ctx->mu, NULL);
        pthread_cond_init(&ctx->cv_start, NULL);
        pthread_cond_init(&ctx->cv_done, NULL);
        ctx->workers = (pthread_t *)calloc(max_threads - 1u, sizeof(pthread_t));
#endif
        if (!ctx->workers) {
            axz_ctx_destroy(ctx);
            return NULL;
        }
        for (uint32_t i = 1u; i < max_threads; i++) {
            axz_worker_arg_t *wa = (axz_worker_arg_t *)malloc(sizeof(axz_worker_arg_t));
            if (!wa) {
                ctx->max_threads = i;
                axz_ctx_destroy(ctx);
                return NULL;
            }
            wa->ctx      = ctx;
            wa->lane_idx = i;
#if defined(_WIN32)
            HANDLE h = CreateThread(NULL, 0, axz_worker_main, wa, 0, NULL);
            if (!h) {
                free(wa);
                ctx->max_threads = i;
                axz_ctx_destroy(ctx);
                return NULL;
            }
            ctx->workers[i - 1u] = h;
#else
            if (pthread_create(&ctx->workers[i - 1u], NULL, axz_worker_main, wa) != 0) {
                free(wa);
                ctx->max_threads = i;
                axz_ctx_destroy(ctx);
                return NULL;
            }
#endif
        }
    }
    return ctx;
}

void axz_ctx_destroy(axz_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->workers && ctx->max_threads > 1u) {
#if defined(_WIN32)
        EnterCriticalSection(&ctx->mu);
        ctx->shutdown = true;
        WakeAllConditionVariable(&ctx->cv_start);
        LeaveCriticalSection(&ctx->mu);
        for (uint32_t i = 1u; i < ctx->max_threads; i++) {
            if (ctx->workers[i - 1u]) {
                WaitForSingleObject(ctx->workers[i - 1u], INFINITE);
                CloseHandle(ctx->workers[i - 1u]);
            }
        }
        free(ctx->workers);
        DeleteCriticalSection(&ctx->mu);
#else
        pthread_mutex_lock(&ctx->mu);
        ctx->shutdown = true;
        pthread_cond_broadcast(&ctx->cv_start);
        pthread_mutex_unlock(&ctx->mu);
        for (uint32_t i = 1u; i < ctx->max_threads; i++) {
            pthread_join(ctx->workers[i - 1u], NULL);
        }
        free(ctx->workers);
        pthread_cond_destroy(&ctx->cv_done);
        pthread_cond_destroy(&ctx->cv_start);
        pthread_mutex_destroy(&ctx->mu);
#endif
    }
    if (ctx->lanes) {
        for (uint32_t i = 0; i < ctx->max_threads; i++) {
            axz_lane_scratch_free(&ctx->lanes[i]);
        }
        free(ctx->lanes);
    }
    free(ctx);
}

static void axz_ctx_run_parallel(axz_ctx_t *ctx, uint32_t lanes, axz_job_fn fn, void *arg) {
    if (lanes > ctx->max_threads) lanes = ctx->max_threads;
    if (lanes <= 1u || ctx->max_threads <= 1u) {
        fn(arg, 0, 1u, &ctx->lanes[0]);
        return;
    }
#if defined(_WIN32)
    EnterCriticalSection(&ctx->mu);
    ctx->job_fn       = fn;
    ctx->job_arg      = arg;
    ctx->active_lanes = lanes;
    ctx->done_workers = 0;
    ctx->generation++;
    WakeAllConditionVariable(&ctx->cv_start);
    LeaveCriticalSection(&ctx->mu);

    fn(arg, 0, lanes, &ctx->lanes[0]);

    EnterCriticalSection(&ctx->mu);
    while (ctx->done_workers < ctx->max_threads - 1u) {
        SleepConditionVariableCS(&ctx->cv_done, &ctx->mu, INFINITE);
    }
    LeaveCriticalSection(&ctx->mu);
#else
    pthread_mutex_lock(&ctx->mu);
    ctx->job_fn       = fn;
    ctx->job_arg      = arg;
    ctx->active_lanes = lanes;
    ctx->done_workers = 0;
    ctx->generation++;
    pthread_cond_broadcast(&ctx->cv_start);
    pthread_mutex_unlock(&ctx->mu);

    fn(arg, 0, lanes, &ctx->lanes[0]);

    pthread_mutex_lock(&ctx->mu);
    while (ctx->done_workers < ctx->max_threads - 1u) {
        pthread_cond_wait(&ctx->cv_done, &ctx->mu);
    }
    pthread_mutex_unlock(&ctx->mu);
#endif
}

/* ------------------------------------------------------------------------- */
/* Archive Header Parsing & Checksum                                         */
/* ------------------------------------------------------------------------- */

uint32_t axz_header_dir_checksum(const uint8_t *src, uint32_t strip_count) {
    if (AXZ_LIKELY(strip_count == 1u)) {
        return axz_checksum32(src, sizeof(axz_wire_header_t) + 20u);
    }
    uint8_t buf[sizeof(axz_wire_header_t) + AXZ_MAX_STRIPS * sizeof(axz_strip_desc_t)];
    size_t total = sizeof(axz_wire_header_t) + (size_t)strip_count * sizeof(axz_strip_desc_t);
    memcpy(buf, src, total);
    axz_store_u32(buf + sizeof(axz_wire_header_t) + 20u, 0);
    return axz_checksum32(buf, total);
}

static bool axz_read_wire_header(const uint8_t *src, size_t src_size, axz_wire_header_t *out) {
    if (!src || src_size < sizeof(axz_wire_header_t)) return false;
    memcpy(out, src, sizeof(*out));
    if (out->magic != AXZ_MAGIC || out->strip_count == 0 || out->strip_count > AXZ_MAX_STRIPS) return false;
    if (out->chunk_size == 0 || out->chunk_size > AXZ_CHUNK_SIZE) return false;
    if ((out->flags & 0xFFFF00E0u) != 0) return false;
    uint32_t xform = (out->flags >> 8) & 0xFFu;
    if (xform > (uint32_t)AXZ_TRANSFORM_SOA) return false;
    if (out->raw_size == 0) {
        if (out->chunk_count != 0) return false;
    } else {
        uint64_t expected_cc = (out->raw_size + out->chunk_size - 1ull) / out->chunk_size;
        if (expected_cc == 0 || expected_cc > 0xFFFFFFFFull || out->chunk_count != (uint32_t)expected_cc) {
            return false;
        }
    }
    uint64_t dir_end = (uint64_t)sizeof(axz_wire_header_t) + (uint64_t)out->strip_count * sizeof(axz_strip_desc_t);
    if (dir_end > (uint64_t)src_size) return false;
    return true;
}

size_t axz_compress_bound(size_t raw_size, uint32_t max_strips) {
    if (max_strips == 0 || max_strips == AXZ_THREADS_AUTO) max_strips = AXZ_MAX_STRIPS;
    if (max_strips > AXZ_MAX_STRIPS) max_strips = AXZ_MAX_STRIPS;
    size_t chunk_sz = AXZ_STATIC_DICT_MAX_CHUNK;
    size_t chunks   = (raw_size + chunk_sz - 1u) / chunk_sz;
    if (chunks < 1u) chunks = 1u;
    size_t overhead = sizeof(axz_wire_header_t) + (size_t)max_strips * sizeof(axz_strip_desc_t) +
                      chunks * sizeof(axz_local_entry_t);
    return overhead + raw_size + AXZ_TAIL_PAD + 256u;
}

bool axz_is_archive(const void *src, size_t src_size) {
    axz_wire_header_t hdr;
    return axz_read_wire_header((const uint8_t *)src, src_size, &hdr);
}

AXZ_INLINE axz_strip_desc_t axz_read_strip_desc(const uint8_t *src, uint32_t idx) {
    axz_strip_desc_t sd;
    memcpy(&sd, src + sizeof(axz_wire_header_t) + (size_t)idx * sizeof(axz_strip_desc_t), sizeof(sd));
    return sd;
}

AXZ_INLINE axz_local_entry_t axz_read_local_entry(const uint8_t *strip_base, uint32_t idx) {
    axz_local_entry_t e;
    memcpy(&e, strip_base + (size_t)idx * sizeof(axz_local_entry_t), sizeof(e));
    return e;
}

axz_status_t axz_inspect(const void *src, size_t src_size, axz_info_t *out_info) {
    if (!src || !out_info) return AXZ_ERR_INVALID_ARG;
    axz_wire_header_t hdr;
    if (!axz_read_wire_header((const uint8_t *)src, src_size, &hdr)) return AXZ_ERR_CORRUPT;
    out_info->raw_size            = hdr.raw_size;
    out_info->chunk_size          = hdr.chunk_size;
    out_info->chunk_count         = hdr.chunk_count;
    out_info->strip_count         = hdr.strip_count;
    out_info->transform           = (axz_transform_t)((hdr.flags >> 8) & 0xFFu);
    out_info->transform_stride    = hdr.transform_stride;
    out_info->dict_id             = hdr.dict_id;
    out_info->user_meta           = hdr.user_meta;
    out_info->has_checksum        = (hdr.flags & AXZ_HDR_FLAG_HAS_CHECKSUM) != 0;
    out_info->per_chunk_transform = (hdr.flags & AXZ_HDR_FLAG_PER_CHUNK_XFORM) != 0;
    return AXZ_OK;
}

axz_status_t axz_frame_compressed_size(const void *src, size_t src_size, size_t *out_frame_size) {
    if (!src || !out_frame_size) return AXZ_ERR_INVALID_ARG;
    const uint8_t *sp = (const uint8_t *)src;
    axz_wire_header_t hdr;
    if (!axz_read_wire_header(sp, src_size, &hdr)) return AXZ_ERR_CORRUPT;
    uint64_t end = (uint64_t)sizeof(axz_wire_header_t) + (uint64_t)hdr.strip_count * sizeof(axz_strip_desc_t);
    for (uint32_t s = 0; s < hdr.strip_count; s++) {
        axz_strip_desc_t sd = axz_read_strip_desc(sp, s);
        if (sd.strip_offset > (uint64_t)src_size || (uint64_t)sd.strip_size > (uint64_t)src_size - sd.strip_offset) {
            return AXZ_ERR_CORRUPT;
        }
        uint64_t send = sd.strip_offset + sd.strip_size;
        if (send > end) end = send;
    }
    if (end + AXZ_TAIL_PAD <= (uint64_t)src_size) {
        *out_frame_size = (size_t)(end + AXZ_TAIL_PAD);
    } else {
        *out_frame_size = (size_t)end;
    }
    return AXZ_OK;
}

/* ------------------------------------------------------------------------- */
/* Multi-Strip Parallel Archive Compress                                     */
/* ------------------------------------------------------------------------- */

typedef struct axz_strip_pub {
    uint8_t *strip_ptr;
    uint32_t strip_size;
    uint32_t chunk_count;
    uint32_t strip_crc;
    uint8_t  pad[44];
} axz_strip_pub_t;

typedef struct axz_comp_job {
    const uint8_t *src;
    size_t         src_size;
    axz_options_t  opts;
    uint32_t       chunk_size;
    uint64_t       chunk_count;
    uint64_t       strip_count;
    bool           use_dict;
    axz_strip_pub_t  strips[AXZ_MAX_STRIPS];
    axz_atomic_i32_t failed;
} axz_comp_job_t;

#ifdef AXZ_EXP_WINDOW
static uint64_t axz_strip_first(uint64_t cc, uint64_t sc_cnt, uint64_t li) {
    uint64_t b = cc / sc_cnt, r = cc % sc_cnt;
    return li * b + (li < r ? li : r);
}
static uint32_t axz_strip_chunks(uint64_t cc, uint64_t sc_cnt, uint64_t li) {
    uint64_t b = cc / sc_cnt, r = cc % sc_cnt;
    return (uint32_t)(b + (li < r ? 1u : 0u));
}
#endif

static void axz_compress_strip_worker(void *varg, uint32_t li, uint32_t lc, axz_lane_scratch_t *sc) {
    (void)lc;
    axz_comp_job_t *job = (axz_comp_job_t *)varg;
    uint64_t sc_cnt = job->strip_count;
    if (li >= sc_cnt) return;

    uint64_t cc = job->chunk_count;
#ifdef AXZ_EXP_WINDOW
    uint32_t my_chunks = axz_strip_chunks(cc, sc_cnt, li);
    uint64_t my_first  = axz_strip_first(cc, sc_cnt, li);
#else
    uint32_t my_chunks = (li < cc) ? (uint32_t)((cc - 1ull - li) / sc_cnt + 1ull) : 0u;
#endif
    if (my_chunks == 0) {
        job->strips[li].strip_ptr   = NULL;
        job->strips[li].strip_size  = 0;
        job->strips[li].chunk_count = 0;
        job->strips[li].strip_crc   = job->opts.checksum ? axz_checksum32(NULL, 0) : 0u;
        return;
    }

    uint32_t chunk_sz    = job->chunk_size;
    size_t   table_bytes = (size_t)my_chunks * sizeof(axz_local_entry_t);
    size_t   need_bytes  = table_bytes + (size_t)my_chunks * ((size_t)chunk_sz + 64u) + 1024u;
    uint32_t dedup_cap   = 0;
#ifndef AXZ_EXP_WINDOW
    if (job->opts.dedup && my_chunks > 1u) {
        dedup_cap = 64u;
        while (dedup_cap < my_chunks * 4u) dedup_cap <<= 1;
    }
#endif

    if (!axz_lane_scratch_ensure_strip(sc, need_bytes, dedup_cap)) {
        axz_atomic_store_rlx(&job->failed, 1);
        return;
    }

    uint8_t *strip_buf = sc->strip_buf;
    axz_local_entry_t *entries = (axz_local_entry_t *)strip_buf;
    uint8_t *payload_buf = strip_buf + table_bytes;

    if (dedup_cap > 0) {
        memset(sc->dedup_keys, 0, (size_t)dedup_cap * sizeof(uint64_t));
    }
    uint64_t dedup_mask = dedup_cap > 0 ? (uint64_t)(dedup_cap - 1u) : 0ull;
    uint32_t cur_off = 0;

    for (uint32_t local_i = 0; local_i < my_chunks; local_i++) {
#ifdef AXZ_EXP_WINDOW
        uint64_t global_ci = my_first + (uint64_t)local_i;
        axz_exp_hist = (local_i > 0 && job->opts.transform == AXZ_TRANSFORM_NONE && !job->use_dict) ? chunk_sz : 0u;
        axz_exp_ld_ok = (job->opts.transform == AXZ_TRANSFORM_NONE && !job->use_dict);
        axz_exp_strip_off = axz_exp_ld_ok ? (uint32_t)((uint64_t)local_i * chunk_sz) : 0u;
        uint64_t strip_raw = (uint64_t)my_chunks * chunk_sz;
        axz_exp_strip_len = strip_raw > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)strip_raw;
        if (local_i == 0) axz_exp_ld_reset = true;
#else
        uint64_t global_ci = (uint64_t)li + (uint64_t)local_i * sc_cnt;
#endif
        uint64_t raw_off   = global_ci * (uint64_t)chunk_sz;
        uint32_t c_raw     = (uint32_t)((job->src_size - raw_off < chunk_sz) ? (job->src_size - raw_off) : chunk_sz);
        const uint8_t *c_in = job->src + raw_off;

        if (job->opts.transform != AXZ_TRANSFORM_NONE) {
            axz_transform_encode(
                job->opts.transform, c_in, sc->xform_tile, c_raw,
                job->opts.transform_stride, (uint32_t)raw_off);
            c_in = sc->xform_tile;
        }

        uint8_t *out_p = payload_buf + cur_off;
        axz_chunk_mode_t c_mode = AXZ_CHUNK_RAW;
        uint32_t c_size = axz_compress_chunk(
            job->opts.level, false, c_in, c_raw, out_p, sc,
            job->use_dict ? job->opts.dict : NULL, &c_mode);
#ifdef AXZ_EXP_WINDOW
        axz_exp_hist = 0; axz_exp_ld_ok = false; axz_exp_strip_off = 0; axz_exp_strip_len = 0;
#endif

        if (c_mode == AXZ_CHUNK_ZERO) {
            entries[local_i].payload_offset = 0;
            entries[local_i].comp_and_mode  = axz_entry_pack(0, AXZ_CHUNK_ZERO);
            entries[local_i].raw_size       = c_raw;
            continue;
        }

        bool is_dup = false;
        uint32_t dup_local = 0;
        if (dedup_cap > 0) {
            uint64_t h = axz_checksum64(out_p, c_size);
            if (h == 0) h = 1ull;
            uint64_t slot = h & dedup_mask;
            for (;;) {
                uint64_t k = sc->dedup_keys[slot];
                if (k == 0) {
                    sc->dedup_keys[slot] = h;
                    sc->dedup_vals[slot] = local_i;
                    break;
                }
                if (k == h) {
                    uint32_t prev = sc->dedup_vals[slot];
                    axz_local_entry_t pe = entries[prev];
                    uint32_t pe_size = pe.comp_and_mode & 0x0FFFFFFFu;
                    axz_chunk_mode_t pe_mode = (axz_chunk_mode_t)(pe.comp_and_mode >> 28);
                    if (pe_size == c_size && pe.raw_size == c_raw && pe_mode == c_mode &&
                        memcmp(payload_buf + pe.payload_offset, out_p, c_size) == 0) {
                        is_dup = true;
                        dup_local = prev;
                        break;
                    }
                }
                slot = (slot + 1ull) & dedup_mask;
            }
        }

        if (is_dup) {
            entries[local_i] = entries[dup_local];
        } else {
            entries[local_i].payload_offset = cur_off;
            entries[local_i].comp_and_mode  = axz_entry_pack(c_size, c_mode);
            entries[local_i].raw_size       = c_raw;
            cur_off += c_size;
        }
    }

    uint32_t my_size = (uint32_t)(table_bytes + cur_off);
    job->strips[li].strip_ptr   = strip_buf;
    job->strips[li].strip_size  = my_size;
    job->strips[li].chunk_count = my_chunks;
    job->strips[li].strip_crc   = job->opts.checksum ? axz_checksum32(strip_buf, my_size) : 0u;
}

axz_status_t axz_ctx_compress(
    axz_ctx_t *ctx, const void *src, size_t src_size,
    void *dst, size_t dst_cap, size_t *out_size, const axz_options_t *opts_in
) {
    if (!ctx || !dst || !out_size) return AXZ_ERR_INVALID_ARG;
    if (src_size > 0 && !src) return AXZ_ERR_INVALID_ARG;

    axz_options_t opts = opts_in ? *opts_in : axz_options_default();
    if (opts.level == 0) opts.level = AXZ_LEVEL_DEFAULT;
    if (opts.level < AXZ_LEVEL_MIN || opts.level > AXZ_LEVEL_MAX) return AXZ_ERR_INVALID_ARG;
    if (opts.transform > AXZ_TRANSFORM_SOA) return AXZ_ERR_INVALID_ARG;

    uint32_t req_threads = opts.threads;
    if (req_threads == AXZ_THREADS_AUTO) req_threads = ctx->max_threads;
    if (req_threads < 1u) req_threads = 1u;
    if (req_threads > ctx->max_threads) req_threads = ctx->max_threads;

    bool use_dict = (opts.dict != NULL && opts.dict->len > 0 && opts.level != 1);
    uint32_t chunk_sz = use_dict ? AXZ_STATIC_DICT_MAX_CHUNK : AXZ_CHUNK_SIZE;
    uint64_t cc = (src_size > 0) ? (((uint64_t)src_size + chunk_sz - 1ull) / chunk_sz) : 0ull;
    if (cc > 0xFFFFFFFFull) return AXZ_ERR_UNSUPPORTED;
    uint64_t sc_cnt = (cc > 0 && (uint64_t)req_threads > cc) ? cc : (uint64_t)req_threads;
    if (sc_cnt < 1ull) sc_cnt = 1ull;

    axz_comp_job_t job;
    memset(&job, 0, sizeof(job));
    job.src         = (const uint8_t *)src;
    job.src_size    = src_size;
    job.opts        = opts;
    job.chunk_size  = chunk_sz;
    job.chunk_count = cc;
    job.strip_count = sc_cnt;
    job.use_dict    = use_dict;
    axz_atomic_store_rlx(&job.failed, 0);

    axz_ctx_run_parallel(ctx, (uint32_t)sc_cnt, axz_compress_strip_worker, &job);

    if (axz_atomic_load_rlx(&job.failed) != 0) return AXZ_ERR_OOM;

    uint64_t strips_base = (uint64_t)sizeof(axz_wire_header_t) + sc_cnt * sizeof(axz_strip_desc_t);
    uint64_t total_strips = 0;
    for (uint64_t j = 0; j < sc_cnt; j++) total_strips += job.strips[j].strip_size;
    uint64_t end_off    = strips_base + total_strips;
    uint64_t final_size = end_off + AXZ_TAIL_PAD;
    if (final_size > (uint64_t)dst_cap) return AXZ_ERR_DST_TOO_SMALL;

    uint8_t *dp = (uint8_t *)dst;
    uint32_t base_flags = AXZ_HDR_FLAG_STRIDED;
    if (opts.checksum)  base_flags |= AXZ_HDR_FLAG_HAS_CHECKSUM;
    if (use_dict)       base_flags |= AXZ_HDR_FLAG_HAS_DICT;
    if (opts.user_meta) base_flags |= AXZ_HDR_FLAG_HAS_META;
    if (opts.transform != AXZ_TRANSFORM_NONE) base_flags |= AXZ_HDR_FLAG_PER_CHUNK_XFORM;

    axz_wire_header_t hdr;
    hdr.magic            = AXZ_MAGIC;
    hdr.flags            = axz_pack_hdr_flags(base_flags, opts.transform);
    hdr.raw_size         = (uint64_t)src_size;
    hdr.chunk_size       = chunk_sz;
    hdr.chunk_count      = (uint32_t)cc;
    hdr.strip_count      = (uint32_t)sc_cnt;
    hdr.transform_stride = opts.transform_stride;
    hdr.dict_id          = use_dict ? opts.dict->id : 0ull;
    hdr.user_meta        = opts.user_meta;
    memcpy(dp, &hdr, sizeof(hdr));

    uint8_t *dir_ptr = dp + sizeof(hdr);
    uint64_t off_acc = strips_base;
    for (uint64_t j = 0; j < sc_cnt; j++) {
        axz_strip_desc_t sd;
        sd.strip_offset = off_acc;
        sd.strip_size   = job.strips[j].strip_size;
        sd.chunk_count  = job.strips[j].chunk_count;
        sd.strip_crc    = job.strips[j].strip_crc;
        sd.hdr_dir_crc  = 0;
        memcpy(dir_ptr + (size_t)j * sizeof(sd), &sd, sizeof(sd));
        if (job.strips[j].strip_size > 0) {
            memcpy(dp + off_acc, job.strips[j].strip_ptr, job.strips[j].strip_size);
        }
        off_acc += job.strips[j].strip_size;
    }
    if (opts.checksum) {
        axz_store_u32(dir_ptr + 20u, axz_header_dir_checksum(dp, (uint32_t)sc_cnt));
    }
    memset(dp + end_off, 0, AXZ_TAIL_PAD);
    *out_size = (size_t)final_size;
    return AXZ_OK;
}

/* ------------------------------------------------------------------------- */
/* Multi-Strip Parallel Archive Decompress                                   */
/* ------------------------------------------------------------------------- */

typedef struct axz_dec_job {
    const uint8_t     *src;
    size_t             src_size;
    uint8_t           *dst;
    axz_wire_header_t  hdr;
    const axz_dict_t  *dict;
    axz_transform_t    transform;
    bool               has_crc;
    bool               per_chunk_xform;
    axz_atomic_i32_t   status;
} axz_dec_job_t;

static void axz_set_err(axz_atomic_i32_t *st, axz_status_t err) {
    int expected = AXZ_OK;
    (void)axz_atomic_cas_strong(st, &expected, (int)err);
}

static bool axz_decode_one_chunk(
    const axz_dec_job_t *job, axz_lane_scratch_t *sc,
    uint64_t global_ci, uint64_t payload_off_base, uint64_t payload_max,
    axz_local_entry_t e
) {
    uint64_t chunk_sz = job->hdr.chunk_size;
    uint64_t raw_off  = global_ci * chunk_sz;
    uint32_t exp_raw  = (uint32_t)((job->hdr.raw_size - raw_off < chunk_sz) ? (job->hdr.raw_size - raw_off) : chunk_sz);
    uint32_t c_size   = e.comp_and_mode & 0x0FFFFFFFu;
    axz_chunk_mode_t c_mode = (axz_chunk_mode_t)(e.comp_and_mode >> 28);

    if (e.raw_size != exp_raw || (uint64_t)e.payload_offset > payload_max ||
        (uint64_t)c_size > payload_max - e.payload_offset) {
        return false;
    }

    uint8_t *chunk_dst = job->dst + raw_off;
    if (job->per_chunk_xform && job->transform != AXZ_TRANSFORM_NONE) {
        if (job->transform == AXZ_TRANSFORM_X86_BRANCH) {
            if (!axz_decompress_chunk_safe(
                    job->src, job->src_size, (size_t)(payload_off_base + e.payload_offset),
                    c_size, chunk_dst, e.raw_size, c_mode, sc, job->dict)) {
                return false;
            }
            axz_transform_decode(AXZ_TRANSFORM_X86_BRANCH, chunk_dst, chunk_dst, e.raw_size, 0, (uint32_t)raw_off);
            return true;
        }
        if (!axz_decompress_chunk_safe(
                job->src, job->src_size, (size_t)(payload_off_base + e.payload_offset),
                c_size, sc->xform_tile, e.raw_size, c_mode, sc, job->dict)) {
            return false;
        }
        axz_transform_decode(job->transform, sc->xform_tile, chunk_dst, e.raw_size, job->hdr.transform_stride, (uint32_t)raw_off);
        return true;
    }

    return axz_decompress_chunk_safe(
        job->src, job->src_size, (size_t)(payload_off_base + e.payload_offset),
        c_size, chunk_dst, e.raw_size, c_mode, sc, job->dict);
}

static void axz_decompress_strip_worker(void *varg, uint32_t li, uint32_t lc, axz_lane_scratch_t *sc) {
    axz_dec_job_t *job = (axz_dec_job_t *)varg;
    const uint8_t *src_ptr = job->src;
    uint64_t src_len = (uint64_t)job->src_size;
    uint64_t sc_cnt  = job->hdr.strip_count;
    uint64_t cc      = job->hdr.chunk_count;

#ifdef AXZ_EXP_WINDOW
    for (uint64_t s = li; s < sc_cnt; s += lc) {
        axz_strip_desc_t sd = axz_read_strip_desc(src_ptr, (uint32_t)s);
        uint64_t table_bytes = (uint64_t)sd.chunk_count * sizeof(axz_local_entry_t);
        if (sd.strip_offset > src_len || (uint64_t)sd.strip_size > src_len - sd.strip_offset || table_bytes > sd.strip_size ||
            sd.chunk_count != axz_strip_chunks(cc, sc_cnt, s)) {
            axz_set_err(&job->status, AXZ_ERR_CORRUPT);
            return;
        }
        if (job->has_crc && axz_checksum32(src_ptr + sd.strip_offset, sd.strip_size) != sd.strip_crc) {
            axz_set_err(&job->status, AXZ_ERR_CHECKSUM);
            return;
        }
        const uint8_t *strip_base = src_ptr + sd.strip_offset;
        uint64_t payload_base = sd.strip_offset + table_bytes;
        uint64_t payload_max  = sd.strip_size - table_bytes;
        uint64_t first = axz_strip_first(cc, sc_cnt, s);
        bool hist_ok = (job->transform == AXZ_TRANSFORM_NONE) && (job->dict == NULL);
        for (uint32_t local_i = 0; local_i < sd.chunk_count; local_i++) {
            uint64_t global_ci = first + local_i;
            axz_local_entry_t ent = axz_read_local_entry(strip_base, local_i);
            axz_exp_hist = hist_ok ? (uint32_t)((uint64_t)local_i * job->hdr.chunk_size) : 0u;   /* the whole strip so far */
            bool ok = global_ci < cc && axz_decode_one_chunk(job, sc, global_ci, payload_base, payload_max, ent);
            axz_exp_hist = 0;
            if (!ok) {
                axz_set_err(&job->status, AXZ_ERR_CORRUPT);
                return;
            }
        }
    }
    return;
#endif

    if (lc == sc_cnt) {
        axz_strip_desc_t sd = axz_read_strip_desc(src_ptr, li);
        uint64_t table_bytes = (uint64_t)sd.chunk_count * sizeof(axz_local_entry_t);
        if (sd.strip_offset > src_len || (uint64_t)sd.strip_size > src_len - sd.strip_offset || table_bytes > sd.strip_size) {
            axz_set_err(&job->status, AXZ_ERR_CORRUPT);
            return;
        }
        if (job->has_crc && axz_checksum32(src_ptr + sd.strip_offset, sd.strip_size) != sd.strip_crc) {
            axz_set_err(&job->status, AXZ_ERR_CHECKSUM);
            return;
        }
        const uint8_t *strip_base = src_ptr + sd.strip_offset;
        uint64_t payload_base = sd.strip_offset + table_bytes;
        uint64_t payload_max  = sd.strip_size - table_bytes;
        for (uint32_t local_i = 0; local_i < sd.chunk_count; local_i++) {
            uint64_t global_ci = (uint64_t)li + (uint64_t)local_i * sc_cnt;
            axz_local_entry_t ent = axz_read_local_entry(strip_base, local_i);
            if (global_ci >= cc || !axz_decode_one_chunk(job, sc, global_ci, payload_base, payload_max, ent)) {
                axz_set_err(&job->status, AXZ_ERR_CORRUPT);
                return;
            }
        }
    } else {
        if (job->has_crc) {
            for (uint64_t s = li; s < sc_cnt; s += lc) {
                axz_strip_desc_t sd = axz_read_strip_desc(src_ptr, (uint32_t)s);
                if (sd.strip_offset > src_len || (uint64_t)sd.strip_size > src_len - sd.strip_offset) {
                    axz_set_err(&job->status, AXZ_ERR_CORRUPT);
                    return;
                }
                if (axz_checksum32(src_ptr + sd.strip_offset, sd.strip_size) != sd.strip_crc) {
                    axz_set_err(&job->status, AXZ_ERR_CHECKSUM);
                    return;
                }
            }
        }
        for (uint64_t ci = li; ci < cc; ci += lc) {
            if (axz_atomic_load_rlx(&job->status) != AXZ_OK) return;
            uint64_t s = ci % sc_cnt;
            uint32_t local_i = (uint32_t)(ci / sc_cnt);
            axz_strip_desc_t sd = axz_read_strip_desc(src_ptr, (uint32_t)s);
            uint64_t table_bytes = (uint64_t)sd.chunk_count * sizeof(axz_local_entry_t);
            if (sd.strip_offset > src_len || (uint64_t)sd.strip_size > src_len - sd.strip_offset ||
                table_bytes > sd.strip_size || local_i >= sd.chunk_count) {
                axz_set_err(&job->status, AXZ_ERR_CORRUPT);
                return;
            }
            const uint8_t *strip_base = src_ptr + sd.strip_offset;
            uint64_t payload_base = sd.strip_offset + table_bytes;
            uint64_t payload_max  = sd.strip_size - table_bytes;
            axz_local_entry_t ent = axz_read_local_entry(strip_base, local_i);
            if (!axz_decode_one_chunk(job, sc, ci, payload_base, payload_max, ent)) {
                axz_set_err(&job->status, AXZ_ERR_CORRUPT);
                return;
            }
        }
    }
}

axz_status_t axz_ctx_decompress(
    axz_ctx_t *ctx, const void *src, size_t src_size,
    void *dst, size_t dst_cap, size_t *out_size,
    const axz_dict_t *dict, uint32_t threads
) {
    if (!ctx || !src || !out_size) return AXZ_ERR_INVALID_ARG;
    axz_wire_header_t hdr;
    if (!axz_read_wire_header((const uint8_t *)src, src_size, &hdr)) return AXZ_ERR_CORRUPT;
    if (hdr.raw_size > (uint64_t)dst_cap) return AXZ_ERR_DST_TOO_SMALL;
    if (hdr.raw_size > 0 && !dst) return AXZ_ERR_INVALID_ARG;
    if (hdr.dict_id != 0 && (!dict || dict->id != hdr.dict_id)) return AXZ_ERR_DICT_MISMATCH;

    const uint8_t *sp = (const uint8_t *)src;
    axz_strip_desc_t sd0 = axz_read_strip_desc(sp, 0);
    bool has_crc = (hdr.flags & AXZ_HDR_FLAG_HAS_CHECKSUM) != 0;
    if (has_crc && sd0.hdr_dir_crc != axz_header_dir_checksum(sp, hdr.strip_count)) {
        return AXZ_ERR_CHECKSUM;
    }

    if (hdr.raw_size == 0 || hdr.chunk_count == 0) {
        if (has_crc) {
            for (uint32_t s = 0; s < hdr.strip_count; s++) {
                axz_strip_desc_t sd = axz_read_strip_desc(sp, s);
                if (sd.strip_offset > src_size || (uint64_t)sd.strip_size > src_size - sd.strip_offset) return AXZ_ERR_CORRUPT;
                if (axz_checksum32(sp + sd.strip_offset, sd.strip_size) != sd.strip_crc) return AXZ_ERR_CHECKSUM;
            }
        }
        *out_size = 0;
        return AXZ_OK;
    }

    /* Validate total chunk count across all strips matches hdr.chunk_count */
    uint64_t sum_chunks = 0;
    for (uint32_t s = 0; s < hdr.strip_count; s++) sum_chunks += axz_read_strip_desc(sp, s).chunk_count;
    if (sum_chunks != (uint64_t)hdr.chunk_count) return AXZ_ERR_CORRUPT;

    if (threads == AXZ_THREADS_AUTO) threads = ctx->max_threads;
    if (threads < 1u) threads = 1u;
    if (threads > ctx->max_threads) threads = ctx->max_threads;
    if (threads > hdr.chunk_count) threads = hdr.chunk_count;

    axz_transform_t xform = (axz_transform_t)((hdr.flags >> 8) & 0xFFu);
    bool per_chunk = (hdr.flags & AXZ_HDR_FLAG_PER_CHUNK_XFORM) != 0;

    uint8_t *whole_tmp = NULL;
    uint8_t *decode_dst = (uint8_t *)dst;
    if (xform != AXZ_TRANSFORM_NONE && !per_chunk && xform != AXZ_TRANSFORM_X86_BRANCH) {
        whole_tmp = (uint8_t *)axz_aligned_alloc64((size_t)hdr.raw_size + 64u);
        if (!whole_tmp) return AXZ_ERR_OOM;
        decode_dst = whole_tmp;
    }

    axz_dec_job_t job;
    job.src             = sp;
    job.src_size        = src_size;
    job.dst             = decode_dst;
    job.hdr             = hdr;
    job.dict            = dict;
    job.transform       = xform;
    job.has_crc         = has_crc;
    job.per_chunk_xform = per_chunk;
    axz_atomic_store_rlx(&job.status, AXZ_OK);

    axz_ctx_run_parallel(ctx, threads, axz_decompress_strip_worker, &job);
    axz_status_t st = (axz_status_t)axz_atomic_load_rlx(&job.status);
    if (st != AXZ_OK) {
        axz_aligned_free(whole_tmp);
        return st;
    }

    if (xform != AXZ_TRANSFORM_NONE && !per_chunk) {
        if (xform == AXZ_TRANSFORM_X86_BRANCH) {
            axz_transform_decode(xform, decode_dst, decode_dst, (size_t)hdr.raw_size, 0, 0);
        } else {
            axz_transform_decode(xform, whole_tmp, (uint8_t *)dst, (size_t)hdr.raw_size, hdr.transform_stride, 0);
            axz_aligned_free(whole_tmp);
        }
    }

    *out_size = (size_t)hdr.raw_size;
    return AXZ_OK;
}

axz_status_t axz_compress(
    const void *src, size_t src_size, void *dst, size_t dst_cap,
    size_t *out_size, const axz_options_t *opts
) {
    uint32_t th = opts ? opts->threads : 1u;
    axz_ctx_t *ctx = axz_ctx_create(th);
    if (!ctx) return AXZ_ERR_OOM;
    axz_status_t st = axz_ctx_compress(ctx, src, src_size, dst, dst_cap, out_size, opts);
    axz_ctx_destroy(ctx);
    return st;
}

axz_status_t axz_decompress(
    const void *src, size_t src_size, void *dst, size_t dst_cap,
    size_t *out_size, const axz_dict_t *dict, uint32_t threads
) {
    axz_ctx_t *ctx = axz_ctx_create(threads);
    if (!ctx) return AXZ_ERR_OOM;
    axz_status_t st = axz_ctx_decompress(ctx, src, src_size, dst, dst_cap, out_size, dict, threads);
    axz_ctx_destroy(ctx);
    return st;
}

/* ------------------------------------------------------------------------- */
/* Micro-Packet API (8-byte Header + Optional DictID + Optional 4B Checksum) */
/* ------------------------------------------------------------------------- */

size_t axz_packet_compress_bound(size_t raw_size) {
    return sizeof(axz_packet_header_t) + sizeof(uint64_t) + raw_size + sizeof(uint32_t) + 64u;
}

bool axz_is_packet(const void *src, size_t src_size) {
    if (!src || src_size < sizeof(axz_packet_header_t)) return false;
    return axz_load_u16((const uint8_t *)src) == AXZ_PACKET_MAGIC;
}

axz_status_t axz_packet_uncompressed_size(const void *src, size_t src_size, size_t *out_raw_size) {
    if (!src || !out_raw_size || src_size < sizeof(axz_packet_header_t)) return AXZ_ERR_CORRUPT;
    axz_packet_header_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != AXZ_PACKET_MAGIC || hdr.raw_size > AXZ_CHUNK_SIZE) return AXZ_ERR_CORRUPT;
    *out_raw_size = hdr.raw_size;
    return AXZ_OK;
}

axz_status_t axz_ctx_packet_compress(
    axz_ctx_t *ctx, const void *src, size_t src_size,
    void *dst, size_t dst_cap, size_t *out_size, const axz_options_t *opts_in
) {
    if (!ctx || !dst || !out_size) return AXZ_ERR_INVALID_ARG;
    if (src_size > 0 && !src) return AXZ_ERR_INVALID_ARG;

    axz_options_t opts = opts_in ? *opts_in : axz_options_default();
    if (opts.level == 0) opts.level = AXZ_LEVEL_DEFAULT;
    if (opts.level < AXZ_LEVEL_MIN || opts.level > AXZ_LEVEL_MAX) return AXZ_ERR_INVALID_ARG;
    if (opts.transform > AXZ_TRANSFORM_SOA) return AXZ_ERR_INVALID_ARG;

    bool use_dict = (opts.dict != NULL && opts.dict->len > 0 && opts.level != 1);
    size_t max_raw = use_dict ? AXZ_STATIC_DICT_MAX_CHUNK : AXZ_CHUNK_SIZE;
    if (src_size > max_raw) return AXZ_ERR_INVALID_ARG;

    uint8_t *dp = (uint8_t *)dst;
    size_t crc_len = opts.checksum ? sizeof(uint32_t) : 0u;
    if (src_size == 0) {
        if (sizeof(axz_packet_header_t) + crc_len > dst_cap) return AXZ_ERR_DST_TOO_SMALL;
        axz_packet_header_t hdr;
        hdr.magic    = AXZ_PACKET_MAGIC;
        hdr.flags    = opts.checksum ? AXZ_PKT_FLAG_HAS_CHECKSUM : 0u;
        hdr.mode     = (uint8_t)AXZ_CHUNK_RAW;
        hdr.raw_size = 0;
        memcpy(dp, &hdr, sizeof(hdr));
        if (opts.checksum) {
            axz_store_u32(dp + sizeof(hdr), axz_checksum32(dp, sizeof(hdr)));
        }
        *out_size = sizeof(hdr) + crc_len;
        return AXZ_OK;
    }

    size_t hdr_len = sizeof(axz_packet_header_t) + (use_dict ? sizeof(uint64_t) : 0u);
    if (hdr_len + src_size + crc_len > dst_cap) return AXZ_ERR_DST_TOO_SMALL;

    axz_lane_scratch_t *sc = &ctx->lanes[0];
    const uint8_t *in_p = (const uint8_t *)src;
    if (opts.transform != AXZ_TRANSFORM_NONE) {
        axz_transform_encode(opts.transform, in_p, sc->xform_tile, src_size, opts.transform_stride, 0);
        in_p = sc->xform_tile;
    }

    axz_chunk_mode_t c_mode = AXZ_CHUNK_RAW;
    uint32_t c_size = axz_compress_chunk(
        opts.level, true, in_p, (uint32_t)src_size, dp + hdr_len, sc,
        use_dict ? opts.dict : NULL, &c_mode);

    uint8_t flags = (uint8_t)(((uint32_t)opts.transform << 1) & 0x1Eu);
    if (opts.checksum) flags |= AXZ_PKT_FLAG_HAS_CHECKSUM;
    if (use_dict)      flags |= AXZ_PKT_FLAG_HAS_DICT;

    axz_packet_header_t hdr;
    hdr.magic    = AXZ_PACKET_MAGIC;
    hdr.flags    = flags;
    hdr.mode     = (uint8_t)c_mode;
    hdr.raw_size = (uint32_t)src_size;
    memcpy(dp, &hdr, sizeof(hdr));
    if (use_dict) axz_store_u64(dp + sizeof(hdr), opts.dict->id);

    size_t body_len = hdr_len + c_size;
    if (opts.checksum) {
        axz_store_u32(dp + body_len, axz_checksum32(dp, body_len));
        body_len += sizeof(uint32_t);
    }
    *out_size = body_len;
    return AXZ_OK;
}

axz_status_t axz_ctx_packet_decompress(
    axz_ctx_t *ctx, const void *src, size_t src_size,
    void *dst, size_t dst_cap, size_t *out_size,
    const axz_dict_t *dict, uint32_t transform_stride
) {
    if (!ctx || !src || !out_size || src_size < sizeof(axz_packet_header_t)) return AXZ_ERR_CORRUPT;
    const uint8_t *sp = (const uint8_t *)src;
    axz_packet_header_t hdr;
    memcpy(&hdr, sp, sizeof(hdr));
    if (hdr.magic != AXZ_PACKET_MAGIC || hdr.raw_size > AXZ_CHUNK_SIZE) return AXZ_ERR_CORRUPT;
    if (hdr.raw_size > dst_cap) return AXZ_ERR_DST_TOO_SMALL;
    if (hdr.raw_size > 0 && !dst) return AXZ_ERR_INVALID_ARG;

    if ((hdr.flags & 0xC0u) != 0) return AXZ_ERR_CORRUPT;
    uint8_t xform_raw = (hdr.flags >> 1) & 0x0Fu;
    if (xform_raw > (uint8_t)AXZ_TRANSFORM_SOA || hdr.mode > (uint8_t)AXZ_CHUNK_PEAK_TINY) return AXZ_ERR_CORRUPT;
    axz_transform_t xform = (axz_transform_t)xform_raw;

    bool has_dict = (hdr.flags & AXZ_PKT_FLAG_HAS_DICT) != 0;
    bool has_crc  = (hdr.flags & AXZ_PKT_FLAG_HAS_CHECKSUM) != 0;
    size_t hdr_len = sizeof(hdr) + (has_dict ? sizeof(uint64_t) : 0u);
    size_t crc_len = has_crc ? sizeof(uint32_t) : 0u;
    if (src_size < hdr_len + crc_len) return AXZ_ERR_CORRUPT;

    if (has_crc) {
        size_t body_end = src_size - sizeof(uint32_t);
        if (axz_checksum32(sp, body_end) != axz_load_u32(sp + body_end)) return AXZ_ERR_CHECKSUM;
    }

    if (has_dict) {
        uint64_t dict_id = axz_load_u64(sp + sizeof(hdr));
        if (!dict || dict->id != dict_id || (uint64_t)dict->len + hdr.raw_size > AXZ_CHUNK_SIZE) {
            return AXZ_ERR_DICT_MISMATCH;
        }
    }

    size_t comp_len = src_size - hdr_len - crc_len;
    if (hdr.raw_size == 0) {
        if (comp_len != 0) return AXZ_ERR_CORRUPT;
        *out_size = 0;
        return AXZ_OK;
    }

    axz_chunk_mode_t mode = (axz_chunk_mode_t)hdr.mode;
    axz_lane_scratch_t *sc = &ctx->lanes[0];
    uint8_t *dp = (uint8_t *)dst;

    if (xform == AXZ_TRANSFORM_NONE) {
        if (!axz_decompress_chunk_safe(sp, src_size - crc_len, hdr_len, (uint32_t)comp_len, dp, hdr.raw_size, mode, sc, dict)) {
            return AXZ_ERR_CORRUPT;
        }
        *out_size = hdr.raw_size;
        return AXZ_OK;
    }

    if (!axz_decompress_chunk_safe(sp, src_size - crc_len, hdr_len, (uint32_t)comp_len, sc->xform_tile, hdr.raw_size, mode, sc, dict)) {
        return AXZ_ERR_CORRUPT;
    }
    axz_transform_decode(xform, sc->xform_tile, dp, hdr.raw_size, transform_stride, 0);
    *out_size = hdr.raw_size;
    return AXZ_OK;
}

axz_status_t axz_packet_compress(
    const void *src, size_t src_size, void *dst, size_t dst_cap,
    size_t *out_size, const axz_options_t *opts
) {
    axz_ctx_t *ctx = axz_ctx_create(1u);
    if (!ctx) return AXZ_ERR_OOM;
    axz_status_t st = axz_ctx_packet_compress(ctx, src, src_size, dst, dst_cap, out_size, opts);
    axz_ctx_destroy(ctx);
    return st;
}

axz_status_t axz_packet_decompress(
    const void *src, size_t src_size, void *dst, size_t dst_cap,
    size_t *out_size, const axz_dict_t *dict, uint32_t transform_stride
) {
    axz_ctx_t *ctx = axz_ctx_create(1u);
    if (!ctx) return AXZ_ERR_OOM;
    axz_status_t st = axz_ctx_packet_decompress(ctx, src, src_size, dst, dst_cap, out_size, dict, transform_stride);
    axz_ctx_destroy(ctx);
    return st;
}

/* ------------------------------------------------------------------------- */
/* Clean-Room FastCDC Content-Defined Chunker (Gear Rolling Hash)            */
/* ------------------------------------------------------------------------- */

#define AXZ_CDC_MIN_CHUNK   (32u * 1024u)
#define AXZ_CDC_AVG_CHUNK   (64u * 1024u)
#define AXZ_CDC_MAX_CHUNK   (128u * 1024u)
#define AXZ_CDC_MASK_STRICT 0x0000D90353570000ull
#define AXZ_CDC_MASK_LOOSE  0x0000590353530000ull

static uint64_t         g_cdc_gear[256];
static axz_atomic_i32_t g_cdc_ready = 0;

static void axz_cdc_init_once(void) {
    if (AXZ_LIKELY(axz_atomic_load_acq(&g_cdc_ready) == 2)) return;
    int expected = 0;
    if (axz_atomic_cas_strong(&g_cdc_ready, &expected, 1)) {
        uint64_t s = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 256; i++) {
            s += 0x9E3779B97F4A7C15ull;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            g_cdc_gear[i] = z ^ (z >> 31);
        }
        axz_atomic_store_rel(&g_cdc_ready, 2);
    } else {
        while (axz_atomic_load_acq(&g_cdc_ready) != 2) {}
    }
}

uint32_t axz_fastcdc_cut(const uint8_t *src, size_t avail) {
    if (!src || avail <= AXZ_CDC_MIN_CHUNK) return (uint32_t)avail;
    axz_cdc_init_once();
    uint32_t limit  = (avail < AXZ_CDC_MAX_CHUNK) ? (uint32_t)avail : AXZ_CDC_MAX_CHUNK;
    uint32_t normal = (avail < AXZ_CDC_AVG_CHUNK) ? (uint32_t)avail : AXZ_CDC_AVG_CHUNK;

    uint64_t fp = 0;
    uint32_t i  = AXZ_CDC_MIN_CHUNK;
    while (i + 4u <= normal) {
        fp = (fp << 1) + g_cdc_gear[src[i + 0u]]; if ((fp & AXZ_CDC_MASK_STRICT) == 0) return i + 1u;
        fp = (fp << 1) + g_cdc_gear[src[i + 1u]]; if ((fp & AXZ_CDC_MASK_STRICT) == 0) return i + 2u;
        fp = (fp << 1) + g_cdc_gear[src[i + 2u]]; if ((fp & AXZ_CDC_MASK_STRICT) == 0) return i + 3u;
        fp = (fp << 1) + g_cdc_gear[src[i + 3u]]; if ((fp & AXZ_CDC_MASK_STRICT) == 0) return i + 4u;
        i += 4u;
    }
    while (i < normal) {
        fp = (fp << 1) + g_cdc_gear[src[i]];
        if ((fp & AXZ_CDC_MASK_STRICT) == 0) return i + 1u;
        i++;
    }
    while (i + 4u <= limit) {
        fp = (fp << 1) + g_cdc_gear[src[i + 0u]]; if ((fp & AXZ_CDC_MASK_LOOSE) == 0) return i + 1u;
        fp = (fp << 1) + g_cdc_gear[src[i + 1u]]; if ((fp & AXZ_CDC_MASK_LOOSE) == 0) return i + 2u;
        fp = (fp << 1) + g_cdc_gear[src[i + 2u]]; if ((fp & AXZ_CDC_MASK_LOOSE) == 0) return i + 3u;
        fp = (fp << 1) + g_cdc_gear[src[i + 3u]]; if ((fp & AXZ_CDC_MASK_LOOSE) == 0) return i + 4u;
        i += 4u;
    }
    while (i < limit) {
        fp = (fp << 1) + g_cdc_gear[src[i]];
        if ((fp & AXZ_CDC_MASK_LOOSE) == 0) return i + 1u;
        i++;
    }
    return limit;
}
