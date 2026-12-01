/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * Reproducible in-memory benchmark suite for AXZ (C).
 *
 * Build standalone:
 *   make bench
 *
 * Build with reference codec comparison (when dev headers are installed):
 *   cc -std=c11 -O3 -DAXZ_BENCH_LZ4 -DAXZ_BENCH_ZSTD -DAXZ_BENCH_ZLIB \
 *      -Ic/include bench/bench_axz.c build/libaxz.a -llz4 -lzstd -lz -lm -pthread -o build/bench_axz
 *
 * Usage:
 *   ./build/bench_axz [--threads N] [--simd scalar|avx2|avx512] [--file path] [--size-mb N]
 */

#if defined(_WIN32)
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <time.h>
#endif

#include "axz.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AXZ_BENCH_LZ4
#include <lz4.h>
#include <lz4hc.h>
#endif
#ifdef AXZ_BENCH_ZSTD
#include <zstd.h>
#endif
#ifdef AXZ_BENCH_ZLIB
#include <zlib.h>
#endif

static double now_sec(void) {
#if defined(_WIN32)
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static uint64_t prng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double median_d(double *arr, int n) {
    qsort(arr, (size_t)n, sizeof(double), cmp_double);
    return arr[n / 2];
}

/* ------------------------------------------------------------------------- */
/* Deterministic Multi-Domain Synthetic Corpus Generators                    */
/* ------------------------------------------------------------------------- */

static void gen_json_logs(uint8_t *buf, size_t n) {
    static const char *endpoints[] = {
        "/api/v2/orders/create", "/api/v2/orders/status", "/api/v2/users/profile",
        "/api/v2/inventory/sync", "/api/v2/metrics/ingest", "/api/v2/auth/refresh",
        "/api/v2/billing/invoice", "/api/v2/search/query"
    };
    static const char *regions[] = { "us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1" };
    static const char *levels[]  = { "INFO", "INFO", "INFO", "WARN", "DEBUG", "ERROR" };
    uint64_t rng = 0x1122334455667788ull;
    size_t pos = 0;
    uint64_t ts = 1770000000000ull;
    uint32_t seq = 1000;
    char line[384];
    while (pos < n) {
        uint64_t r = prng_next(&rng);
        ts += (r & 127u) + 1u;
        seq++;
        int len = snprintf(
            line, sizeof(line),
            "{\"ts\":%llu,\"seq\":%u,\"lvl\":\"%s\",\"region\":\"%s\","
            "\"ep\":\"%s\",\"uid\":%u,\"status\":%u,\"lat_us\":%u,"
            "\"bytes\":%u,\"cache\":%s,\"trace\":\"%08x%08x\"}\n",
            (unsigned long long)ts, seq, levels[(r >> 8) % 6u], regions[(r >> 12) & 3u],
            endpoints[(r >> 16) & 7u], (unsigned)((r >> 20) & 0x3FFFu),
            ((r >> 34) & 31u) == 0 ? 500u : 200u,
            (unsigned)(120u + ((r >> 40) & 2047u)),
            (unsigned)(256u + ((r >> 51) & 4095u)),
            ((r >> 63) ? "true" : "false"),
            (unsigned)(r & 0xFFFFFFFFu), (unsigned)(r >> 32)
        );
        size_t take = ((size_t)len < n - pos) ? (size_t)len : (n - pos);
        memcpy(buf + pos, line, take);
        pos += take;
    }
}

static void gen_source_code(uint8_t *buf, size_t n) {
    static const char *types[] = { "uint32_t", "uint64_t", "size_t", "int32_t", "double", "float" };
    static const char *ops[]   = { "update", "encode", "decode", "verify", "dispatch", "transform", "flush", "parse" };
    static const char *objs[]  = { "chunk", "strip", "packet", "frame", "header", "buffer", "window", "stream" };
    uint64_t rng = 0xAABBCCDDEEFF0011ull;
    size_t pos = 0;
    uint32_t fn_id = 0;
    char block[640];
    while (pos < n) {
        uint64_t r = prng_next(&rng);
        fn_id++;
        int len = snprintf(
            block, sizeof(block),
            "/* Auto-generated kernel %u for %s %s */\n"
            "static inline %s axz_%s_%s_%u(const uint8_t *src, size_t len, uint32_t flags) {\n"
            "    if (!src || len < %u) return 0;\n"
            "    %s acc = (%s)(flags ^ 0x%04xu);\n"
            "    for (size_t i = 0; i < len; i += %u) {\n"
            "        acc += (%s)src[i] * %uu;\n"
            "        if ((acc & 0xFFu) == %uu) acc ^= (acc >> 7);\n"
            "    }\n"
            "    return acc;\n"
            "}\n\n",
            fn_id, ops[r & 7u], objs[(r >> 3) & 7u],
            types[(r >> 6) % 6u], ops[r & 7u], objs[(r >> 3) & 7u], fn_id & 255u,
            (unsigned)(8u + ((r >> 12) & 31u)),
            types[(r >> 6) % 6u], types[(r >> 6) % 6u], (unsigned)((r >> 18) & 0xFFFFu),
            (unsigned)(1u << ((r >> 34) & 3u)),
            types[(r >> 6) % 6u], (unsigned)(3u + ((r >> 38) & 63u)),
            (unsigned)((r >> 44) & 255u)
        );
        size_t take = ((size_t)len < n - pos) ? (size_t)len : (n - pos);
        memcpy(buf + pos, block, take);
        pos += take;
    }
}

static void gen_mixed_binary(uint8_t *buf, size_t n) {
    /* Synthetic x86-64 machine code with realistic E8 relative CALLs + prologue/epilogue idioms */
    static const uint8_t idioms[][8] = {
        { 0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20 },
        { 0x48, 0x8B, 0x45, 0xF8, 0x48, 0x89, 0xC7, 0x90 },
        { 0x48, 0x83, 0xC4, 0x20, 0x5D, 0xC3, 0x0F, 0x1F },
        { 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54 },
        { 0x48, 0x85, 0xFF, 0x74, 0x14, 0x48, 0x8B, 0x07 },
        { 0x0F, 0xB6, 0x04, 0x0A, 0x88, 0x04, 0x0B, 0x48 },
        { 0x89, 0xF8, 0xC1, 0xE8, 0x04, 0x83, 0xE0, 0x0F },
        { 0xC5, 0xFE, 0x6F, 0x06, 0xC5, 0xFE, 0x7F, 0x07 },
    };
    uint64_t rng = 0xCAFEBABE12345678ull;
    size_t pos = 0;
    while (pos < n) {
        uint64_t r = prng_next(&rng);
        if ((r & 7u) == 0 && pos + 5u <= n) {
            buf[pos] = 0xE8;
            uint32_t target = (uint32_t)((r >> 8) & 0x1Fu) * 0x1200u + 0x401000u;
            uint32_t rel = target - (uint32_t)(pos + 5u);
            memcpy(buf + pos + 1u, &rel, 4u);
            pos += 5u;
        } else {
            size_t take = (n - pos >= 8u) ? 8u : (n - pos);
            memcpy(buf + pos, idioms[(r >> 3) & 7u], take);
            if (take >= 4u && ((r >> 16) & 3u) == 0) {
                buf[pos + 3u] ^= (uint8_t)((r >> 24) & 0x3Fu);
            }
            pos += take;
        }
    }
}

static void gen_mixed_corpus(uint8_t *buf, size_t n) {
    size_t s1 = (n * 40u) / 100u;
    size_t s2 = (n * 35u) / 100u;
    size_t s3 = n - s1 - s2;
    gen_json_logs(buf, s1);
    gen_source_code(buf + s1, s2);
    gen_mixed_binary(buf + s1 + s2, s3);
}

static void gen_float32_wave(uint8_t *buf, size_t n) {
    size_t cnt = n / 4u;
    uint64_t rng = 0x55AA33CC11997755ull;
    for (size_t i = 0; i < cnt; i++) {
        double t = (double)i * 0.004;
        float v = (float)(sin(t) * 120.0 + cos(t * 0.17) * 45.0 + ((int)(prng_next(&rng) & 15u) - 8) * 0.002);
        memcpy(buf + i * 4u, &v, 4u);
    }
}

static void gen_rgba8_image(uint8_t *buf, size_t n) {
    size_t pixels = n / 4u;
    const size_t width = 2048u;
    uint64_t rng = 0x778899AABBCCDDEEull;
    for (size_t p = 0; p < pixels; p++) {
        size_t x = p % width;
        size_t y = p / width;
        int d = (int)(prng_next(&rng) & 3u) - 1;
        uint8_t g = (uint8_t)(((x * 255u / width) + (y * 3u)) & 0xFFu);
        uint8_t r = (uint8_t)(g + 12 + d);
        uint8_t b = (uint8_t)(g - 18 - d);
        buf[p * 4u + 0u] = r;
        buf[p * 4u + 1u] = g;
        buf[p * 4u + 2u] = b;
        buf[p * 4u + 3u] = 255u;
    }
}

static void gen_delta_u32(uint8_t *buf, size_t n) {
    size_t cnt = n / 4u;
    uint64_t rng = 0x13579BDF2468ACE0ull;
    uint32_t v = 1000000u;
    for (size_t i = 0; i < cnt; i++) {
        v += (uint32_t)(1u + (prng_next(&rng) & 63u));
        memcpy(buf + i * 4u, &v, 4u);
    }
}

/* ------------------------------------------------------------------------- */
/* Benchmark Harness                                                         */
/* ------------------------------------------------------------------------- */

static void bench_axz_case(
    axz_ctx_t *ctx, const char *label, const uint8_t *src, size_t n,
    uint8_t *comp, size_t comp_cap, uint8_t *dec,
    int level, axz_transform_t xform, uint32_t threads
) {
    axz_options_t opts = axz_options_default();
    opts.level     = level;
    opts.transform = xform;
    opts.threads   = threads;
    opts.checksum  = true;

    size_t csz = 0, dsz = 0;
    /* Warmup + correctness verification */
    if (axz_ctx_compress(ctx, src, n, comp, comp_cap, &csz, &opts) != AXZ_OK) {
        fprintf(stderr, "BENCH FAIL: compress %s\n", label);
        exit(1);
    }
    if (axz_ctx_decompress(ctx, comp, csz, dec, n, &dsz, NULL, threads) != AXZ_OK ||
        dsz != n || memcmp(src, dec, n) != 0) {
        fprintf(stderr, "BENCH FAIL: decompress verify %s\n", label);
        exit(1);
    }

    const int runs = 7;
    double c_mbs[7], d_mbs[7];
    for (int r = 0; r < runs; r++) {
        int reps = 0;
        double t0 = now_sec(), dt = 0.0;
        do {
            axz_ctx_compress(ctx, src, n, comp, comp_cap, &csz, &opts);
            reps++;
            dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 64);
        c_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }
    for (int r = 0; r < runs; r++) {
        int reps = 0;
        double t0 = now_sec(), dt = 0.0;
        do {
            axz_ctx_decompress(ctx, comp, csz, dec, n, &dsz, NULL, threads);
            reps++;
            dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 256);
        d_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }

    double ratio = (double)n / (double)csz;
    printf("  %-26s | %6.2fx (%5.1f%%) | %8.1f MiB/s | %8.1f MiB/s\n",
           label, ratio, 100.0 * (double)csz / (double)n,
           median_d(c_mbs, runs), median_d(d_mbs, runs));
}

#ifdef AXZ_BENCH_LZ4
static void bench_lz4_case(const char *label, const uint8_t *src, size_t n, uint8_t *comp, uint8_t *dec, int hc_level) {
    int cap = LZ4_compressBound((int)n);
    int csz = hc_level > 0 ? LZ4_compress_HC((const char *)src, (char *)comp, (int)n, cap, hc_level)
                           : LZ4_compress_default((const char *)src, (char *)comp, (int)n, cap);
    int dsz = LZ4_decompress_safe((const char *)comp, (char *)dec, csz, (int)n);
    if (csz <= 0 || dsz != (int)n || memcmp(src, dec, n) != 0) {
        fprintf(stderr, "LZ4 bench error\n"); exit(1);
    }
    const int runs = 7;
    double c_mbs[7], d_mbs[7];
    for (int r = 0; r < runs; r++) {
        int reps = 0; double t0 = now_sec(), dt = 0.0;
        do {
            csz = hc_level > 0 ? LZ4_compress_HC((const char *)src, (char *)comp, (int)n, cap, hc_level)
                               : LZ4_compress_default((const char *)src, (char *)comp, (int)n, cap);
            reps++; dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 64);
        c_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }
    for (int r = 0; r < runs; r++) {
        int reps = 0; double t0 = now_sec(), dt = 0.0;
        do {
            dsz = LZ4_decompress_safe((const char *)comp, (char *)dec, csz, (int)n);
            reps++; dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 256);
        d_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }
    printf("  %-26s | %6.2fx (%5.1f%%) | %8.1f MiB/s | %8.1f MiB/s\n",
           label, (double)n / (double)csz, 100.0 * (double)csz / (double)n,
           median_d(c_mbs, runs), median_d(d_mbs, runs));
}
#endif

#ifdef AXZ_BENCH_ZSTD
static void bench_zstd_case(const char *label, const uint8_t *src, size_t n, uint8_t *comp, size_t comp_cap, uint8_t *dec, int level, int threads) {
    ZSTD_CCtx *cctx = ZSTD_createCCtx();
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
    if (threads > 1) ZSTD_CCtx_setParameter(cctx, ZSTD_c_nbWorkers, threads);

    size_t csz = ZSTD_compress2(cctx, comp, comp_cap, src, n);
    size_t dsz = ZSTD_decompressDCtx(dctx, dec, n, comp, csz);
    if (ZSTD_isError(csz) || ZSTD_isError(dsz) || dsz != n || memcmp(src, dec, n) != 0) {
        fprintf(stderr, "Zstd bench error\n"); exit(1);
    }
    const int runs = 7;
    double c_mbs[7], d_mbs[7];
    for (int r = 0; r < runs; r++) {
        int reps = 0; double t0 = now_sec(), dt = 0.0;
        do {
            csz = ZSTD_compress2(cctx, comp, comp_cap, src, n);
            reps++; dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 64);
        c_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }
    for (int r = 0; r < runs; r++) {
        int reps = 0; double t0 = now_sec(), dt = 0.0;
        do {
            dsz = ZSTD_decompressDCtx(dctx, dec, n, comp, csz);
            reps++; dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 256);
        d_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }
    printf("  %-26s | %6.2fx (%5.1f%%) | %8.1f MiB/s | %8.1f MiB/s\n",
           label, (double)n / (double)csz, 100.0 * (double)csz / (double)n,
           median_d(c_mbs, runs), median_d(d_mbs, runs));
    ZSTD_freeCCtx(cctx);
    ZSTD_freeDCtx(dctx);
}
#endif

#ifdef AXZ_BENCH_ZLIB
static void bench_zlib_case(const char *label, const uint8_t *src, size_t n, uint8_t *comp, size_t comp_cap, uint8_t *dec, int level) {
    uLongf bound = compressBound((uLong)n);
    uint8_t *zbuf = (bound > comp_cap) ? (uint8_t *)malloc((size_t)bound) : comp;
    uLongf zcap = (bound > comp_cap) ? bound : (uLongf)comp_cap;
    uLongf csz = zcap, dsz = (uLongf)n;
    int rc1 = compress2(zbuf, &csz, src, (uLong)n, level);
    int rc2 = (rc1 == Z_OK) ? uncompress(dec, &dsz, zbuf, csz) : rc1;
    if (rc1 != Z_OK || rc2 != Z_OK || dsz != n || memcmp(src, dec, n) != 0) {
        fprintf(stderr, "zlib bench error (%s): rc1=%d rc2=%d csz=%lu dsz=%lu\n",
                label, rc1, rc2, (unsigned long)csz, (unsigned long)dsz);
        if (zbuf != comp) free(zbuf);
        return;
    }
    const int runs = 5;
    double c_mbs[5], d_mbs[5];
    for (int r = 0; r < runs; r++) {
        int reps = 0; double t0 = now_sec(), dt = 0.0;
        do {
            csz = zcap;
            compress2(zbuf, &csz, src, (uLong)n, level);
            reps++; dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 32);
        c_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }
    for (int r = 0; r < runs; r++) {
        int reps = 0; double t0 = now_sec(), dt = 0.0;
        do {
            dsz = (uLongf)n;
            uncompress(dec, &dsz, zbuf, csz);
            reps++; dt = now_sec() - t0;
        } while (dt < 0.06 && reps < 64);
        d_mbs[r] = ((double)n * (double)reps) / (dt * 1024.0 * 1024.0);
    }
    printf("  %-26s | %6.2fx (%5.1f%%) | %8.1f MiB/s | %8.1f MiB/s\n",
           label, (double)n / (double)csz, 100.0 * (double)csz / (double)n,
           median_d(c_mbs, runs), median_d(d_mbs, runs));
    if (zbuf != comp) free(zbuf);
}
#endif

static void run_suite(axz_ctx_t *ctx, const char *title, const uint8_t *src, size_t n, uint32_t threads, axz_transform_t extra_xf, const char *extra_xf_name) {
    size_t comp_cap = axz_compress_bound(n, threads) + (n / 128u) + 65536u;
    uint8_t *comp = (uint8_t *)malloc(comp_cap);
    uint8_t *dec  = (uint8_t *)malloc(n + 64u);
    if (!comp || !dec) { fprintf(stderr, "OOM\n"); exit(1); }

    printf("\n=== %s (%.2f MiB, %u thread%s, SIMD: %s) ===\n",
           title, (double)n / (1024.0 * 1024.0), threads, threads == 1 ? "" : "s", axz_cpu_simd_name());
    printf("  %-26s | %-15s | %-14s | %-14s\n", "Codec / Mode", "Ratio (Size)", "Compress", "Decompress");
    printf("  ---------------------------+-----------------+----------------+----------------\n");

    bench_axz_case(ctx, "AXZ -1", src, n, comp, comp_cap, dec, 1, AXZ_TRANSFORM_NONE, threads);
    bench_axz_case(ctx, "AXZ -2", src, n, comp, comp_cap, dec, 2, AXZ_TRANSFORM_NONE, threads);
    bench_axz_case(ctx, "AXZ -3", src, n, comp, comp_cap, dec, 3, AXZ_TRANSFORM_NONE, threads);
    bench_axz_case(ctx, "AXZ -4", src, n, comp, comp_cap, dec, 4, AXZ_TRANSFORM_NONE, threads);
    bench_axz_case(ctx, "AXZ -5", src, n, comp, comp_cap, dec, 5, AXZ_TRANSFORM_NONE, threads);
    if (extra_xf != AXZ_TRANSFORM_NONE && extra_xf_name) {
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "AXZ -3 + %s", extra_xf_name);
        bench_axz_case(ctx, lbl, src, n, comp, comp_cap, dec, 3, extra_xf, threads);
        snprintf(lbl, sizeof(lbl), "AXZ -5 + %s", extra_xf_name);
        bench_axz_case(ctx, lbl, src, n, comp, comp_cap, dec, 5, extra_xf, threads);
    }

    if (threads == 1u) {
#ifdef AXZ_BENCH_LZ4
        bench_lz4_case("LZ4 (default)", src, n, comp, dec, 0);
        bench_lz4_case("LZ4-HC -9",     src, n, comp, dec, 9);
#endif
#ifdef AXZ_BENCH_ZSTD
        bench_zstd_case("Zstd -1", src, n, comp, comp_cap, dec, 1, 1);
        bench_zstd_case("Zstd -3", src, n, comp, comp_cap, dec, 3, 1);
#endif
#ifdef AXZ_BENCH_ZLIB
        bench_zlib_case("zlib -1", src, n, comp, comp_cap, dec, 1);
        bench_zlib_case("zlib -6", src, n, comp, comp_cap, dec, 6);
#endif
    } else {
#ifdef AXZ_BENCH_ZSTD
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "Zstd -1 (-T%u)", threads);
        bench_zstd_case(lbl, src, n, comp, comp_cap, dec, 1, (int)threads);
        snprintf(lbl, sizeof(lbl), "Zstd -3 (-T%u)", threads);
        bench_zstd_case(lbl, src, n, comp, comp_cap, dec, 3, (int)threads);
#endif
    }

    free(comp);
    free(dec);
}

static void bench_packets(axz_ctx_t *ctx) {
    const size_t n_pkts = 1000u;
    const size_t pkt_sz = 1024u;
    uint8_t *pool = (uint8_t *)malloc(n_pkts * pkt_sz);
    gen_json_logs(pool, n_pkts * pkt_sz);

    const uint8_t *samples[32];
    size_t sample_sz[32];
    for (size_t i = 0; i < 32; i++) { samples[i] = pool + i * pkt_sz; sample_sz[i] = pkt_sz; }
    axz_dict_t dict;
    if (axz_dict_train(samples, sample_sz, 32, 8192u, &dict) != AXZ_OK) { fprintf(stderr, "dict train failed\n"); exit(1); }

    uint8_t cbuf[4096], dbuf[2048];
    printf("\n=== Micro-Packets (1000 x 1 KiB JSON RPCs, SIMD: %s) ===\n", axz_cpu_simd_name());
    for (int with_dict = 0; with_dict < 2; with_dict++) {
        axz_options_t o = axz_options_default();
        o.level = 3;
        o.dict  = with_dict ? &dict : NULL;
        size_t total_raw = 0, total_comp = 0;

        /* Pre-compress into array for decode timing */
        uint8_t *all_c = (uint8_t *)malloc(n_pkts * 2048u);
        size_t  *lens  = (size_t *)malloc(n_pkts * sizeof(size_t));

        double t0 = now_sec();
        for (int rep = 0; rep < 20; rep++) {
            total_raw = 0; total_comp = 0;
            for (size_t i = 0; i < n_pkts; i++) {
                size_t cl = 0;
                axz_ctx_packet_compress(ctx, pool + i * pkt_sz, pkt_sz, all_c + i * 2048u, 2048u, &cl, &o);
                lens[i] = cl;
                total_raw += pkt_sz;
                total_comp += cl;
            }
        }
        double ct = now_sec() - t0;

        double t1 = now_sec();
        for (int rep = 0; rep < 40; rep++) {
            for (size_t i = 0; i < n_pkts; i++) {
                size_t dl = 0;
                if (axz_ctx_packet_decompress(ctx, all_c + i * 2048u, lens[i], dbuf, sizeof(dbuf), &dl, o.dict, 0) != AXZ_OK || dl != pkt_sz) {
                    fprintf(stderr, "pkt dec fail\n"); exit(1);
                }
            }
        }
        double dt = now_sec() - t1;
        (void)cbuf;
        printf("  %-26s | %6.2fx (%5.1f%%) | %8.1f MiB/s | %8.1f MiB/s\n",
               with_dict ? "AXZ Packet + 8 KiB Dict" : "AXZ Packet (no dict)",
               (double)total_raw / (double)total_comp,
               100.0 * (double)total_comp / (double)total_raw,
               ((double)total_raw * 20.0) / (ct * 1024.0 * 1024.0),
               ((double)total_raw * 40.0) / (dt * 1024.0 * 1024.0));
        free(all_c);
        free(lens);
    }
    free(pool);
}

int main(int argc, char **argv) {
    uint32_t threads = 1u;
    size_t size_mb = 16u;
    const char *file_path = NULL;
    bool run_mt = true;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = (uint32_t)strtoul(argv[++i], NULL, 10);
            run_mt = false;
        } else if (strcmp(argv[i], "--size-mb") == 0 && i + 1 < argc) {
            size_mb = (size_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--file") == 0 && i + 1 < argc) {
            file_path = argv[++i];
        } else if (strcmp(argv[i], "--simd") == 0 && i + 1 < argc) {
            const char *s = argv[++i];
            if (strcmp(s, "scalar") == 0) axz_set_simd_override(AXZ_SIMD_SCALAR);
            else if (strcmp(s, "avx2") == 0) axz_set_simd_override(AXZ_SIMD_AVX2);
            else if (strcmp(s, "avx512") == 0) axz_set_simd_override(AXZ_SIMD_AVX512);
        }
    }

    uint32_t hw = axz_hardware_threads();
    printf("AXZ C Benchmark v%s | Active SIMD: %s | Hardware threads: %u\n",
           axz_version_string(), axz_cpu_simd_name(), hw);

    uint32_t pool_t = run_mt ? hw : threads;
    axz_ctx_t *ctx = axz_ctx_create(pool_t);
    if (!ctx) { fprintf(stderr, "ctx_create failed\n"); return 1; }

    if (file_path) {
        FILE *f = fopen(file_path, "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", file_path); return 1; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        uint8_t *buf = (uint8_t *)malloc((size_t)sz);
        if (fread(buf, 1u, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read failed\n"); return 1; }
        fclose(f);
        axz_transform_t xf = AXZ_TRANSFORM_NONE;
        const char *xf_name = NULL;
        if (sz >= 4 && ((buf[0] == 0x7Fu && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F') || (buf[0] == 'M' && buf[1] == 'Z'))) {
            xf = AXZ_TRANSFORM_X86_BRANCH;
            xf_name = "X86_Branch";
        }
        run_suite(ctx, file_path, buf, (size_t)sz, run_mt ? 1u : threads, xf, xf_name);
        if (run_mt && hw > 1u) {
            run_suite(ctx, file_path, buf, (size_t)sz, hw, xf, xf_name);
        }
        free(buf);
        axz_ctx_destroy(ctx);
        return 0;
    }

    size_t n = size_mb * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) { fprintf(stderr, "OOM\n"); return 1; }

    /* Raw checksum & FastCDC throughput */
    gen_mixed_corpus(buf, n);
    volatile uint64_t sink = 0;
    double t0 = now_sec();
    for (int i = 0; i < 64; i++) sink ^= axz_checksum64(buf, n);
    double cks_gbs = ((double)n * 64.0) / ((now_sec() - t0) * 1024.0 * 1024.0 * 1024.0);
    t0 = now_sec();
    for (int i = 0; i < 8; i++) {
        size_t off = 0;
        while (off < n) off += axz_fastcdc_cut(buf + off, n - off);
        sink ^= off;
    }
    double cdc_gbs = ((double)n * 8.0) / ((now_sec() - t0) * 1024.0 * 1024.0 * 1024.0);
    printf("Primitives (1T): checksum64 = %.2f GiB/s | FastCDC = %.2f GiB/s (sink=%llx)\n",
           cks_gbs, cdc_gbs, (unsigned long long)(sink & 0xFFFFu));

    /* 1. Mixed general-purpose corpus (1T + All Cores) */
    run_suite(ctx, "Mixed General (JSON+Code+Bin)", buf, n, run_mt ? 1u : threads, AXZ_TRANSFORM_NONE, NULL);
    if (run_mt && hw > 1u) {
        run_suite(ctx, "Mixed General (JSON+Code+Bin)", buf, n, hw, AXZ_TRANSFORM_NONE, NULL);
    }

    /* 2. Structured JSON/API Logs (1T) */
    gen_json_logs(buf, n);
    run_suite(ctx, "Structured JSON Logs", buf, n, run_mt ? 1u : threads, AXZ_TRANSFORM_NONE, NULL);

    /* 3. Float32 Waveforms / Tensors */
    gen_float32_wave(buf, n);
    run_suite(ctx, "Float32 Telemetry/Tensors", buf, n, run_mt ? 1u : threads, AXZ_TRANSFORM_FLOAT4_XOR, "Float4_Xor");

    /* 4. RGBA8 Texture / Image */
    gen_rgba8_image(buf, n);
    run_suite(ctx, "RGBA8 Image Pixels", buf, n, run_mt ? 1u : threads, AXZ_TRANSFORM_RGBA8, "RGBA8");

    /* 5. Uint32 Timestamps / IDs */
    gen_delta_u32(buf, n);
    run_suite(ctx, "Uint32 Monotonic IDs", buf, n, run_mt ? 1u : threads, AXZ_TRANSFORM_DELTA_U32, "Delta_U32");

    /* 6. Micro-packets */
    bench_packets(ctx);

    free(buf);
    axz_ctx_destroy(ctx);
    return 0;
}
