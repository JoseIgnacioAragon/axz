/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * Comprehensive test, adversarial fuzz, and C<->Odin interop harness for AXZ.
 */

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include "axz.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define EXPECT(cond, ...)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);            \
            fprintf(stderr, __VA_ARGS__);                                     \
            fprintf(stderr, "\n");                                            \
            g_failures++;                                                     \
        }                                                                     \
    } while (0)

static uint64_t prng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static uint8_t *make_text(size_t n) {
    static const char phrase[] =
        "{\"timestamp\":1733012345,\"service\":\"axz-gateway\",\"level\":\"info\","
        "\"route\":\"/v1/compress/stream\",\"status\":200,\"latency_us\":42,\"region\":\"us-east-1\"}\n";
    size_t plen = sizeof(phrase) - 1u;
    uint8_t *buf = (uint8_t *)malloc(n + 1u);
    for (size_t i = 0; i < n; i++) {
        buf[i] = (uint8_t)phrase[(i + (i / 1024u) * 7u) % plen];
    }
    return buf;
}

static uint8_t *make_random(size_t n, uint64_t seed) {
    uint8_t *buf = (uint8_t *)malloc(n + 1u);
    uint64_t s = seed;
    for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)(prng_next(&s) >> 56);
    return buf;
}

static uint8_t *make_mixed(size_t n) {
    uint8_t *buf = (uint8_t *)malloc(n + 1u);
    uint64_t s = 0xCAFEBABE12345678ull;
    for (size_t i = 0; i < n; i++) {
        size_t block = (i / 4096u) % 5u;
        switch (block) {
        case 0: buf[i] = 0; break;
        case 1: buf[i] = (uint8_t)((i * 3u + (i >> 5)) & 0x3Fu); break;
        case 2: buf[i] = (uint8_t)(prng_next(&s) >> 56); break;
        case 3: buf[i] = (uint8_t)('a' + (i % 13u)); break;
        default: buf[i] = (i % 37u == 0) ? 0xE8u : (uint8_t)((i * 17u) & 0xFFu); break;
        }
    }
    return buf;
}

static void test_checksum_determinism(void) {
    printf("[test] checksum determinism across SIMD levels...\n");
    axz_simd_level_t hw = axz_cpu_simd_level();
    uint8_t *buf = make_random(4096u, 0x9988776655443322ull);

    for (size_t len = 0; len <= 512u; len++) {
        axz_set_simd_override(AXZ_SIMD_SCALAR);
        uint64_t h_scalar = axz_checksum64(buf, len);
        uint32_t c_scalar = axz_checksum32(buf, len);

        for (int s = 1; s <= (int)hw; s++) {
            axz_set_simd_override(s);
            uint64_t h_simd = axz_checksum64(buf, len);
            uint32_t c_simd = axz_checksum32(buf, len);
            EXPECT(h_simd == h_scalar, "checksum64 mismatch at len=%zu simd=%d", len, s);
            EXPECT(c_simd == c_scalar, "checksum32 mismatch at len=%zu simd=%d", len, s);
        }
    }
    /* Large length check */
    axz_set_simd_override(AXZ_SIMD_SCALAR);
    uint64_t big_s = axz_checksum64(buf, 4096u);
    axz_set_simd_override(-1);
    uint64_t big_hw = axz_checksum64(buf, 4096u);
    EXPECT(big_s == big_hw, "checksum64 4096 mismatch");

    free(buf);
}

static void test_all_levels_and_simd_cross(void) {
    printf("[test] all 5 levels across edge sizes and SIMD backends...\n");
    axz_simd_level_t hw = axz_cpu_simd_level();
    static const int levels[] = { 1, 2, 3, 4, 5 };
    static const size_t sizes[] = {0, 1, 7, 15, 24, 31, 32, 63, 64, 257, 4096, 65537, 300000};

    axz_ctx_t *ctx = axz_ctx_create(4u);
    EXPECT(ctx != NULL, "ctx create failed");

    for (size_t li = 0; li < sizeof(levels) / sizeof(levels[0]); li++) {
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            size_t sz = sizes[si];
            uint8_t *src = (si % 3u == 0) ? make_text(sz) : ((si % 3u == 1) ? make_mixed(sz) : make_random(sz, 0x12345u + sz));
            size_t cap = axz_compress_bound(sz, 4u);
            uint8_t *comp = (uint8_t *)malloc(cap);
            uint8_t *dec  = (uint8_t *)malloc(sz + 1u);

            axz_options_t opts = axz_options_default();
            opts.level   = levels[li];
            opts.threads = (sz > 100000u) ? 4u : 1u;

            axz_set_simd_override(-1);
            size_t clen = 0;
            axz_status_t st = axz_ctx_compress(ctx, src, sz, comp, cap, &clen, &opts);
            EXPECT(st == AXZ_OK, "compress failed level=%d sz=%zu: %s", levels[li], sz, axz_status_string(st));
            EXPECT(axz_is_archive(comp, clen), "is_archive false level=%d sz=%zu", levels[li], sz);

            axz_info_t info;
            EXPECT(axz_inspect(comp, clen, &info) == AXZ_OK && info.raw_size == sz, "inspect mismatch");

            /* Decode on EVERY supported SIMD level (Scalar, AVX2, AVX-512) and multiple thread counts */
            for (int s = 0; s <= (int)hw; s++) {
                axz_set_simd_override(s);
                memset(dec, 0xCC, sz);
                size_t dlen = 0;
                uint32_t dthreads = (s == 0) ? 1u : ((sz > 100000u) ? 3u : 1u);
                st = axz_ctx_decompress(ctx, comp, clen, dec, sz, &dlen, NULL, dthreads);
                EXPECT(st == AXZ_OK && dlen == sz && (sz == 0 || memcmp(src, dec, sz) == 0),
                       "decode mismatch level=%d sz=%zu simd=%d st=%s", levels[li], sz, s, axz_status_string(st));
            }
            free(src); free(comp); free(dec);
        }
    }

    /* All-zero fast path test */
    size_t zsz = 512u * 1024u;
    uint8_t *zeros = (uint8_t *)calloc(1u, zsz);
    size_t zcap = axz_compress_bound(zsz, 2u);
    uint8_t *zcomp = (uint8_t *)malloc(zcap);
    uint8_t *zdec  = (uint8_t *)malloc(zsz);
    memset(zdec, 0xAB, zsz);
    axz_options_t zopts = axz_options_default();
    zopts.threads = 2u;
    size_t zclen = 0, zdlen = 0;
    axz_set_simd_override(-1);
    EXPECT(axz_ctx_compress(ctx, zeros, zsz, zcomp, zcap, &zclen, &zopts) == AXZ_OK, "zero compress failed");
    EXPECT(zclen < 512u, "zeros did not hit .Zero fast path: %zu bytes", zclen);
    EXPECT(axz_ctx_decompress(ctx, zcomp, zclen, zdec, zsz, &zdlen, NULL, 2u) == AXZ_OK &&
           zdlen == zsz && memcmp(zeros, zdec, zsz) == 0, "zero decompress mismatch");
    free(zeros); free(zcomp); free(zdec);

    axz_ctx_destroy(ctx);
}

static void test_transforms(void) {
    printf("[test] all 11 lossless transforms (direct + multi-strip archive + scalar/AVX2)...\n");
    axz_simd_level_t hw = axz_cpu_simd_level();
    static const size_t sizes[] = {0, 1, 13, 4096, 4111, 300017};
    axz_ctx_t *ctx = axz_ctx_create(4u);

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t sz = sizes[si];
        uint8_t *src = make_mixed(sz);
        uint8_t *enc = (uint8_t *)malloc(sz + 1u);
        uint8_t *dec = (uint8_t *)malloc(sz + 1u);
        size_t cap = axz_compress_bound(sz, 4u);
        uint8_t *comp = (uint8_t *)malloc(cap);

        for (int t = AXZ_TRANSFORM_NONE; t <= AXZ_TRANSFORM_SOA; t++) {
            uint32_t stride = (t == AXZ_TRANSFORM_SOA) ? 12u : 0u;
            axz_transform_encode((axz_transform_t)t, src, enc, sz, stride, 0x1000u);
            for (int s = 0; s <= (int)hw; s++) {
                axz_set_simd_override(s);
                memset(dec, 0xEE, sz);
                axz_transform_decode((axz_transform_t)t, enc, dec, sz, stride, 0x1000u);
                EXPECT(sz == 0 || memcmp(src, dec, sz) == 0, "direct transform=%d sz=%zu simd=%d mismatch", t, sz, s);
            }

            axz_set_simd_override(-1);
            axz_options_t opts = axz_options_default();
            opts.level            = 2;
            opts.transform        = (axz_transform_t)t;
            opts.transform_stride = stride;
            opts.threads          = (sz > 100000u) ? 4u : 1u;
            size_t clen = 0, dlen = 0;
            EXPECT(axz_ctx_compress(ctx, src, sz, comp, cap, &clen, &opts) == AXZ_OK,
                   "archive compress transform=%d sz=%zu failed", t, sz);
            memset(dec, 0xDD, sz);
            EXPECT(axz_ctx_decompress(ctx, comp, clen, dec, sz, &dlen, NULL, 3u) == AXZ_OK &&
                   dlen == sz && (sz == 0 || memcmp(src, dec, sz) == 0),
                   "archive decompress transform=%d sz=%zu mismatch", t, sz);
        }
        free(src); free(enc); free(dec); free(comp);
    }
    axz_ctx_destroy(ctx);
}

static void test_packets_and_dict(void) {
    printf("[test] micro-packets, static dictionary training & .axzdict serialization...\n");
    const size_t nsamples = 16u;
    uint8_t *samples[16];
    size_t   ssizes[16];
    for (size_t i = 0; i < nsamples; i++) {
        ssizes[i]  = 1024u + i * 256u;
        samples[i] = make_text(ssizes[i]);
    }

    axz_dict_t dict;
    EXPECT(axz_dict_train((const uint8_t *const *)samples, ssizes, nsamples, AXZ_STATIC_DICT_SIZE, &dict) == AXZ_OK,
           "dict_train failed");
    EXPECT(dict.id != 0 && dict.len > 0 && dict.anchor_count > 0 && dict.has_lut, "dict fields invalid");

    /* Serialize & deserialize roundtrip */
    size_t scap = axz_dict_serialize_bound(&dict);
    uint8_t *ser = (uint8_t *)malloc(scap);
    size_t slen = 0;
    EXPECT(axz_dict_serialize(&dict, ser, scap, &slen) == AXZ_OK, "dict_serialize failed");

    axz_dict_t dict2;
    EXPECT(axz_dict_deserialize(ser, slen, &dict2) == AXZ_OK, "dict_deserialize failed");
    EXPECT(dict2.id == dict.id && dict2.len == dict.len &&
           memcmp(dict2.data, dict.data, dict.len) == 0 &&
           memcmp(dict2.lut.decode_lut, dict.lut.decode_lut, 64) == 0, "dict roundtrip mismatch");

    /* Corrupt dictionary rejection */
    ser[slen / 2u] ^= 0xFFu;
    EXPECT(axz_dict_deserialize(ser, slen, &dict2) == AXZ_ERR_CHECKSUM, "corrupt dict not rejected");
    EXPECT(axz_dict_deserialize(ser, slen - 1u, &dict2) == AXZ_ERR_CORRUPT, "truncated dict not rejected");
    free(ser);

    /* Packet roundtrip with & without dict */
    static const size_t psizes[] = {0, 1, 17, 128, 512, 2048, 8192};
    axz_ctx_t *ctx = axz_ctx_create(1u);
    for (size_t i = 0; i < sizeof(psizes) / sizeof(psizes[0]); i++) {
        size_t sz = psizes[i];
        uint8_t *src = make_text(sz);
        size_t cap = axz_packet_compress_bound(sz);
        uint8_t *c1 = (uint8_t *)malloc(cap);
        uint8_t *c2 = (uint8_t *)malloc(cap);
        uint8_t *dec = (uint8_t *)malloc(sz + 1u);

        axz_options_t o1 = axz_options_default();
        o1.level = 3;
        axz_options_t o2 = o1;
        o2.dict = &dict;

        size_t n1 = 0, n2 = 0, dn = 0;
        EXPECT(axz_ctx_packet_compress(ctx, src, sz, c1, cap, &n1, &o1) == AXZ_OK && axz_is_packet(c1, n1), "pkt c1 failed");
        EXPECT(axz_ctx_packet_compress(ctx, src, sz, c2, cap, &n2, &o2) == AXZ_OK && axz_is_packet(c2, n2), "pkt c2 failed");

        EXPECT(axz_ctx_packet_decompress(ctx, c1, n1, dec, sz, &dn, NULL, 0) == AXZ_OK &&
               dn == sz && (sz == 0 || memcmp(src, dec, sz) == 0), "pkt d1 mismatch");
        memset(dec, 0x55, sz);
        EXPECT(axz_ctx_packet_decompress(ctx, c2, n2, dec, sz, &dn, &dict, 0) == AXZ_OK &&
               dn == sz && (sz == 0 || memcmp(src, dec, sz) == 0), "pkt d2 mismatch");

        if (sz >= 128u) {
            EXPECT(n2 <= n1, "static dict did not help on sz=%zu (%zu vs %zu)", sz, n2, n1);
            EXPECT(axz_ctx_packet_decompress(ctx, c2, n2, dec, sz, &dn, NULL, 0) == AXZ_ERR_DICT_MISMATCH,
                   "nil dict not rejected");
            axz_dict_t bad = dict;
            bad.id ^= 1ull;
            EXPECT(axz_ctx_packet_decompress(ctx, c2, n2, dec, sz, &dn, &bad, 0) == AXZ_ERR_DICT_MISMATCH,
                   "wrong dict id not rejected");
        }
        free(src); free(c1); free(c2); free(dec);
    }

    /* Multi-chunk archive with static dict */
    size_t asz = 600u * 1024u;
    uint8_t *asrc = make_text(asz);
    size_t acap = axz_compress_bound(asz, 2u);
    uint8_t *acomp = (uint8_t *)malloc(acap);
    uint8_t *adec  = (uint8_t *)malloc(asz);
    axz_options_t aopts = axz_options_default();
    aopts.dict = &dict;
    size_t aclen = 0, adlen = 0;
    EXPECT(axz_ctx_compress(ctx, asrc, asz, acomp, acap, &aclen, &aopts) == AXZ_OK, "dict archive compress failed");
    EXPECT(axz_ctx_decompress(ctx, acomp, aclen, adec, asz, &adlen, &dict, 1u) == AXZ_OK &&
           adlen == asz && memcmp(asrc, adec, asz) == 0, "dict archive decompress mismatch");
    EXPECT(axz_ctx_decompress(ctx, acomp, aclen, adec, asz, &adlen, NULL, 1u) == AXZ_ERR_DICT_MISMATCH,
           "dict archive nil dict not rejected");

    free(asrc); free(acomp); free(adec);
    for (size_t i = 0; i < nsamples; i++) free(samples[i]);
    axz_ctx_destroy(ctx);
}

static void test_fastcdc(void) {
    printf("[test] FastCDC determinism and bounds...\n");
    uint8_t *buf = make_random(256u * 1024u, 0xABCDEF0123456789ull);
    uint32_t c1 = axz_fastcdc_cut(buf, 256u * 1024u);
    uint32_t c2 = axz_fastcdc_cut(buf, 256u * 1024u);
    EXPECT(c1 == c2 && c1 >= 32768u && c1 <= 131072u, "FastCDC cut invalid: %u", c1);
    EXPECT(axz_fastcdc_cut(buf, 1024u) == 1024u, "FastCDC short buffer mismatch");
    free(buf);
}

static void test_adversarial_fuzz(void) {
    printf("[test] adversarial truncation & corruption fuzz (2000+ cases, ASan/UBSan clean)...\n");
    size_t sz = 80u * 1024u;
    uint8_t *src = make_mixed(sz);
    size_t cap = axz_compress_bound(sz, 2u);
    uint8_t *comp = (uint8_t *)malloc(cap);
    uint8_t *mut  = (uint8_t *)malloc(cap);
    uint8_t *dec  = (uint8_t *)malloc(sz);

    axz_ctx_t *ctx = axz_ctx_create(2u);
    static const int flevels[] = { 1, 2, 4, 5 };

    for (size_t li = 0; li < sizeof(flevels) / sizeof(flevels[0]); li++) {
        axz_options_t opts = axz_options_default();
        opts.level    = flevels[li];
        opts.checksum = false; /* Disable checksum so fuzz mutations reach inner Peak/Turbo/Nib/Rep0 decoders */
        size_t clen = 0;
        EXPECT(axz_ctx_compress(ctx, src, sz, comp, cap, &clen, &opts) == AXZ_OK, "fuzz setup compress failed");

        /* Truncation sweep (every 97 bytes + first 128 + last 128 bytes) */
        for (size_t t = 0; t < clen; t++) {
            if (t > 128u && t + 128u < clen && (t % 97u) != 0) continue;
            size_t out_n = 0;
            (void)axz_ctx_decompress(ctx, comp, t, dec, sz, &out_n, NULL, 1u);
        }

        /* 500 random bit/byte mutations per level */
        uint64_t seed = 0xDEADBEEF00000000ull | (uint64_t)li;
        for (int iter = 0; iter < 500; iter++) {
            memcpy(mut, comp, clen);
            int flips = 1 + (int)(prng_next(&seed) & 7u);
            for (int f = 0; f < flips; f++) {
                size_t pos = (size_t)(prng_next(&seed) % clen);
                mut[pos] ^= (uint8_t)(1u + (prng_next(&seed) % 255u));
            }
            size_t out_n = 0;
            (void)axz_ctx_decompress(ctx, mut, clen, dec, sz, &out_n, NULL, 1u);
        }

        /* Checksummed archive MUST reject single-bit flip everywhere before tail pad */
        opts.checksum = true;
        EXPECT(axz_ctx_compress(ctx, src, sz, comp, cap, &clen, &opts) == AXZ_OK, "crc compress failed");
        size_t payload_end = clen - AXZ_TAIL_PAD;
        for (int iter = 0; iter < 64; iter++) {
            memcpy(mut, comp, clen);
            size_t pos = (size_t)(prng_next(&seed) % payload_end);
            mut[pos] ^= 0x01u;
            size_t out_n = 0;
            axz_status_t st = axz_ctx_decompress(ctx, mut, clen, dec, sz, &out_n, NULL, 1u);
            EXPECT(st != AXZ_OK, "checksum failed to detect flip at pos=%zu/%zu", pos, payload_end);
        }
    }

    /* Random garbage packets */
    uint64_t gseed = 0x55AA55AA11223344ull;
    for (int iter = 0; iter < 200; iter++) {
        size_t glen = 8u + (size_t)(prng_next(&gseed) % 512u);
        uint8_t *g = make_random(glen, gseed + (uint64_t)iter);
        g[0] = 0x41u; g[1] = 0x50u; /* force AP magic */
        g[2] &= (uint8_t)~0x20u;    /* clear checksum bit to stress decoder */
        size_t out_n = 0;
        (void)axz_ctx_packet_decompress(ctx, g, glen, dec, sz, &out_n, NULL, 0);
        free(g);
    }

    free(src); free(comp); free(mut); free(dec);
    axz_ctx_destroy(ctx);
}

/* Cross-language interop helper: dump or verify C<->Odin test vectors in <dir> */
static bool write_file(const char *path, const uint8_t *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = (len == 0 || fwrite(data, 1u, len, f) == len);
    fclose(f);
    return ok;
}

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = (uint8_t *)malloc((size_t)sz + 1u);
    if (sz > 0 && fread(b, 1u, (size_t)sz, f) != (size_t)sz) { free(b); fclose(f); return NULL; }
    fclose(f);
    *out_len = (size_t)sz;
    return b;
}

static int run_interop_dump(const char *dir) {
    size_t raw_sz = 320u * 1024u;
    uint8_t *raw = make_mixed(raw_sz);
    char path[512];
    snprintf(path, sizeof(path), "%s/raw.bin", dir);
    if (!write_file(path, raw, raw_sz)) return 1;

    /* Train & dump dictionary */
    const uint8_t *samples[1] = {raw};
    size_t ssizes[1] = {32768u};
    axz_dict_t dict;
    if (axz_dict_train(samples, ssizes, 1u, 4096u, &dict) != AXZ_OK) return 1;
    size_t dcap = axz_dict_serialize_bound(&dict);
    uint8_t *dser = (uint8_t *)malloc(dcap);
    size_t dlen = 0;
    if (axz_dict_serialize(&dict, dser, dcap, &dlen) != AXZ_OK) return 1;
    snprintf(path, sizeof(path), "%s/c.axzdict", dir);
    if (!write_file(path, dser, dlen)) return 1;
    free(dser);

    axz_ctx_t *ctx = axz_ctx_create(4u);
    size_t cap = axz_compress_bound(raw_sz, 4u);
    uint8_t *comp = (uint8_t *)malloc(cap);

    static const int lvls[] = { 1, 2, 3, 4, 5 };
    static const axz_transform_t xfs[] = {
        AXZ_TRANSFORM_NONE, AXZ_TRANSFORM_DELTA_U32, AXZ_TRANSFORM_X86_BRANCH,
        AXZ_TRANSFORM_FLOAT4_XOR, AXZ_TRANSFORM_RGBA8
    };

    for (size_t i = 0; i < 5u; i++) {
        axz_options_t o = axz_options_default();
        o.level     = lvls[i];
        o.transform = xfs[i];
        o.threads   = 4u;
        o.dict      = (i == 1u) ? &dict : NULL;
        size_t clen = 0;
        if (axz_ctx_compress(ctx, raw, raw_sz, comp, cap, &clen, &o) != AXZ_OK) return 1;
        snprintf(path, sizeof(path), "%s/c_case_%zu.axz", dir, i);
        if (!write_file(path, comp, clen)) return 1;
    }

    /* Micro-packet with dict */
    size_t psz = 2048u;
    size_t pcap = axz_packet_compress_bound(psz);
    uint8_t *pcomp = (uint8_t *)malloc(pcap);
    axz_options_t po = axz_options_default();
    po.level = 3;
    po.dict  = &dict;
    size_t plen = 0;
    if (axz_ctx_packet_compress(ctx, raw, psz, pcomp, pcap, &plen, &po) != AXZ_OK) return 1;
    snprintf(path, sizeof(path), "%s/c_pkt.axzp", dir);
    if (!write_file(path, pcomp, plen)) return 1;

    free(pcomp); free(comp); free(raw);
    axz_ctx_destroy(ctx);
    return 0;
}

static int run_interop_verify(const char *dir) {
    char path[512];
    size_t raw_sz = 0;
    snprintf(path, sizeof(path), "%s/raw.bin", dir);
    uint8_t *raw = read_file(path, &raw_sz);
    if (!raw) return 1;

    size_t dsz = 0;
    snprintf(path, sizeof(path), "%s/odin.axzdict", dir);
    uint8_t *dser = read_file(path, &dsz);
    if (!dser) { free(raw); return 1; }
    axz_dict_t dict;
    if (axz_dict_deserialize(dser, dsz, &dict) != AXZ_OK) { free(dser); free(raw); return 1; }
    free(dser);

    axz_ctx_t *ctx = axz_ctx_create(4u);
    uint8_t *dec = (uint8_t *)malloc(raw_sz);
    for (size_t i = 0; i < 5u; i++) {
        size_t csz = 0;
        snprintf(path, sizeof(path), "%s/odin_case_%zu.axz", dir, i);
        uint8_t *comp = read_file(path, &csz);
        if (!comp) return 1;
        size_t out_n = 0;
        axz_status_t st = axz_ctx_decompress(ctx, comp, csz, dec, raw_sz, &out_n, (i == 1u) ? &dict : NULL, 4u);
        free(comp);
        if (st != AXZ_OK || out_n != raw_sz || memcmp(raw, dec, raw_sz) != 0) {
            fprintf(stderr, "INTEROP FAIL: C failed to decode odin_case_%zu.axz: %s\n", i, axz_status_string(st));
            return 1;
        }
    }

    size_t psz = 0;
    snprintf(path, sizeof(path), "%s/odin_pkt.axzp", dir);
    uint8_t *pcomp = read_file(path, &psz);
    if (!pcomp) return 1;
    size_t out_n = 0;
    axz_status_t st = axz_ctx_packet_decompress(ctx, pcomp, psz, dec, 2048u, &out_n, &dict, 0);
    free(pcomp);
    if (st != AXZ_OK || out_n != 2048u || memcmp(raw, dec, 2048u) != 0) {
        fprintf(stderr, "INTEROP FAIL: C failed to decode odin_pkt.axzp: %s\n", axz_status_string(st));
        return 1;
    }

    free(dec); free(raw);
    axz_ctx_destroy(ctx);
    printf("INTEROP PASS: C successfully decoded all Odin archives, packets, transforms, and .axzdict!\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "--interop-dump") == 0)   return run_interop_dump(argv[2]);
    if (argc == 3 && strcmp(argv[1], "--interop-verify") == 0) return run_interop_verify(argv[2]);

    printf("=== AXZ C Test Suite (v%s, SIMD: %s, HW threads: %u) ===\n",
           axz_version_string(), axz_cpu_simd_name(), axz_hardware_threads());
    test_checksum_determinism();
    test_all_levels_and_simd_cross();
    test_transforms();
    test_packets_and_dict();
    test_fastcdc();
    test_adversarial_fuzz();

    if (g_failures == 0) {
        printf("ALL C TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
    return 1;
}
