/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * Minimal example demonstrating AXZ archive compression, reusable contexts,
 * micro-packets with a static dictionary, and lossless pre-filters.
 */

#include "axz.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    printf("AXZ v%s (SIMD: %s, hardware threads: %u)\n",
           axz_version_string(), axz_cpu_simd_name(), axz_hardware_threads());

    /* 1. Multi-thread archive compression with a reusable context */
    const size_t raw_size = 512u * 1024u;
    uint8_t *raw  = (uint8_t *)malloc(raw_size);
    uint8_t *comp = (uint8_t *)malloc(axz_compress_bound(raw_size, 4));
    uint8_t *dec  = (uint8_t *)malloc(raw_size);
    if (!raw || !comp || !dec) return 1;

    for (size_t i = 0; i < raw_size; i++) {
        raw[i] = (uint8_t)("{\"event\":\"tick\",\"entity\":42,\"ok\":true}\n"[i % 40]);
    }

    axz_ctx_t *ctx = axz_ctx_create(4);
    if (!ctx) return 1;

    axz_options_t opts = axz_options_default();
    opts.level   = AXZ_LEVEL_DEFAULT;
    opts.threads = 4;

    size_t comp_size = 0;
    axz_status_t st = axz_ctx_compress(ctx, raw, raw_size, comp, axz_compress_bound(raw_size, 4), &comp_size, &opts);
    if (st != AXZ_OK) {
        fprintf(stderr, "compress failed: %s\n", axz_status_string(st));
        return 1;
    }

    axz_info_t info;
    if (axz_inspect(comp, comp_size, &info) != AXZ_OK) return 1;

    size_t dec_size = 0;
    st = axz_ctx_decompress(ctx, comp, comp_size, dec, raw_size, &dec_size, NULL, 4);
    if (st != AXZ_OK || dec_size != raw_size || memcmp(raw, dec, raw_size) != 0) {
        fprintf(stderr, "decompress failed: %s\n", axz_status_string(st));
        return 1;
    }

    printf("Archive: %zu -> %zu bytes (%.2fx), strips=%u, checksum=%s\n",
           raw_size, comp_size, (double)raw_size / (double)comp_size,
           info.strip_count, info.has_checksum ? "yes" : "no");

    /* 2. Micro-packet compression (8-byte header) with a trained 4 KiB static dictionary */
    const uint8_t *samples[1] = { raw };
    const size_t   sizes[1]   = { 16384u };
    axz_dict_t dict;
    if (axz_dict_train(samples, sizes, 1, 4096u, &dict) != AXZ_OK) return 1;

    const char *msg = "{\"event\":\"tick\",\"entity\":42,\"ok\":true}\n"
                      "{\"event\":\"tick\",\"entity\":43,\"ok\":true}\n";
    size_t msg_len = strlen(msg);
    uint8_t pkt_buf[512], pkt_dec[512];
    size_t pkt_len = 0, pkt_dec_len = 0;

    axz_options_t popts = axz_options_default();
    popts.level = 3;
    popts.dict  = &dict;
    if (axz_ctx_packet_compress(ctx, msg, msg_len, pkt_buf, sizeof(pkt_buf), &pkt_len, &popts) != AXZ_OK) return 1;
    if (axz_ctx_packet_decompress(ctx, pkt_buf, pkt_len, pkt_dec, sizeof(pkt_dec), &pkt_dec_len, &dict, 0) != AXZ_OK) return 1;
    if (pkt_dec_len != msg_len || memcmp(msg, pkt_dec, msg_len) != 0) return 1;

    printf("Packet:  %zu -> %zu bytes (dict id=0x%016llx)\n",
           msg_len, pkt_len, (unsigned long long)dict.id);

    axz_ctx_destroy(ctx);
    free(raw);
    free(comp);
    free(dec);
    return 0;
}
