/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 José Ignacio Aragón
 *
 * Standalone `axz` Unix-style streaming CLI tool.
 *
 * Examples:
 *   axz file.bin                       # compress -> file.bin.axz (default level 3, all cores)
 *   axz -1 file.bin                    # fastest compression (level 1)
 *   axz -5 file.bin                    # highest ratio (level 5, full SIMD decode speed)
 *   axz -d file.bin.axz                # decompress -> file.bin
 *   axz -t file.bin.axz                # verify checksums & decompress integrity
 *   tar cf - dir/ | axz > dir.tar.axz  # bounded-RAM multi-frame streaming pipe
 *   axz -dc dir.tar.axz | tar xf -     # streaming decompress pipe
 *   axz info file.bin.axz              # inspect archive header(s)
 *   axz train-dict -o api.axzdict sample1.json sample2.json
 */

#if defined(_WIN32)
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

#include "axz.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AXZ_CLI_DEFAULT_FRAME_BYTES (16u * 1024u * 1024u)

static double now_sec(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static bool file_exists(const char *path) {
#if defined(_WIN32)
    return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
#else
    struct stat st;
    return stat(path, &st) == 0;
#endif
}

static bool stdin_is_tty(void) {
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) != 0;
#else
    return isatty(STDIN_FILENO) != 0;
#endif
}

static void init_binary_stdio(void) {
#if defined(_WIN32)
    (void)_setmode(_fileno(stdin), _O_BINARY);
    (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
}

static bool write_all(FILE *f, const void *buf, size_t len) {
    return len == 0 || fwrite(buf, 1u, len, f) == len;
}

static size_t read_full(FILE *f, uint8_t *buf, size_t cap) {
    size_t got = 0;
    while (got < cap) {
        size_t n = fread(buf + got, 1u, cap - got, f);
        got += n;
        if (n == 0) break;
    }
    return got;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "axz: cannot open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    int64_t sz = _ftelli64(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (_fseeki64(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
#else
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    off_t sz = ftello(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
#endif
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static bool parse_level(const char *s, int *out) {
    if (s[0] >= '1' && s[0] <= '5' && s[1] == '\0') {
        *out = s[0] - '0';
        return true;
    }
    return false;
}

static bool parse_transform(const char *s, axz_transform_t *out, bool *is_auto) {
    *is_auto = false;
    if (strcmp(s, "auto") == 0)      { *out = AXZ_TRANSFORM_NONE; *is_auto = true; return true; }
    if (strcmp(s, "none") == 0)      { *out = AXZ_TRANSFORM_NONE; return true; }
    if (strcmp(s, "planes2") == 0)   { *out = AXZ_TRANSFORM_PLANES_2; return true; }
    if (strcmp(s, "planes4") == 0)   { *out = AXZ_TRANSFORM_PLANES_4; return true; }
    if (strcmp(s, "planes8") == 0)   { *out = AXZ_TRANSFORM_PLANES_8; return true; }
    if (strcmp(s, "delta16") == 0)   { *out = AXZ_TRANSFORM_DELTA_U16; return true; }
    if (strcmp(s, "delta32") == 0)   { *out = AXZ_TRANSFORM_DELTA_U32; return true; }
    if (strcmp(s, "delta64") == 0)   { *out = AXZ_TRANSFORM_DELTA_U64; return true; }
    if (strcmp(s, "float4xor") == 0) { *out = AXZ_TRANSFORM_FLOAT4_XOR; return true; }
    if (strcmp(s, "rgba8") == 0)     { *out = AXZ_TRANSFORM_RGBA8; return true; }
    if (strcmp(s, "x86") == 0)       { *out = AXZ_TRANSFORM_X86_BRANCH; return true; }
    if (strcmp(s, "soa") == 0)       { *out = AXZ_TRANSFORM_SOA; return true; }
    return false;
}

static const char *transform_name(axz_transform_t t) {
    switch (t) {
    case AXZ_TRANSFORM_NONE:       return "none";
    case AXZ_TRANSFORM_PLANES_2:   return "planes2";
    case AXZ_TRANSFORM_PLANES_4:   return "planes4";
    case AXZ_TRANSFORM_PLANES_8:   return "planes8";
    case AXZ_TRANSFORM_DELTA_U16:  return "delta16";
    case AXZ_TRANSFORM_DELTA_U32:  return "delta32";
    case AXZ_TRANSFORM_DELTA_U64:  return "delta64";
    case AXZ_TRANSFORM_FLOAT4_XOR: return "float4xor";
    case AXZ_TRANSFORM_RGBA8:      return "rgba8";
    case AXZ_TRANSFORM_X86_BRANCH: return "x86";
    case AXZ_TRANSFORM_SOA:        return "soa";
    default:                       return "unknown";
    }
}

static axz_transform_t detect_auto_transform(const uint8_t *buf, size_t len) {
    /* Detect ELF x86-64 (e_machine == 62) or PE/MZ executable */
    if (len >= 20u && buf[0] == 0x7Fu && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F') {
        uint16_t machine = (uint16_t)buf[18] | ((uint16_t)buf[19] << 8);
        if (machine == 62u || machine == 3u) return AXZ_TRANSFORM_X86_BRANCH;
    }
    if (len >= 64u && buf[0] == 'M' && buf[1] == 'Z') {
        return AXZ_TRANSFORM_X86_BRANCH;
    }
    return AXZ_TRANSFORM_NONE;
}

static bool load_dict_file(const char *path, axz_dict_t *dict) {
    size_t sz = 0;
    uint8_t *buf = read_entire_file(path, &sz);
    if (!buf) return false;
    axz_status_t st = axz_dict_deserialize(buf, sz, dict);
    free(buf);
    if (st != AXZ_OK) {
        fprintf(stderr, "axz: invalid dictionary '%s': %s\n", path, axz_status_string(st));
        return false;
    }
    return true;
}

static void print_usage(void) {
    printf(
        "AXZ v%s (%s, %u hardware threads)\n"
        "\nUsage:\n"
        "  axz [options] [input] [-o output]    Compress file or stdin (default)\n"
        "  axz -d [options] [input] [-o output] Decompress file or stdin\n"
        "  axz -t [options] [input]             Verify archive integrity\n"
        "  axz info <input>                     Inspect AXZ archive or packet\n"
        "  axz train-dict -o <dict> [--size N] <samples...>\n"
        "  axz -V | --version | version         Show version & SIMD backend\n"
        "\nOptions:\n"
        "  -1 .. -5 / --level <1..5>   Compression level (1 = fastest, 3 = default, 5 = best ratio)\n"
        "  -d, --decompress            Decompress mode\n"
        "  -t, --test                  Verify integrity without writing output\n"
        "  -c, --stdout                Write output to stdout\n"
        "  -o <file>                   Output file path\n"
        "  -T <N|auto>, --threads <N>  Worker threads / strips (default: auto)\n"
        "  -f, --force                 Overwrite existing output file\n"
        "  --rm                        Remove input file after successful operation\n"
        "  -q, --quiet                 Suppress progress output\n"
        "  --block-mb <N>              Streaming frame size in MiB (default: 16)\n"
        "  --transform <name>          Pre-filter: none|auto|planes2|planes4|planes8|delta16|delta32|delta64|float4xor|rgba8|x86|soa\n"
        "  --stride <N>                Byte stride for --transform soa\n"
        "  --dict <file.axzdict>       External 8 KiB static dictionary\n"
        "  --no-dedup                  Disable intra-strip chunk deduplication\n"
        "  --no-checksum               Disable archive checksums\n",
        axz_version_string(), axz_cpu_simd_name(), axz_hardware_threads());
}

/* Streaming multi-frame compress: bounded RAM (frame_bytes per AXZ frame). */
static int stream_compress(
    FILE *fin, FILE *fout, const axz_options_t *opts_in,
    bool auto_xform, size_t frame_bytes, bool quiet, const char *in_label, const char *out_label
) {
    axz_ctx_t *ctx = axz_ctx_create(opts_in->threads);
    if (!ctx) { fprintf(stderr, "axz: context init failed\n"); return 1; }

    size_t comp_cap = axz_compress_bound(frame_bytes, opts_in->threads);
    uint8_t *in_buf   = (uint8_t *)malloc(frame_bytes);
    uint8_t *comp_buf = (uint8_t *)malloc(comp_cap);
    if (!in_buf || !comp_buf) {
        free(in_buf); free(comp_buf); axz_ctx_destroy(ctx);
        fprintf(stderr, "axz: out of memory\n");
        return 1;
    }

    axz_options_t opts = *opts_in;
    uint64_t total_in = 0, total_out = 0;
    uint32_t frames = 0;
    double t0 = now_sec();

    for (;;) {
        size_t got = read_full(fin, in_buf, frame_bytes);
        if (got == 0 && frames > 0) break;
        if (frames == 0 && auto_xform && got > 0) {
            opts.transform = detect_auto_transform(in_buf, got);
        }
        size_t out_n = 0;
        axz_status_t st = axz_ctx_compress(ctx, in_buf, got, comp_buf, comp_cap, &out_n, &opts);
        if (st != AXZ_OK) {
            fprintf(stderr, "axz: compress failed: %s\n", axz_status_string(st));
            free(in_buf); free(comp_buf); axz_ctx_destroy(ctx);
            return 1;
        }
        if (!write_all(fout, comp_buf, out_n)) {
            fprintf(stderr, "axz: write error: %s\n", strerror(errno));
            free(in_buf); free(comp_buf); axz_ctx_destroy(ctx);
            return 1;
        }
        total_in  += got;
        total_out += out_n;
        frames++;
        if (got < frame_bytes) break;
    }

    double dt = now_sec() - t0;
    free(in_buf); free(comp_buf); axz_ctx_destroy(ctx);
    if (!quiet) {
        double ratio = total_out > 0 ? (double)total_in / (double)total_out : 0.0;
        double mbps  = dt > 0.0 ? ((double)total_in / (1024.0 * 1024.0)) / dt : 0.0;
        fprintf(stderr, "%s -> %s: %llu -> %llu bytes (%.3fx, %u frame%s, %.1f MB/s)\n",
                in_label, out_label, (unsigned long long)total_in, (unsigned long long)total_out,
                ratio, frames, frames == 1u ? "" : "s", mbps);
    }
    return 0;
}

/* Streaming multi-frame decompress / verify: reads 1..N concatenated AXZ frames in bounded RAM. */
static int stream_decompress(
    FILE *fin, FILE *fout, uint32_t threads, const axz_dict_t *dict,
    bool verify_only, bool quiet, const char *in_label, const char *out_label
) {
    axz_ctx_t *ctx = axz_ctx_create(threads);
    if (!ctx) { fprintf(stderr, "axz: context init failed\n"); return 1; }

    uint8_t *frame_buf = NULL;
    size_t   frame_cap = 0;
    uint8_t *out_buf   = NULL;
    size_t   out_cap   = 0;

    uint64_t total_in = 0, total_out = 0;
    uint32_t frames = 0;
    double t0 = now_sec();

    for (;;) {
        uint8_t hdr_raw[48];
        size_t hgot = read_full(fin, hdr_raw, sizeof(hdr_raw));
        if (hgot == 0) {
            if (frames == 0) {
                fprintf(stderr, "axz: empty input '%s'\n", in_label);
                free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
                return 1;
            }
            break;
        }
        if (hgot < sizeof(hdr_raw)) {
            fprintf(stderr, "axz: truncated archive header in '%s'\n", in_label);
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }

        uint32_t strip_count = (uint32_t)hdr_raw[24] | ((uint32_t)hdr_raw[25] << 8) |
                               ((uint32_t)hdr_raw[26] << 16) | ((uint32_t)hdr_raw[27] << 24);
        if (strip_count == 0 || strip_count > AXZ_MAX_STRIPS) {
            fprintf(stderr, "axz: corrupt archive header in '%s'\n", in_label);
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }

        size_t dir_bytes = (size_t)strip_count * 24u;
        uint8_t dir_raw[AXZ_MAX_STRIPS * 24u];
        if (read_full(fin, dir_raw, dir_bytes) != dir_bytes) {
            fprintf(stderr, "axz: truncated strip directory in '%s'\n", in_label);
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }

        /* Inspect header + strip dir to compute exact frame wire size */
        uint8_t probe[48 + AXZ_MAX_STRIPS * 24u];
        memcpy(probe, hdr_raw, 48u);
        memcpy(probe + 48u, dir_raw, dir_bytes);
        axz_info_t info;
        axz_status_t st = axz_inspect(probe, 48u + dir_bytes, &info);
        if (st != AXZ_OK) {
            fprintf(stderr, "axz: corrupt archive in '%s': %s\n", in_label, axz_status_string(st));
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }

        uint64_t end_off = 48ull + dir_bytes;
        for (uint32_t s = 0; s < strip_count; s++) {
            const uint8_t *sd = dir_raw + (size_t)s * 24u;
            uint64_t soff = 0;
            uint32_t ssz  = 0;
            memcpy(&soff, sd, 8u);
            memcpy(&ssz, sd + 8u, 4u);
            if (soff + ssz > end_off) end_off = soff + ssz;
        }
        uint64_t frame_bytes = end_off + AXZ_TAIL_PAD;
        if (frame_bytes > (uint64_t)1024u * 1024u * 1024u) {
            fprintf(stderr, "axz: frame size %llu exceeds 1 GiB limit\n", (unsigned long long)frame_bytes);
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }

        if ((size_t)frame_bytes > frame_cap) {
            uint8_t *nb = (uint8_t *)realloc(frame_buf, (size_t)frame_bytes);
            if (!nb) {
                fprintf(stderr, "axz: out of memory\n");
                free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
                return 1;
            }
            frame_buf = nb;
            frame_cap = (size_t)frame_bytes;
        }
        memcpy(frame_buf, probe, 48u + dir_bytes);
        size_t rem_to_read = (size_t)frame_bytes - (48u + dir_bytes);
        size_t rgot = read_full(fin, frame_buf + 48u + dir_bytes, rem_to_read);
        /* Allow archives stripped of optional trailing 64B tail pad when EOF is reached */
        size_t actual_frame_len = 48u + dir_bytes + rgot;
        if (actual_frame_len < (size_t)end_off) {
            fprintf(stderr, "axz: truncated frame data in '%s'\n", in_label);
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }

        if ((size_t)info.raw_size > out_cap) {
            size_t want = (size_t)info.raw_size > 0 ? (size_t)info.raw_size : 1u;
            uint8_t *nb = (uint8_t *)realloc(out_buf, want);
            if (!nb) {
                fprintf(stderr, "axz: out of memory\n");
                free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
                return 1;
            }
            out_buf = nb;
            out_cap = want;
        }

        size_t dec_n = 0;
        st = axz_ctx_decompress(ctx, frame_buf, actual_frame_len, out_buf, (size_t)info.raw_size, &dec_n, dict, threads);
        if (st != AXZ_OK) {
            fprintf(stderr, "axz: %s failed on frame %u: %s\n",
                    verify_only ? "verify" : "decompress", frames, axz_status_string(st));
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }
        if (!verify_only && !write_all(fout, out_buf, dec_n)) {
            fprintf(stderr, "axz: write error: %s\n", strerror(errno));
            free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
            return 1;
        }
        total_in  += actual_frame_len;
        total_out += dec_n;
        frames++;
    }

    double dt = now_sec() - t0;
    free(frame_buf); free(out_buf); axz_ctx_destroy(ctx);
    if (!quiet) {
        double mbps = dt > 0.0 ? ((double)total_out / (1024.0 * 1024.0)) / dt : 0.0;
        if (verify_only) {
            fprintf(stderr, "OK: %s (%llu bytes, %u frame%s verified, %.1f MB/s)\n",
                    in_label, (unsigned long long)total_out, frames, frames == 1u ? "" : "s", mbps);
        } else {
            fprintf(stderr, "%s -> %s: %llu -> %llu bytes (%u frame%s, %.1f MB/s)\n",
                    in_label, out_label, (unsigned long long)total_in, (unsigned long long)total_out,
                    frames, frames == 1u ? "" : "s", mbps);
        }
    }
    return 0;
}

static int cmd_info(int argc, char **argv) {
    if (argc < 1) { print_usage(); return 1; }
    size_t len = 0;
    uint8_t *buf = read_entire_file(argv[0], &len);
    if (!buf) return 1;

    if (axz_is_archive(buf, len)) {
        size_t off = 0;
        uint32_t frames = 0;
        uint64_t tot_raw = 0;
        while (off < len) {
            axz_info_t info;
            size_t fsz = 0;
            if (axz_inspect(buf + off, len - off, &info) != AXZ_OK ||
                axz_frame_compressed_size(buf + off, len - off, &fsz) != AXZ_OK || fsz == 0) {
                fprintf(stderr, "axz: corrupt frame %u at offset %zu\n", frames, off);
                free(buf);
                return 1;
            }
            if (frames == 0) {
                printf("Format:     AXZ Archive\n");
                printf("File size:  %zu bytes\n", len);
            }
            printf("Frame %u:    raw=%llu B, comp=%zu B (%.3fx), chunks=%u (sz=%u), strips=%u, xform=%s, crc=%s, dict=0x%016llx\n",
                   frames, (unsigned long long)info.raw_size, fsz,
                   fsz > 0 ? (double)info.raw_size / (double)fsz : 0.0,
                   info.chunk_count, info.chunk_size, info.strip_count,
                   transform_name(info.transform), info.has_checksum ? "yes" : "no",
                   (unsigned long long)info.dict_id);
            tot_raw += info.raw_size;
            off += fsz;
            frames++;
        }
        if (frames > 1u) {
            printf("Total:      %u frames, raw=%llu B, comp=%zu B (%.3fx)\n",
                   frames, (unsigned long long)tot_raw, len, len > 0 ? (double)tot_raw / (double)len : 0.0);
        }
        free(buf);
        return 0;
    }
    if (axz_is_packet(buf, len)) {
        size_t raw_sz = 0;
        if (axz_packet_uncompressed_size(buf, len, &raw_sz) == AXZ_OK) {
            printf("Format:     AXZ Micro-Packet (AP)\n");
            printf("Compressed: %zu bytes\n", len);
            printf("Raw size:   %zu bytes (%.3fx)\n", raw_sz, len > 0 ? (double)raw_sz / (double)len : 0.0);
            free(buf);
            return 0;
        }
    }
    free(buf);
    fprintf(stderr, "axz: '%s' is not a recognized AXZ archive or packet\n", argv[0]);
    return 1;
}

static int cmd_train_dict(int argc, char **argv) {
    const char *out_path = NULL;
    uint32_t target_size = AXZ_STATIC_DICT_SIZE;
    const char **paths = (const char **)calloc((size_t)(argc + 1), sizeof(char *));
    size_t npaths = 0;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
            target_size = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else {
            paths[npaths++] = argv[i];
        }
    }
    if (!out_path || npaths == 0) { free(paths); print_usage(); return 1; }

    uint8_t **samples = (uint8_t **)calloc(npaths, sizeof(uint8_t *));
    size_t   *sizes   = (size_t *)calloc(npaths, sizeof(size_t));
    size_t loaded = 0;
    for (size_t i = 0; i < npaths; i++) {
        samples[loaded] = read_entire_file(paths[i], &sizes[loaded]);
        if (samples[loaded]) loaded++;
    }
    free(paths);
    if (loaded == 0) { free(samples); free(sizes); return 1; }

    axz_dict_t dict;
    axz_status_t st = axz_dict_train((const uint8_t *const *)samples, sizes, loaded, target_size, &dict);
    for (size_t i = 0; i < loaded; i++) free(samples[i]);
    free(samples); free(sizes);
    if (st != AXZ_OK) {
        fprintf(stderr, "axz: dict training failed: %s\n", axz_status_string(st));
        return 1;
    }

    size_t cap = axz_dict_serialize_bound(&dict);
    uint8_t *ser = (uint8_t *)malloc(cap);
    size_t ser_len = 0;
    st = axz_dict_serialize(&dict, ser, cap, &ser_len);
    if (st != AXZ_OK) { free(ser); fprintf(stderr, "axz: serialize failed\n"); return 1; }
    FILE *f = fopen(out_path, "wb");
    bool ok = f != NULL && write_all(f, ser, ser_len) && fclose(f) == 0;
    free(ser);
    if (!ok) { fprintf(stderr, "axz: failed to write '%s'\n", out_path); return 1; }
    printf("Trained dictionary -> %s (%u bytes, %u anchors, id=0x%016llx)\n",
           out_path, dict.len, dict.anchor_count, (unsigned long long)dict.id);
    return 0;
}

int main(int argc, char **argv) {
    init_binary_stdio();
    if (argc >= 2) {
        if (strcmp(argv[1], "info") == 0)       return cmd_info(argc - 2, argv + 2);
        if (strcmp(argv[1], "train-dict") == 0) return cmd_train_dict(argc - 2, argv + 2);
        if (strcmp(argv[1], "version") == 0 || strcmp(argv[1], "-V") == 0 || strcmp(argv[1], "--version") == 0) {
            printf("axz %s (SIMD: %s, threads: %u)\n", axz_version_string(), axz_cpu_simd_name(), axz_hardware_threads());
            return 0;
        }
        if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "help") == 0) {
            print_usage();
            return 0;
        }
    }

    enum { MODE_COMPRESS, MODE_DECOMPRESS, MODE_TEST } mode = MODE_COMPRESS;
    int start_idx = 1;
    if (argc >= 2) {
        if (strcmp(argv[1], "c") == 0 || strcmp(argv[1], "compress") == 0) { mode = MODE_COMPRESS; start_idx = 2; }
        else if (strcmp(argv[1], "d") == 0 || strcmp(argv[1], "decompress") == 0) { mode = MODE_DECOMPRESS; start_idx = 2; }
        else if (strcmp(argv[1], "t") == 0 || strcmp(argv[1], "test") == 0) { mode = MODE_TEST; start_idx = 2; }
    }

    axz_options_t opts = axz_options_default();
    opts.threads = AXZ_THREADS_AUTO;
    bool to_stdout  = false;
    bool force      = false;
    bool remove_src = false;
    bool quiet      = false;
    bool auto_xform = false;
    size_t frame_bytes = AXZ_CLI_DEFAULT_FRAME_BYTES;
    const char *dict_path = NULL;
    const char *in_path   = NULL;
    const char *out_path  = NULL;

    for (int i = start_idx; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-d") == 0 || strcmp(a, "--decompress") == 0) {
            mode = MODE_DECOMPRESS;
        } else if (strcmp(a, "-t") == 0 || strcmp(a, "--test") == 0) {
            mode = MODE_TEST;
        } else if (strcmp(a, "-c") == 0 || strcmp(a, "--stdout") == 0) {
            to_stdout = true;
        } else if (strcmp(a, "-dc") == 0 || strcmp(a, "-cd") == 0) {
            mode = MODE_DECOMPRESS; to_stdout = true;
        } else if (strcmp(a, "-f") == 0 || strcmp(a, "--force") == 0) {
            force = true;
        } else if (strcmp(a, "--rm") == 0) {
            remove_src = true;
        } else if (strcmp(a, "-q") == 0 || strcmp(a, "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(a, "--no-dedup") == 0) {
            opts.dedup = false;
        } else if (strcmp(a, "--no-checksum") == 0) {
            opts.checksum = false;
        } else if (a[0] == '-' && a[1] >= '1' && a[1] <= '5' && a[2] == '\0') {
            parse_level(a + 1, &opts.level);
        } else if (strcmp(a, "--level") == 0 && i + 1 < argc) {
            if (!parse_level(argv[++i], &opts.level)) { fprintf(stderr, "axz: invalid level '%s'\n", argv[i]); return 1; }
        } else if ((strcmp(a, "-T") == 0 || strcmp(a, "--threads") == 0) && i + 1 < argc) {
            const char *v = argv[++i];
            opts.threads = (strcmp(v, "auto") == 0) ? AXZ_THREADS_AUTO : (uint32_t)strtoul(v, NULL, 10);
        } else if (strcmp(a, "-o") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(a, "--block-mb") == 0 && i + 1 < argc) {
            size_t mb = (size_t)strtoul(argv[++i], NULL, 10);
            if (mb < 1u) mb = 1u;
            if (mb > 256u) mb = 256u;
            frame_bytes = mb * 1024u * 1024u;
        } else if (strcmp(a, "--transform") == 0 && i + 1 < argc) {
            if (!parse_transform(argv[++i], &opts.transform, &auto_xform)) {
                fprintf(stderr, "axz: invalid transform '%s'\n", argv[i]); return 1;
            }
        } else if (strcmp(a, "--stride") == 0 && i + 1 < argc) {
            opts.transform_stride = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(a, "--dict") == 0 && i + 1 < argc) {
            dict_path = argv[++i];
        } else if (strcmp(a, "-") == 0) {
            in_path = "-";
        } else if (a[0] == '-') {
            fprintf(stderr, "axz: unknown option '%s'\n", a);
            return 1;
        } else if (!in_path) {
            in_path = a;
        } else if (!out_path && mode != MODE_TEST) {
            out_path = a;
        } else {
            fprintf(stderr, "axz: unexpected argument '%s'\n", a);
            return 1;
        }
    }

    bool use_stdin = (!in_path || strcmp(in_path, "-") == 0);
    if (use_stdin && stdin_is_tty()) {
        print_usage();
        return 1;
    }

    axz_dict_t dict;
    if (dict_path) {
        if (!load_dict_file(dict_path, &dict)) return 1;
        opts.dict = &dict;
    }

    FILE *fin = use_stdin ? stdin : fopen(in_path, "rb");
    if (!fin) {
        fprintf(stderr, "axz: cannot open '%s': %s\n", in_path, strerror(errno));
        return 1;
    }

    char auto_out[4096];
    FILE *fout = NULL;
    const char *out_label = "stdout";
    if (mode != MODE_TEST) {
        if (to_stdout || (use_stdin && !out_path)) {
            fout = stdout;
            out_label = "stdout";
        } else {
            if (!out_path) {
                if (mode == MODE_COMPRESS) {
                    snprintf(auto_out, sizeof(auto_out), "%s.axz", in_path);
                } else {
                    size_t nlen = strlen(in_path);
                    if (nlen > 4u && strcmp(in_path + nlen - 4u, ".axz") == 0 && nlen < sizeof(auto_out)) {
                        memcpy(auto_out, in_path, nlen - 4u);
                        auto_out[nlen - 4u] = '\0';
                    } else {
                        snprintf(auto_out, sizeof(auto_out), "%s.out", in_path);
                    }
                }
                out_path = auto_out;
            }
            if (!force && file_exists(out_path)) {
                fprintf(stderr, "axz: '%s' already exists (use -f to overwrite)\n", out_path);
                if (!use_stdin) fclose(fin);
                return 1;
            }
            fout = fopen(out_path, "wb");
            if (!fout) {
                fprintf(stderr, "axz: cannot write '%s': %s\n", out_path, strerror(errno));
                if (!use_stdin) fclose(fin);
                return 1;
            }
            out_label = out_path;
        }
    }

    const char *in_label = use_stdin ? "stdin" : in_path;
    int rc = 0;
    if (mode == MODE_COMPRESS) {
        rc = stream_compress(fin, fout, &opts, auto_xform, frame_bytes, quiet, in_label, out_label);
    } else {
        rc = stream_decompress(fin, fout, opts.threads, opts.dict, mode == MODE_TEST, quiet, in_label, out_label);
    }

    if (!use_stdin) fclose(fin);
    if (fout && fout != stdout) {
        if (fclose(fout) != 0) rc = 1;
        if (rc != 0) remove(out_path);
    }
    if (rc == 0 && remove_src && !use_stdin) {
        remove(in_path);
    }
    return rc;
}
