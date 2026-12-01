# AXZ

**Axiom's multi-core native lossless compression algorithm, with wire-compatible C11 and Odin implementations.**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

AXZ is a clean-room, Apache-2.0-licensed compression algorithm, library, and streaming CLI designed primarily for **games and real-time asset pipelines** (*"compress once, load thousands of times"* workloads like game paks, streaming textures/meshes/levels, rollback snapshots, and netcode micro-packets), where fast decompression and **parallel multi-core scaling** matter as much as compression ratio (as well as columnar/telemetry storage, RPCs, and build tooling).

---

## Highlights

- **Planar LZ + Pure-SIMD Entropy**: Separates tokens, offsets, literals, and length extensions into independent streams decoded in parallel with branchless SIMD (`Nib4` / `Nib5` / `Nib6` via `vpshufb` / `vpermb` + `vpexpandb`, and Kogge-Stone `Rep0` offset expansion).
- **Five Strictly Monotonic Levels (`1..5`)**: From raw-stream planar LZ (`-1`) through 16-bit hash chains (`-4`) up to a forward dynamic-programming optimal parser (`-5`). All emit standard AXZ chunks that share the same SIMD decoders.
- **Multi-Strip Parallel Archives**: Interleaved 256 KiB chunks across up to 64 strips with reusable persistent thread pools (`axz_ctx_t`), intra-strip chunk deduplication, and deterministic SIMD 64-bit checksums. Both compression and decompression scale across all cores.
- **Runtime SIMD Dispatch**: Single binary automatically dispatches **x86-64 AVX-512VBMI2**, **AVX2**, or portable **Scalar** via CPUID + XGETBV, with zero external dependencies.
- **11 Per-Chunk Reversible Pre-Filters**: `Planes_2/4/8`, `Delta_U16/32/64` (AVX2 Kogge-Stone prefix decode), `Float4_Xor`, `RGBA8` (Sub-Green + horizontal delta), `X86_Branch` (bijective `E8` CALL filter), and arbitrary-stride `SoA`, executed per chunk in L2-hot tiles with zero full-file scratch allocation.
- **Micro-Packets & 8 KiB Static Dictionaries (`.axzdict`)**: 8-byte header framing for 64 B – 248 KiB RPCs and KV payloads, paired with trainable L1d-hot static dictionaries with pre-hashed anchors and zero-header static LUTs.
- **Dual C11 & Native Odin Implementations**: 100% bit-for-bit wire-compatible across archives, micro-packets, transforms, checksums, and `.axzdict` files (verified by bi-directional interop tests).
- **Cross-Platform**: Linux, macOS, and **Windows** (MSVC `cl.exe`, CMake, Clang, MinGW, and native Odin `windows_amd64`).
- **Standalone Streaming CLI (`axz`)**: Unix-style CLI with bounded-RAM multi-frame stdin/stdout piping, auto-transform detection (ELF/PE), integrity verification, inspection, and dictionary training.

---

## Quick Start

### Linux / macOS

```bash
# Make (builds build/libaxz.a + build/axz CLI)
make
make test          # C unit + 2,000-case adversarial fuzz suite
make test-san      # ASan + UBSan verification
make test-odin     # Native Odin tests (requires odin)
make test-interop  # Bi-directional C <-> Odin 5-level wire verification
make bench         # In-memory benchmark suite

# Or CMake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Windows (MSVC / CMake / Odin)

```bat
:: From a Visual Studio x64 Developer Command Prompt:
build.bat

:: Or with CMake + Ninja / Visual Studio:
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure

:: Native Odin library tests on Windows:
odin test odin\axz -o:speed
```

---

## CLI Usage (`axz`)

```bash
# Compress (default: level 3, all CPU cores, checksums enabled)
axz archive.tar                  # -> archive.tar.axz
axz -1 fast.bin                  # Level 1 (fastest)
axz -5 release.tar               # Level 5 (highest ratio, full SIMD decode speed)
axz --transform float4xor data.f32
axz --transform auto app.bin     # Auto-enables x86 branch filter on ELF/PE binaries

# Decompress / verify / inspect
axz -d archive.tar.axz           # -> archive.tar
axz -t archive.tar.axz           # Verify checksums & full decode integrity
axz info archive.tar.axz         # Inspect frame headers, strips, transforms, dict ID

# Bounded-RAM multi-frame streaming pipes
tar cf - src/ | axz -3 > src.tar.axz
axz -dc src.tar.axz | tar xf -

# Train & use an 8 KiB static dictionary for small files / logs / RPCs
axz train-dict -o api.axzdict sample1.json sample2.json
axz --dict api.axzdict payload.json
axz -d --dict api.axzdict payload.json.axz
```

---

## C11 Library API

Include [`c/include/axz.h`](c/include/axz.h) and link `libaxz.a` (or `target_link_libraries(app PRIVATE axz::axz)` in CMake):

```c
#include "axz.h"

axz_ctx_t *ctx = axz_ctx_create(AXZ_THREADS_AUTO);

axz_options_t opts = axz_options_default();
opts.level   = 3; // 1..5 (default: 3)
opts.threads = AXZ_THREADS_AUTO;

size_t comp_size = 0;
axz_status_t st = axz_ctx_compress(ctx, src, src_len, comp, comp_cap, &comp_size, &opts);

size_t dec_size = 0;
st = axz_ctx_decompress(ctx, comp, comp_size, dec, raw_len, &dec_size, NULL, AXZ_THREADS_AUTO);

axz_ctx_destroy(ctx);
```

See [`examples/basic.c`](examples/basic.c) for archive + dictionary-assisted micro-packet usage.

---

## Native Odin Package

Drop [`odin/axz/`](odin/axz/) directly into your Odin project. It is pure native Odin with self-contained AVX2 SIMD helpers and runtime CPU detection:

```odin
import axz "path/to/odin/axz"

ctx, ok := axz.ctx_create(axz.THREADS_AUTO)
defer axz.ctx_destroy(ctx)

opts := axz.options_default()
opts.level   = 3 // 1..5 (default: 3)
opts.threads = axz.THREADS_AUTO

comp_len, st := axz.ctx_compress(ctx, src, comp, opts)
dec_len, dst := axz.ctx_decompress(ctx, comp[:comp_len], dec, nil, axz.THREADS_AUTO)
```

See [`examples/basic.odin`](examples/basic.odin).

---

## Compression Levels & Pre-Filters

| Level | Algorithm | Best For |
|---:|---|---|
| **`-1`** | Raw-stream planar LZ (`min_match=6`) | Real-time capture, scratch/IPC, max speed |
| **`-2`** | DoD-3 (128 KiB) + 1-step lazy + SIMD `Nib4/5/6` & `Rep0` | Fast general-purpose compression |
| **`-3`** *(default)* | DoD-6 (256 KiB) + 2-step lazy + interior inserts + `Nib/Rep0` | Balanced default for files, assets, logs |
| **`-4`** | 16-bit hash chain (depth 24) + cost-aware 2-step lazy | Tighter archives at moderate compression speed |
| **`-5`** | Forward DP optimal parser (depth 32, `min_match=4`, Nib-aware cost) | Shipping game paks & release assets (*compress once, load thousands of times*) |

| Transform | CLI Flag | Target Data |
|---|---|---|
| `None` | `none` | General text, JSON, source code |
| `Planes_2` / `Planes_4` / `Planes_8` | `planes2` / `planes4` / `planes8` | 16/32/64-bit numeric arrays (`f16`, `f32`, `f64`, integers) |
| `Delta_U16` / `Delta_U32` / `Delta_U64` | `delta16` / `delta32` / `delta64` | Sorted IDs, timestamps, PCM audio, index buffers |
| `Float4_Xor` | `float4xor` | Smooth `f32` waveforms, sensor streams, ML weights |
| `RGBA8` | `rgba8` | Uncompressed 8-bit RGBA textures & framebuffers |
| `X86_Branch` | `x86` (`auto` detects ELF/PE) | x86-64 executables and shared libraries |
| `SoA` | `soa --stride N` | Fixed-stride records / vertex buffers / columnar structs |

---

## How It Works

If you want to understand how AXZ works, or if you want to hack on the codec yourself, here is the full architecture from top to bottom. See [`SPEC.md`](SPEC.md) for the exact byte-level wire format.

```text
Input Buffer
  │
  ▼  1. Split into 256 KiB chunks, interleaved across up to 64 independent strips
        (global_chunk = strip_idx + local_idx * strip_count)
  │
  ▼  2. Per-chunk reversible pre-filter (runs in each worker's L2-hot tile buffer)
        Delta_U16/32/64 · Float4_Xor · RGBA8 · Planes_2/4/8 · X86_Branch · SoA
  │
  ▼  3. Planar LZ match finder (levels 1..5 emit the same fast-decode chunk format)
        Splits every chunk into 5 independent byte-aligned streams:
        [ Tokens ] [ Offsets ] [ Literals ] [ ext_l / ext_m ] [ ext_off ]
  │
  ▼  4. Pure-SIMD per-stream entropy coding (zero bit-level serial loops)
        Tokens / Literals / Off_Hi -> Raw | Nib4 | Nib5 | Nib6
        Offsets                    -> Raw | Rep0 (bitmask) | Split (lo + Nib hi)
  │
  ▼  5. Intra-strip chunk deduplication + 4-way SIMD 64-bit strip checksum
  │
  ▼  6. Self-delimiting "AXZ1" frame + 64-byte SIMD over-read trailer (AXZ_TAIL_PAD)
```

### 1. Planar Streams Instead of Interleaved Bitstreams

Classic LZ+entropy codecs (Deflate, Zstd) rely on bit-level Huffman or ANS state machines that carry serial data dependencies from symbol to symbol. AXZ avoids serial entropy decoding altogether by separating each 256 KiB chunk into five independent byte-aligned planes:

- **Tokens**: 1 byte per match: upper nibble = literal length (`0..14`, or `15` -> spill to `ext_l`), lower nibble = match length minus `min_match` (`0..14`, or `15` -> spill to `ext_m`).
- **Offsets**: 16-bit near offsets (`1..64511`); values `>= 0xFC00` signal a far 18-bit offset whose top byte lives in `ext_off`.
- **Literals**: raw literal bytes concatenated into one contiguous buffer.
- **`ext_l` / `ext_m`**: varint-style length spill bytes (`255` continues), touched only when a literal or match length exceeds 14.
- **`ext_off`**: extra high byte for far matches (`>= 64512` bytes back).

On decompression, AXZ expands the entire Token, Offset, and Literal planes in bulk using wide SIMD instructions **before** running the LZ copy loop. Because every frame ends with a 64-byte zero trailer (`AXZ_TAIL_PAD`), the decoder can issue unaligned 16/32-byte wild copies without per-byte bounds checks in the hot loop.

### 2. Pure-SIMD Entropy (`Nib4` / `Nib5` / `Nib6` & `Rep0`)

Instead of variable-length bit codes, each plane independently evaluates four fixed-width SIMD encodings (plus `Raw`) and keeps whichever is smallest. This is fixed-width packing, not Huffman or ANS, so it gives up ratio in exchange for decode speed:

- **`Nib4` / `Nib5` / `Nib6`** pack symbols in **64-symbol superblocks**:
  - The top **15** (`Nib4`), **31** (`Nib5`), or **63** (`Nib6`) most frequent byte values in the stream go into a small lookup table (`16`, `32`, or `64` bytes).
  - Each 64-symbol block stores **32 bytes of low nibbles** (`low = sym 0..31`, `high = sym 32..63`), plus **0, 1, or 2 `u64` high-bit masks** (bit 4 for `Nib5`, bits 4 & 5 for `Nib6`).
  - Any symbol outside the top-K emits the max code (`15`/`31`/`63`) as an escape and appends its raw byte to a separate escape stream.
  - **Decode is branchless SIMD**: one vector table lookup (`vpshufb` on AVX2, `vpermb` on AVX-512VBMI2) decodes 32–64 symbols at once, and escaped lanes are scattered in place via `vpexpandb` (AVX-512VBMI2) or mask-LUT expansion (AVX2).
- **`Rep0` Offset Coding** exploits repeated match distances (common in structs, JSON, tables, and columnar data):
  - A 1-bit-per-token mask records `1` when the offset changes and `0` when it repeats the previous offset.
  - Only changed `u16` offsets are stored; on decode, a branchless SIMD prefix fill broadcasts repeated offsets across whole vectors before the LZ loop runs.

### 3. How Levels `1..5` Work (Same Fast Decoder, Smarter Parsers)

All five levels target the exact same chunk decoders (`TURBO` for `-1`; `PEAK` / `PEAK_SMALL` / `PEAK_TINY` for `-2..-5`). Spending more time at encode never adds decoder complexity; on some inputs `-5` decodes faster than `-2` because higher ratios produce fewer tokens and fewer memory copies.

- **`-1`**: Single-probe hash table emitting raw planar streams (`TURBO`, `min_match=6`), skipping entropy search for maximum encode speed.
- **`-2` / `-3`**: **DoD-3 / DoD-6** (3-way / 6-way set-associative hash tables with 1-step / 2-step lazy matching and interior hash inserts) feeding full adaptive `Nib4/5/6` + `Rep0` Peak chunks. The associative buckets stay cache-friendly with zero linked-list pointer chasing.
- **`-4`**: 16-bit hash chain (up to 24 probes per position) with cost-aware 2-step lazy matching and incompressible miss-stride acceleration.
- **`-5`**: **Forward dynamic-programming (DP) optimal parser** (chain depth 32, `min_match=4`):
  1. Runs a quick entropy scan to build a **chunk-adaptive Nib literal cost table** (frequent bytes cost ~4–6 bits; escaped bytes cost ~12–14 bits).
  2. Walks forward across the chunk relaxing literal and match edges using exact bit-cost estimates for tokens, `Rep0` hits, near vs. far offsets, and `ext_m` spills, then backtracks the globally cheapest path.

### 4. Multi-Strip Parallelism, Deduplication & L2-Hot Pre-Filters

- **Strided Strips**: Chunks are assigned round-robin across `strip_count` strips (`1..64`). Every worker thread owns its own strip end-to-end (pre-filter → LZ → entropy → dedup → checksum) with zero cross-thread locks, using staggered cache-line-aligned scratch arenas inside `axz_ctx_t`.
- **Zero-Allocation Pre-Filters**: Transforms like `Delta_U32` (AVX2 Kogge-Stone prefix decode), `Float4_Xor`, `RGBA8` (Sub-Green + horizontal delta), `X86_Branch` (bijective `E8` CALL), and `SoA` run **per 256 KiB chunk** right inside each worker's L2-hot tile buffer rather than allocating a full-file copy.
- **Deduplication & Zero Elision**: All-zero chunks emit `ZERO` mode (0 payload bytes), and duplicate chunks within a strip point at the first copy's `payload_offset`.

### 5. Micro-Packets (`"AP"`) & 8 KiB Static Dictionaries (`.axzdict`)

- Payloads from 64 B to 248 KiB use an 8-byte `"AP"` micro-packet header (plus optional 4-byte checksum / 8-byte dict ID) instead of the 48-byte archive + strip directory + 64-byte trailer.
- `axz train-dict` builds an L1d-hot **≤8 KiB** dictionary file (`.axzdict`) containing three things:
  1. Up to 8 KiB of shared corpus bytes prepended as virtual history (`offset` can reach straight into the dictionary).
  2. Up to 2,048 **pre-hashed `Dict_Anchor` entries** so the encoder seeds its hash table in O(anchors) instead of re-hashing the dictionary on every packet.
  3. A **64-byte static Nib LUT** so tiny packets can use `Nib4/5/6` with `TOK_STATIC_LUT` / `LIT_STATIC_LUT` flags and **zero inline LUT overhead**.

### Want to Experiment?

- **Tweak a parser or prototype a new level**: Start in [`c/src/axz_codec.c`](c/src/axz_codec.c) (`axz_compress_chunk_peak`, `axz_compress_chunk_hc`, `axz_compress_chunk_dp`) and its mirror in [`odin/axz/axz.odin`](odin/axz/axz.odin).
- **Add a domain pre-filter**: Add a forward/inverse pair in [`c/src/axz_transforms.c`](c/src/axz_transforms.c) and [`odin/axz/transforms.odin`](odin/axz/transforms.odin).
- **A/B test Scalar vs. AVX2 vs. AVX-512VBMI2 on your CPU**: Call `axz_set_simd_override(AXZ_SIMD_SCALAR | AXZ_SIMD_AVX2 | AXZ_SIMD_AVX512)` in C (see [`c/src/axz_simd.c`](c/src/axz_simd.c)) or inspect how [`bench/bench_axz.c`](bench/bench_axz.c) sweeps backends.
- **Inspect frames & verify wire compatibility**: Run `axz info <file.axz>` to inspect headers/strips/transforms, and run `make test-interop` after any format or encoder tweak to verify C and Odin still produce and decode bit-identical streams.

---

## Repository Layout

```text
axz/
├── c/
│   ├── include/axz.h        # Public C11 API (static & shared/DLL exports)
│   ├── src/
│   │   ├── axz_internal.h   # Wire structs, portable atomics/intrinsics, scratch layout
│   │   ├── axz_simd.c       # Runtime CPUID/XGETBV dispatch, Scalar/AVX2/AVX-512VBMI2 kernels
│   │   ├── axz_transforms.c # 11 lossless pre-filters (AVX2 + scalar)
│   │   ├── axz_codec.c      # Levels 1..5 (raw LZ, DoD-3/6, hash chain, DP optimal), dict trainer
│   │   └── axz_archive.c    # Multi-strip archive, thread pool (POSIX + Win32), packets, FastCDC
│   └── cli/main.c           # Standalone streaming `axz` CLI (POSIX + Windows)
├── odin/axz/                # Native Odin implementation (100% wire-compatible)
│   ├── axz.odin             # Core codec (levels 1..5), archives, micro-packets, FastCDC
│   ├── simd_avx2.odin       # Self-contained upstream Odin AVX2 helpers + runtime detect
│   ├── transforms.odin      # All 11 lossless pre-filters (AVX2 + scalar)
│   ├── dict.odin            # Static dictionary trainer & .axzdict serializer
│   ├── threads.odin         # Persistent cross-platform worker pool & staggered scratch
│   └── axz_test.odin        # Native Odin unit & corruption tests
├── tests/                   # C unit/fuzz harness + bi-directional C <-> Odin interop runner
├── bench/                   # Reproducible C & Odin in-memory benchmark suites
├── examples/                # Minimal C and Odin usage examples
├── SPEC.md                  # Complete AXZ / AP / AXZD wire-format specification
├── CMakeLists.txt           # Cross-platform CMake build (Linux, macOS, Windows)
├── Makefile                 # POSIX Make build & install
├── build.sh / build.bat     # One-command build & test scripts (POSIX / Windows MSVC)
├── LICENSE                  # Apache License 2.0
└── NOTICE                   # Clean-room attribution notice
```

---

## Roadmap

- **ARM64 NEON SIMD backend** (`vqtbl1q_u8` / `vqtbl4q_u8` for `Nib4`/`Nib5`/`Nib6`, NEON `Rep0`, checksum, and pre-filters): ARM64 targets (Apple Silicon, Linux ARM64 / Graviton, consoles/mobile) currently build and run cleanly on the portable scalar fallback; a dedicated NEON backend is planned next to bring Apple Silicon & ARM64 decode to parity with the x86-64 AVX2 / AVX-512VBMI2 backends.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for clean-room details.
