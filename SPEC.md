# AXZ Wire Format Specification (v1.0)

All multi-byte integer fields are **little-endian**. All frame formats are shared bit-for-bit between the C (`c/`) and Odin (`odin/axz/`) implementations.

---

## 1. AXZ Multi-Strip Archive Frame (`"AXZ1"`)

An AXZ frame is self-delimiting (`axz_frame_compressed_size`) so multiple frames can be concatenated directly for bounded-RAM streaming (pipes, stdin/stdout, `.tar.axz`).

### 1.1 Archive Header (48 bytes)

| Offset | Size | Field | Description |
|---:|---:|---|---|
| 0 | 4 | `magic` | `0x315A5841` (`"AXZ1"`) |
| 4 | 4 | `flags` | Bits `0..7`: header flags; bits `8..15`: `Transform` ID (`0..10`); bits `16..31`: reserved (`0`) |
| 8 | 8 | `raw_size` | Uncompressed payload length in bytes |
| 16 | 4 | `chunk_size` | Nominal chunk size (`262144` or `253952` when `HAS_DICT` is set; must be `1..262144`) |
| 20 | 4 | `chunk_count` | Number of chunks (`ceil(raw_size / chunk_size)`, or `0` if `raw_size == 0`) |
| 24 | 4 | `strip_count` | Number of interleaved strips (`1..64`) |
| 28 | 4 | `transform_stride` | Element stride for `Transform.SoA` (`0` otherwise) |
| 32 | 8 | `dict_id` | Static dictionary 64-bit ID (`0` if unused) |
| 40 | 8 | `user_meta` | Optional caller-defined 64-bit metadata tag |

Header flag bits (`flags & 0xFF`):
- Bit 0 (`0x01`): `HDR_FLAG_STRIDED`: chunks are interleaved across strips (`global_chunk = strip_idx + local_idx * strip_count`)
- Bit 1 (`0x02`): `HDR_FLAG_HAS_DICT`: external static dictionary required
- Bit 2 (`0x04`): `HDR_FLAG_HAS_META`: `user_meta` is populated
- Bit 3 (`0x08`): `HDR_FLAG_HAS_CHECKSUM`: header/directory and strip checksums are populated
- Bit 4 (`0x10`): `HDR_FLAG_PER_CHUNK_XFORM`: `Transform` is applied independently per chunk (enabling L2-hot parallel transform encode/decode with zero full-file scratch)

### 1.2 Strip Directory (`strip_count * 24` bytes, immediately following header)

Each 24-byte `Strip_Desc`:
- `strip_offset` (`u64`): byte offset from frame start to strip data
- `strip_size` (`u32`): byte length of strip (`local_entries + payloads`)
- `chunk_count` (`u32`): number of chunks owned by this strip
- `strip_crc` (`u32`): `checksum32(strip_bytes)` if `HAS_CHECKSUM`
- `hdr_dir_crc` (`u32`): in strip `0` only, `checksum32(header || strip_directory_with_hdr_dir_crc_zeroed)`

### 1.3 Strip Layout

Each strip starts with `chunk_count * 12` bytes of `Local_Entry` records:
- `payload_offset` (`u32`): offset from start of strip payload section (multiple chunks may share the same `payload_offset` via intra-strip deduplication)
- `comp_and_mode` (`u32`): bits `0..27` = compressed chunk byte length, bits `28..31` = `Chunk_Mode`
- `raw_size` (`u32`): uncompressed byte length of this chunk

Followed by the packed chunk payloads.

### 1.4 Frame Trailer

Every AXZ frame ends with `64` zero bytes (`AXZ_TAIL_PAD`) after the end of the last strip, allowing safe SIMD over-reads at stream end without per-byte bounds checks.

---

## 2. Chunk Modes

| Mode | Value | Description |
|---|---:|---|
| `RAW` | `1` | Uncompressed literal bytes (`comp_size == raw_size`) |
| `ZERO` | `2` | All-zero chunk (`comp_size == 0`) |
| `TURBO` | `5` | Planar raw-stream LZ (`min_match = 6`, 15-bit near / 23-bit far offsets) |
| `PEAK` | `7` | Full 32-byte Peak header + planar LZ + adaptive Nib4/5/6 & Rep0 streams |
| `PEAK_SMALL` | `8` | Compact 18-byte Peak header (all stream lengths `<= 65535`) |
| `PEAK_TINY` | `9` | Minimal 7-byte Peak header (all streams Raw, `ext_l`/`ext_m <= 255`) |

---

## 3. Peak Chunk Layout

### 3.1 Peak Headers

`PEAK` (32 bytes):
`u32 tok_raw_len, tok_comp_len, off_hi_comp, lit_raw_len, lit_comp_len, ext_l_len, ext_m_len; u8 tok_mode, off_hi_mode, lit_mode, flags;`

`PEAK_SMALL` (18 bytes): same fields with `u16` lengths.

`PEAK_TINY` (7 bytes): `u16 tok_raw_len, lit_raw_len; u8 ext_l_len, ext_m_len, flags;` (all stream modes implicitly `RAW`).

Peak `flags`:
- Bit 0: `COLD_EXT` (extension streams are sparse)
- Bit 1: `STATIC_DICT` (output history is prefixed with `dict.data[0..dict.len]`)
- Bit 2: `TOK_STATIC_LUT` (token Nib stream uses dictionary's static LUT, omitting inline LUT)
- Bit 3: `LIT_STATIC_LUT` (literal Nib stream uses dictionary's static LUT, omitting inline LUT)
- Bits `4..5`: `min_match` code (`0 => 6`, `1 => 4`, `2 => 5`, `3 => 8`)

### 3.2 Planar Streams (in order)

1. **Tokens** (`tok_comp_len` bytes, mode `RAW | NIB4 | NIB5 | NIB6`):
   Each token byte encodes `lit_code = tok >> 4` (`0..15`), `match_code = tok & 15` (`0..15`).
   Value `15` signals continuation bytes in `ext_l` / `ext_m` (sum of bytes until a byte `< 255`).
2. **Offsets**:
   - `RAW`: `tok_raw_len * 2` bytes of little-endian `u16` offsets.
   - `REP0`: `ceil(tok_raw_len / 8)` mask bytes (`bit == 1` means new `u16` offset, `0` repeats previous offset, initial `rep0 = 1`) followed by `off_hi_comp * 2` new `u16` offset bytes.
   - `NIB4 | NIB5 | NIB6`: `tok_raw_len` raw `off_lo` bytes followed by `off_hi_comp` Nib-coded `off_hi` bytes; zipped to `u16` (`lo | (hi << 8)`).
   - Offsets `< 0xFC00` (`64512`) are direct near offsets (`1..64511`). Offsets `>= 0xFC00` encode far offsets `(off16 & 0x03FF) | (ext_off_byte << 10)`.
3. **Literals** (`lit_comp_len` bytes, mode `RAW | NIB4 | NIB5 | NIB6`).
4. **Length extensions**: `ext_l` (`ext_l_len` bytes), `ext_m` (`ext_m_len` bytes).
5. **Far offset high bytes**: `ext_off` (remaining bytes to chunk end).

### 3.3 SIMD-Native Planar Entropy (`NIB4`, `NIB5`, `NIB6`)

For `n` symbols split into `sblocks = n / 64` superblocks and `tail = n % 64`:
- Optional inline LUT (`16` bytes for Nib4, `32` for Nib5, `64` for Nib6) unless static LUT flag is set.
- `u32 esc_len` (`escape_count + tail`).
- `sblocks * 32` bytes of low nibbles: in each 32-byte block, low nibbles (`b & 0xF`) are symbols `0..31` and high nibbles (`b >> 4`) are symbols `32..63`.
- Nib5 adds `sblocks * 8` bytes of bit-4 masks (`u64` per 64 symbols).
- Nib6 adds `sblocks * 8` bytes of bit-4 masks and `sblocks * 8` bytes of bit-5 masks.
- Escape symbol is the max code (`15`, `31`, or `63`); raw escaped bytes are stored consecutively, followed by `tail` raw tail bytes.

---

## 4. Micro-Packet Frame (`"AP"`)

Designed for 64 B – 248 KiB RPCs, telemetry messages, and KV entries:
- `u16 magic` = `0x5041` (`"AP"`)
- `u8 flags`: bit 0 = `HAS_DICT`, bits `1..4` = `Transform` (`0..10`), bit 5 = `HAS_CHECKSUM`
- `u8 mode`: `Chunk_Mode` (`RAW`, `ZERO`, `TURBO`, `PEAK`, `PEAK_SMALL`, `PEAK_TINY`)
- `u32 raw_size`
- Optional `u32 checksum32(header || payload)` immediately after header if `HAS_CHECKSUM`
- Optional `u64 dict_id` if `HAS_DICT`
- Chunk payload bytes (no 64-byte trailer required)

---

## 5. Portable Static Dictionary (`.axzdict`, `"AXZD"`)

32-byte header:
- `u32 magic` = `0x445A5841` (`"AXZD"`)
- `u32 version` = `1`
- `u64 id` = `checksum64(dict_data)` (non-zero)
- `u32 dict_len` (`<= 8192`)
- `u32 anchor_count` (`<= 2048`)
- `u32 flags` (bit 0 = `HAS_LUT`)
- `u32 checksum` (`checksum32` of entire file with `checksum` field zeroed)

Followed by `dict_len` dictionary bytes, `anchor_count * 8` bytes of `Dict_Anchor` (`u16 bucket, u16 pos, u8 tag, u8 pad[3]`), and optional 64-byte static decode LUT.

---

## 6. Deterministic Checksum (`checksum64` / `checksum32`)

4-way 256-bit (128 B/iter) multiply-xorshift-rotate accumulator with an architecture-independent 64-bit tail mixer. Scalar, AVX2, and AVX-512 backends in both C and Odin produce **bit-identical** `u64` and `u32` digests (`checksum32(x) = u32(h ^ (h >> 32))`).
