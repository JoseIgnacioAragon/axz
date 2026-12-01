// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// AXZ: Standalone SIMD-native lossless compression codec for Odin.
// 100% wire-compatible with the C11 implementation (`c/include/axz.h`).

package axz

import "base:intrinsics"
import "core:mem"
import "core:simd"
import x86 "core:simd/x86"

VERSION_STRING :: "1.0.0"

LEVEL_MIN     :: 1
LEVEL_DEFAULT :: 3
LEVEL_MAX     :: 5

CHUNK_SIZE            :: u32(256 * 1024)
STATIC_DICT_SIZE      :: u32(8192)
STATIC_DICT_MAX_CHUNK :: CHUNK_SIZE - STATIC_DICT_SIZE
STATIC_DICT_ANCHORS   :: u32(2048)
MAX_STRIPS            :: u32(64)
TAIL_PAD              :: u32(64)
THREADS_AUTO          :: u32(0xFFFF_FFFF)

AXZ_MAGIC           :: u32(0x315A5841) // "AXZ1"
PACKET_MAGIC        :: u16(0x5041)     // "AP"
MIN_REMAIN          :: u32(16)
TURBO_MIN_MATCH     :: u32(6)
TURBO_HASH_BITS     :: 14
TURBO_HASH_SIZE     :: u32(1 << TURBO_HASH_BITS)
PEAK_NEAR_LIMIT     :: u32(0xFC00)
PEAK_HASH_BITS      :: 14
PEAK_HASH_SIZE      :: u32(1 << PEAK_HASH_BITS)
PEAK_POS_MASK       :: u32(0x3FFFF)
HC_HASH_BITS        :: 16
HC_HASH_SIZE        :: u32(1 << HC_HASH_BITS)

MASK4 :: u64(0x0000_0000_FFFF_FFFF)
MASK5 :: u64(0x0000_00FF_FFFF_FFFF)
MASK6 :: u64(0x0000_FFFF_FFFF_FFFF)
MASK8 :: u64(0xFFFF_FFFF_FFFF_FFFF)

HDR_FLAG_STRIDED         :: u32(1 << 0)
HDR_FLAG_HAS_DICT        :: u32(1 << 1)
HDR_FLAG_HAS_META        :: u32(1 << 2)
HDR_FLAG_HAS_CHECKSUM    :: u32(1 << 3)
HDR_FLAG_PER_CHUNK_XFORM :: u32(1 << 4)

PKT_FLAG_HAS_DICT     :: u8(1 << 0)
PKT_FLAG_HAS_CHECKSUM :: u8(1 << 5)

PEAK_FLAG_COLD_EXT       :: u8(1 << 0)
PEAK_FLAG_STATIC_DICT    :: u8(1 << 1)
PEAK_FLAG_TOK_STATIC_LUT :: u8(1 << 2)
PEAK_FLAG_LIT_STATIC_LUT :: u8(1 << 3)
PEAK_MIN_MATCH_SHIFT     :: u8(4)
PEAK_MIN_MATCH_MASK      :: u8(0x30)

Status :: enum i32 {
	Ok            = 0,
	Invalid_Arg   = -1,
	Dst_Too_Small = -2,
	Corrupt       = -3,
	Checksum      = -4,
	Dict_Mismatch = -5,
	Unsupported   = -6,
	OOM           = -7,
}

Chunk_Mode :: enum u8 {
	Raw        = 1,
	Zero       = 2,
	Turbo      = 5,
	Peak       = 7,
	Peak_Small = 8,
	Peak_Tiny  = 9,
}

Stream_Mode :: enum u8 {
	Raw  = 0,
	Nib4 = 1,
	Nib5 = 2,
	Nib6 = 3,
	Rep0 = 4,
}

Static_LUT :: struct {
	decode_lut:  [64]u8,
	encode_map4: [256]u8,
	encode_map5: [256]u8,
	encode_map6: [256]u8,
}

Dict_Anchor :: struct {
	bucket: u16,
	pos:    u16,
	tag:    u8,
	pad:    [3]u8,
}
#assert(size_of(Dict_Anchor) == 8)

Dict :: struct {
	id:           u64,
	len:          u32,
	anchor_count: u32,
	has_lut:      bool,
	data:         [STATIC_DICT_SIZE]u8,
	anchors:      [STATIC_DICT_ANCHORS]Dict_Anchor,
	lut:          Static_LUT,
}

Options :: struct {
	level:            int, // 1..5 (0 = LEVEL_DEFAULT = 3)
	transform:        Transform,
	transform_stride: u32,
	threads:          u32,
	dedup:            bool,
	checksum:         bool,
	user_meta:        u64,
	dict:             ^Dict,
}

OPTIONS_DEFAULT :: Options {
	level    = LEVEL_DEFAULT,
	threads  = 1,
	dedup    = true,
	checksum = true,
}

options_default :: proc() -> Options {
	return OPTIONS_DEFAULT
}

Info :: struct {
	raw_size:            u64,
	chunk_size:          u32,
	chunk_count:         u32,
	strip_count:         u32,
	transform:           Transform,
	transform_stride:    u32,
	dict_id:             u64,
	user_meta:           u64,
	has_checksum:        bool,
	per_chunk_transform: bool,
}

Wire_Header :: struct {
	magic:            u32,
	flags:            u32,
	raw_size:         u64,
	chunk_size:       u32,
	chunk_count:      u32,
	strip_count:      u32,
	transform_stride: u32,
	dict_id:          u64,
	user_meta:        u64,
}
#assert(size_of(Wire_Header) == 48)

Strip_Desc :: struct {
	strip_offset: u64,
	strip_size:   u32,
	chunk_count:  u32,
	strip_crc:    u32,
	hdr_dir_crc:  u32,
}
#assert(size_of(Strip_Desc) == 24)

Local_Entry :: struct {
	payload_offset: u32,
	comp_and_mode:  u32,
	raw_size:       u32,
}
#assert(size_of(Local_Entry) == 12)

Packet_Header :: struct #packed {
	magic:    u16,
	flags:    u8,
	mode:     u8,
	raw_size: u32,
}
#assert(size_of(Packet_Header) == 8)

Peak_Header :: struct {
	tok_raw_len:  u32,
	tok_comp_len: u32,
	off_hi_comp:  u32,
	lit_raw_len:  u32,
	lit_comp_len: u32,
	ext_l_len:    u32,
	ext_m_len:    u32,
	tok_mode:     u8,
	off_hi_mode:  u8,
	lit_mode:     u8,
	flags:        u8,
}
#assert(size_of(Peak_Header) == 32)

Peak_Small_Header :: struct #packed {
	tok_raw_len:  u16,
	tok_comp_len: u16,
	off_hi_comp:  u16,
	lit_raw_len:  u16,
	lit_comp_len: u16,
	ext_l_len:    u16,
	ext_m_len:    u16,
	tok_mode:     u8,
	off_hi_mode:  u8,
	lit_mode:     u8,
	flags:        u8,
}
#assert(size_of(Peak_Small_Header) == 18)

Peak_Tiny_Header :: struct #packed {
	tok_raw_len: u16,
	lit_raw_len: u16,
	ext_l_len:   u8,
	ext_m_len:   u8,
	flags:       u8,
}
#assert(size_of(Peak_Tiny_Header) == 7)

Turbo_Header :: struct {
	tokens_len:   u32,
	offsets_len:  u32,
	literals_len: u32,
	ext_l_len:    u32,
	ext_m_len:    u32,
}
#assert(size_of(Turbo_Header) == 20)

// ---------------------------------------------------------------------------
// Low-Level Unaligned & SIMD Helpers
// ---------------------------------------------------------------------------

load_u16 :: #force_inline proc(p: [^]u8) -> u16 { return intrinsics.unaligned_load(cast(^u16)p) }
store_u16 :: #force_inline proc(p: [^]u8, v: u16) { intrinsics.unaligned_store(cast(^u16)p, v) }
load_u32 :: #force_inline proc(p: [^]u8) -> u32 { return intrinsics.unaligned_load(cast(^u32)p) }
store_u32 :: #force_inline proc(p: [^]u8, v: u32) { intrinsics.unaligned_store(cast(^u32)p, v) }
load_u64 :: #force_inline proc(p: [^]u8) -> u64 { return intrinsics.unaligned_load(cast(^u64)p) }
store_u64 :: #force_inline proc(p: [^]u8, v: u64) { intrinsics.unaligned_store(cast(^u64)p, v) }
load_u8x16 :: #force_inline proc(p: [^]u8) -> simd.u8x16 { return intrinsics.unaligned_load(cast(^simd.u8x16)p) }
store_u8x16 :: #force_inline proc(p: [^]u8, v: simd.u8x16) { intrinsics.unaligned_store(cast(^simd.u8x16)p, v) }

when ODIN_ARCH == .amd64 {
	@(enable_target_feature = "avx")
	load_u8x32 :: #force_inline proc(p: [^]u8) -> simd.u8x32 {
		return intrinsics.unaligned_load(cast(^simd.u8x32)p)
	}
	@(enable_target_feature = "avx")
	store_u8x32 :: #force_inline proc(p: [^]u8, v: simd.u8x32) {
		intrinsics.unaligned_store(cast(^simd.u8x32)p, v)
	}
}

// ---------------------------------------------------------------------------
// Deterministic Portable 128 B/iter Checksum (Bit-Identical to C Scalar & AVX2)
// ---------------------------------------------------------------------------

@(private = "file")
tail_hash64 :: proc(data: [^]u8, length: int) -> u64 {
	c0: u64 = 0xCBF2_9CE4_8422_2325
	c1: u64 = 0x9E37_79B9_7F4A_7C15
	c2: u64 = 0x517C_C1B7_2722_0A95
	c3: u64 = 0x2545_F491_4F6C_DD1D
	i := 0
	for i + 32 <= length {
		c0 = (c0 ~ load_u64(data[i:]))      * 0x9E37_79B9_7F4A_7C15
		c1 = (c1 ~ load_u64(data[i + 8:]))  * 0xBF58_476D_1CE4_E5B9
		c2 = (c2 ~ load_u64(data[i + 16:])) * 0x94D0_49BB_1331_11EB
		c3 = (c3 ~ load_u64(data[i + 24:])) * 0xFF51_AFD7_ED55_8CCD
		i += 32
	}
	for i + 8 <= length {
		c0 = (c0 ~ load_u64(data[i:])) * 0x9E37_79B9_7F4A_7C15
		c0 ~= c0 >> 29
		i += 8
	}
	for i < length {
		c0 = (c0 ~ u64(data[i])) * 0x0000_0100_0000_01B3
		i += 1
	}
	h := (c0 ~ (c1 << 17) ~ (c1 >> 15)) * 0xFF51_AFD7_ED55_8CCD
	h ~= (c2 ~ (c3 << 31) ~ (c3 >> 13))
	h ~= h >> 33
	h *= 0xC4CE_B9FE_1A85_EC53
	h ~= h >> 33
	return h
}

@(private = "file")
checksum_finalize :: #force_inline proc(a0, a1, a2, a3: [4]u64, tail_ptr: [^]u8, tail_len, total_len: int) -> u64 {
	h := u64(total_len) * 0x9E37_79B9_7F4A_7C15
	#unroll for k in 0 ..< 4 {
		h ~= (a0[k] * 0xBF58_476D_1CE4_E5B9) ~ (a1[k] * 0x94D0_49BB_1331_11EB)
		h = (h ~ (h >> 31)) * 0xFF51_AFD7_ED55_8CCD
		h ~= (a2[k] * 0xC4CE_B9FE_1A85_EC53) ~ (a3[k] * 0x517C_C1B7_2722_0A95)
		h = (h ~ (h >> 29)) * 0x9E37_79B9_7F4A_7C15
	}
	if tail_len > 0 {
		h ~= tail_hash64(tail_ptr, tail_len)
	}
	h ~= h >> 33
	h *= 0xFF51_AFD7_ED55_8CCD
	h ~= h >> 33
	h *= 0xC4CE_B9FE_1A85_EC53
	h ~= h >> 33
	return h
}

checksum64_scalar :: proc(data: []u8) -> u64 {
	length := len(data)
	sp := raw_data(data)
	if length < 128 { return tail_hash64(sp, length) }
	a0 := [4]u64{0xCBF2_9CE4_8422_2325, 0x94D0_49BB_1331_11EB, 0xBF58_476D_1CE4_E5B9, 0x9E37_79B9_7F4A_7C15}
	a1 := [4]u64{0xC4CE_B9FE_1A85_EC53, 0xFF51_AFD7_ED55_8CCD, 0x2545_F491_4F6C_DD1D, 0x517C_C1B7_2722_0A95}
	a2 := [4]u64{0x8EBC_6AF0_9C88_C6E3, 0xE703_7ED1_A0B4_28DB, 0xA076_1D64_78BD_642F, 0xD6E8_FEB8_6659_FD93}
	a3 := [4]u64{0x27D4_EB2F_1656_67C5, 0x9FB2_1C65_1E98_DF25, 0x1D8E_4E27_C47D_124F, 0x5899_65CC_7537_4CC3}
	prime :: u64(0x9E37_79B1)

	rot :: #force_inline proc(a: ^[4]u64) {
		lo0, hi0 := a[0], a[1]
		a[0] = (lo0 >> 32) | ((hi0 & 0xFFFF_FFFF) << 32)
		a[1] = (hi0 >> 32) | ((lo0 & 0xFFFF_FFFF) << 32)
		lo1, hi1 := a[2], a[3]
		a[2] = (lo1 >> 32) | ((hi1 & 0xFFFF_FFFF) << 32)
		a[3] = (hi1 >> 32) | ((lo1 & 0xFFFF_FFFF) << 32)
	}

	i := 0
	for i + 128 <= length {
		v0, v1, v2, v3: [4]u64
		#unroll for k in 0 ..< 4 {
			v0[k] = load_u64(sp[i + k * 8:])
			v1[k] = load_u64(sp[i + 32 + k * 8:])
			v2[k] = load_u64(sp[i + 64 + k * 8:])
			v3[k] = load_u64(sp[i + 96 + k * 8:])
		}
		rot(&a0); rot(&a1); rot(&a2); rot(&a3)
		#unroll for k in 0 ..< 4 {
			m0 := u64(u32(v0[k] ~ (v0[k] >> 32))) * prime
			m1 := u64(u32(v1[k] ~ (v1[k] >> 32))) * prime
			m2 := u64(u32(v2[k] ~ (v2[k] >> 32))) * prime
			m3 := u64(u32(v3[k] ~ (v3[k] >> 32))) * prime
			a0[k] += m0 ~ v1[k]
			a1[k] += m1 ~ v2[k]
			a2[k] += m2 ~ v3[k]
			a3[k] += m3 ~ v0[k]
		}
		i += 128
	}
	return checksum_finalize(a0, a1, a2, a3, sp[i:], length - i, length)
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2")
	checksum64_avx2 :: #force_no_inline proc(data: [^]u8, length: int) -> u64 {
		if length < 128 { return tail_hash64(data, length) }
		acc0 := x86._mm256_set_epi64x(
			transmute(i64)u64(0x9E37_79B9_7F4A_7C15), transmute(i64)u64(0xBF58_476D_1CE4_E5B9),
			transmute(i64)u64(0x94D0_49BB_1331_11EB), transmute(i64)u64(0xCBF2_9CE4_8422_2325),
		)
		acc1 := x86._mm256_set_epi64x(
			transmute(i64)u64(0x517C_C1B7_2722_0A95), transmute(i64)u64(0x2545_F491_4F6C_DD1D),
			transmute(i64)u64(0xFF51_AFD7_ED55_8CCD), transmute(i64)u64(0xC4CE_B9FE_1A85_EC53),
		)
		acc2 := x86._mm256_set_epi64x(
			transmute(i64)u64(0xD6E8_FEB8_6659_FD93), transmute(i64)u64(0xA076_1D64_78BD_642F),
			transmute(i64)u64(0xE703_7ED1_A0B4_28DB), transmute(i64)u64(0x8EBC_6AF0_9C88_C6E3),
		)
		acc3 := x86._mm256_set_epi64x(
			transmute(i64)u64(0x5899_65CC_7537_4CC3), transmute(i64)u64(0x1D8E_4E27_C47D_124F),
			transmute(i64)u64(0x9FB2_1C65_1E98_DF25), transmute(i64)u64(0x27D4_EB2F_1656_67C5),
		)
		prime := x86._mm256_set1_epi32(transmute(i32)u32(0x9E37_79B1))
		i := 0
		for i + 128 <= length {
			v0 := transmute(x86.__m256i)load_u8x32(data[i:])
			v1 := transmute(x86.__m256i)load_u8x32(data[i + 32:])
			v2 := transmute(x86.__m256i)load_u8x32(data[i + 64:])
			v3 := transmute(x86.__m256i)load_u8x32(data[i + 96:])

			m0 := avx2_mul_epu32(avx2_xor_si256(v0, avx2_srli_epi64(v0, 32)), prime)
			m1 := avx2_mul_epu32(avx2_xor_si256(v1, avx2_srli_epi64(v1, 32)), prime)
			m2 := avx2_mul_epu32(avx2_xor_si256(v2, avx2_srli_epi64(v2, 32)), prime)
			m3 := avx2_mul_epu32(avx2_xor_si256(v3, avx2_srli_epi64(v3, 32)), prime)

			acc0 = avx2_add_epi64(avx2_shuffle_epi32(acc0, 0x39), avx2_xor_si256(m0, v1))
			acc1 = avx2_add_epi64(avx2_shuffle_epi32(acc1, 0x39), avx2_xor_si256(m1, v2))
			acc2 = avx2_add_epi64(avx2_shuffle_epi32(acc2, 0x39), avx2_xor_si256(m2, v3))
			acc3 = avx2_add_epi64(avx2_shuffle_epi32(acc3, 0x39), avx2_xor_si256(m3, v0))
			i += 128
		}
		return checksum_finalize(
			transmute([4]u64)acc0, transmute([4]u64)acc1,
			transmute([4]u64)acc2, transmute([4]u64)acc3,
			data[i:], length - i, length,
		)
	}
}

checksum64 :: proc(data: []u8) -> u64 {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			return checksum64_avx2(raw_data(data), len(data))
		}
	}
	return checksum64_scalar(data)
}

checksum32 :: proc(data: []u8) -> u32 {
	h := checksum64(data)
	return u32(h ~ (h >> 32))
}

@(private = "file")
header_dir_checksum :: proc(src_ptr: [^]u8, sc: u32) -> u32 {
	if intrinsics.expect(sc == 1, true) {
		return checksum32(src_ptr[:size_of(Wire_Header) + 20])
	}
	buf: [size_of(Wire_Header) + int(MAX_STRIPS) * size_of(Strip_Desc)]u8 = ---
	total := size_of(Wire_Header) + int(sc) * size_of(Strip_Desc)
	mem.copy(&buf[0], src_ptr, total)
	store_u32(&buf[size_of(Wire_Header) + 20], 0)
	return checksum32(buf[:total])
}

// ---------------------------------------------------------------------------
// SIMD Zero-Scan, Zero-Fill, Match Count, Overlap Copy, Tables
// ---------------------------------------------------------------------------

@(private = "file", rodata)
OVERLAP_SHUF_MASK := [16]simd.u8x16{
	{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
	{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
	{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
	{0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0},
	{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3},
	{0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0},
	{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3},
	{0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, 0, 1},
	{0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 1, 2, 3, 4, 5, 6},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 0, 1},
	{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0},
}

@(private = "file", rodata)
OVERLAP_STEP := [16]uintptr{
	16, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15,
}

@(private = "file")
make_expand_shuf :: proc "contextless" (base_idx: u64) -> (tbl: [256]u64) {
	for m in 0 ..< 256 {
		w: u64 = 0
		idx := base_idx
		for b in 0 ..< 8 {
			val: u64 = 0x80
			if (m & (1 << u32(b))) != 0 { val = idx; idx += 1 }
			w |= val << u32(b * 8)
		}
		tbl[m] = w
	}
	return tbl
}

@(private = "file")
make_popcnt8 :: proc "contextless" () -> (tbl: [256]u8) {
	for m in 0 ..< 256 { tbl[m] = u8(intrinsics.count_ones(u8(m))) }
	return tbl
}

@(private = "file")
make_rep0_exp16 :: proc "contextless" () -> (tbl: [256][16]u8) {
	for m in 0 ..< 256 {
		pos := u8(0)
		for k in 0 ..< 8 {
			if ((m >> u32(k)) & 1) != 0 {
				tbl[m][k * 2] = pos
				tbl[m][k * 2 + 1] = pos + 1
				pos += 2
			} else {
				tbl[m][k * 2] = 0x80
				tbl[m][k * 2 + 1] = 0x80
			}
		}
	}
	return tbl
}

@(private = "file") EXPAND_SHUF_LO: [256]u64
@(private = "file") EXPAND_SHUF_HI: [256]u64
@(private = "file") POPCNT8:        [256]u8
@(private = "file") REP0_EXP16_LUT: [256][16]u8
@(private = "file") CDC_GEAR_TABLE: [256]u64

@(private = "file", init)
init_lookup_tables :: proc "contextless" () {
	EXPAND_SHUF_LO = make_expand_shuf(0)
	EXPAND_SHUF_HI = make_expand_shuf(8)
	POPCNT8        = make_popcnt8()
	REP0_EXP16_LUT = make_rep0_exp16()
	CDC_GEAR_TABLE = make_cdc_gear_table()
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2")
	is_all_zero_avx2 :: proc(data: [^]u8, length: u32) -> bool {
		i: u32 = 0
		if length >= 32 {
			v0 := transmute(x86.__m256i)load_u8x32(data)
			if x86._mm256_testz_si256(v0, v0) == 0 { return false }
			i = 32
		}
		a0, a1, a2, a3: simd.u8x32
		for i + 128 <= length {
			a0 = simd.bit_or(a0, load_u8x32(data[i:]))
			a1 = simd.bit_or(a1, load_u8x32(data[i + 32:]))
			a2 = simd.bit_or(a2, load_u8x32(data[i + 64:]))
			a3 = simd.bit_or(a3, load_u8x32(data[i + 96:]))
			i += 128
		}
		acc := simd.bit_or(simd.bit_or(a0, a1), simd.bit_or(a2, a3))
		for i + 32 <= length {
			acc = simd.bit_or(acc, load_u8x32(data[i:]))
			i += 32
		}
		acci := transmute(x86.__m256i)acc
		if x86._mm256_testz_si256(acci, acci) == 0 { return false }
		for i < length {
			if data[i] != 0 { return false }
			i += 1
		}
		return true
	}

	@(private = "file", enable_target_feature = "avx,avx2")
	zero_mem_avx2 :: proc(dst: [^]u8, length: u32) {
		z: simd.u8x32
		i: u32 = 0
		for i + 128 <= length {
			store_u8x32(dst[i:], z); store_u8x32(dst[i + 32:], z)
			store_u8x32(dst[i + 64:], z); store_u8x32(dst[i + 96:], z)
			i += 128
		}
		for i + 32 <= length { store_u8x32(dst[i:], z); i += 32 }
		for i < length { dst[i] = 0; i += 1 }
	}

	@(private = "file", enable_target_feature = "avx,avx2")
	count_match_avx2 :: #force_no_inline proc(a, b: [^]u8, start_m, max_len: u32) -> u32 {
		m := start_m
		for m + 32 <= max_len {
			va := load_u8x32(a[m:])
			vb := load_u8x32(b[m:])
			eq := u32(avx2_movemask_epi8(transmute(x86.__m256i)simd.lanes_eq(va, vb)))
			diff := ~eq
			if diff != 0 { return m + intrinsics.count_trailing_zeros(diff) }
			m += 32
		}
		for m + 8 <= max_len {
			diff := load_u64(a[m:]) ~ load_u64(b[m:])
			if diff != 0 { return m + u32(intrinsics.count_trailing_zeros(diff) >> 3) }
			m += 8
		}
		for m < max_len && a[m] == b[m] { m += 1 }
		return m
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	zip_off16_avx2 :: #force_no_inline proc(off_lo, off_hi, dst16: [^]u8, n: u32) {
		i: uintptr = 0
		nn := uintptr(n)
		for i + 32 <= nn {
			lo := transmute(x86.__m256i)load_u8x32(off_lo[i:])
			hi := transmute(x86.__m256i)load_u8x32(off_hi[i:])
			u_lo := avx2_unpacklo_epi8(lo, hi)
			u_hi := avx2_unpackhi_epi8(lo, hi)
			store_u8x32(dst16[i * 2:],      transmute(simd.u8x32)avx2_permute2x128_si256(u_lo, u_hi, 0x20))
			store_u8x32(dst16[i * 2 + 32:], transmute(simd.u8x32)avx2_permute2x128_si256(u_lo, u_hi, 0x31))
			i += 32
		}
		for i < nn {
			dst16[i * 2] = off_lo[i]
			dst16[i * 2 + 1] = off_hi[i]
			i += 1
		}
	}
}

@(private = "file")
is_all_zero :: proc(data: [^]u8, length: u32) -> bool {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 { return is_all_zero_avx2(data, length) }
	}
	i: u32 = 0
	for i + 8 <= length {
		if load_u64(data[i:]) != 0 { return false }
		i += 8
	}
	for i < length { if data[i] != 0 { return false }; i += 1 }
	return true
}

@(private = "file")
zero_mem :: #force_inline proc(dst: [^]u8, length: u32) {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 { zero_mem_avx2(dst, length); return }
	}
	mem.zero(dst, int(length))
}

@(private = "file")
count_match :: #force_inline proc(a, b: [^]u8, max_len: u32) -> u32 {
	m: u32 = 4
	if m + 8 <= max_len {
		diff := load_u64(a[4:]) ~ load_u64(b[4:])
		if diff != 0 { return 4 + u32(intrinsics.count_trailing_zeros(diff) >> 3) }
		m = 12
	}
	when ODIN_ARCH == .amd64 {
		if m + 32 <= max_len && g_has_avx2 {
			return count_match_avx2(a, b, m, max_len)
		}
	}
	for m + 8 <= max_len {
		diff := load_u64(a[m:]) ~ load_u64(b[m:])
		if diff != 0 { return m + u32(intrinsics.count_trailing_zeros(diff) >> 3) }
		m += 8
	}
	for m < max_len && a[m] == b[m] { m += 1 }
	return m
}

zip_off16 :: proc(off_lo, off_hi, dst16: [^]u8, n: u32) {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 { zip_off16_avx2(off_lo, off_hi, dst16, n); return }
	}
	for i: u32 = 0; i < n; i += 1 {
		dst16[i * 2] = off_lo[i]
		dst16[i * 2 + 1] = off_hi[i]
	}
}

// ---------------------------------------------------------------------------
// Nib4 / Nib5 / Nib6 Encoders & Decoders + Rep0
// ---------------------------------------------------------------------------

@(private = "file")
peak_top63 :: proc(src: [^]u8, n: u32, top_syms: ^[63]u8) -> (h15, h31, h63: u32) {
	f: [4][272]u32
	i: u32 = 0
	for i + 4 <= n {
		f[0][src[i]] += 1; f[1][src[i + 1]] += 1; f[2][src[i + 2]] += 1; f[3][src[i + 3]] += 1
		i += 4
	}
	for i < n { f[0][src[i]] += 1; i += 1 }
	freqs: [256]u32 = ---
	for s in 0 ..< 256 { freqs[s] = f[0][s] + f[1][s] + f[2][s] + f[3][s] }
	used: [256]bool
	for k in 0 ..< 63 {
		best_s := 0; best_c: u32 = 0
		for s in 0 ..< 256 {
			if !used[s] && freqs[s] > best_c { best_c = freqs[s]; best_s = s }
		}
		used[best_s] = true
		top_syms[k] = u8(best_s)
		if k < 15 { h15 += best_c }
		if k < 31 { h31 += best_c }
		h63 += best_c
	}
	return
}

@(private = "file")
nib4_encode_body :: proc(src: [^]u8, n: u32, map_tbl: ^[256]u8, dst, esc_scratch: [^]u8) -> u32 {
	sblocks := n >> 6
	nib_p := dst[4:]
	esc_p := esc_scratch
	for b: u32 = 0; b < sblocks; b += 1 {
		base := src[b << 6:]
		c_lo, c_hi: [32]u8 = ---, ---
		for k: u32 = 0; k < 32; k += 1 {
			v := base[k]; c := map_tbl[v]; c_lo[k] = c
			esc_p[0] = v; esc_p = esc_p[1 if c == 15 else 0:]
		}
		for k: u32 = 0; k < 32; k += 1 {
			v := base[32 + k]; c := map_tbl[v]; c_hi[k] = c
			esc_p[0] = v; esc_p = esc_p[1 if c == 15 else 0:]
		}
		for k: u32 = 0; k < 32; k += 1 { nib_p[k] = c_lo[k] | (c_hi[k] << 4) }
		nib_p = nib_p[32:]
	}
	tail := n & 63
	if tail > 0 { mem.copy(esc_p, src[sblocks << 6:], int(tail)); esc_p = esc_p[tail:] }
	esc_len := u32(uintptr(esc_p) - uintptr(esc_scratch))
	store_u32(dst, esc_len)
	if esc_len > 0 { mem.copy(nib_p, esc_scratch, int(esc_len)) }
	return 4 + sblocks * 32 + esc_len
}

@(private = "file")
nib5_encode_body :: proc(src: [^]u8, n: u32, map_tbl: ^[256]u8, dst, esc_scratch: [^]u8) -> u32 {
	sblocks := n >> 6
	nib_p := dst[4:]
	hib_p := nib_p[sblocks * 32:]
	esc_p := esc_scratch
	for b: u32 = 0; b < sblocks; b += 1 {
		base := src[b << 6:]
		c_lo, c_hi: [32]u8 = ---, ---
		hi0, hi1: u32 = 0, 0
		for k: u32 = 0; k < 32; k += 1 {
			v := base[k]; c := map_tbl[v]; c_lo[k] = c & 0x0F; hi0 |= u32(c >> 4) << k
			esc_p[0] = v; esc_p = esc_p[1 if c == 31 else 0:]
		}
		for k: u32 = 0; k < 32; k += 1 {
			v := base[32 + k]; c := map_tbl[v]; c_hi[k] = c & 0x0F; hi1 |= u32(c >> 4) << k
			esc_p[0] = v; esc_p = esc_p[1 if c == 31 else 0:]
		}
		for k: u32 = 0; k < 32; k += 1 { nib_p[k] = c_lo[k] | (c_hi[k] << 4) }
		store_u64(hib_p, u64(hi0) | (u64(hi1) << 32))
		nib_p = nib_p[32:]; hib_p = hib_p[8:]
	}
	tail := n & 63
	if tail > 0 { mem.copy(esc_p, src[sblocks << 6:], int(tail)); esc_p = esc_p[tail:] }
	esc_len := u32(uintptr(esc_p) - uintptr(esc_scratch))
	store_u32(dst, esc_len)
	if esc_len > 0 { mem.copy(hib_p, esc_scratch, int(esc_len)) }
	return 4 + sblocks * 40 + esc_len
}

@(private = "file")
nib6_encode_body :: proc(src: [^]u8, n: u32, map_tbl: ^[256]u8, dst, esc_scratch: [^]u8) -> u32 {
	sblocks := n >> 6
	nib_p := dst[4:]
	b4_p := nib_p[sblocks * 32:]
	b5_p := b4_p[sblocks * 8:]
	esc_p := esc_scratch
	for b: u32 = 0; b < sblocks; b += 1 {
		base := src[b << 6:]
		c_lo, c_hi: [32]u8 = ---, ---
		b4_0, b4_1, b5_0, b5_1: u32 = 0, 0, 0, 0
		for k: u32 = 0; k < 32; k += 1 {
			v := base[k]; c := map_tbl[v]; c_lo[k] = c & 0x0F
			b4_0 |= u32((c >> 4) & 1) << k; b5_0 |= u32((c >> 5) & 1) << k
			esc_p[0] = v; esc_p = esc_p[1 if c == 63 else 0:]
		}
		for k: u32 = 0; k < 32; k += 1 {
			v := base[32 + k]; c := map_tbl[v]; c_hi[k] = c & 0x0F
			b4_1 |= u32((c >> 4) & 1) << k; b5_1 |= u32((c >> 5) & 1) << k
			esc_p[0] = v; esc_p = esc_p[1 if c == 63 else 0:]
		}
		for k: u32 = 0; k < 32; k += 1 { nib_p[k] = c_lo[k] | (c_hi[k] << 4) }
		store_u64(b4_p, u64(b4_0) | (u64(b4_1) << 32))
		store_u64(b5_p, u64(b5_0) | (u64(b5_1) << 32))
		nib_p = nib_p[32:]; b4_p = b4_p[8:]; b5_p = b5_p[8:]
	}
	tail := n & 63
	if tail > 0 { mem.copy(esc_p, src[sblocks << 6:], int(tail)); esc_p = esc_p[tail:] }
	esc_len := u32(uintptr(esc_p) - uintptr(esc_scratch))
	store_u32(dst, esc_len)
	if esc_len > 0 { mem.copy(b5_p, esc_scratch, int(esc_len)) }
	return 4 + sblocks * 48 + esc_len
}

@(private = "file")
peak_encode_stream :: proc(
	src: [^]u8, n: u32, dst, esc_scratch: [^]u8, roi_shift: u32, allow_nib6: bool, static_lut: ^Static_LUT = nil,
) -> (mode: Stream_Mode, comp_len: u32, used_static: bool) {
	if n < 64 { return .Raw, n, false }
	sblocks := n >> 6
	tail := n & 63
	roi_cap := n - (n >> roi_shift)
	best_est := roi_cap
	pick := Stream_Mode.Raw
	pick_static := false

	if static_lut != nil && n <= 4096 {
		h4, h5, h6: u32 = 0, 0, 0
		for i: u32 = 0; i < n; i += 1 {
			b := src[i]
			if static_lut.encode_map4[b] != 15 { h4 += 1 }
			if static_lut.encode_map5[b] != 31 { h5 += 1 }
			if static_lut.encode_map6[b] != 63 { h6 += 1 }
		}
		se4 := 4 + sblocks * 32 + (n - h4) + tail
		se5 := 4 + sblocks * 40 + (n - h5) + tail
		se6 := (4 + sblocks * 48 + (n - h6) + tail) if allow_nib6 else 0xFFFF_FFFF
		step := n >> 5
		if se4 < best_est { best_est = se4; pick = .Nib4; pick_static = true }
		if se5 + (step if pick == .Nib4 else 0) < best_est { best_est = se5; pick = .Nib5; pick_static = true }
		if allow_nib6 && se6 + (step if pick != .Raw else 0) < best_est { best_est = se6; pick = .Nib6; pick_static = true }
	}

	top_syms: [63]u8 = ---
	if n >= 256 {
		h15, h31, h63 := peak_top63(src, n, &top_syms)
		est4 := 20 + sblocks * 32 + (n - h15) + tail
		est5 := 36 + sblocks * 40 + (n - h31) + tail
		est6 := 68 + sblocks * 48 + (n - h63) + tail
		step := n >> 5
		if est4 < best_est { best_est = est4; pick = .Nib4; pick_static = false }
		if est5 + (step if pick == .Nib4 else 0) < best_est { best_est = est5; pick = .Nib5; pick_static = false }
		if allow_nib6 && est6 + (step if pick != .Raw else 0) < best_est { best_est = est6; pick = .Nib6; pick_static = false }
	}
	if pick == .Raw { return .Raw, n, false }

	if pick_static {
		sz: u32
		#partial switch pick {
		case .Nib4: sz = nib4_encode_body(src, n, &static_lut.encode_map4, dst, esc_scratch)
		case .Nib5: sz = nib5_encode_body(src, n, &static_lut.encode_map5, dst, esc_scratch)
		case .Nib6: sz = nib6_encode_body(src, n, &static_lut.encode_map6, dst, esc_scratch)
		}
		if sz < roi_cap { return pick, sz, true }
		return .Raw, n, false
	}

	map_tbl: [256]u8 = ---
	sz: u32
	#partial switch pick {
	case .Nib4:
		for s in 0 ..< 256 { map_tbl[s] = 15 }
		for k in 0 ..< 15 { dst[k] = top_syms[k]; map_tbl[top_syms[k]] = u8(k) }
		dst[15] = 0
		sz = 16 + nib4_encode_body(src, n, &map_tbl, dst[16:], esc_scratch)
	case .Nib5:
		for s in 0 ..< 256 { map_tbl[s] = 31 }
		for k in 0 ..< 31 { dst[k] = top_syms[k]; map_tbl[top_syms[k]] = u8(k) }
		dst[31] = 0
		sz = 32 + nib5_encode_body(src, n, &map_tbl, dst[32:], esc_scratch)
	case .Nib6:
		for s in 0 ..< 256 { map_tbl[s] = 63 }
		for k in 0 ..< 63 { dst[k] = top_syms[k]; map_tbl[top_syms[k]] = u8(k) }
		dst[63] = 0
		sz = 64 + nib6_encode_body(src, n, &map_tbl, dst[64:], esc_scratch)
	}
	if sz < roi_cap { return pick, sz, false }
	return .Raw, n, false
}

@(private = "file")
peak_encode_rep0 :: proc(offsets: [^]u8, tok_cnt: u32, dst: [^]u8) -> (new_cnt, total_bytes: u32) {
	mask_bytes := (tok_cnt + 7) >> 3
	mem.zero(dst, int(mask_bytes))
	out_offs := dst[mask_bytes:]
	prev_o := u16(1)
	nc: u32 = 0
	for k: u32 = 0; k < tok_cnt; k += 1 {
		o := load_u16(offsets[k * 2:])
		if o >= u16(PEAK_NEAR_LIMIT) {
			dst[k >> 3] |= u8(1) << (k & 7)
			store_u16(out_offs[nc * 2:], o)
			nc += 1
			prev_o = 0
		} else if o != prev_o {
			dst[k >> 3] |= u8(1) << (k & 7)
			store_u16(out_offs[nc * 2:], o)
			nc += 1
			prev_o = o
		}
	}
	return nc, mask_bytes + nc * 2
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	merge_esc32_avx2 :: #force_inline proc(
		base_out, eq_mask: x86.__m256i, m: u32, esc_p_ptr: ^[^]u8, esc_only_end: [^]u8,
	) -> (res: x86.__m256i, ok: bool) {
		ep := esc_p_ptr^
		b0 := m & 0xFF; b1 := (m >> 8) & 0xFF; b2 := (m >> 16) & 0xFF; b3 := m >> 24
		c0 := uintptr(POPCNT8[b0])
		c1 := c0 + uintptr(POPCNT8[b1])
		c2 := c1 + uintptr(POPCNT8[b2])
		c3 := c2 + uintptr(POPCNT8[b3])
		if intrinsics.expect(c3 > uintptr(esc_only_end) - uintptr(ep), false) { return {}, false }
		e0 := transmute(i64)load_u64(ep)
		e1 := transmute(i64)load_u64(ep[c0:])
		e2 := transmute(i64)load_u64(ep[c1:])
		e3 := transmute(i64)load_u64(ep[c2:])
		esc_p_ptr^ = ep[c3:]
		esc_vec := x86._mm256_set_epi64x(e3, e2, e1, e0)
		shuf_vec := x86._mm256_set_epi64x(
			transmute(i64)EXPAND_SHUF_HI[b3], transmute(i64)EXPAND_SHUF_LO[b2],
			transmute(i64)EXPAND_SHUF_HI[b1], transmute(i64)EXPAND_SHUF_LO[b0],
		)
		return avx2_blendv_epi8(base_out, avx2_shuffle_epi8(esc_vec, shuf_vec), eq_mask), true
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	nib4_decode_avx2 :: #force_no_inline proc(lut_src, body_src, dst: [^]u8, n, body_comp_len: u32) -> bool {
		if body_comp_len < 4 { return false }
		sblocks := u64(n >> 6); tail := u64(n & 63)
		esc_len := u64(load_u32(body_src))
		if esc_len < tail || 4 + sblocks * 32 + esc_len != u64(body_comp_len) { return false }
		lut256 := avx2_broadcastsi128_si256(transmute(x86.__m128i)load_u8x16(lut_src))
		nib_p := body_src[4:]; esc_p := nib_p[sblocks * 32:]
		esc_only := esc_len - tail; esc_only_end := esc_p[esc_only:]
		mask0f := simd.u8x32(0x0F); v15 := simd.u8x32(15)
		out_p := dst
		if esc_only == 0 {
			for b: u64 = 0; b < sblocks; b += 1 {
				p32 := load_u8x32(nib_p); nib_p = nib_p[32:]
				n0 := simd.bit_and(p32, mask0f)
				n1 := simd.bit_and(simd.shr(p32, simd.u8x32(4)), mask0f)
				store_u8x32(out_p,      transmute(simd.u8x32)avx2_shuffle_epi8(lut256, transmute(x86.__m256i)n0))
				store_u8x32(out_p[32:], transmute(simd.u8x32)avx2_shuffle_epi8(lut256, transmute(x86.__m256i)n1))
				out_p = out_p[64:]
			}
		} else if esc_only * 4 >= u64(n) {
			for b: u64 = 0; b < sblocks; b += 1 {
				p32 := load_u8x32(nib_p); nib_p = nib_p[32:]
				n0 := simd.bit_and(p32, mask0f)
				n1 := simd.bit_and(simd.shr(p32, simd.u8x32(4)), mask0f)
				out0 := avx2_shuffle_epi8(lut256, transmute(x86.__m256i)n0)
				out1 := avx2_shuffle_epi8(lut256, transmute(x86.__m256i)n1)
				eq0 := transmute(x86.__m256i)simd.lanes_eq(n0, v15)
				eq1 := transmute(x86.__m256i)simd.lanes_eq(n1, v15)
				m0 := u32(avx2_movemask_epi8(eq0)); m1 := u32(avx2_movemask_epi8(eq1))
				if m0 != 0 { ok: bool; out0, ok = merge_esc32_avx2(out0, eq0, m0, &esc_p, esc_only_end); if !ok { return false } }
				if m1 != 0 { ok: bool; out1, ok = merge_esc32_avx2(out1, eq1, m1, &esc_p, esc_only_end); if !ok { return false } }
				store_u8x32(out_p, transmute(simd.u8x32)out0); store_u8x32(out_p[32:], transmute(simd.u8x32)out1)
				out_p = out_p[64:]
			}
			if uintptr(esc_p) != uintptr(esc_only_end) { return false }
		} else {
			for b: u64 = 0; b < sblocks; b += 1 {
				p32 := load_u8x32(nib_p); nib_p = nib_p[32:]
				n0 := simd.bit_and(p32, mask0f)
				n1 := simd.bit_and(simd.shr(p32, simd.u8x32(4)), mask0f)
				store_u8x32(out_p,      transmute(simd.u8x32)avx2_shuffle_epi8(lut256, transmute(x86.__m256i)n0))
				store_u8x32(out_p[32:], transmute(simd.u8x32)avx2_shuffle_epi8(lut256, transmute(x86.__m256i)n1))
				m0 := u32(avx2_movemask_epi8(transmute(x86.__m256i)simd.lanes_eq(n0, v15)))
				m1 := u32(avx2_movemask_epi8(transmute(x86.__m256i)simd.lanes_eq(n1, v15)))
				esc64 := u64(m0) | (u64(m1) << 32)
				if esc64 != 0 {
					if intrinsics.expect(uintptr(intrinsics.count_ones(esc64)) > uintptr(esc_only_end) - uintptr(esc_p), false) { return false }
					for esc64 != 0 {
						bit := intrinsics.count_trailing_zeros(esc64)
						out_p[bit] = esc_p[0]; esc_p = esc_p[1:]; esc64 &= esc64 - 1
					}
				}
				out_p = out_p[64:]
			}
			if uintptr(esc_p) != uintptr(esc_only_end) { return false }
		}
		if tail > 0 { mem.copy(out_p, esc_only_end, int(tail)) }
		return true
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	nib5_decode_avx2 :: #force_no_inline proc(lut_src, body_src, dst: [^]u8, n, body_comp_len: u32) -> bool {
		if body_comp_len < 4 { return false }
		sblocks := u64(n >> 6); tail := u64(n & 63)
		esc_len := u64(load_u32(body_src))
		if esc_len < tail || 4 + sblocks * 40 + esc_len != u64(body_comp_len) { return false }
		lut_lo := avx2_broadcastsi128_si256(transmute(x86.__m128i)load_u8x16(lut_src))
		lut_hi := avx2_broadcastsi128_si256(transmute(x86.__m128i)load_u8x16(lut_src[16:]))
		nib_p := body_src[4:]; hib_p := nib_p[sblocks * 32:]; esc_p := hib_p[sblocks * 8:]
		esc_only := esc_len - tail; esc_only_end := esc_p[esc_only:]
		mask0f := simd.u8x32(0x0F); v15 := simd.u8x32(15)
		byte_sel := transmute(x86.__m256i)simd.u8x32{
			0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
			2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
		}
		bit_pos := simd.u8x32{
			1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
			1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
		}
		out_p := dst
		if esc_only * 4 >= u64(n) && esc_only > 0 {
			for b: u64 = 0; b < sblocks; b += 1 {
				p32 := load_u8x32(nib_p); nib_p = nib_p[32:]
				hb0 := x86._mm256_set1_epi32(i32(load_u32(hib_p)))
				hb1 := x86._mm256_set1_epi32(i32(load_u32(hib_p[4:])))
				hib_p = hib_p[8:]
				n0 := simd.bit_and(p32, mask0f); n1 := simd.bit_and(simd.shr(p32, simd.u8x32(4)), mask0f)
				n0i := transmute(x86.__m256i)n0; n1i := transmute(x86.__m256i)n1
				hm0 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(hb0, byte_sel), bit_pos), bit_pos)
				hm1 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(hb1, byte_sel), bit_pos), bit_pos)
				out0 := avx2_blendv_epi8(avx2_shuffle_epi8(lut_lo, n0i), avx2_shuffle_epi8(lut_hi, n0i), hm0)
				out1 := avx2_blendv_epi8(avx2_shuffle_epi8(lut_lo, n1i), avx2_shuffle_epi8(lut_hi, n1i), hm1)
				eq0 := avx2_and_si256(transmute(x86.__m256i)simd.lanes_eq(n0, v15), hm0)
				eq1 := avx2_and_si256(transmute(x86.__m256i)simd.lanes_eq(n1, v15), hm1)
				m0 := u32(avx2_movemask_epi8(eq0)); m1 := u32(avx2_movemask_epi8(eq1))
				if m0 != 0 { ok: bool; out0, ok = merge_esc32_avx2(out0, eq0, m0, &esc_p, esc_only_end); if !ok { return false } }
				if m1 != 0 { ok: bool; out1, ok = merge_esc32_avx2(out1, eq1, m1, &esc_p, esc_only_end); if !ok { return false } }
				store_u8x32(out_p, transmute(simd.u8x32)out0); store_u8x32(out_p[32:], transmute(simd.u8x32)out1)
				out_p = out_p[64:]
			}
		} else {
			for b: u64 = 0; b < sblocks; b += 1 {
				p32 := load_u8x32(nib_p); nib_p = nib_p[32:]
				hb0 := x86._mm256_set1_epi32(i32(load_u32(hib_p)))
				hb1 := x86._mm256_set1_epi32(i32(load_u32(hib_p[4:])))
				hi64 := load_u64(hib_p); hib_p = hib_p[8:]
				n0 := simd.bit_and(p32, mask0f); n1 := simd.bit_and(simd.shr(p32, simd.u8x32(4)), mask0f)
				n0i := transmute(x86.__m256i)n0; n1i := transmute(x86.__m256i)n1
				hm0 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(hb0, byte_sel), bit_pos), bit_pos)
				hm1 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(hb1, byte_sel), bit_pos), bit_pos)
				store_u8x32(out_p,      transmute(simd.u8x32)avx2_blendv_epi8(avx2_shuffle_epi8(lut_lo, n0i), avx2_shuffle_epi8(lut_hi, n0i), hm0))
				store_u8x32(out_p[32:], transmute(simd.u8x32)avx2_blendv_epi8(avx2_shuffle_epi8(lut_lo, n1i), avx2_shuffle_epi8(lut_hi, n1i), hm1))
				m0 := u32(avx2_movemask_epi8(transmute(x86.__m256i)simd.lanes_eq(n0, v15)))
				m1 := u32(avx2_movemask_epi8(transmute(x86.__m256i)simd.lanes_eq(n1, v15)))
				esc64 := (u64(m0) | (u64(m1) << 32)) & hi64
				if esc64 != 0 {
					if intrinsics.expect(uintptr(intrinsics.count_ones(esc64)) > uintptr(esc_only_end) - uintptr(esc_p), false) { return false }
					for esc64 != 0 {
						bit := intrinsics.count_trailing_zeros(esc64)
						out_p[bit] = esc_p[0]; esc_p = esc_p[1:]; esc64 &= esc64 - 1
					}
				}
				out_p = out_p[64:]
			}
		}
		if uintptr(esc_p) != uintptr(esc_only_end) { return false }
		if tail > 0 { mem.copy(out_p, esc_only_end, int(tail)) }
		return true
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	nib6_decode_avx2 :: #force_no_inline proc(lut_src, body_src, dst: [^]u8, n, body_comp_len: u32) -> bool {
		if body_comp_len < 4 { return false }
		sblocks := u64(n >> 6); tail := u64(n & 63)
		esc_len := u64(load_u32(body_src))
		if esc_len < tail || 4 + sblocks * 48 + esc_len != u64(body_comp_len) { return false }
		lut0 := avx2_broadcastsi128_si256(transmute(x86.__m128i)load_u8x16(lut_src))
		lut1 := avx2_broadcastsi128_si256(transmute(x86.__m128i)load_u8x16(lut_src[16:]))
		lut2 := avx2_broadcastsi128_si256(transmute(x86.__m128i)load_u8x16(lut_src[32:]))
		lut3 := avx2_broadcastsi128_si256(transmute(x86.__m128i)load_u8x16(lut_src[48:]))
		nib_p := body_src[4:]; b4_p := nib_p[sblocks * 32:]; b5_p := b4_p[sblocks * 8:]; esc_p := b5_p[sblocks * 8:]
		esc_only := esc_len - tail; esc_only_end := esc_p[esc_only:]
		mask0f := simd.u8x32(0x0F); v15 := simd.u8x32(15)
		byte_sel := transmute(x86.__m256i)simd.u8x32{
			0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
			2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
		}
		bit_pos := simd.u8x32{
			1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
			1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128,
		}
		out_p := dst
		if esc_only * 4 >= u64(n) && esc_only > 0 {
			for b: u64 = 0; b < sblocks; b += 1 {
				p32 := load_u8x32(nib_p); nib_p = nib_p[32:]
				b4_0 := x86._mm256_set1_epi32(i32(load_u32(b4_p))); b4_1 := x86._mm256_set1_epi32(i32(load_u32(b4_p[4:]))); b4_p = b4_p[8:]
				b5_0 := x86._mm256_set1_epi32(i32(load_u32(b5_p))); b5_1 := x86._mm256_set1_epi32(i32(load_u32(b5_p[4:]))); b5_p = b5_p[8:]
				n0 := simd.bit_and(p32, mask0f); n1 := simd.bit_and(simd.shr(p32, simd.u8x32(4)), mask0f)
				n0i := transmute(x86.__m256i)n0; n1i := transmute(x86.__m256i)n1
				m4_0 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b4_0, byte_sel), bit_pos), bit_pos)
				m5_0 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b5_0, byte_sel), bit_pos), bit_pos)
				lo_0 := avx2_blendv_epi8(avx2_shuffle_epi8(lut0, n0i), avx2_shuffle_epi8(lut1, n0i), m4_0)
				hi_0 := avx2_blendv_epi8(avx2_shuffle_epi8(lut2, n0i), avx2_shuffle_epi8(lut3, n0i), m4_0)
				out0 := avx2_blendv_epi8(lo_0, hi_0, m5_0)
				m4_1 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b4_1, byte_sel), bit_pos), bit_pos)
				m5_1 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b5_1, byte_sel), bit_pos), bit_pos)
				lo_1 := avx2_blendv_epi8(avx2_shuffle_epi8(lut0, n1i), avx2_shuffle_epi8(lut1, n1i), m4_1)
				hi_1 := avx2_blendv_epi8(avx2_shuffle_epi8(lut2, n1i), avx2_shuffle_epi8(lut3, n1i), m4_1)
				out1 := avx2_blendv_epi8(lo_1, hi_1, m5_1)
				eq0 := avx2_and_si256(transmute(x86.__m256i)simd.lanes_eq(n0, v15), avx2_and_si256(m4_0, m5_0))
				eq1 := avx2_and_si256(transmute(x86.__m256i)simd.lanes_eq(n1, v15), avx2_and_si256(m4_1, m5_1))
				m0 := u32(avx2_movemask_epi8(eq0)); m1 := u32(avx2_movemask_epi8(eq1))
				if m0 != 0 { ok: bool; out0, ok = merge_esc32_avx2(out0, eq0, m0, &esc_p, esc_only_end); if !ok { return false } }
				if m1 != 0 { ok: bool; out1, ok = merge_esc32_avx2(out1, eq1, m1, &esc_p, esc_only_end); if !ok { return false } }
				store_u8x32(out_p, transmute(simd.u8x32)out0); store_u8x32(out_p[32:], transmute(simd.u8x32)out1)
				out_p = out_p[64:]
			}
		} else {
			for b: u64 = 0; b < sblocks; b += 1 {
				p32 := load_u8x32(nib_p); nib_p = nib_p[32:]
				b4_0 := x86._mm256_set1_epi32(i32(load_u32(b4_p))); b4_1 := x86._mm256_set1_epi32(i32(load_u32(b4_p[4:])))
				b4_64 := load_u64(b4_p); b4_p = b4_p[8:]
				b5_0 := x86._mm256_set1_epi32(i32(load_u32(b5_p))); b5_1 := x86._mm256_set1_epi32(i32(load_u32(b5_p[4:])))
				b5_64 := load_u64(b5_p); b5_p = b5_p[8:]
				n0 := simd.bit_and(p32, mask0f); n1 := simd.bit_and(simd.shr(p32, simd.u8x32(4)), mask0f)
				n0i := transmute(x86.__m256i)n0; n1i := transmute(x86.__m256i)n1
				m4_0 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b4_0, byte_sel), bit_pos), bit_pos)
				m5_0 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b5_0, byte_sel), bit_pos), bit_pos)
				lo_0 := avx2_blendv_epi8(avx2_shuffle_epi8(lut0, n0i), avx2_shuffle_epi8(lut1, n0i), m4_0)
				hi_0 := avx2_blendv_epi8(avx2_shuffle_epi8(lut2, n0i), avx2_shuffle_epi8(lut3, n0i), m4_0)
				store_u8x32(out_p, transmute(simd.u8x32)avx2_blendv_epi8(lo_0, hi_0, m5_0))
				m4_1 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b4_1, byte_sel), bit_pos), bit_pos)
				m5_1 := transmute(x86.__m256i)simd.lanes_eq(simd.bit_and(transmute(simd.u8x32)avx2_shuffle_epi8(b5_1, byte_sel), bit_pos), bit_pos)
				lo_1 := avx2_blendv_epi8(avx2_shuffle_epi8(lut0, n1i), avx2_shuffle_epi8(lut1, n1i), m4_1)
				hi_1 := avx2_blendv_epi8(avx2_shuffle_epi8(lut2, n1i), avx2_shuffle_epi8(lut3, n1i), m4_1)
				store_u8x32(out_p[32:], transmute(simd.u8x32)avx2_blendv_epi8(lo_1, hi_1, m5_1))
				m0 := u32(avx2_movemask_epi8(transmute(x86.__m256i)simd.lanes_eq(n0, v15)))
				m1 := u32(avx2_movemask_epi8(transmute(x86.__m256i)simd.lanes_eq(n1, v15)))
				esc64 := (u64(m0) | (u64(m1) << 32)) & b4_64 & b5_64
				if esc64 != 0 {
					if intrinsics.expect(uintptr(intrinsics.count_ones(esc64)) > uintptr(esc_only_end) - uintptr(esc_p), false) { return false }
					for esc64 != 0 {
						bit := intrinsics.count_trailing_zeros(esc64)
						out_p[bit] = esc_p[0]; esc_p = esc_p[1:]; esc64 &= esc64 - 1
					}
				}
				out_p = out_p[64:]
			}
		}
		if uintptr(esc_p) != uintptr(esc_only_end) { return false }
		if tail > 0 { mem.copy(out_p, esc_only_end, int(tail)) }
		return true
	}

	@(private = "file", enable_target_feature = "sse2,avx,avx2,ssse3")
	rep0_expand_avx2 :: proc(new_offs, sp_end, mask_bytes, dst: [^]u8, count: int) -> bool {
		sp := new_offs
		dp := dst
		zero := x86._mm256_setzero_si256()
		bcast_w7 := x86._mm256_set1_epi16(0x0F0E)
		carry := x86._mm256_set1_epi16(1)
		lut := &REP0_EXP16_LUT
		pop := &POPCNT8

		i := 0
		for i + 16 <= count && uintptr(sp) + 32 <= uintptr(sp_end) {
			m0 := mask_bytes[i >> 3]
			m1 := mask_bytes[(i >> 3) + 1]
			s0 := intrinsics.unaligned_load(cast(^x86.__m128i)sp); sp = sp[int(pop[m0]) * 2:]
			s1 := intrinsics.unaligned_load(cast(^x86.__m128i)sp); sp = sp[int(pop[m1]) * 2:]
			v0 := x86._mm_shuffle_epi8(s0, intrinsics.unaligned_load(cast(^x86.__m128i)&lut[m0][0]))
			v1 := x86._mm_shuffle_epi8(s1, intrinsics.unaligned_load(cast(^x86.__m128i)&lut[m1][0]))
			v := x86._mm256_setr_m128i(v0, v1)
			v = avx2_blendv_epi8(v, avx2_slli_si256(v, 2), avx2_cmpeq_epi16(v, zero))
			v = avx2_blendv_epi8(v, avx2_slli_si256(v, 4), avx2_cmpeq_epi16(v, zero))
			v = avx2_blendv_epi8(v, avx2_slli_si256(v, 8), avx2_cmpeq_epi16(v, zero))
			v_l0 := avx2_blendv_epi8(v, carry, avx2_cmpeq_epi16(v, zero))
			w7 := avx2_shuffle_epi8(v_l0, bcast_w7)
			lo_to_hi := avx2_permute2x128_si256(carry, w7, 0x20)
			v = avx2_blendv_epi8(v, lo_to_hi, avx2_cmpeq_epi16(v, zero))
			intrinsics.unaligned_store(cast(^x86.__m256i)dp[i * 2:], v)
			hi7 := avx2_shuffle_epi8(v, bcast_w7)
			carry = avx2_permute2x128_si256(hi7, hi7, 0x11)
			i += 16
		}
		rep0 := u16(x86._mm256_cvtsi256_si32(carry))
		for i < count {
			if ((mask_bytes[i >> 3] >> u32(i & 7)) & 1) != 0 {
				if uintptr(sp) + 2 > uintptr(sp_end) { return false }
				rep0 = load_u16(sp); sp = sp[2:]
			}
			store_u16(dp[i * 2:], rep0)
			i += 1
		}
		return uintptr(sp) == uintptr(sp_end)
	}
}

@(private = "file")
nib4_decode :: proc(lut, body, dst: [^]u8, n, body_len: u32) -> bool {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 { return nib4_decode_avx2(lut, body, dst, n, body_len) }
	}
	if body_len < 4 { return false }
	sblocks := u64(n >> 6); tail := u64(n & 63); esc_len := u64(load_u32(body))
	if esc_len < tail || 4 + sblocks * 32 + esc_len != u64(body_len) { return false }
	nib_p := body[4:]; esc_p := nib_p[sblocks * 32:]; esc_end := esc_p[esc_len - tail:]; out_p := dst
	for b: u64 = 0; b < sblocks; b += 1 {
		for k in 0 ..< 32 {
			c := nib_p[k] & 0x0F
			if c == 15 { if uintptr(esc_p) >= uintptr(esc_end) { return false }; out_p[k] = esc_p[0]; esc_p = esc_p[1:] } else { out_p[k] = lut[c] }
		}
		for k in 0 ..< 32 {
			c := nib_p[k] >> 4
			if c == 15 { if uintptr(esc_p) >= uintptr(esc_end) { return false }; out_p[32 + k] = esc_p[0]; esc_p = esc_p[1:] } else { out_p[32 + k] = lut[c] }
		}
		nib_p = nib_p[32:]; out_p = out_p[64:]
	}
	if uintptr(esc_p) != uintptr(esc_end) { return false }
	if tail > 0 { mem.copy(out_p, esc_end, int(tail)) }
	return true
}

@(private = "file")
nib5_decode :: proc(lut, body, dst: [^]u8, n, body_len: u32) -> bool {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 { return nib5_decode_avx2(lut, body, dst, n, body_len) }
	}
	if body_len < 4 { return false }
	sblocks := u64(n >> 6); tail := u64(n & 63); esc_len := u64(load_u32(body))
	if esc_len < tail || 4 + sblocks * 40 + esc_len != u64(body_len) { return false }
	nib_p := body[4:]; hib_p := nib_p[sblocks * 32:]; esc_p := hib_p[sblocks * 8:]; esc_end := esc_p[esc_len - tail:]; out_p := dst
	for b: u64 = 0; b < sblocks; b += 1 {
		hi64 := load_u64(hib_p)
		for k: u32 = 0; k < 32; k += 1 {
			c := (nib_p[k] & 0x0F) | u8(((hi64 >> k) & 1) << 4)
			if c == 31 { if uintptr(esc_p) >= uintptr(esc_end) { return false }; out_p[k] = esc_p[0]; esc_p = esc_p[1:] } else { out_p[k] = lut[c] }
		}
		for k: u32 = 0; k < 32; k += 1 {
			c := (nib_p[k] >> 4) | u8(((hi64 >> (32 + k)) & 1) << 4)
			if c == 31 { if uintptr(esc_p) >= uintptr(esc_end) { return false }; out_p[32 + k] = esc_p[0]; esc_p = esc_p[1:] } else { out_p[32 + k] = lut[c] }
		}
		nib_p = nib_p[32:]; hib_p = hib_p[8:]; out_p = out_p[64:]
	}
	if uintptr(esc_p) != uintptr(esc_end) { return false }
	if tail > 0 { mem.copy(out_p, esc_end, int(tail)) }
	return true
}

@(private = "file")
nib6_decode :: proc(lut, body, dst: [^]u8, n, body_len: u32) -> bool {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 { return nib6_decode_avx2(lut, body, dst, n, body_len) }
	}
	if body_len < 4 { return false }
	sblocks := u64(n >> 6); tail := u64(n & 63); esc_len := u64(load_u32(body))
	if esc_len < tail || 4 + sblocks * 48 + esc_len != u64(body_len) { return false }
	nib_p := body[4:]; b4_p := nib_p[sblocks * 32:]; b5_p := b4_p[sblocks * 8:]; esc_p := b5_p[sblocks * 8:]; esc_end := esc_p[esc_len - tail:]; out_p := dst
	for b: u64 = 0; b < sblocks; b += 1 {
		b4 := load_u64(b4_p); b5 := load_u64(b5_p)
		for k: u32 = 0; k < 32; k += 1 {
			c := (nib_p[k] & 0x0F) | u8(((b4 >> k) & 1) << 4) | u8(((b5 >> k) & 1) << 5)
			if c == 63 { if uintptr(esc_p) >= uintptr(esc_end) { return false }; out_p[k] = esc_p[0]; esc_p = esc_p[1:] } else { out_p[k] = lut[c] }
		}
		for k: u32 = 0; k < 32; k += 1 {
			c := (nib_p[k] >> 4) | u8(((b4 >> (32 + k)) & 1) << 4) | u8(((b5 >> (32 + k)) & 1) << 5)
			if c == 63 { if uintptr(esc_p) >= uintptr(esc_end) { return false }; out_p[32 + k] = esc_p[0]; esc_p = esc_p[1:] } else { out_p[32 + k] = lut[c] }
		}
		nib_p = nib_p[32:]; b4_p = b4_p[8:]; b5_p = b5_p[8:]; out_p = out_p[64:]
	}
	if uintptr(esc_p) != uintptr(esc_end) { return false }
	if tail > 0 { mem.copy(out_p, esc_end, int(tail)) }
	return true
}

@(private = "file")
rep0_expand :: proc(new_offs, sp_end, mask_bytes, dst: [^]u8, count: int) -> bool {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 { return rep0_expand_avx2(new_offs, sp_end, mask_bytes, dst, count) }
	}
	sp := new_offs; rep0 := u16(1)
	for i in 0 ..< count {
		if ((mask_bytes[i >> 3] >> u32(i & 7)) & 1) != 0 {
			if uintptr(sp) + 2 > uintptr(sp_end) { return false }
			rep0 = load_u16(sp); sp = sp[2:]
		}
		store_u16(dst[i * 2:], rep0)
	}
	return uintptr(sp) == uintptr(sp_end)
}

// ---------------------------------------------------------------------------
// Peak & Ultra & Turbo Chunk Compressors
// ---------------------------------------------------------------------------

peak_hash6_tag :: #force_inline proc(v: u64) -> (bucket, tag: u32) {
	mul := (v & MASK6) * 0x9E37_79B9_7F4A_7C15
	return u32(mul >> (64 - PEAK_HASH_BITS)), u32((mul >> (64 - PEAK_HASH_BITS - 3)) & 7)
}

@(private = "file")
peak_hash_tag_n :: #force_inline proc(v, mask: u64) -> (bucket, tag: u32) {
	mul := (v & mask) * 0x9E37_79B9_7F4A_7C15
	return u32(mul >> (64 - PEAK_HASH_BITS)), u32((mul >> (64 - PEAK_HASH_BITS - 3)) & 7)
}

@(private = "file")
emit_extra_len_slow :: #force_no_inline proc(ext: [^]u8, ext_len: ^u32, val: u32) {
	v := val; p := ext_len^
	for v >= 255 { ext[p] = 255; p += 1; v -= 255 }
	ext[p] = u8(v)
	ext_len^ = p + 1
}

@(private = "file")
emit_extra_len :: #force_inline proc(ext: [^]u8, ext_len: ^u32, val: u32) {
	if intrinsics.expect(val < 255, true) {
		p := ext_len^; ext[p] = u8(val); ext_len^ = p + 1
		return
	}
	emit_extra_len_slow(ext, ext_len, val)
}

@(private = "file")
Peak_Cfg :: struct {
	min_match:         u32,
	short_near:        u32,
	lazy_cap:          u32,
	tok_roi_shift:     u32,
	off_hi_roi_shift:  u32,
	lit_roi_shift:     u32,
	is_max:            bool,
	allow_nib6_meta:   bool,
	skip_random_guard: bool,
}

@(private = "file")
peak_cfg_for_level :: proc(level: int, is_packet: bool) -> Peak_Cfg {
	c := Peak_Cfg{
		min_match         = 5 if is_packet else 6,
		short_near        = 16384 if is_packet else 8192,
		lazy_cap          = 32,
		tok_roi_shift     = 5 if is_packet else 4,
		off_hi_roi_shift  = 4 if is_packet else 3,
		lit_roi_shift     = 5 if is_packet else 4,
		allow_nib6_meta   = true,
		skip_random_guard = is_packet,
	}
	if level == 3 {
		c.is_max = true; c.lazy_cap = 48
	} else if level == 4 {
		c.is_max = true; c.short_near = 16384; c.lazy_cap = 96
		c.tok_roi_shift = 6; c.off_hi_roi_shift = 5; c.lit_roi_shift = 6
	} else if level >= 5 {
		c.is_max = true; c.min_match = 4; c.short_near = 16384; c.lazy_cap = 128
		c.tok_roi_shift = 7; c.off_hi_roi_shift = 6; c.lit_roi_shift = 7
	}
	return c
}

@(private = "file")
min_match_mask :: #force_inline proc(mm: u32) -> u64 {
	if mm == 4 { return MASK4 }
	if mm == 5 { return MASK5 }
	if mm == 8 { return MASK8 }
	return MASK6
}

@(private = "file")
peak_accept :: #force_inline proc(mlen, moff, min_match, short_near: u32) -> bool {
	if mlen >= 10 { return true }
	if mlen >= min_match + 1 { return moff < PEAK_NEAR_LIMIT }
	return mlen == min_match && moff < short_near
}

@(private = "file")
peak_score :: #force_inline proc(mlen, moff: u32) -> i32 {
	return i32(mlen) - (1 if moff >= PEAK_NEAR_LIMIT else 0)
}

@(private = "file")
peak_finalize :: proc(
	src_in: [^]u8, src_len: u32, dst: [^]u8, sc: ^Lane_Scratch, cfg: Peak_Cfg,
	dict: ^Dict, use_dict: bool, tok_raw_len, lit_raw_len, ext_l_len, ext_m_len, ext_off_len: u32,
) -> (comp_size: u32, mode: Chunk_Mode) {
	if !cfg.skip_random_guard && !use_dict && tok_raw_len <= 16 && lit_raw_len >= 512 {
		seen: [4]u64
		for k: u32 = 0; k < 256; k += 1 {
			b := sc.literals[k]
			seen[b >> 6] |= u64(1) << (b & 63)
		}
		if intrinsics.count_ones(seen[0]) + intrinsics.count_ones(seen[1]) + intrinsics.count_ones(seen[2]) + intrinsics.count_ones(seen[3]) >= 112 {
			mem.copy(dst, src_in, int(src_len))
			return src_len, .Raw
		}
	}

	static_lut: ^Static_LUT = &dict.lut if (dict != nil && dict.has_lut) else nil

	tok_mode := Stream_Mode.Raw; tok_comp_len := tok_raw_len; tok_src := sc.tokens; tok_static := false
	if tok_raw_len >= 256 {
		tm, tsz, ts := peak_encode_stream(sc.tokens, tok_raw_len, sc.tmp_tok, sc.tmp_esc, cfg.tok_roi_shift, cfg.allow_nib6_meta, nil)
		if tm != .Raw { tok_mode = tm; tok_comp_len = tsz; tok_src = sc.tmp_tok; tok_static = ts }
	}

	off_hi_mode := Stream_Mode.Raw; off_hi_comp: u32 = 0
	if tok_raw_len >= 256 {
		om, osz, _ := peak_encode_stream(sc.off_hi, tok_raw_len, sc.tmp_offh, sc.tmp_esc, cfg.off_hi_roi_shift, cfg.allow_nib6_meta, nil)
		if om != .Raw { off_hi_mode = om; off_hi_comp = osz }
	}
	off_total_len := (tok_raw_len + off_hi_comp) if off_hi_mode != .Raw else (tok_raw_len * 2)

	lit_mode := Stream_Mode.Raw; lit_comp_len := lit_raw_len; lit_src := sc.literals; lit_static := false
	lit_min: u32 = 64 if static_lut != nil else 512
	if lit_raw_len >= lit_min {
		lm, lsz, ls := peak_encode_stream(sc.literals, lit_raw_len, sc.tmp_lit, sc.tmp_esc, cfg.lit_roi_shift, true, static_lut)
		if lm != .Raw { lit_mode = lm; lit_comp_len = lsz; lit_src = sc.tmp_lit; lit_static = ls }
	}

	if tok_raw_len >= 64 {
		rep_new_cnt, rep_bytes := peak_encode_rep0(sc.offsets, tok_raw_len, sc.tmp_esc)
		raw_off_bytes := tok_raw_len * 2
		if rep_bytes + (raw_off_bytes >> 4) <= raw_off_bytes {
			if off_hi_mode == .Raw || rep_bytes <= off_total_len + (off_total_len >> 5) {
				off_hi_mode = .Rep0; off_hi_comp = rep_new_cnt; off_total_len = rep_bytes
			}
		}
	}

	if tok_raw_len <= 65535 && lit_raw_len <= 65535 && ext_l_len <= 255 && ext_m_len <= 255 {
		if tok_mode != .Raw || off_hi_mode != .Raw || lit_mode != .Raw {
			raw_tiny := u32(size_of(Peak_Tiny_Header)) + tok_raw_len + tok_raw_len * 2 + lit_raw_len + ext_l_len + ext_m_len + ext_off_len
			cur_hdr := u32(size_of(Peak_Small_Header)) if (tok_comp_len <= 65535 && off_hi_comp <= 65535 && lit_comp_len <= 65535) else u32(size_of(Peak_Header))
			cur_tot := cur_hdr + tok_comp_len + off_total_len + lit_comp_len + ext_l_len + ext_m_len + ext_off_len
			if raw_tiny <= cur_tot {
				tok_mode = .Raw; tok_comp_len = tok_raw_len; tok_src = sc.tokens; tok_static = false
				off_hi_mode = .Raw; off_hi_comp = 0; off_total_len = tok_raw_len * 2
				lit_mode = .Raw; lit_comp_len = lit_raw_len; lit_src = sc.literals; lit_static = false
			}
		}
	}

	out_mode := Chunk_Mode.Peak; hdr_size := u32(size_of(Peak_Header))
	if tok_mode == .Raw && off_hi_mode == .Raw && lit_mode == .Raw &&
		tok_raw_len <= 65535 && lit_raw_len <= 65535 && ext_l_len <= 255 && ext_m_len <= 255 {
		out_mode = .Peak_Tiny; hdr_size = u32(size_of(Peak_Tiny_Header))
	} else if tok_raw_len <= 65535 && tok_comp_len <= 65535 && off_hi_comp <= 65535 &&
		lit_raw_len <= 65535 && lit_comp_len <= 65535 && ext_l_len <= 65535 && ext_m_len <= 65535 {
		out_mode = .Peak_Small; hdr_size = u32(size_of(Peak_Small_Header))
	}

	total_size := hdr_size + tok_comp_len + off_total_len + lit_comp_len + ext_l_len + ext_m_len + ext_off_len
	if total_size >= src_len {
		mem.copy(dst, src_in, int(src_len))
		return src_len, .Raw
	}

	flags: u8 = 0
	if (ext_l_len + ext_m_len) * 8 < tok_raw_len { flags |= PEAK_FLAG_COLD_EXT }
	if use_dict   { flags |= PEAK_FLAG_STATIC_DICT }
	if tok_static { flags |= PEAK_FLAG_TOK_STATIC_LUT }
	if lit_static { flags |= PEAK_FLAG_LIT_STATIC_LUT }
	if cfg.min_match == 4      { flags |= (1 << PEAK_MIN_MATCH_SHIFT) }
	else if cfg.min_match == 5 { flags |= (2 << PEAK_MIN_MATCH_SHIFT) }
	else if cfg.min_match == 8 { flags |= (3 << PEAK_MIN_MATCH_SHIFT) }

	#partial switch out_mode {
	case .Peak_Tiny:
		th := Peak_Tiny_Header{tok_raw_len = u16(tok_raw_len), lit_raw_len = u16(lit_raw_len), ext_l_len = u8(ext_l_len), ext_m_len = u8(ext_m_len), flags = flags}
		mem.copy(dst, &th, size_of(th))
	case .Peak_Small:
		sh := Peak_Small_Header{
			tok_raw_len = u16(tok_raw_len), tok_comp_len = u16(tok_comp_len), off_hi_comp = u16(off_hi_comp),
			lit_raw_len = u16(lit_raw_len), lit_comp_len = u16(lit_comp_len), ext_l_len = u16(ext_l_len), ext_m_len = u16(ext_m_len),
			tok_mode = u8(tok_mode), off_hi_mode = u8(off_hi_mode), lit_mode = u8(lit_mode), flags = flags,
		}
		mem.copy(dst, &sh, size_of(sh))
	case:
		ph := Peak_Header{
			tok_raw_len = tok_raw_len, tok_comp_len = tok_comp_len, off_hi_comp = off_hi_comp,
			lit_raw_len = lit_raw_len, lit_comp_len = lit_comp_len, ext_l_len = ext_l_len, ext_m_len = ext_m_len,
			tok_mode = u8(tok_mode), off_hi_mode = u8(off_hi_mode), lit_mode = u8(lit_mode), flags = flags,
		}
		mem.copy(dst, &ph, size_of(ph))
	}

	p := hdr_size
	if tok_comp_len > 0 { mem.copy(dst[p:], tok_src, int(tok_comp_len)); p += tok_comp_len }
	if off_hi_mode == .Raw {
		if tok_raw_len > 0 { mem.copy(dst[p:], sc.offsets, int(tok_raw_len * 2)); p += tok_raw_len * 2 }
	} else if off_hi_mode == .Rep0 {
		mem.copy(dst[p:], sc.tmp_esc, int(off_total_len)); p += off_total_len
	} else {
		mem.copy(dst[p:], sc.off_lo, int(tok_raw_len)); p += tok_raw_len
		mem.copy(dst[p:], sc.tmp_offh, int(off_hi_comp)); p += off_hi_comp
	}
	if lit_comp_len > 0 { mem.copy(dst[p:], lit_src, int(lit_comp_len)); p += lit_comp_len }
	if ext_l_len > 0    { mem.copy(dst[p:], sc.ext_l, int(ext_l_len)); p += ext_l_len }
	if ext_m_len > 0    { mem.copy(dst[p:], sc.ext_m, int(ext_m_len)); p += ext_m_len }
	if ext_off_len > 0  { mem.copy(dst[p:], sc.ext_off, int(ext_off_len)); p += ext_off_len }
	return p, out_mode
}

@(private = "file")
peak_ins3 :: #force_inline proc(src: [^]u8, pos: u32, ht: [^]u64, mask: u64) {
	h, tag := peak_hash_tag_n(load_u64(src[pos:]), mask)
	ht[h] = ((ht[h] << 21) | u64(pos) | (u64(tag) << 18)) & 0x7FFF_FFFF_FFFF_FFFF
}

@(private = "file")
peak_ins6 :: #force_inline proc(src: [^]u8, pos: u32, ht: [^]u64, mask: u64) {
	h, tag := peak_hash_tag_n(load_u64(src[pos:]), mask)
	b := h * 2
	w0, w1 := ht[b], ht[b + 1]
	ht[b]     = ((w0 << 21) | u64(pos) | (u64(tag) << 18)) & 0x7FFF_FFFF_FFFF_FFFF
	ht[b + 1] = ((w1 << 21) | ((w0 >> 42) & 0x1F_FFFF)) & 0x7FFF_FFFF_FFFF_FFFF
}

@(private = "file")
peak_probe3 :: #force_inline proc(src: [^]u8, src_len, pos: u32, cur8: u64, ht: [^]u64, min_match, short_near: u32, mask: u64) -> (bl, bo: u32) {
	h, tag := peak_hash_tag_n(cur8, mask)
	entry := ht[h]
	ht[h] = ((entry << 21) | u64(pos) | (u64(tag) << 18)) & 0x7FFF_FFFF_FFFF_FFFF
	best_sc: i32 = -1
	#unroll for k in 0 ..< 3 {
		e := u32(entry >> u32(k * 21))
		if ((e >> 18) & 7) == tag {
			c := e & PEAK_POS_MASK
			if c < pos && ((load_u64(src[c:]) ~ cur8) & mask) == 0 {
				m := count_match(src[pos:], src[c:], src_len - pos)
				o := pos - c
				if peak_accept(m, o, min_match, short_near) {
					sc := peak_score(m, o)
					if sc > best_sc || (sc == best_sc && o < bo) { best_sc = sc; bl = m; bo = o }
				}
			}
		}
	}
	return
}

@(private = "file")
peak_probe6 :: #force_inline proc(src: [^]u8, src_len, pos: u32, cur8: u64, ht: [^]u64, min_match, short_near: u32, mask: u64) -> (bl, bo: u32) {
	h, tag := peak_hash_tag_n(cur8, mask)
	b := h * 2
	w0, w1 := ht[b], ht[b + 1]
	ht[b]     = ((w0 << 21) | u64(pos) | (u64(tag) << 18)) & 0x7FFF_FFFF_FFFF_FFFF
	ht[b + 1] = ((w1 << 21) | ((w0 >> 42) & 0x1F_FFFF)) & 0x7FFF_FFFF_FFFF_FFFF
	best_sc: i32 = -1
	#unroll for k in 0 ..< 3 {
		e := u32(w0 >> u32(k * 21))
		if ((e >> 18) & 7) == tag {
			c := e & PEAK_POS_MASK
			if c < pos && ((load_u64(src[c:]) ~ cur8) & mask) == 0 {
				m := count_match(src[pos:], src[c:], src_len - pos)
				o := pos - c
				if peak_accept(m, o, min_match, short_near) {
					sc := peak_score(m, o)
					if sc > best_sc || (sc == best_sc && o < bo) { best_sc = sc; bl = m; bo = o }
				}
			}
		}
	}
	#unroll for k in 0 ..< 3 {
		e := u32(w1 >> u32(k * 21))
		if ((e >> 18) & 7) == tag {
			c := e & PEAK_POS_MASK
			if c < pos && ((load_u64(src[c:]) ~ cur8) & mask) == 0 {
				m := count_match(src[pos:], src[c:], src_len - pos)
				o := pos - c
				if peak_accept(m, o, min_match, short_near) {
					sc := peak_score(m, o)
					if sc > best_sc || (sc == best_sc && o < bo) { best_sc = sc; bl = m; bo = o }
				}
			}
		}
	}
	return
}

@(private = "file")
peak_seed_dict :: proc(work: [^]u8, ht: [^]u64, dict: ^Dict, is_max: bool, min_match: u32) {
	if min_match == 6 {
		cnt := min(dict.anchor_count, STATIC_DICT_ANCHORS)
		for i: u32 = 0; i < cnt; i += 1 {
			a := dict.anchors[i]
			slot := u64(a.pos) | (u64(a.tag & 7) << 18)
			if is_max {
				b := u32(a.bucket) * 2
				w0, w1 := ht[b], ht[b + 1]
				ht[b]     = ((w0 << 21) | slot) & 0x7FFF_FFFF_FFFF_FFFF
				ht[b + 1] = ((w1 << 21) | ((w0 >> 42) & 0x1F_FFFF)) & 0x7FFF_FFFF_FFFF_FFFF
			} else {
				h := u32(a.bucket)
				ht[h] = ((ht[h] << 21) | slot) & 0x7FFF_FFFF_FFFF_FFFF
			}
		}
	} else {
		mask := min_match_mask(min_match)
		lim := dict.len - 8 if dict.len > 8 else 0
		for pos: u32 = 0; pos < lim; pos += 2 {
			if is_max { peak_ins6(work, pos, ht, mask) } else { peak_ins3(work, pos, ht, mask) }
		}
	}
}

@(private = "file")
compress_chunk_peak :: proc(
	src_in: [^]u8, src_len: u32, dst: [^]u8, sc: ^Lane_Scratch, level: int, is_packet: bool, dict: ^Dict,
) -> (comp_size: u32, mode: Chunk_Mode) {
	if is_all_zero(src_in, src_len) { return 0, .Zero }
	cfg := peak_cfg_for_level(level, is_packet)
	min_len: u32 = 24 if (dict != nil && dict.len > 0) else 32
	if src_len < min_len { mem.copy(dst, src_in, int(src_len)); return src_len, .Raw }

	ht := sc.ht64
	mask := min_match_mask(cfg.min_match)
	use_dict := dict != nil && dict.len > 0 && dict.len <= STATIC_DICT_SIZE && (dict.len + src_len <= CHUNK_SIZE)
	mem.zero(ht, int(PEAK_HASH_SIZE * (2 if cfg.is_max else 1)) * size_of(u64))

	src := src_in
	dict_prefix: u32 = 0
	total_len := src_len
	if use_dict {
		work := lane_dict_prepare(sc, dict)
		dict_prefix = dict.len
		mem.copy(work[dict_prefix:], src_in, int(src_len))
		peak_seed_dict(work, ht, dict, cfg.is_max, cfg.min_match)
		src = work
		total_len = dict_prefix + src_len
	}

	tok_p, off_p, olo_p, ohi_p, lit_p, ext_off_p := sc.tokens, sc.offsets, sc.off_lo, sc.off_hi, sc.literals, sc.ext_off
	ext_l_len, ext_m_len: u32 = 0, 0
	rep0: u32 = 1

	ip := dict_prefix if use_dict else u32(1)
	anchor := dict_prefix
	match_limit := total_len - MIN_REMAIN
	if !use_dict {
		if cfg.is_max { peak_ins6(src, 0, ht, mask) } else { peak_ins3(src, 0, ht, mask) }
	}

	step_acc: u32 = 1 << 6
	for ip < match_limit {
		cur8 := load_u64(src[ip:])
		match_len, match_off: u32
		if cfg.is_max {
			match_len, match_off = peak_probe6(src, total_len, ip, cur8, ht, cfg.min_match, cfg.short_near, mask)
		} else {
			match_len, match_off = peak_probe3(src, total_len, ip, cur8, ht, cfg.min_match, cfg.short_near, mask)
		}

		if rep0 > 0 && rep0 <= ip && ((load_u64(src[ip - rep0:]) ~ cur8) & mask) == 0 {
			rm := count_match(src[ip:], src[ip - rep0:], total_len - ip)
			if rm >= cfg.min_match && (match_len < cfg.min_match || i32(rm) + 2 > peak_score(match_len, match_off)) {
				match_len = rm; match_off = rep0
			}
		}

		if match_len < cfg.min_match {
			ip += step_acc >> 6
			step_acc += 1
			continue
		}

		if match_len < cfg.lazy_cap && ip + 1 < match_limit {
			ip1 := ip + 1
			l1, o1: u32
			if cfg.is_max { l1, o1 = peak_probe6(src, total_len, ip1, load_u64(src[ip1:]), ht, cfg.min_match, cfg.short_near, mask) }
			else          { l1, o1 = peak_probe3(src, total_len, ip1, load_u64(src[ip1:]), ht, cfg.min_match, cfg.short_near, mask) }
			if l1 >= cfg.min_match && peak_score(l1, o1) >= peak_score(match_len, match_off) + 2 {
				ip = ip1; match_len = l1; match_off = o1
				if cfg.is_max && match_len < cfg.lazy_cap && ip + 1 < match_limit {
					ip2 := ip + 1
					l2, o2 := peak_probe6(src, total_len, ip2, load_u64(src[ip2:]), ht, cfg.min_match, cfg.short_near, mask)
					if l2 >= cfg.min_match && peak_score(l2, o2) >= peak_score(match_len, match_off) + 2 {
						ip = ip2; match_len = l2; match_off = o2
					}
				}
			}
		}

		step_acc = 1 << 6
		cur_lits := ip - anchor
		if cur_lits > 0 { mem.copy(lit_p, src[anchor:], int(cur_lits)); lit_p = lit_p[cur_lits:] }

		lit_code := min(cur_lits, u32(15))
		m_excess := match_len - cfg.min_match
		m_code := min(m_excess, u32(15))
		tok_p[0] = u8(lit_code << 4) | u8(m_code); tok_p = tok_p[1:]
		if cur_lits >= 15 { emit_extra_len(sc.ext_l, &ext_l_len, cur_lits - 15) }
		if m_excess >= 15 { emit_extra_len(sc.ext_m, &ext_m_len, m_excess - 15) }

		off16: u16
		if match_off < PEAK_NEAR_LIMIT {
			off16 = u16(match_off); rep0 = match_off
		} else {
			off16 = u16(PEAK_NEAR_LIMIT | (match_off & 0x03FF))
			ext_off_p[0] = u8(match_off >> 10); ext_off_p = ext_off_p[1:]
			rep0 = 0
		}
		store_u16(off_p, off16); off_p = off_p[2:]
		olo_p[0] = u8(off16 & 0xFF); olo_p = olo_p[1:]
		ohi_p[0] = u8(off16 >> 8);   ohi_p = ohi_p[1:]

		old_ip := ip
		ip += match_len
		anchor = ip
		if ip < match_limit {
			if cfg.is_max {
				if old_ip + 1 < ip - 2 { peak_ins6(src, old_ip + 1, ht, mask) }
				if old_ip + 2 < ip - 2 { peak_ins6(src, old_ip + 2, ht, mask) }
				if ip - 3 > old_ip + 2 { peak_ins6(src, ip - 3, ht, mask) }
				peak_ins6(src, ip - 2, ht, mask)
			} else {
				peak_ins3(src, ip - 2, ht, mask)
			}
		}
	}

	tail_lits := total_len - anchor
	if tail_lits > 0 { mem.copy(lit_p, src[anchor:], int(tail_lits)); lit_p = lit_p[tail_lits:] }

	return peak_finalize(
		src_in, src_len, dst, sc, cfg, dict, use_dict,
		u32(uintptr(tok_p) - uintptr(sc.tokens)),
		u32(uintptr(lit_p) - uintptr(sc.literals)),
		ext_l_len, ext_m_len,
		u32(uintptr(ext_off_p) - uintptr(sc.ext_off)),
	)
}

// Level 4: 16-bit Hash Chain (Depth 24) + Cost-Aware 2-Step Lazy -> standard Peak chunks
@(private = "file") HC_NIL       :: u32(0xFFFF_FFFF)
@(private = "file") HC_MAX_CHAIN :: u32(24)

@(private = "file")
hc_hash :: #force_inline proc(v, mask: u64) -> u32 {
	return u32(((v & mask) * 0x9E37_79B9_7F4A_7C15) >> (64 - HC_HASH_BITS))
}

@(private = "file")
hc_insert :: #force_inline proc(src: [^]u8, pos: u32, head, prev: [^]u32, mask: u64) {
	h := hc_hash(load_u64(src[pos:]), mask)
	prev[pos] = head[h]
	head[h] = pos
}

@(private = "file")
hc_probe :: #force_inline proc(
	src: [^]u8, total_len, pos: u32, cur8: u64, head, prev: [^]u32, rep0, min_m: u32, mask: u64,
) -> (bl, bo: u32) {
	h := hc_hash(cur8, mask)
	c := head[h]
	prev[pos] = c
	head[h] = pos
	best_sc: i32 = -1

	if rep0 > 0 && rep0 <= pos && ((load_u64(src[pos - rep0:]) ~ cur8) & mask) == 0 {
		rm := count_match(src[pos:], src[pos - rep0:], total_len - pos)
		if rm >= min_m { bl = rm; bo = rep0; best_sc = i32(rm) + 2 }
	}
	steps: u32 = 0
	max_len := total_len - pos
	for c != HC_NIL && steps < HC_MAX_CHAIN {
		steps += 1
		o := pos - c
		if o >= CHUNK_SIZE { break }
		if ((load_u64(src[c:]) ~ cur8) & mask) == 0 {
			if bl < min_m || (bl < max_len && src[c + bl] == src[pos + bl]) {
				m := count_match(src[pos:], src[c:], max_len)
				if peak_accept(m, o, min_m, 16384) {
					sc := i32(m) - (2 if o >= PEAK_NEAR_LIMIT else 0) + (2 if o == rep0 else 0)
					if sc > best_sc || (sc == best_sc && o < bo) {
						best_sc = sc; bl = m; bo = o
						if bl >= 128 { break }
					}
				}
			}
		}
		c = prev[c]
	}
	return
}

@(private = "file")
compress_chunk_hc :: proc(
	src_in: [^]u8, src_len: u32, dst: [^]u8, sc: ^Lane_Scratch, is_packet: bool, dict: ^Dict,
) -> (comp_size: u32, mode: Chunk_Mode) {
	if is_all_zero(src_in, src_len) { return 0, .Zero }
	min_len: u32 = 24 if (dict != nil && dict.len > 0) else 32
	if src_len < min_len { mem.copy(dst, src_in, int(src_len)); return src_len, .Raw }
	if !lane_scratch_ensure_hc(sc) {
		return compress_chunk_peak(src_in, src_len, dst, sc, 3, is_packet, dict)
	}

	cfg := peak_cfg_for_level(4, is_packet)
	min_m := cfg.min_match
	mask := min_match_mask(min_m)
	head := raw_data(sc.hc_head)
	prev := raw_data(sc.hc_prev)
	mem.set(head, 0xFF, int(HC_HASH_SIZE) * size_of(u32))

	use_dict := dict != nil && dict.len > 0 && dict.len <= STATIC_DICT_SIZE && (dict.len + src_len <= CHUNK_SIZE)
	src := src_in; dict_prefix: u32 = 0; total_len := src_len
	if use_dict {
		work := lane_dict_prepare(sc, dict)
		dict_prefix = dict.len
		mem.copy(work[dict_prefix:], src_in, int(src_len))
		dlim := dict_prefix - 8 if dict_prefix > 8 else 0
		for p: u32 = 0; p < dlim; p += 1 { hc_insert(work, p, head, prev, mask) }
		src = work; total_len = dict_prefix + src_len
	}

	tok_p, off_p, olo_p, ohi_p, lit_p, ext_off_p := sc.tokens, sc.offsets, sc.off_lo, sc.off_hi, sc.literals, sc.ext_off
	ext_l_len, ext_m_len: u32 = 0, 0
	rep0: u32 = 1
	ip := dict_prefix if use_dict else u32(1)
	anchor := dict_prefix
	match_limit := total_len - MIN_REMAIN
	if !use_dict { hc_insert(src, 0, head, prev, mask) }

	for ip < match_limit {
		match_len, match_off := hc_probe(src, total_len, ip, load_u64(src[ip:]), head, prev, rep0, min_m, mask)
		if match_len < min_m { ip += 1 + ((ip - anchor) >> 7); continue }

		if match_len < cfg.lazy_cap && ip + 1 < match_limit {
			l1, o1 := hc_probe(src, total_len, ip + 1, load_u64(src[ip + 1:]), head, prev, rep0, min_m, mask)
			s0 := i32(match_len) - (2 if match_off >= PEAK_NEAR_LIMIT else 0) + (2 if match_off == rep0 else 0)
			s1 := i32(l1) - (2 if o1 >= PEAK_NEAR_LIMIT else 0) + (2 if o1 == rep0 else 0)
			if l1 >= min_m && s1 >= s0 + 2 {
				ip += 1; match_len = l1; match_off = o1; s0 = s1
				if match_len < cfg.lazy_cap && ip + 1 < match_limit {
					l2, o2 := hc_probe(src, total_len, ip + 1, load_u64(src[ip + 1:]), head, prev, rep0, min_m, mask)
					s2 := i32(l2) - (2 if o2 >= PEAK_NEAR_LIMIT else 0) + (2 if o2 == rep0 else 0)
					if l2 >= min_m && s2 >= s0 + 2 { ip += 1; match_len = l2; match_off = o2 }
				}
			}
		}

		cur_lits := ip - anchor
		if cur_lits > 0 { mem.copy(lit_p, src[anchor:], int(cur_lits)); lit_p = lit_p[cur_lits:] }
		lit_code := min(cur_lits, u32(15))
		m_excess := match_len - min_m
		m_code := min(m_excess, u32(15))
		tok_p[0] = u8(lit_code << 4) | u8(m_code); tok_p = tok_p[1:]
		if cur_lits >= 15 { emit_extra_len(sc.ext_l, &ext_l_len, cur_lits - 15) }
		if m_excess >= 15 { emit_extra_len(sc.ext_m, &ext_m_len, m_excess - 15) }

		off16: u16
		if match_off < PEAK_NEAR_LIMIT { off16 = u16(match_off); rep0 = match_off } else {
			off16 = u16(PEAK_NEAR_LIMIT | (match_off & 0x03FF))
			ext_off_p[0] = u8(match_off >> 10); ext_off_p = ext_off_p[1:]
			rep0 = 0
		}
		store_u16(off_p, off16); off_p = off_p[2:]
		olo_p[0] = u8(off16 & 0xFF); olo_p = olo_p[1:]
		ohi_p[0] = u8(off16 >> 8);   ohi_p = ohi_p[1:]

		next_ip := ip + match_len
		ins_end := min(next_ip, match_limit)
		if match_len <= 64 {
			for p := ip + 1; p < ins_end; p += 1 { hc_insert(src, p, head, prev, mask) }
		} else {
			e1 := min(ip + 16, ins_end)
			for p := ip + 1; p < e1; p += 1 { hc_insert(src, p, head, prev, mask) }
			ts := max(e1, ins_end - 16 if ins_end > 16 else ip + 1)
			for p := ts; p < ins_end; p += 1 { hc_insert(src, p, head, prev, mask) }
		}
		ip = next_ip; anchor = ip
	}

	tail_lits := total_len - anchor
	if tail_lits > 0 { mem.copy(lit_p, src[anchor:], int(tail_lits)); lit_p = lit_p[tail_lits:] }
	return peak_finalize(
		src_in, src_len, dst, sc, cfg, dict, use_dict,
		u32(uintptr(tok_p) - uintptr(sc.tokens)),
		u32(uintptr(lit_p) - uintptr(sc.literals)),
		ext_l_len, ext_m_len,
		u32(uintptr(ext_off_p) - uintptr(sc.ext_off)),
	)
}

// Level 5: Forward DP Optimal Parser (Depth 32, min_match=4, Nib Cost) -> standard Peak chunks
@(private = "file") DP_MAX_CHAIN :: u32(32)
@(private = "file") DP_RELAX_CAP :: u32(32)
@(private = "file") DP_SKIP_LEN  :: u32(128)
@(private = "file") DP_INF       :: u32(0x3FFF_FFFF)

@(private = "file")
dp_match_cost :: #force_inline proc(mlen, moff, cur_rep0: u32) -> u32 {
	cost: u32
	if moff == cur_rep0 {
		cost = 18
	} else if moff < 256 {
		cost = 38
	} else if moff < PEAK_NEAR_LIMIT {
		cost = 44
	} else {
		cost = 60
	}
	exc := mlen - 4
	if exc >= 15 {
		cost += 16 * (1 + (exc - 15) / 255)
	}
	return cost
}

@(private = "file")
dp_looks_incompressible :: proc(src: [^]u8, length: u32) -> bool {
	if length < 4096 { return false }
	probe_ht: [2048]u32 = ---
	mem.set(&probe_ht[0], 0xFF, size_of(probe_ht))
	hits: u32 = 0
	lim := length - 8
	for p: u32 = 0; p < lim; p += 8 {
		v := load_u32(src[p:])
		h := (v * 2654435761) >> 21
		prev_p := probe_ht[h]
		probe_ht[h] = p
		if prev_p != HC_NIL && load_u32(src[prev_p:]) == v {
			hits += 1
		}
	}
	return hits * 64 < (length >> 3)
}

@(private = "file")
compress_chunk_dp :: proc(
	src_in: [^]u8, src_len: u32, dst: [^]u8, sc: ^Lane_Scratch, is_packet: bool, dict: ^Dict,
) -> (comp_size: u32, mode: Chunk_Mode) {
	if is_all_zero(src_in, src_len) { return 0, .Zero }
	min_len: u32 = 24 if (dict != nil && dict.len > 0) else 32
	if src_len < min_len { mem.copy(dst, src_in, int(src_len)); return src_len, .Raw }

	use_dict := dict != nil && dict.len > 0 && dict.len <= STATIC_DICT_SIZE && (dict.len + src_len <= CHUNK_SIZE)
	if !use_dict && !is_packet && dp_looks_incompressible(src_in, src_len) {
		return compress_chunk_hc(src_in, src_len, dst, sc, is_packet, dict)
	}
	if !lane_scratch_ensure_dp(sc) {
		return compress_chunk_hc(src_in, src_len, dst, sc, is_packet, dict)
	}

	cfg      := peak_cfg_for_level(5, is_packet)
	head     := raw_data(sc.hc_head)
	prev     := raw_data(sc.hc_prev)
	dp_price := raw_data(sc.dp_price)
	dp_mlen  := raw_data(sc.dp_mlen)
	dp_moff  := raw_data(sc.dp_moff)
	dp_rep0  := raw_data(sc.dp_rep0)
	mem.set(head, 0xFF, int(HC_HASH_SIZE) * size_of(u32))

	src := src_in; dict_prefix: u32 = 0; total_len := src_len
	if use_dict {
		work := lane_dict_prepare(sc, dict)
		dict_prefix = dict.len
		mem.copy(work[dict_prefix:], src_in, int(src_len))
		dlim := dict_prefix - 4 if dict_prefix > 4 else 0
		for p: u32 = 0; p < dlim; p += 1 { hc_insert(work, p, head, prev, MASK4) }
		src = work; total_len = dict_prefix + src_len
	}

	top_syms: [63]u8 = ---
	h15, _, h63 := peak_top63(src[dict_prefix:], src_len, &top_syms)
	lit_cost: [256]u32
	for i in 0 ..< 256 { lit_cost[i] = 16 }
	if h63 * 2 > src_len {
		c15: u32 = 8 if (h15 * 4 > src_len * 3) else 9
		for i in 0 ..< 15  { lit_cost[top_syms[i]] = c15 }
		for i in 15 ..< 31 { lit_cost[top_syms[i]] = 11 }
		for i in 31 ..< 63 { lit_cost[top_syms[i]] = 13 }
	}

	for i := dict_prefix + 1; i <= total_len; i += 1 { dp_price[i] = DP_INF }
	dp_price[dict_prefix] = 0
	dp_mlen[dict_prefix]  = 0
	dp_moff[dict_prefix]  = 0
	dp_rep0[dict_prefix]  = 1

	match_limit := total_len - MIN_REMAIN

	for pos := dict_prefix; pos < total_len; pos += 1 {
		cur_p := dp_price[pos]
		if cur_p == DP_INF { continue }
		cur_rep0 := dp_rep0[pos]

		lp := cur_p + lit_cost[src[pos]]
		if lp < dp_price[pos + 1] {
			dp_price[pos + 1] = lp
			dp_mlen[pos + 1]  = 0
			dp_moff[pos + 1]  = 0
			dp_rep0[pos + 1]  = cur_rep0
		}

		if pos >= match_limit { continue }

		cur8 := load_u64(src[pos:])
		cur4 := u32(cur8)
		h    := hc_hash(cur8, MASK4)
		c    := head[h]
		prev[pos] = c
		head[h]   = pos

		max_len := total_len - pos
		best_len: u32 = 3
		best_off: u32 = 0

		if cur_rep0 > 0 && cur_rep0 <= pos && load_u32(src[pos - cur_rep0:]) == cur4 {
			rm := count_match(src[pos:], src[pos - cur_rep0:], max_len)
			cap_m := min(rm, DP_RELAX_CAP)
			for k: u32 = 4; k <= cap_m; k += 1 {
				mp := cur_p + dp_match_cost(k, cur_rep0, cur_rep0)
				if mp < dp_price[pos + k] {
					dp_price[pos + k] = mp
					dp_mlen[pos + k]  = k
					dp_moff[pos + k]  = cur_rep0
					dp_rep0[pos + k]  = cur_rep0
				}
			}
			if rm > DP_RELAX_CAP {
				mp := cur_p + dp_match_cost(rm, cur_rep0, cur_rep0)
				if mp < dp_price[pos + rm] {
					dp_price[pos + rm] = mp
					dp_mlen[pos + rm]  = rm
					dp_moff[pos + rm]  = cur_rep0
					dp_rep0[pos + rm]  = cur_rep0
				}
			}
			best_len = rm
			best_off = cur_rep0
		}

		steps: u32 = 0
		for c != HC_NIL && steps < DP_MAX_CHAIN && best_len < DP_SKIP_LEN {
			steps += 1
			o := pos - c
			if o >= CHUNK_SIZE { break }
			if load_u32(src[c:]) == cur4 &&
			   (best_len < 4 || (best_len < max_len && src[c + best_len] == src[pos + best_len])) {
				m := count_match(src[pos:], src[c:], max_len)
				if m > best_len {
					nrep: u32 = o if o < PEAK_NEAR_LIMIT else 0
					cap_m := min(m, DP_RELAX_CAP)
					for k := best_len + 1; k <= cap_m; k += 1 {
						mp := cur_p + dp_match_cost(k, o, cur_rep0)
						if mp < dp_price[pos + k] {
							dp_price[pos + k] = mp
							dp_mlen[pos + k]  = k
							dp_moff[pos + k]  = o
							dp_rep0[pos + k]  = nrep
						}
					}
					if m > DP_RELAX_CAP {
						mp := cur_p + dp_match_cost(m, o, cur_rep0)
						if mp < dp_price[pos + m] {
							dp_price[pos + m] = mp
							dp_mlen[pos + m]  = m
							dp_moff[pos + m]  = o
							dp_rep0[pos + m]  = nrep
						}
					}
					best_len = m
					best_off = o
				}
			}
			c = prev[c]
		}

		if best_len >= DP_SKIP_LEN && best_off > 0 {
			end_p := pos + best_len
			ins_end := min(end_p, match_limit)
			e1 := min(pos + 16, ins_end)
			for p := pos + 1; p < e1; p += 1 { hc_insert(src, p, head, prev, MASK4) }
			ts := max(e1, ins_end - 16 if ins_end > 16 else pos + 1)
			for p := ts; p < ins_end; p += 1 { hc_insert(src, p, head, prev, MASK4) }
			pos = end_p - 1
		}
	}

	n_seq: u32 = 0
	cur := total_len
	for cur > dict_prefix {
		ml := dp_mlen[cur]
		if ml == 0 {
			cur -= 1
		} else {
			dp_price[n_seq] = cur
			n_seq += 1
			cur -= ml
		}
	}

	tok_p, off_p, olo_p, ohi_p, lit_p, ext_off_p := sc.tokens, sc.offsets, sc.off_lo, sc.off_hi, sc.literals, sc.ext_off
	ext_l_len, ext_m_len: u32 = 0, 0
	anchor := dict_prefix

	for idx := n_seq; idx > 0; idx -= 1 {
		end_p     := dp_price[idx - 1]
		match_len := dp_mlen[end_p]
		match_off := dp_moff[end_p]
		ip        := end_p - match_len

		cur_lits := ip - anchor
		if cur_lits > 0 { mem.copy(lit_p, src[anchor:], int(cur_lits)); lit_p = lit_p[cur_lits:] }
		lit_code := min(cur_lits, u32(15))
		m_excess := match_len - 4
		m_code   := min(m_excess, u32(15))
		tok_p[0] = u8(lit_code << 4) | u8(m_code); tok_p = tok_p[1:]
		if cur_lits >= 15 { emit_extra_len(sc.ext_l, &ext_l_len, cur_lits - 15) }
		if m_excess >= 15 { emit_extra_len(sc.ext_m, &ext_m_len, m_excess - 15) }

		off16: u16
		if match_off < PEAK_NEAR_LIMIT { off16 = u16(match_off) } else {
			off16 = u16(PEAK_NEAR_LIMIT | (match_off & 0x03FF))
			ext_off_p[0] = u8(match_off >> 10); ext_off_p = ext_off_p[1:]
		}
		store_u16(off_p, off16); off_p = off_p[2:]
		olo_p[0] = u8(off16 & 0xFF); olo_p = olo_p[1:]
		ohi_p[0] = u8(off16 >> 8);   ohi_p = ohi_p[1:]
		anchor = end_p
	}

	tail_lits := total_len - anchor
	if tail_lits > 0 { mem.copy(lit_p, src[anchor:], int(tail_lits)); lit_p = lit_p[tail_lits:] }
	return peak_finalize(
		src_in, src_len, dst, sc, cfg, dict, use_dict,
		u32(uintptr(tok_p) - uintptr(sc.tokens)),
		u32(uintptr(lit_p) - uintptr(sc.literals)),
		ext_l_len, ext_m_len,
		u32(uintptr(ext_off_p) - uintptr(sc.ext_off)),
	)
}

@(private = "file")
turbo_hash6 :: #force_inline proc(v: u64) -> u32 {
	return u32(((v & MASK6) * 0x9E37_79B9_7F4A_7C15) >> (64 - TURBO_HASH_BITS))
}

@(private = "file")
turbo_accept :: #force_inline proc(mlen, moff: u32) -> bool {
	if mlen >= 10 { return true }
	if mlen >= 7  { return moff < 32768 }
	return mlen == 6 && moff < 8192
}

@(private = "file")
compress_chunk_turbo :: proc(src: [^]u8, src_len: u32, dst: [^]u8, sc: ^Lane_Scratch) -> (comp_size: u32, mode: Chunk_Mode) {
	if is_all_zero(src, src_len) { return 0, .Zero }
	if src_len < 32 { mem.copy(dst, src, int(src_len)); return src_len, .Raw }

	ht := sc.ht64
	mem.zero(ht, int(TURBO_HASH_SIZE) * size_of(u64))
	tok_p, off_p, lit_p, ext_off_p := sc.tokens, sc.offsets, sc.literals, sc.ext_off
	ext_l_len, ext_m_len: u32 = 0, 0
	ip, anchor: u32 = 1, 0
	match_limit := src_len - MIN_REMAIN
	ht[turbo_hash6(load_u64(src))] = 0
	step_acc: u32 = 1 << 6

	for ip < match_limit {
		cur8 := load_u64(src[ip:])
		h := turbo_hash6(cur8)
		entry := ht[h]; ht[h] = (entry << 32) | u64(ip)
		s0, s1 := u32(entry), u32(entry >> 32)
		match_len, match_off: u32 = 0, 0
		if s0 < ip && ((load_u64(src[s0:]) ~ cur8) & MASK6) == 0 {
			m0 := count_match(src[ip:], src[s0:], src_len - ip); o0 := ip - s0
			if turbo_accept(m0, o0) { match_len = m0; match_off = o0 }
		}
		if s1 != s0 && s1 < ip && ((load_u64(src[s1:]) ~ cur8) & MASK6) == 0 {
			m1 := count_match(src[ip:], src[s1:], src_len - ip); o1 := ip - s1
			if turbo_accept(m1, o1) && m1 > match_len { match_len = m1; match_off = o1 }
		}
		if match_len < TURBO_MIN_MATCH { ip += step_acc >> 6; step_acc += 1; continue }

		if match_len < 32 && ip + 1 < match_limit {
			ip1 := ip + 1; next8 := load_u64(src[ip1:])
			h1 := turbo_hash6(next8); e1 := ht[h1]; ht[h1] = (e1 << 32) | u64(ip1)
			c0, c1 := u32(e1), u32(e1 >> 32)
			b1_len, b1_off: u32 = 0, 0
			if c0 < ip1 && ((load_u64(src[c0:]) ~ next8) & MASK6) == 0 {
				m0 := count_match(src[ip1:], src[c0:], src_len - ip1); o0 := ip1 - c0
				if turbo_accept(m0, o0) { b1_len = m0; b1_off = o0 }
			}
			if c1 != c0 && c1 < ip1 && ((load_u64(src[c1:]) ~ next8) & MASK6) == 0 {
				m1 := count_match(src[ip1:], src[c1:], src_len - ip1); o1 := ip1 - c1
				if turbo_accept(m1, o1) && m1 > b1_len { b1_len = m1; b1_off = o1 }
			}
			pen: u32 = 1 if (b1_off >= 32768 && match_off < 32768) else 0
			if b1_len >= match_len + 2 + pen { ip = ip1; match_len = b1_len; match_off = b1_off }
		}

		step_acc = 1 << 6
		cur_lits := ip - anchor
		if cur_lits > 0 { mem.copy(lit_p, src[anchor:], int(cur_lits)); lit_p = lit_p[cur_lits:] }
		lit_code := min(cur_lits, u32(15)); m_excess := match_len - TURBO_MIN_MATCH; m_code := min(m_excess, u32(15))
		tok_p[0] = u8(lit_code << 4) | u8(m_code); tok_p = tok_p[1:]
		if cur_lits >= 15 { emit_extra_len(sc.ext_l, &ext_l_len, cur_lits - 15) }
		if m_excess >= 15 { emit_extra_len(sc.ext_m, &ext_m_len, m_excess - 15) }
		if match_off < 32768 {
			store_u16(off_p, u16(match_off))
		} else {
			store_u16(off_p, u16(match_off & 0x7FFF) | 0x8000)
			ext_off_p[0] = u8(match_off >> 15); ext_off_p = ext_off_p[1:]
		}
		off_p = off_p[2:]
		ip += match_len; anchor = ip
		if ip < match_limit {
			p2 := ip - 2; h2 := turbo_hash6(load_u64(src[p2:]))
			ht[h2] = (ht[h2] << 32) | u64(p2)
		}
	}

	tail_lits := src_len - anchor
	if tail_lits > 0 { mem.copy(lit_p, src[anchor:], int(tail_lits)); lit_p = lit_p[tail_lits:] }

	tok_len := u32(uintptr(tok_p) - uintptr(sc.tokens))
	off_len := u32(uintptr(off_p) - uintptr(sc.offsets))
	lit_len := u32(uintptr(lit_p) - uintptr(sc.literals))
	ext_off_len := u32(uintptr(ext_off_p) - uintptr(sc.ext_off))
	total_size := u32(size_of(Turbo_Header)) + tok_len + off_len + lit_len + ext_l_len + ext_m_len + ext_off_len
	if total_size >= src_len { mem.copy(dst, src, int(src_len)); return src_len, .Raw }

	hdr := Turbo_Header{tokens_len = tok_len, offsets_len = off_len, literals_len = lit_len, ext_l_len = ext_l_len, ext_m_len = ext_m_len}
	mem.copy(dst, &hdr, size_of(hdr))
	p := u32(size_of(hdr))
	if tok_len > 0     { mem.copy(dst[p:], sc.tokens, int(tok_len)); p += tok_len }
	if off_len > 0     { mem.copy(dst[p:], sc.offsets, int(off_len)); p += off_len }
	if lit_len > 0     { mem.copy(dst[p:], sc.literals, int(lit_len)); p += lit_len }
	if ext_l_len > 0   { mem.copy(dst[p:], sc.ext_l, int(ext_l_len)); p += ext_l_len }
	if ext_m_len > 0   { mem.copy(dst[p:], sc.ext_m, int(ext_m_len)); p += ext_m_len }
	if ext_off_len > 0 { mem.copy(dst[p:], sc.ext_off, int(ext_off_len)); p += ext_off_len }
	return p, .Turbo
}

@(private = "file")
compress_chunk :: proc(level: int, is_packet: bool, src: [^]u8, src_len: u32, dst: [^]u8, sc: ^Lane_Scratch, dict: ^Dict) -> (u32, Chunk_Mode) {
	if level <= 1 { return compress_chunk_turbo(src, src_len, dst, sc) }
	if level == 4 { return compress_chunk_hc(src, src_len, dst, sc, is_packet, dict) }
	if level >= 5 { return compress_chunk_dp(src, src_len, dst, sc, is_packet, dict) }
	return compress_chunk_peak(src, src_len, dst, sc, level, is_packet, dict)
}

// ---------------------------------------------------------------------------
// Peak & Turbo Decoders (AVX2 + Scalar)
// ---------------------------------------------------------------------------

@(private = "file")
Peak_Bounds :: struct {
	tok_end, lit_end, ext_l_end, ext_m_end, ext_off_end, dst_base: [^]u8,
}

@(private = "file")
tail_copy_small :: #force_inline proc(dst, src: [^]u8, n: uintptr) {
	if n <= 16 {
		i: uintptr = 0
		for i + 8 <= n { store_u64(dst[i:], load_u64(src[i:])); i += 8 }
		if i + 4 <= n  { store_u32(dst[i:], load_u32(src[i:])); i += 4 }
		for i < n      { dst[i] = src[i]; i += 1 }
		return
	}
	mem.copy(dst, src, int(n))
}

@(private = "file")
peak_tail :: #force_no_inline proc(
	tok_p, tok_end, off_p, lit_p, lit_end, ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst_base, op, op_end: [^]u8,
	has_pending: bool, pend_l, pend_m, pend_off, min_match: uintptr,
) -> bool {
	tp, ofp, lp, el, em, eo, o := tok_p, off_p, lit_p, ext_l, ext_m, ext_off, op
	if uintptr(o) > uintptr(op_end) || uintptr(lp) > uintptr(lit_end) ||
	   uintptr(el) > uintptr(ext_l_end) || uintptr(em) > uintptr(ext_m_end) || uintptr(eo) > uintptr(ext_off_end) {
		return false
	}
	if has_pending {
		if pend_l > uintptr(op_end) - uintptr(o) || pend_l > uintptr(lit_end) - uintptr(lp) { return false }
		if pend_l > 0 { tail_copy_small(o, lp, pend_l); o = o[pend_l:]; lp = lp[pend_l:] }
		if pend_m > uintptr(op_end) - uintptr(o) || pend_off == 0 || pend_off > uintptr(o) - uintptr(dst_base) { return false }
		msrc := ([^]u8)(uintptr(o) - pend_off)
		if pend_off >= pend_m { tail_copy_small(o, msrc, pend_m) } else { for k: uintptr = 0; k < pend_m; k += 1 { o[k] = msrc[k] } }
		o = o[pend_m:]
	}
	for uintptr(tp) < uintptr(tok_end) {
		tok := uintptr(tp[0]); tp = tp[1:]
		l_len := tok >> 4
		if l_len == 15 {
			for { if uintptr(el) >= uintptr(ext_l_end) { return false }; b := el[0]; el = el[1:]; l_len += uintptr(b); if b != 255 { break } }
		}
		m_code := tok & 15; m_len := m_code + min_match
		if m_code == 15 {
			for { if uintptr(em) >= uintptr(ext_m_end) { return false }; b := em[0]; em = em[1:]; m_len += uintptr(b); if b != 255 { break } }
		}
		off := uintptr(load_u16(ofp)); ofp = ofp[2:]
		if off >= uintptr(PEAK_NEAR_LIMIT) {
			if uintptr(eo) >= uintptr(ext_off_end) { return false }
			off = (off & 0x03FF) | (uintptr(eo[0]) << 10); eo = eo[1:]
		}
		if l_len > uintptr(op_end) - uintptr(o) || l_len > uintptr(lit_end) - uintptr(lp) { return false }
		if l_len > 0 { tail_copy_small(o, lp, l_len); o = o[l_len:]; lp = lp[l_len:] }
		if m_len > uintptr(op_end) - uintptr(o) || off == 0 || off > uintptr(o) - uintptr(dst_base) { return false }
		msrc := ([^]u8)(uintptr(o) - off)
		if off >= m_len { tail_copy_small(o, msrc, m_len) } else { for k: uintptr = 0; k < m_len; k += 1 { o[k] = msrc[k] } }
		o = o[m_len:]
	}
	tail_rem := uintptr(op_end) - uintptr(o)
	if tail_rem != uintptr(lit_end) - uintptr(lp) || uintptr(el) != uintptr(ext_l_end) || uintptr(em) != uintptr(ext_m_end) || uintptr(eo) != uintptr(ext_off_end) {
		return false
	}
	if tail_rem > 0 { tail_copy_small(o, lp, tail_rem) }
	return true
}

when ODIN_ARCH == .amd64 {
	@(private = "file")
	wild_copy_16 :: #force_inline proc(dst, src: [^]u8, length: uintptr) {
		off: uintptr = 16
		for off < length { store_u8x16(dst[off:], load_u8x16(src[off:])); off += 16 }
	}
	@(private = "file", enable_target_feature = "avx,avx2")
	wild_copy_32 :: #force_inline proc(dst, src: [^]u8, length: uintptr) {
		off: uintptr = 32
		for off < length { store_u8x32(dst[off:], load_u8x32(src[off:])); off += 32 }
	}
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	copy_overlap_long :: #force_no_inline proc(op, msrc: [^]u8, off, m_len: uintptr) {
		v := load_u8x16(msrc); m := OVERLAP_SHUF_MASK[off]
		pat128 := x86._mm_shuffle_epi8(transmute(x86.__m128i)v, transmute(x86.__m128i)m)
		step := OVERLAP_STEP[off]
		if intrinsics.expect(step == 16, true) {
			pat256 := transmute(simd.u8x32)avx2_broadcastsi128_si256(pat128)
			k: uintptr = 0
			for k + 128 <= m_len {
				store_u8x32(op[k:], pat256); store_u8x32(op[k + 32:], pat256)
				store_u8x32(op[k + 64:], pat256); store_u8x32(op[k + 96:], pat256)
				k += 128
			}
			for k < m_len { store_u8x32(op[k:], pat256); k += 32 }
			return
		}
		pat := transmute(simd.u8x16)pat128
		store_u8x16(op, pat)
		k := step
		for k < m_len { store_u8x16(op[k:], pat); k += step }
	}
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	copy_overlap_fast :: #force_inline proc(op, msrc: [^]u8, off, m_len: uintptr) {
		if intrinsics.expect(m_len <= 16, true) {
			v := load_u8x16(msrc); m := OVERLAP_SHUF_MASK[off]
			store_u8x16(op, transmute(simd.u8x16)x86._mm_shuffle_epi8(transmute(x86.__m128i)v, transmute(x86.__m128i)m))
		} else {
			copy_overlap_long(op, msrc, off, m_len)
		}
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	peak_loop_branchless :: #force_no_inline proc(
		tok_p_in, off_p_in, lit_p_in, ext_l_in, ext_m_in, ext_off_in, dst: [^]u8,
		b: ^Peak_Bounds, raw_size, fast_margin: u32, $MIN_MATCH: uintptr, $HAS_FAR: bool,
	) -> bool {
		tok_p, off_p, lit_p, ext_l, ext_m, ext_off := tok_p_in, off_p_in, lit_p_in, ext_l_in, ext_m_in, ext_off_in
		op := dst
		op_fast_end := dst[raw_size - fast_margin:] if raw_size > fast_margin else dst
		dst_base_u := uintptr(b.dst_base)
		has_pending := false
		pend_l, pend_m, pend_off: uintptr = 0, 0, 0

		for uintptr(tok_p) < uintptr(b.tok_end) && uintptr(op) < uintptr(op_fast_end) {
			if intrinsics.expect(uintptr(lit_p) > uintptr(b.lit_end) || uintptr(ext_l) > uintptr(b.ext_l_end) || uintptr(ext_m) > uintptr(b.ext_m_end) || uintptr(ext_off) > uintptr(b.ext_off_end), false) { return false }
			rem_tok := uintptr(b.tok_end) - uintptr(tok_p)
			lit_safe := (uintptr(b.lit_end) - uintptr(lit_p)) >> 5
			el_safe := (uintptr(b.ext_l_end) - uintptr(ext_l)) + 32
			em_safe := (uintptr(b.ext_m_end) - uintptr(ext_m)) + 32
			batch := min(rem_tok, max(uintptr(1), min(lit_safe, min(el_safe, em_safe))))
			when HAS_FAR {
				eo_safe := (uintptr(b.ext_off_end) - uintptr(ext_off)) + 32
				batch = min(batch, max(uintptr(1), eo_safe))
			}
			tok_batch_end := tok_p[batch:]
			for uintptr(tok_p) < uintptr(tok_batch_end) && uintptr(op) < uintptr(op_fast_end) {
				tok := uintptr(tok_p[0]); tok_p = tok_p[1:]
				off := uintptr(load_u16(off_p)); off_p = off_p[2:]
				l_len := tok >> 4; m_code := tok & 15
				is_le := uintptr(1) if l_len == 15 else 0
				l_len += uintptr(ext_l[0]) if is_le != 0 else 0; ext_l = ext_l[is_le:]
				is_me := uintptr(1) if m_code == 15 else 0
				m_len := m_code + MIN_MATCH + (uintptr(ext_m[0]) if is_me != 0 else 0); ext_m = ext_m[is_me:]
				when HAS_FAR {
					is_far := uintptr(1) if off >= uintptr(PEAK_NEAR_LIMIT) else 0
					far_off := (off & 0x03FF) | (uintptr(ext_off[0]) << 10)
					off = far_off if is_far != 0 else off
					ext_off = ext_off[is_far:]
				}
				if intrinsics.expect((l_len | m_len) > 32, false) {
					if intrinsics.expect(uintptr(lit_p) > uintptr(b.lit_end) || uintptr(ext_l) > uintptr(b.ext_l_end) || uintptr(ext_m) > uintptr(b.ext_m_end) || uintptr(ext_off) > uintptr(b.ext_off_end), false) { return false }
					rebatch := l_len > 32
					if l_len == 15 + 255 {
						rebatch = true
						for { if intrinsics.expect(uintptr(ext_l) >= uintptr(b.ext_l_end), false) { return false }; eb := ext_l[0]; ext_l = ext_l[1:]; l_len += uintptr(eb); if eb != 255 { break } }
					}
					if m_len == MIN_MATCH + 15 + 255 {
						rebatch = true
						for { if intrinsics.expect(uintptr(ext_m) >= uintptr(b.ext_m_end), false) { return false }; eb := ext_m[0]; ext_m = ext_m[1:]; m_len += uintptr(eb); if eb != 255 { break } }
					}
					if intrinsics.expect(l_len > uintptr(b.lit_end) - uintptr(lit_p), false) { return false }
					if intrinsics.expect(l_len + m_len > uintptr(op_fast_end) - uintptr(op), false) {
						has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break
					}
					store_u8x32(op, load_u8x32(lit_p)); if l_len > 32 { wild_copy_32(op, lit_p, l_len) }
					op = op[l_len:]; lit_p = lit_p[l_len:]
					if intrinsics.expect(off == 0 || off > uintptr(op) - dst_base_u, false) { return false }
					msrc := ([^]u8)(uintptr(op) - off)
					if off >= 32 { store_u8x32(op, load_u8x32(msrc)); if m_len > 32 { wild_copy_32(op, msrc, m_len) } }
					else if off >= 16 { store_u8x16(op, load_u8x16(msrc)); if m_len > 16 { wild_copy_16(op, msrc, m_len) } }
					else { copy_overlap_fast(op, msrc, off, m_len) }
					op = op[m_len:]
					if rebatch { break }
					continue
				}
				store_u8x32(op, load_u8x32(lit_p))
				op = op[l_len:]; lit_p = lit_p[l_len:]
				if intrinsics.expect(off == 0 || off > uintptr(op) - dst_base_u, false) { return false }
				msrc := ([^]u8)(uintptr(op) - off)
				if intrinsics.expect(off >= 32, true) { store_u8x32(op, load_u8x32(msrc)) }
				else if off >= 16 { store_u8x16(op, load_u8x16(msrc)); store_u8x16(op[16:], load_u8x16(msrc[16:])) }
				else { copy_overlap_fast(op, msrc, off, m_len) }
				op = op[m_len:]
			}
			if has_pending { break }
		}
		op_end := dst[raw_size:]
		if uintptr(op) > uintptr(op_end) || uintptr(lit_p) > uintptr(b.lit_end) { return false }
		if has_pending || uintptr(tok_p) < uintptr(b.tok_end) {
			return peak_tail(tok_p, b.tok_end, off_p, lit_p, b.lit_end, ext_l, b.ext_l_end, ext_m, b.ext_m_end, ext_off, b.ext_off_end, b.dst_base, op, op_end, has_pending, pend_l, pend_m, pend_off, MIN_MATCH)
		}
		tail_rem := uintptr(op_end) - uintptr(op)
		if tail_rem != uintptr(b.lit_end) - uintptr(lit_p) || uintptr(ext_l) != uintptr(b.ext_l_end) || uintptr(ext_m) != uintptr(b.ext_m_end) || uintptr(ext_off) != uintptr(b.ext_off_end) { return false }
		if tail_rem > 0 { tail_copy_small(op, lit_p, tail_rem) }
		return true
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	peak_loop_cold_ext :: #force_no_inline proc(
		tok_p_in, off_p_in, lit_p_in, ext_l_in, ext_m_in, ext_off_in, dst: [^]u8,
		b: ^Peak_Bounds, raw_size, fast_margin: u32, $MIN_MATCH: uintptr, $COLD_FAR: bool,
	) -> bool {
		tok_p, off_p, lit_p, ext_l, ext_m, ext_off := tok_p_in, off_p_in, lit_p_in, ext_l_in, ext_m_in, ext_off_in
		op := dst
		op_fast_end := dst[raw_size - fast_margin:] if raw_size > fast_margin else dst
		dst_base_u := uintptr(b.dst_base)
		has_pending := false
		pend_l, pend_m, pend_off: uintptr = 0, 0, 0

		when COLD_FAR {
			safe64k_u := min(dst_base_u + 65535, uintptr(op_fast_end))
			for uintptr(tok_p) < uintptr(b.tok_end) && uintptr(op) < uintptr(op_fast_end) {
				if intrinsics.expect(uintptr(lit_p) > uintptr(b.lit_end), false) { return false }
				rem_tok := uintptr(b.tok_end) - uintptr(tok_p)
				lit_safe := (uintptr(b.lit_end) - uintptr(lit_p)) >> 4
				batch := min(rem_tok, max(uintptr(1), lit_safe))
				tok_batch_end := tok_p[batch:]
				in_phase_b := uintptr(op) >= safe64k_u
				phase_end := op_fast_end if in_phase_b else ([^]u8)(safe64k_u)

				for uintptr(tok_p) < uintptr(tok_batch_end) && uintptr(op) < uintptr(phase_end) {
					tok := uintptr(tok_p[0]); tok_p = tok_p[1:]
					off := uintptr(load_u16(off_p)); off_p = off_p[2:]
					l_len := tok >> 4; m_code := tok & 15
					if intrinsics.expect((u32(l_len == 15) | u32(m_code == 15) | u32(off - 32 >= uintptr(PEAK_NEAR_LIMIT) - 32)) != 0, false) {
						if intrinsics.expect(uintptr(lit_p) > uintptr(b.lit_end), false) { return false }
						if off >= uintptr(PEAK_NEAR_LIMIT) {
							if intrinsics.expect(uintptr(ext_off) >= uintptr(b.ext_off_end), false) { return false }
							off = (off & 0x03FF) | (uintptr(ext_off[0]) << 10); ext_off = ext_off[1:]
						}
						if l_len == 15 {
							for { if intrinsics.expect(uintptr(ext_l) >= uintptr(b.ext_l_end), false) { return false }; eb := ext_l[0]; ext_l = ext_l[1:]; l_len += uintptr(eb); if eb != 255 { break } }
						}
						m_len := m_code + MIN_MATCH
						if m_code == 15 {
							for { if intrinsics.expect(uintptr(ext_m) >= uintptr(b.ext_m_end), false) { return false }; eb := ext_m[0]; ext_m = ext_m[1:]; m_len += uintptr(eb); if eb != 255 { break } }
						}
						if intrinsics.expect(l_len > uintptr(b.lit_end) - uintptr(lit_p), false) { return false }
						if intrinsics.expect(l_len + m_len > uintptr(op_fast_end) - uintptr(op), false) {
							has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break
						}
						store_u8x32(op, load_u8x32(lit_p)); if l_len > 32 { wild_copy_32(op, lit_p, l_len) }
						op = op[l_len:]; lit_p = lit_p[l_len:]
						if intrinsics.expect(off == 0 || off > uintptr(op) - dst_base_u, false) { return false }
						msrc := ([^]u8)(uintptr(op) - off)
						if off >= 32 { store_u8x32(op, load_u8x32(msrc)); if m_len > 32 { wild_copy_32(op, msrc, m_len) } }
						else if off >= 16 { store_u8x16(op, load_u8x16(msrc)); if m_len > 16 { wild_copy_16(op, msrc, m_len) } }
						else { copy_overlap_fast(op, msrc, off, m_len) }
						op = op[m_len:]
						if l_len > 16 { break }
						continue
					}
					store_u8x16(op, load_u8x16(lit_p))
					op = op[l_len:]; lit_p = lit_p[l_len:]
					if !in_phase_b && intrinsics.expect(off > uintptr(op) - dst_base_u, false) { return false }
					store_u8x32(op, load_u8x32(([^]u8)(uintptr(op) - off)))
					op = op[m_code + MIN_MATCH:]
				}
				if has_pending { break }
			}
		} else {
			for uintptr(tok_p) < uintptr(b.tok_end) && uintptr(op) < uintptr(op_fast_end) {
				if intrinsics.expect(uintptr(lit_p) > uintptr(b.lit_end) || uintptr(ext_off) > uintptr(b.ext_off_end), false) { return false }
				rem_tok := uintptr(b.tok_end) - uintptr(tok_p)
				lit_safe := (uintptr(b.lit_end) - uintptr(lit_p)) >> 4
				eo_safe := (uintptr(b.ext_off_end) - uintptr(ext_off)) + 32
				batch := min(rem_tok, max(uintptr(1), min(lit_safe, eo_safe)))
				tok_batch_end := tok_p[batch:]
				for uintptr(tok_p) < uintptr(tok_batch_end) && uintptr(op) < uintptr(op_fast_end) {
					tok := uintptr(tok_p[0]); tok_p = tok_p[1:]
					off := uintptr(load_u16(off_p)); off_p = off_p[2:]
					l_len := tok >> 4; m_code := tok & 15
					is_far := uintptr(1) if off >= uintptr(PEAK_NEAR_LIMIT) else 0
					far_off := (off & 0x03FF) | (uintptr(ext_off[0]) << 10)
					off = far_off if is_far != 0 else off; ext_off = ext_off[is_far:]
					if intrinsics.expect((u32(l_len == 15) | u32(m_code == 15) | u32(off < 32)) != 0, false) {
						if intrinsics.expect(uintptr(lit_p) > uintptr(b.lit_end) || uintptr(ext_off) > uintptr(b.ext_off_end), false) { return false }
						if l_len == 15 {
							for { if intrinsics.expect(uintptr(ext_l) >= uintptr(b.ext_l_end), false) { return false }; eb := ext_l[0]; ext_l = ext_l[1:]; l_len += uintptr(eb); if eb != 255 { break } }
						}
						m_len := m_code + MIN_MATCH
						if m_code == 15 {
							for { if intrinsics.expect(uintptr(ext_m) >= uintptr(b.ext_m_end), false) { return false }; eb := ext_m[0]; ext_m = ext_m[1:]; m_len += uintptr(eb); if eb != 255 { break } }
						}
						if intrinsics.expect(l_len > uintptr(b.lit_end) - uintptr(lit_p), false) { return false }
						if intrinsics.expect(l_len + m_len > uintptr(op_fast_end) - uintptr(op), false) {
							has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break
						}
						store_u8x32(op, load_u8x32(lit_p)); if l_len > 32 { wild_copy_32(op, lit_p, l_len) }
						op = op[l_len:]; lit_p = lit_p[l_len:]
						if intrinsics.expect(off == 0 || off > uintptr(op) - dst_base_u, false) { return false }
						msrc := ([^]u8)(uintptr(op) - off)
						if off >= 32 { store_u8x32(op, load_u8x32(msrc)); if m_len > 32 { wild_copy_32(op, msrc, m_len) } }
						else if off >= 16 { store_u8x16(op, load_u8x16(msrc)); if m_len > 16 { wild_copy_16(op, msrc, m_len) } }
						else { copy_overlap_fast(op, msrc, off, m_len) }
						op = op[m_len:]
						if l_len > 16 { break }
						continue
					}
					store_u8x16(op, load_u8x16(lit_p))
					op = op[l_len:]; lit_p = lit_p[l_len:]
					if intrinsics.expect(off > uintptr(op) - dst_base_u, false) { return false }
					store_u8x32(op, load_u8x32(([^]u8)(uintptr(op) - off)))
					op = op[m_code + MIN_MATCH:]
				}
				if has_pending { break }
			}
		}
		op_end := dst[raw_size:]
		if uintptr(op) > uintptr(op_end) || uintptr(lit_p) > uintptr(b.lit_end) { return false }
		if has_pending || uintptr(tok_p) < uintptr(b.tok_end) {
			return peak_tail(tok_p, b.tok_end, off_p, lit_p, b.lit_end, ext_l, b.ext_l_end, ext_m, b.ext_m_end, ext_off, b.ext_off_end, b.dst_base, op, op_end, has_pending, pend_l, pend_m, pend_off, MIN_MATCH)
		}
		tail_rem := uintptr(op_end) - uintptr(op)
		if tail_rem != uintptr(b.lit_end) - uintptr(lit_p) || uintptr(ext_l) != uintptr(b.ext_l_end) || uintptr(ext_m) != uintptr(b.ext_m_end) || uintptr(ext_off) != uintptr(b.ext_off_end) { return false }
		if tail_rem > 0 { tail_copy_small(op, lit_p, tail_rem) }
		return true
	}
}

@(private = "file")
peak_decode_stream :: proc(
	mode: Stream_Mode, src, dst: [^]u8, raw_len, comp_len: u32, use_static: bool, static_lut: ^Static_LUT,
) -> (out: [^]u8, ok: bool) {
	switch mode {
	case .Raw:
		if comp_len != raw_len { return nil, false }
		return src, true
	case .Nib4:
		if use_static { if !nib4_decode(&static_lut.decode_lut[0], src, dst, raw_len, comp_len) { return nil, false } }
		else { if comp_len < 16 || !nib4_decode(src, src[16:], dst, raw_len, comp_len - 16) { return nil, false } }
		return dst, true
	case .Nib5:
		if use_static { if !nib5_decode(&static_lut.decode_lut[0], src, dst, raw_len, comp_len) { return nil, false } }
		else { if comp_len < 32 || !nib5_decode(src, src[32:], dst, raw_len, comp_len - 32) { return nil, false } }
		return dst, true
	case .Nib6:
		if use_static { if !nib6_decode(&static_lut.decode_lut[0], src, dst, raw_len, comp_len) { return nil, false } }
		else { if comp_len < 64 || !nib6_decode(src, src[64:], dst, raw_len, comp_len - 64) { return nil, false } }
		return dst, true
	case .Rep0:
		return nil, false
	}
	return nil, false
}

@(private = "file")
decompress_peak_chunk :: proc(
	src: [^]u8, comp_size: u32, dst: [^]u8, raw_size: u32, mode: Chunk_Mode, sc: ^Lane_Scratch, dict: ^Dict,
) -> bool {
	if raw_size == 0 || raw_size > CHUNK_SIZE { return false }
	hdr: Peak_Header
	hdr_size: u32
	if mode == .Peak {
		if comp_size < size_of(Peak_Header) { return false }
		mem.copy(&hdr, src, size_of(hdr)); hdr_size = size_of(hdr)
	} else if mode == .Peak_Small {
		if comp_size < size_of(Peak_Small_Header) { return false }
		sh: Peak_Small_Header; mem.copy(&sh, src, size_of(sh))
		hdr = {
			tok_raw_len = u32(sh.tok_raw_len), tok_comp_len = u32(sh.tok_comp_len), off_hi_comp = u32(sh.off_hi_comp),
			lit_raw_len = u32(sh.lit_raw_len), lit_comp_len = u32(sh.lit_comp_len), ext_l_len = u32(sh.ext_l_len), ext_m_len = u32(sh.ext_m_len),
			tok_mode = sh.tok_mode, off_hi_mode = sh.off_hi_mode, lit_mode = sh.lit_mode, flags = sh.flags,
		}
		hdr_size = size_of(sh)
	} else if mode == .Peak_Tiny {
		if comp_size < size_of(Peak_Tiny_Header) { return false }
		th: Peak_Tiny_Header; mem.copy(&th, src, size_of(th))
		hdr = {
			tok_raw_len = u32(th.tok_raw_len), tok_comp_len = u32(th.tok_raw_len),
			lit_raw_len = u32(th.lit_raw_len), lit_comp_len = u32(th.lit_raw_len),
			ext_l_len = u32(th.ext_l_len), ext_m_len = u32(th.ext_m_len), flags = th.flags,
		}
		hdr_size = size_of(th)
	} else {
		return false
	}

	if hdr.tok_mode > u8(Stream_Mode.Nib6) || hdr.lit_mode > u8(Stream_Mode.Nib6) || hdr.off_hi_mode > u8(Stream_Mode.Rep0) { return false }
	if hdr.tok_raw_len > raw_size / 4 || hdr.lit_raw_len > raw_size { return false }

	tok_mode := Stream_Mode(hdr.tok_mode); off_hi_mode := Stream_Mode(hdr.off_hi_mode); lit_mode := Stream_Mode(hdr.lit_mode)
	if tok_mode == .Raw && hdr.tok_comp_len != hdr.tok_raw_len { return false }
	if lit_mode == .Raw && hdr.lit_comp_len != hdr.lit_raw_len { return false }

	off_total: u64
	if off_hi_mode == .Raw {
		off_total = u64(hdr.tok_raw_len) * 2
	} else if off_hi_mode == .Rep0 {
		if hdr.off_hi_comp > hdr.tok_raw_len { return false }
		off_total = ((u64(hdr.tok_raw_len) + 7) >> 3) + u64(hdr.off_hi_comp) * 2
	} else {
		off_total = u64(hdr.tok_raw_len) + u64(hdr.off_hi_comp)
	}
	min_bytes := u64(hdr_size) + u64(hdr.tok_comp_len) + off_total + u64(hdr.lit_comp_len) + u64(hdr.ext_l_len) + u64(hdr.ext_m_len)
	if min_bytes > u64(comp_size) { return false }

	use_dict := (hdr.flags & PEAK_FLAG_STATIC_DICT) != 0
	tok_static := (hdr.flags & PEAK_FLAG_TOK_STATIC_LUT) != 0
	lit_static := (hdr.flags & PEAK_FLAG_LIT_STATIC_LUT) != 0
	if use_dict && (dict == nil || dict.len == 0 || u64(dict.len) + u64(raw_size) > u64(CHUNK_SIZE)) { return false }
	if (tok_static || lit_static) && (dict == nil || !dict.has_lut) { return false }

	p := src[hdr_size:]
	tok_in := p; p = p[hdr.tok_comp_len:]

	off_p: [^]u8
	if off_hi_mode == .Raw {
		off_p = p; p = p[hdr.tok_raw_len * 2:]
	} else if off_hi_mode == .Rep0 {
		mask_bytes := (hdr.tok_raw_len + 7) >> 3
		mask_p := p; p = p[mask_bytes:]
		new_offs := p; p = p[hdr.off_hi_comp * 2:]
		if !rep0_expand(new_offs, p, mask_p, sc.dec_off16, int(hdr.tok_raw_len)) { return false }
		off_p = sc.dec_off16
	} else {
		off_lo_in := p; p = p[hdr.tok_raw_len:]
		off_hi_in := p; p = p[hdr.off_hi_comp:]
		hi_dec, hi_ok := peak_decode_stream(off_hi_mode, off_hi_in, sc.dec_off_hi, hdr.tok_raw_len, hdr.off_hi_comp, false, nil)
		if !hi_ok { return false }
		zip_off16(off_lo_in, hi_dec, sc.dec_off16, hdr.tok_raw_len)
		off_p = sc.dec_off16
	}

	lit_in := p; p = p[hdr.lit_comp_len:]
	ext_l := p; p = p[hdr.ext_l_len:]; ext_l_end := p
	ext_m := p; p = p[hdr.ext_m_len:]; ext_m_end := p
	ext_off := p; ext_off_end := src[comp_size:]

	static_lut: ^Static_LUT = &dict.lut if (dict != nil && dict.has_lut) else nil
	tok_p := tok_in
	if tok_mode != .Raw {
		ok: bool; tok_p, ok = peak_decode_stream(tok_mode, tok_in, sc.dec_tok, hdr.tok_raw_len, hdr.tok_comp_len, tok_static, static_lut)
		if !ok { return false }
	}
	lit_p := lit_in
	if lit_mode != .Raw {
		ok: bool; lit_p, ok = peak_decode_stream(lit_mode, lit_in, sc.dec_lit, hdr.lit_raw_len, hdr.lit_comp_len, lit_static, static_lut)
		if !ok { return false }
	}

	dst_base, decode_dst := dst, dst
	if use_dict {
		work := lane_dict_prepare(sc, dict)
		dst_base = work; decode_dst = work[dict.len:]
	}

	bounds := Peak_Bounds{
		tok_end = tok_p[hdr.tok_raw_len:], lit_end = lit_p[hdr.lit_raw_len:],
		ext_l_end = ext_l_end, ext_m_end = ext_m_end, ext_off_end = ext_off_end, dst_base = dst_base,
	}
	mm_code := (hdr.flags & PEAK_MIN_MATCH_MASK) >> PEAK_MIN_MATCH_SHIFT
	dec_ok := false
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			cold := (hdr.flags & PEAK_FLAG_COLD_EXT) != 0
			ext_off_len := u64(comp_size) - min_bytes
			has_far := ext_off_len > 0
			cold_far := ext_off_len * 16 <= u64(hdr.tok_raw_len)
			margin: u32 = 0 if use_dict else (48 if cold else 96)
			dispatch :: #force_inline proc(
				tp, ofp, lp, el, em, eo, dd: [^]u8, b: ^Peak_Bounds, rs, mg: u32, cold, hf, cf: bool, $MM: uintptr,
			) -> bool {
				if cold {
					if cf { return peak_loop_cold_ext(tp, ofp, lp, el, em, eo, dd, b, rs, mg, MM, true) }
					return peak_loop_cold_ext(tp, ofp, lp, el, em, eo, dd, b, rs, mg, MM, false)
				}
				if hf { return peak_loop_branchless(tp, ofp, lp, el, em, eo, dd, b, rs, mg, MM, true) }
				return peak_loop_branchless(tp, ofp, lp, el, em, eo, dd, b, rs, mg, MM, false)
			}
			switch mm_code {
			case 0: dec_ok = dispatch(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, margin, cold, has_far, cold_far, 6)
			case 1: dec_ok = dispatch(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, margin, cold, has_far, cold_far, 4)
			case 2: dec_ok = dispatch(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, margin, cold, has_far, cold_far, 5)
			case 3: dec_ok = dispatch(tok_p, off_p, lit_p, ext_l, ext_m, ext_off, decode_dst, &bounds, raw_size, margin, cold, has_far, cold_far, 8)
			}
		} else {
			mm: uintptr = 6
			if mm_code == 1 { mm = 4 } else if mm_code == 2 { mm = 5 } else if mm_code == 3 { mm = 8 }
			dec_ok = peak_tail(tok_p, bounds.tok_end, off_p, lit_p, bounds.lit_end, ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst_base, decode_dst, decode_dst[raw_size:], false, 0, 0, 0, mm)
		}
	} else {
		mm: uintptr = 6
		if mm_code == 1 { mm = 4 } else if mm_code == 2 { mm = 5 } else if mm_code == 3 { mm = 8 }
		dec_ok = peak_tail(tok_p, bounds.tok_end, off_p, lit_p, bounds.lit_end, ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst_base, decode_dst, decode_dst[raw_size:], false, 0, 0, 0, mm)
	}
	if !dec_ok { return false }
	if use_dict { mem.copy(dst, decode_dst, int(raw_size)) }
	return true
}

@(private = "file")
turbo_tail :: #force_no_inline proc(
	tok_p, tok_end, off_p, lit_p, lit_end, ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst_base, op, op_end: [^]u8,
	has_pending: bool, pend_l, pend_m, pend_off: uintptr,
) -> bool {
	tp, ofp, lp, el, em, eo, o := tok_p, off_p, lit_p, ext_l, ext_m, ext_off, op
	if uintptr(o) > uintptr(op_end) || uintptr(lp) > uintptr(lit_end) ||
	   uintptr(el) > uintptr(ext_l_end) || uintptr(em) > uintptr(ext_m_end) || uintptr(eo) > uintptr(ext_off_end) { return false }
	if has_pending {
		if pend_l > uintptr(op_end) - uintptr(o) || pend_l > uintptr(lit_end) - uintptr(lp) { return false }
		if pend_l > 0 { mem.copy(o, lp, int(pend_l)); o = o[pend_l:]; lp = lp[pend_l:] }
		if pend_m > uintptr(op_end) - uintptr(o) || pend_off == 0 || pend_off > uintptr(o) - uintptr(dst_base) { return false }
		msrc := ([^]u8)(uintptr(o) - pend_off)
		if pend_off >= pend_m { mem.copy(o, msrc, int(pend_m)) } else { for k: uintptr = 0; k < pend_m; k += 1 { o[k] = msrc[k] } }
		o = o[pend_m:]
	}
	for uintptr(tp) < uintptr(tok_end) {
		tok := uintptr(tp[0]); tp = tp[1:]
		l_len := tok >> 4
		if l_len == 15 {
			for { if uintptr(el) >= uintptr(ext_l_end) { return false }; b := el[0]; el = el[1:]; l_len += uintptr(b); if b != 255 { break } }
		}
		m_code := tok & 15; m_len := m_code + uintptr(TURBO_MIN_MATCH)
		if m_code == 15 {
			for { if uintptr(em) >= uintptr(ext_m_end) { return false }; b := em[0]; em = em[1:]; m_len += uintptr(b); if b != 255 { break } }
		}
		off16 := uintptr(load_u16(ofp)); ofp = ofp[2:]
		off := off16
		if off16 >= 32768 {
			if uintptr(eo) >= uintptr(ext_off_end) { return false }
			off = (off16 & 0x7FFF) | (uintptr(eo[0]) << 15); eo = eo[1:]
		}
		if l_len > uintptr(op_end) - uintptr(o) || l_len > uintptr(lit_end) - uintptr(lp) { return false }
		if l_len > 0 { mem.copy(o, lp, int(l_len)); o = o[l_len:]; lp = lp[l_len:] }
		if m_len > uintptr(op_end) - uintptr(o) || off == 0 || off > uintptr(o) - uintptr(dst_base) { return false }
		msrc := ([^]u8)(uintptr(o) - off)
		if off >= m_len { mem.copy(o, msrc, int(m_len)) } else { for k: uintptr = 0; k < m_len; k += 1 { o[k] = msrc[k] } }
		o = o[m_len:]
	}
	tail_rem := uintptr(op_end) - uintptr(o)
	if tail_rem != uintptr(lit_end) - uintptr(lp) || uintptr(el) != uintptr(ext_l_end) || uintptr(em) != uintptr(ext_m_end) || uintptr(eo) != uintptr(ext_off_end) { return false }
	if tail_rem > 0 { mem.copy(o, lp, int(tail_rem)) }
	return true
}

@(private = "file")
decompress_turbo_chunk :: proc(src: [^]u8, comp_size: u32, dst: [^]u8, raw_size: u32) -> bool {
	if raw_size == 0 || raw_size > CHUNK_SIZE || comp_size < size_of(Turbo_Header) { return false }
	hdr: Turbo_Header
	mem.copy(&hdr, src, size_of(hdr))
	if u64(hdr.offsets_len) != u64(hdr.tokens_len) * 2 || hdr.tokens_len > raw_size / TURBO_MIN_MATCH || hdr.literals_len > raw_size { return false }
	min_bytes := u64(size_of(hdr)) + u64(hdr.tokens_len) + u64(hdr.offsets_len) + u64(hdr.literals_len) + u64(hdr.ext_l_len) + u64(hdr.ext_m_len)
	if min_bytes > u64(comp_size) { return false }

	tok_p := src[size_of(hdr):]; tok_end := tok_p[hdr.tokens_len:]
	off_p := tok_end; lit_p := off_p[hdr.offsets_len:]; lit_end := lit_p[hdr.literals_len:]
	ext_l := lit_end; ext_l_end := ext_l[hdr.ext_l_len:]
	ext_m := ext_l_end; ext_m_end := ext_m[hdr.ext_m_len:]
	ext_off := ext_m_end; ext_off_end := src[comp_size:]

	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			return decompress_turbo_avx2(tok_p, tok_end, off_p, lit_p, lit_end, ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst, raw_size)
		}
	}
	return turbo_tail(tok_p, tok_end, off_p, lit_p, lit_end, ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst, dst, dst[raw_size:], false, 0, 0, 0)
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	decompress_turbo_avx2 :: #force_no_inline proc(
		tok_p_in, tok_end, off_p_in, lit_p_in, lit_end, ext_l_in, ext_l_end, ext_m_in, ext_m_end, ext_off_in, ext_off_end, dst: [^]u8,
		raw_size: u32,
	) -> bool {
		tok_p, off_p, lit_p, ext_l, ext_m, ext_off := tok_p_in, off_p_in, lit_p_in, ext_l_in, ext_m_in, ext_off_in
		op := dst
		op_fast_end := dst[raw_size - 96:] if raw_size > 96 else dst
		safe32k_u := min(uintptr(dst) + 32768, uintptr(op_fast_end))
		has_pending := false
		pend_l, pend_m, pend_off: uintptr = 0, 0, 0

		for uintptr(tok_p) < uintptr(tok_end) && uintptr(op) < uintptr(op_fast_end) {
			if intrinsics.expect(uintptr(lit_p) > uintptr(lit_end) || uintptr(ext_l) > uintptr(ext_l_end) || uintptr(ext_m) > uintptr(ext_m_end) || uintptr(ext_off) > uintptr(ext_off_end), false) { return false }
			rem_tok := uintptr(tok_end) - uintptr(tok_p)
			lit_safe := (uintptr(lit_end) - uintptr(lit_p)) >> 5
			el_safe := (uintptr(ext_l_end) - uintptr(ext_l)) + 32
			em_safe := (uintptr(ext_m_end) - uintptr(ext_m)) + 32
			batch := min(rem_tok, max(uintptr(1), min(lit_safe, min(el_safe, em_safe))))
			tok_batch_end := tok_p[batch:]
			in_phase_b := uintptr(op) >= safe32k_u
			phase_end := op_fast_end if in_phase_b else ([^]u8)(safe32k_u)

			for uintptr(tok_p) < uintptr(tok_batch_end) && uintptr(op) < uintptr(phase_end) {
				tok := uintptr(tok_p[0]); tok_p = tok_p[1:]
				off := uintptr(load_u16(off_p)); off_p = off_p[2:]
				l_len := tok >> 4; m_code := tok & 15
				is_le := uintptr(1) if l_len == 15 else 0
				l_len += uintptr(ext_l[0]) if is_le != 0 else 0; ext_l = ext_l[is_le:]
				is_me := uintptr(1) if m_code == 15 else 0
				m_len := m_code + uintptr(TURBO_MIN_MATCH) + (uintptr(ext_m[0]) if is_me != 0 else 0); ext_m = ext_m[is_me:]

				if intrinsics.expect((u32((l_len | m_len) > 32) | u32(off >= 32768)) != 0, false) {
					if intrinsics.expect(uintptr(lit_p) > uintptr(lit_end) || uintptr(ext_l) > uintptr(ext_l_end) || uintptr(ext_m) > uintptr(ext_m_end), false) { return false }
					rebatch := l_len > 32
					if off >= 32768 {
						if intrinsics.expect(uintptr(ext_off) >= uintptr(ext_off_end), false) { return false }
						off = (off & 0x7FFF) | (uintptr(ext_off[0]) << 15); ext_off = ext_off[1:]
					}
					if l_len == 15 + 255 {
						rebatch = true
						for { if intrinsics.expect(uintptr(ext_l) >= uintptr(ext_l_end), false) { return false }; eb := ext_l[0]; ext_l = ext_l[1:]; l_len += uintptr(eb); if eb != 255 { break } }
					}
					if m_len == uintptr(TURBO_MIN_MATCH) + 15 + 255 {
						rebatch = true
						for { if intrinsics.expect(uintptr(ext_m) >= uintptr(ext_m_end), false) { return false }; eb := ext_m[0]; ext_m = ext_m[1:]; m_len += uintptr(eb); if eb != 255 { break } }
					}
					if intrinsics.expect(l_len > uintptr(lit_end) - uintptr(lit_p), false) { return false }
					if intrinsics.expect(l_len + m_len > uintptr(op_fast_end) - uintptr(op), false) {
						has_pending = true; pend_l = l_len; pend_m = m_len; pend_off = off; break
					}
					store_u8x32(op, load_u8x32(lit_p)); if l_len > 32 { wild_copy_32(op, lit_p, l_len) }
					op = op[l_len:]; lit_p = lit_p[l_len:]
					if intrinsics.expect(off == 0 || off > uintptr(op) - uintptr(dst), false) { return false }
					msrc := ([^]u8)(uintptr(op) - off)
					if off >= 32 { store_u8x32(op, load_u8x32(msrc)); if m_len > 32 { wild_copy_32(op, msrc, m_len) } }
					else if off >= 16 { store_u8x16(op, load_u8x16(msrc)); if m_len > 16 { wild_copy_16(op, msrc, m_len) } }
					else { copy_overlap_fast(op, msrc, off, m_len) }
					op = op[m_len:]
					if rebatch { break }
					continue
				}
				store_u8x32(op, load_u8x32(lit_p))
				op = op[l_len:]; lit_p = lit_p[l_len:]
				if !in_phase_b && intrinsics.expect(off > uintptr(op) - uintptr(dst), false) { return false }
				msrc := ([^]u8)(uintptr(op) - off)
				if intrinsics.expect(off >= 32, true) { store_u8x32(op, load_u8x32(msrc)) }
				else if off >= 16 { store_u8x16(op, load_u8x16(msrc)); store_u8x16(op[16:], load_u8x16(msrc[16:])) }
				else { if intrinsics.expect(off == 0, false) { return false }; copy_overlap_fast(op, msrc, off, m_len) }
				op = op[m_len:]
			}
			if has_pending { break }
		}
		op_end := dst[raw_size:]
		if uintptr(op) > uintptr(op_end) || uintptr(lit_p) > uintptr(lit_end) { return false }
		if has_pending || uintptr(tok_p) < uintptr(tok_end) {
			return turbo_tail(tok_p, tok_end, off_p, lit_p, lit_end, ext_l, ext_l_end, ext_m, ext_m_end, ext_off, ext_off_end, dst, op, op_end, has_pending, pend_l, pend_m, pend_off)
		}
		tail_rem := uintptr(op_end) - uintptr(op)
		if tail_rem != uintptr(lit_end) - uintptr(lit_p) || uintptr(ext_l) != uintptr(ext_l_end) || uintptr(ext_m) != uintptr(ext_m_end) || uintptr(ext_off) != uintptr(ext_off_end) { return false }
		if tail_rem > 0 { mem.copy(op, lit_p, int(tail_rem)) }
		return true
	}
}

@(private = "file")
decompress_chunk_safe :: proc(
	src_base: [^]u8, src_total_len, chunk_off: u64, c_size: u32, dst: [^]u8, raw_size: u32,
	mode: Chunk_Mode, sc: ^Lane_Scratch, dict: ^Dict,
) -> bool {
	if chunk_off > src_total_len || u64(c_size) > src_total_len - chunk_off { return false }
	sp := src_base[chunk_off:]
	if !(mode == .Raw || mode == .Zero || chunk_off + u64(c_size) + u64(TAIL_PAD) <= src_total_len) {
		if c_size > CHUNK_SIZE { return false }
		if c_size > 0 { mem.copy(sc.dec_pad, sp, int(c_size)) }
		mem.zero(sc.dec_pad[c_size:], int(TAIL_PAD))
		sp = sc.dec_pad
	}
	switch mode {
	case .Zero:
		if c_size != 0 { return false }
		zero_mem(dst, raw_size)
		return true
	case .Raw:
		if c_size != raw_size { return false }
		if raw_size > 0 { mem.copy(dst, sp, int(raw_size)) }
		return true
	case .Peak, .Peak_Small, .Peak_Tiny:
		return decompress_peak_chunk(sp, c_size, dst, raw_size, mode, sc, dict)
	case .Turbo:
		return decompress_turbo_chunk(sp, c_size, dst, raw_size)
	}
	return false
}

// ---------------------------------------------------------------------------
// AXZ Multi-Strip Archive Public API
// ---------------------------------------------------------------------------

@(private = "file")
read_wire_header :: proc(data: []u8) -> (hdr: Wire_Header, ok: bool) {
	if len(data) < size_of(Wire_Header) { return {}, false }
	mem.copy(&hdr, raw_data(data), size_of(hdr))
	if hdr.magic != AXZ_MAGIC || hdr.strip_count == 0 || hdr.strip_count > MAX_STRIPS { return {}, false }
	if hdr.chunk_size == 0 || hdr.chunk_size > CHUNK_SIZE { return {}, false }
	if (hdr.flags & 0xFFFF_00E0) != 0 || ((hdr.flags >> 8) & 0xFF) > u32(Transform.SoA) { return {}, false }
	if hdr.raw_size == 0 {
		if hdr.chunk_count != 0 { return {}, false }
	} else {
		exp_cc := (hdr.raw_size + u64(hdr.chunk_size) - 1) / u64(hdr.chunk_size)
		if exp_cc == 0 || exp_cc > u64(max(u32)) || u64(hdr.chunk_count) != exp_cc { return {}, false }
	}
	dir_end := u64(size_of(Wire_Header)) + u64(hdr.strip_count) * u64(size_of(Strip_Desc))
	if dir_end > u64(len(data)) { return {}, false }
	return hdr, true
}

@(private = "file")
read_strip_desc :: #force_inline proc(src: [^]u8, idx: u32) -> (sd: Strip_Desc) {
	mem.copy(&sd, src[size_of(Wire_Header) + int(idx) * size_of(Strip_Desc):], size_of(sd))
	return
}

@(private = "file")
read_local_entry :: #force_inline proc(strip_base: [^]u8, idx: u32) -> (e: Local_Entry) {
	mem.copy(&e, strip_base[int(idx) * size_of(Local_Entry):], size_of(e))
	return
}

compress_bound :: proc(raw_size: int, max_strips: u32 = MAX_STRIPS) -> int {
	ms := MAX_STRIPS if (max_strips == 0 || max_strips == THREADS_AUTO || max_strips > MAX_STRIPS) else max_strips
	cs := int(STATIC_DICT_MAX_CHUNK)
	chunks := max((max(raw_size, 0) + cs - 1) / cs, 1)
	overhead := size_of(Wire_Header) + int(ms) * size_of(Strip_Desc) + chunks * size_of(Local_Entry)
	return overhead + max(raw_size, 0) + int(TAIL_PAD) + 256
}

is_archive :: proc(data: []u8) -> bool {
	_, ok := read_wire_header(data)
	return ok
}

inspect :: proc(data: []u8) -> (info: Info, st: Status) {
	hdr, ok := read_wire_header(data)
	if !ok { return {}, .Corrupt }
	return Info {
		raw_size            = hdr.raw_size,
		chunk_size          = hdr.chunk_size,
		chunk_count         = hdr.chunk_count,
		strip_count         = hdr.strip_count,
		transform           = Transform((hdr.flags >> 8) & 0xFF),
		transform_stride    = hdr.transform_stride,
		dict_id             = hdr.dict_id,
		user_meta           = hdr.user_meta,
		has_checksum        = (hdr.flags & HDR_FLAG_HAS_CHECKSUM) != 0,
		per_chunk_transform = (hdr.flags & HDR_FLAG_PER_CHUNK_XFORM) != 0,
	}, .Ok
}

frame_compressed_size :: proc(data: []u8) -> (size: int, st: Status) {
	hdr, ok := read_wire_header(data)
	if !ok { return 0, .Corrupt }
	sp := raw_data(data)
	end := u64(size_of(Wire_Header)) + u64(hdr.strip_count) * u64(size_of(Strip_Desc))
	for s: u32 = 0; s < hdr.strip_count; s += 1 {
		sd := read_strip_desc(sp, s)
		if sd.strip_offset > u64(len(data)) || u64(sd.strip_size) > u64(len(data)) - sd.strip_offset { return 0, .Corrupt }
		send := sd.strip_offset + u64(sd.strip_size)
		if send > end { end = send }
	}
	if end + u64(TAIL_PAD) <= u64(len(data)) { return int(end + u64(TAIL_PAD)), .Ok }
	return int(end), .Ok
}

@(private = "file")
Strip_Pub :: struct {
	strip_ptr:   [^]u8,
	strip_size:  u32,
	chunk_count: u32,
	strip_crc:   u32,
	_pad:        [44]u8,
}

@(private = "file")
Comp_Job :: struct {
	src:         []u8,
	opts:        Options,
	chunk_size:  u32,
	chunk_count: u64,
	strip_count: u64,
	use_dict:    bool,
	strips:      [MAX_STRIPS]Strip_Pub,
	failed:      u32,
}

@(private = "file")
compress_strip_worker :: proc(varg: rawptr, li, lc: u32, sc: ^Lane_Scratch) {
	_ = lc
	job := cast(^Comp_Job)varg
	sc_cnt := job.strip_count
	if u64(li) >= sc_cnt { return }

	cc := job.chunk_count
	my_chunks := u32((cc - 1 - u64(li)) / sc_cnt + 1) if u64(li) < cc else 0
	if my_chunks == 0 {
		job.strips[li] = {strip_crc = checksum32(nil) if job.opts.checksum else 0}
		return
	}

	chunk_sz := job.chunk_size
	table_bytes := int(my_chunks) * size_of(Local_Entry)
	need_bytes := table_bytes + int(my_chunks) * (int(chunk_sz) + 64) + 1024
	dedup_cap := 0
	if job.opts.dedup && my_chunks > 1 {
		dedup_cap = 64
		for dedup_cap < int(my_chunks) * 4 { dedup_cap <<= 1 }
	}
	if !lane_scratch_ensure_strip(sc, need_bytes, dedup_cap) {
		intrinsics.atomic_store_explicit(&job.failed, 1, .Relaxed)
		return
	}

	strip_buf := raw_data(sc.strip_buf)
	entries := (cast([^]Local_Entry)strip_buf)[:my_chunks]
	payload_buf := strip_buf[table_bytes:]
	if dedup_cap > 0 { mem.zero(raw_data(sc.dedup_keys), dedup_cap * size_of(u64)) }
	dedup_mask := u64(dedup_cap - 1) if dedup_cap > 0 else 0
	cur_off: u32 = 0
	src_ptr := raw_data(job.src)

	for local_i: u32 = 0; local_i < my_chunks; local_i += 1 {
		global_ci := u64(li) + u64(local_i) * sc_cnt
		raw_off := global_ci * u64(chunk_sz)
		c_raw := u32(min(u64(chunk_sz), u64(len(job.src)) - raw_off))
		c_in := src_ptr[raw_off:]

		if job.opts.transform != .None {
			transform_encode(job.opts.transform, c_in[:c_raw], sc.xform_tile[:c_raw], job.opts.transform_stride, u32(raw_off))
			c_in = sc.xform_tile
		}

		out_p := payload_buf[cur_off:]
		c_size, c_mode := compress_chunk(job.opts.level, false, c_in, c_raw, out_p, sc, job.opts.dict if job.use_dict else nil)
		if c_mode == .Zero {
			entries[local_i] = {payload_offset = 0, comp_and_mode = u32(Chunk_Mode.Zero) << 28, raw_size = c_raw}
			continue
		}

		is_dup := false; dup_local: u32 = 0
		if dedup_cap > 0 {
			h := checksum64(out_p[:c_size])
			if h == 0 { h = 1 }
			slot := h & dedup_mask
			for {
				k := sc.dedup_keys[slot]
				if k == 0 { sc.dedup_keys[slot] = h; sc.dedup_vals[slot] = local_i; break }
				if k == h {
					prev := sc.dedup_vals[slot]
					pe := entries[prev]
					if (pe.comp_and_mode & 0x0FFF_FFFF) == c_size && pe.raw_size == c_raw && Chunk_Mode(pe.comp_and_mode >> 28) == c_mode &&
					   mem.compare_ptrs(payload_buf[pe.payload_offset:], out_p, int(c_size)) == 0 {
						is_dup = true; dup_local = prev; break
					}
				}
				slot = (slot + 1) & dedup_mask
			}
		}
		if is_dup {
			entries[local_i] = entries[dup_local]
		} else {
			entries[local_i] = {payload_offset = cur_off, comp_and_mode = (c_size & 0x0FFF_FFFF) | (u32(c_mode) << 28), raw_size = c_raw}
			cur_off += c_size
		}
	}

	my_size := u32(table_bytes) + cur_off
	job.strips[li] = {
		strip_ptr   = strip_buf,
		strip_size  = my_size,
		chunk_count = my_chunks,
		strip_crc   = checksum32(strip_buf[:my_size]) if job.opts.checksum else 0,
	}
}

ctx_compress :: proc(ctx: ^Context, src, dst: []u8, opts_in := OPTIONS_DEFAULT) -> (comp_size: int, st: Status) {
	if ctx == nil { return 0, .Invalid_Arg }
	opts := opts_in
	if opts.level == 0 { opts.level = LEVEL_DEFAULT }
	if opts.level < LEVEL_MIN || opts.level > LEVEL_MAX { return 0, .Invalid_Arg }
	if u8(opts.transform) > u8(Transform.SoA) { return 0, .Invalid_Arg }

	req := ctx.max_threads if opts.threads == THREADS_AUTO else clamp(opts.threads, u32(1), ctx.max_threads)
	use_dict := opts.dict != nil && opts.dict.len > 0 && opts.level != 1
	chunk_sz := STATIC_DICT_MAX_CHUNK if use_dict else CHUNK_SIZE
	cc := u64((len(src) + int(chunk_sz) - 1) / int(chunk_sz)) if len(src) > 0 else 0
	if cc > u64(max(u32)) { return 0, .Unsupported }
	sc_cnt := max(u64(1), min(u64(req), cc))

	job := Comp_Job {
		src = src, opts = opts, chunk_size = chunk_sz, chunk_count = cc, strip_count = sc_cnt, use_dict = use_dict,
	}
	ctx_run_parallel(ctx, u32(sc_cnt), compress_strip_worker, &job)
	if intrinsics.atomic_load_explicit(&job.failed, .Relaxed) != 0 { return 0, .OOM }

	strips_base := u64(size_of(Wire_Header)) + sc_cnt * u64(size_of(Strip_Desc))
	total_strips: u64 = 0
	for j: u64 = 0; j < sc_cnt; j += 1 { total_strips += u64(job.strips[j].strip_size) }
	end_off := strips_base + total_strips
	final_size := end_off + u64(TAIL_PAD)
	if final_size > u64(len(dst)) { return 0, .Dst_Too_Small }

	dp := raw_data(dst)
	base_flags := HDR_FLAG_STRIDED
	if opts.checksum         { base_flags |= HDR_FLAG_HAS_CHECKSUM }
	if use_dict              { base_flags |= HDR_FLAG_HAS_DICT }
	if opts.user_meta != 0   { base_flags |= HDR_FLAG_HAS_META }
	if opts.transform != .None { base_flags |= HDR_FLAG_PER_CHUNK_XFORM }

	hdr := Wire_Header {
		magic            = AXZ_MAGIC,
		flags            = (base_flags & 0xFF) | (u32(opts.transform) << 8),
		raw_size         = u64(len(src)),
		chunk_size       = chunk_sz,
		chunk_count      = u32(cc),
		strip_count      = u32(sc_cnt),
		transform_stride = opts.transform_stride,
		dict_id          = opts.dict.id if use_dict else 0,
		user_meta        = opts.user_meta,
	}
	mem.copy(dp, &hdr, size_of(hdr))

	dir_ptr := dp[size_of(hdr):]
	off_acc := strips_base
	for j: u64 = 0; j < sc_cnt; j += 1 {
		sd := Strip_Desc {
			strip_offset = off_acc,
			strip_size   = job.strips[j].strip_size,
			chunk_count  = job.strips[j].chunk_count,
			strip_crc    = job.strips[j].strip_crc,
		}
		mem.copy(dir_ptr[int(j) * size_of(sd):], &sd, size_of(sd))
		if job.strips[j].strip_size > 0 {
			mem.copy(dp[off_acc:], job.strips[j].strip_ptr, int(job.strips[j].strip_size))
		}
		off_acc += u64(job.strips[j].strip_size)
	}
	if opts.checksum {
		store_u32(dir_ptr[20:], header_dir_checksum(dp, u32(sc_cnt)))
	}
	mem.zero(dp[end_off:], int(TAIL_PAD))
	return int(final_size), .Ok
}

@(private = "file")
Dec_Job :: struct {
	src:             []u8,
	dst:             []u8,
	hdr:             Wire_Header,
	dict:            ^Dict,
	transform:       Transform,
	has_crc:         bool,
	per_chunk_xform: bool,
	status:          i32,
}

@(private = "file")
set_dec_err :: #force_inline proc(st: ^i32, err: Status) {
	_, _ = intrinsics.atomic_compare_exchange_strong_explicit(st, i32(Status.Ok), i32(err), .Relaxed, .Relaxed)
}

@(private = "file")
decode_one_chunk :: proc(
	job: ^Dec_Job, sc: ^Lane_Scratch, global_ci, payload_base, payload_max: u64, e: Local_Entry,
) -> bool {
	chunk_sz := u64(job.hdr.chunk_size)
	raw_off := global_ci * chunk_sz
	exp_raw := u32(min(chunk_sz, job.hdr.raw_size - raw_off))
	c_size := e.comp_and_mode & 0x0FFF_FFFF
	c_mode := Chunk_Mode(e.comp_and_mode >> 28)
	if e.raw_size != exp_raw || u64(e.payload_offset) > payload_max || u64(c_size) > payload_max - u64(e.payload_offset) {
		return false
	}
	chunk_dst := raw_data(job.dst)[raw_off:]
	if job.per_chunk_xform && job.transform != .None {
		if job.transform == .X86_Branch {
			if !decompress_chunk_safe(raw_data(job.src), u64(len(job.src)), payload_base + u64(e.payload_offset), c_size, chunk_dst, e.raw_size, c_mode, sc, job.dict) {
				return false
			}
			transform_decode(.X86_Branch, chunk_dst[:e.raw_size], chunk_dst[:e.raw_size], 0, u32(raw_off))
			return true
		}
		if !decompress_chunk_safe(raw_data(job.src), u64(len(job.src)), payload_base + u64(e.payload_offset), c_size, sc.xform_tile, e.raw_size, c_mode, sc, job.dict) {
			return false
		}
		transform_decode(job.transform, sc.xform_tile[:e.raw_size], chunk_dst[:e.raw_size], job.hdr.transform_stride, u32(raw_off))
		return true
	}
	return decompress_chunk_safe(raw_data(job.src), u64(len(job.src)), payload_base + u64(e.payload_offset), c_size, chunk_dst, e.raw_size, c_mode, sc, job.dict)
}

@(private = "file")
decompress_strip_worker :: proc(varg: rawptr, li, lc: u32, sc: ^Lane_Scratch) {
	job := cast(^Dec_Job)varg
	sp := raw_data(job.src)
	src_len := u64(len(job.src))
	sc_cnt := u64(job.hdr.strip_count)
	cc := u64(job.hdr.chunk_count)

	if u64(lc) == sc_cnt {
		sd := read_strip_desc(sp, li)
		table_bytes := u64(sd.chunk_count) * u64(size_of(Local_Entry))
		if sd.strip_offset > src_len || u64(sd.strip_size) > src_len - sd.strip_offset || table_bytes > u64(sd.strip_size) {
			set_dec_err(&job.status, .Corrupt); return
		}
		if job.has_crc && checksum32(sp[sd.strip_offset:sd.strip_offset + u64(sd.strip_size)]) != sd.strip_crc {
			set_dec_err(&job.status, .Checksum); return
		}
		strip_base := sp[sd.strip_offset:]
		payload_base := sd.strip_offset + table_bytes
		payload_max := u64(sd.strip_size) - table_bytes
		for local_i: u32 = 0; local_i < sd.chunk_count; local_i += 1 {
			global_ci := u64(li) + u64(local_i) * sc_cnt
			if global_ci >= cc || !decode_one_chunk(job, sc, global_ci, payload_base, payload_max, read_local_entry(strip_base, local_i)) {
				set_dec_err(&job.status, .Corrupt); return
			}
		}
	} else {
		if job.has_crc {
			for s := u64(li); s < sc_cnt; s += u64(lc) {
				sd := read_strip_desc(sp, u32(s))
				if sd.strip_offset > src_len || u64(sd.strip_size) > src_len - sd.strip_offset {
					set_dec_err(&job.status, .Corrupt); return
				}
				if checksum32(sp[sd.strip_offset:sd.strip_offset + u64(sd.strip_size)]) != sd.strip_crc {
					set_dec_err(&job.status, .Checksum); return
				}
			}
		}
		for ci := u64(li); ci < cc; ci += u64(lc) {
			if intrinsics.atomic_load_explicit(&job.status, .Relaxed) != i32(Status.Ok) { return }
			s := ci % sc_cnt
			local_i := u32(ci / sc_cnt)
			sd := read_strip_desc(sp, u32(s))
			table_bytes := u64(sd.chunk_count) * u64(size_of(Local_Entry))
			if sd.strip_offset > src_len || u64(sd.strip_size) > src_len - sd.strip_offset || table_bytes > u64(sd.strip_size) || local_i >= sd.chunk_count {
				set_dec_err(&job.status, .Corrupt); return
			}
			strip_base := sp[sd.strip_offset:]
			if !decode_one_chunk(job, sc, ci, sd.strip_offset + table_bytes, u64(sd.strip_size) - table_bytes, read_local_entry(strip_base, local_i)) {
				set_dec_err(&job.status, .Corrupt); return
			}
		}
	}
}

ctx_decompress :: proc(
	ctx: ^Context, src, dst: []u8, dict: ^Dict = nil, threads: u32 = 1,
) -> (raw_size: int, st: Status) {
	if ctx == nil { return 0, .Invalid_Arg }
	hdr, ok := read_wire_header(src)
	if !ok { return 0, .Corrupt }
	if hdr.raw_size > u64(len(dst)) { return 0, .Dst_Too_Small }
	if hdr.dict_id != 0 && (dict == nil || dict.id != hdr.dict_id) { return 0, .Dict_Mismatch }

	sp := raw_data(src)
	sd0 := read_strip_desc(sp, 0)
	has_crc := (hdr.flags & HDR_FLAG_HAS_CHECKSUM) != 0
	if has_crc && sd0.hdr_dir_crc != header_dir_checksum(sp, hdr.strip_count) { return 0, .Checksum }

	if hdr.raw_size == 0 || hdr.chunk_count == 0 {
		if has_crc {
			for s: u32 = 0; s < hdr.strip_count; s += 1 {
				sd := read_strip_desc(sp, s)
				if sd.strip_offset > u64(len(src)) || u64(sd.strip_size) > u64(len(src)) - sd.strip_offset { return 0, .Corrupt }
				if checksum32(sp[sd.strip_offset:sd.strip_offset + u64(sd.strip_size)]) != sd.strip_crc { return 0, .Checksum }
			}
		}
		return 0, .Ok
	}

	sum_chunks: u64 = 0
	for s: u32 = 0; s < hdr.strip_count; s += 1 { sum_chunks += u64(read_strip_desc(sp, s).chunk_count) }
	if sum_chunks != u64(hdr.chunk_count) { return 0, .Corrupt }

	th := ctx.max_threads if threads == THREADS_AUTO else clamp(threads, u32(1), ctx.max_threads)
	th = min(th, hdr.chunk_count)
	xform := Transform((hdr.flags >> 8) & 0xFF)
	per_chunk := (hdr.flags & HDR_FLAG_PER_CHUNK_XFORM) != 0

	whole_tmp: []u8
	defer if len(whole_tmp) > 0 { delete(whole_tmp, ctx.allocator) }
	decode_dst := dst[:int(hdr.raw_size)]
	if xform != .None && !per_chunk && xform != .X86_Branch {
		err: mem.Allocator_Error
		whole_tmp, err = make([]u8, int(hdr.raw_size), ctx.allocator)
		if err != nil { return 0, .OOM }
		decode_dst = whole_tmp
	}

	job := Dec_Job {
		src = src, dst = decode_dst, hdr = hdr, dict = dict,
		transform = xform, has_crc = has_crc, per_chunk_xform = per_chunk,
	}
	ctx_run_parallel(ctx, th, decompress_strip_worker, &job)
	res_st := Status(intrinsics.atomic_load_explicit(&job.status, .Relaxed))
	if res_st != .Ok { return 0, res_st }

	if xform != .None && !per_chunk {
		if xform == .X86_Branch {
			transform_decode(xform, decode_dst, decode_dst, 0, 0)
		} else {
			transform_decode(xform, whole_tmp, dst[:int(hdr.raw_size)], hdr.transform_stride, 0)
		}
	}
	return int(hdr.raw_size), .Ok
}

// Convenience One-Shot Wrappers
compress :: proc(src, dst: []u8, opts := OPTIONS_DEFAULT, allocator := context.allocator) -> (int, Status) {
	ctx, ok := ctx_create(opts.threads, allocator)
	if !ok { return 0, .OOM }
	defer ctx_destroy(ctx)
	return ctx_compress(ctx, src, dst, opts)
}

decompress :: proc(src, dst: []u8, dict: ^Dict = nil, threads: u32 = 1, allocator := context.allocator) -> (int, Status) {
	ctx, ok := ctx_create(threads, allocator)
	if !ok { return 0, .OOM }
	defer ctx_destroy(ctx)
	return ctx_decompress(ctx, src, dst, dict, threads)
}

compress_alloc :: proc(src: []u8, allocator := context.allocator, opts := OPTIONS_DEFAULT) -> ([]u8, Status) {
	buf, err := make([]u8, compress_bound(len(src), opts.threads), allocator)
	if err != nil { return nil, .OOM }
	n, st := compress(src, buf, opts, allocator)
	if st != .Ok { delete(buf, allocator); return nil, st }
	return buf[:n], .Ok
}

decompress_alloc :: proc(src: []u8, allocator := context.allocator, dict: ^Dict = nil, threads: u32 = 1) -> ([]u8, Status) {
	info, st := inspect(src)
	if st != .Ok { return nil, st }
	buf, err := make([]u8, int(info.raw_size), allocator)
	if err != nil { return nil, .OOM }
	n, dst_st := decompress(src, buf, dict, threads, allocator)
	if dst_st != .Ok || u64(n) != info.raw_size { delete(buf, allocator); return nil, dst_st }
	return buf, .Ok
}

// ---------------------------------------------------------------------------
// Micro-Packet API (8-byte Header)
// ---------------------------------------------------------------------------

packet_compress_bound :: proc(raw_size: int) -> int {
	return size_of(Packet_Header) + size_of(u64) + max(raw_size, 0) + size_of(u32) + 64
}

is_packet :: proc(data: []u8) -> bool {
	if len(data) < size_of(Packet_Header) { return false }
	return load_u16(raw_data(data)) == PACKET_MAGIC
}

packet_uncompressed_size :: proc(data: []u8) -> (int, Status) {
	if len(data) < size_of(Packet_Header) { return 0, .Corrupt }
	hdr: Packet_Header
	mem.copy(&hdr, raw_data(data), size_of(hdr))
	if hdr.magic != PACKET_MAGIC || hdr.raw_size > CHUNK_SIZE { return 0, .Corrupt }
	return int(hdr.raw_size), .Ok
}

ctx_packet_compress :: proc(
	ctx: ^Context, src, dst: []u8, opts_in := OPTIONS_DEFAULT,
) -> (comp_size: int, st: Status) {
	if ctx == nil { return 0, .Invalid_Arg }
	opts := opts_in
	if opts.level == 0 { opts.level = LEVEL_DEFAULT }
	if opts.level < LEVEL_MIN || opts.level > LEVEL_MAX { return 0, .Invalid_Arg }
	if u8(opts.transform) > u8(Transform.SoA) { return 0, .Invalid_Arg }

	use_dict := opts.dict != nil && opts.dict.len > 0 && opts.level != 1
	max_raw := int(STATIC_DICT_MAX_CHUNK) if use_dict else int(CHUNK_SIZE)
	if len(src) > max_raw { return 0, .Invalid_Arg }

	dp := raw_data(dst)
	crc_len := size_of(u32) if opts.checksum else 0
	if len(src) == 0 {
		if size_of(Packet_Header) + crc_len > len(dst) { return 0, .Dst_Too_Small }
		hdr := Packet_Header{magic = PACKET_MAGIC, flags = PKT_FLAG_HAS_CHECKSUM if opts.checksum else 0, mode = u8(Chunk_Mode.Raw), raw_size = 0}
		mem.copy(dp, &hdr, size_of(hdr))
		if opts.checksum { store_u32(dp[size_of(hdr):], checksum32(dst[:size_of(hdr)])) }
		return size_of(hdr) + crc_len, .Ok
	}

	hdr_len := size_of(Packet_Header) + (size_of(u64) if use_dict else 0)
	if hdr_len + len(src) + crc_len > len(dst) { return 0, .Dst_Too_Small }

	sc := &ctx.lanes[0]
	in_p := raw_data(src)
	if opts.transform != .None {
		transform_encode(opts.transform, src, sc.xform_tile[:len(src)], opts.transform_stride, 0)
		in_p = sc.xform_tile
	}
	c_size, c_mode := compress_chunk(opts.level, true, in_p, u32(len(src)), dp[hdr_len:], sc, opts.dict if use_dict else nil)

	flags := u8((u32(opts.transform) << 1) & 0x1E)
	if opts.checksum { flags |= PKT_FLAG_HAS_CHECKSUM }
	if use_dict      { flags |= PKT_FLAG_HAS_DICT }
	hdr := Packet_Header{magic = PACKET_MAGIC, flags = flags, mode = u8(c_mode), raw_size = u32(len(src))}
	mem.copy(dp, &hdr, size_of(hdr))
	if use_dict { store_u64(dp[size_of(hdr):], opts.dict.id) }

	body_len := hdr_len + int(c_size)
	if opts.checksum {
		store_u32(dp[body_len:], checksum32(dst[:body_len]))
		body_len += size_of(u32)
	}
	return body_len, .Ok
}

ctx_packet_decompress :: proc(
	ctx: ^Context, src, dst: []u8, dict: ^Dict = nil, transform_stride: u32 = 0,
) -> (raw_size: int, st: Status) {
	if ctx == nil || len(src) < size_of(Packet_Header) { return 0, .Corrupt }
	sp := raw_data(src)
	hdr: Packet_Header
	mem.copy(&hdr, sp, size_of(hdr))
	if hdr.magic != PACKET_MAGIC || hdr.raw_size > CHUNK_SIZE { return 0, .Corrupt }
	if int(hdr.raw_size) > len(dst) { return 0, .Dst_Too_Small }
	if (hdr.flags & 0xC0) != 0 { return 0, .Corrupt }
	xform_raw := (hdr.flags >> 1) & 0x0F
	if xform_raw > u8(Transform.SoA) || hdr.mode > u8(Chunk_Mode.Peak_Tiny) { return 0, .Corrupt }
	xform := Transform(xform_raw)

	has_dict := (hdr.flags & PKT_FLAG_HAS_DICT) != 0
	has_crc := (hdr.flags & PKT_FLAG_HAS_CHECKSUM) != 0
	hdr_len := size_of(hdr) + (size_of(u64) if has_dict else 0)
	crc_len := size_of(u32) if has_crc else 0
	if len(src) < hdr_len + crc_len { return 0, .Corrupt }

	if has_crc {
		body_end := len(src) - size_of(u32)
		if checksum32(src[:body_end]) != load_u32(sp[body_end:]) { return 0, .Checksum }
	}
	if has_dict {
		dict_id := load_u64(sp[size_of(hdr):])
		if dict == nil || dict.id != dict_id || u64(dict.len) + u64(hdr.raw_size) > u64(CHUNK_SIZE) {
			return 0, .Dict_Mismatch
		}
	}

	comp_len := len(src) - hdr_len - crc_len
	if hdr.raw_size == 0 {
		if comp_len != 0 { return 0, .Corrupt }
		return 0, .Ok
	}

	sc := &ctx.lanes[0]
	mode := Chunk_Mode(hdr.mode)
	if xform == .None {
		if !decompress_chunk_safe(sp, u64(len(src) - crc_len), u64(hdr_len), u32(comp_len), raw_data(dst), hdr.raw_size, mode, sc, dict) {
			return 0, .Corrupt
		}
		return int(hdr.raw_size), .Ok
	}
	if !decompress_chunk_safe(sp, u64(len(src) - crc_len), u64(hdr_len), u32(comp_len), sc.xform_tile, hdr.raw_size, mode, sc, dict) {
		return 0, .Corrupt
	}
	transform_decode(xform, sc.xform_tile[:hdr.raw_size], dst[:hdr.raw_size], transform_stride, 0)
	return int(hdr.raw_size), .Ok
}

packet_compress :: proc(
	src, dst: []u8, opts := OPTIONS_DEFAULT, allocator := context.allocator,
) -> (int, Status) {
	ctx, ok := ctx_create(1, allocator)
	if !ok { return 0, .OOM }
	defer ctx_destroy(ctx)
	return ctx_packet_compress(ctx, src, dst, opts)
}

packet_decompress :: proc(
	src, dst: []u8, dict: ^Dict = nil, transform_stride: u32 = 0, allocator := context.allocator,
) -> (int, Status) {
	ctx, ok := ctx_create(1, allocator)
	if !ok { return 0, .OOM }
	defer ctx_destroy(ctx)
	return ctx_packet_decompress(ctx, src, dst, dict, transform_stride)
}

// ---------------------------------------------------------------------------
// Clean-Room FastCDC Content-Defined Chunker (Gear Rolling Hash)
// ---------------------------------------------------------------------------

CDC_MIN_CHUNK   :: u32(32 * 1024)
CDC_AVG_CHUNK   :: u32(64 * 1024)
CDC_MAX_CHUNK   :: u32(128 * 1024)
CDC_MASK_STRICT :: u64(0x0000_D903_5357_0000)
CDC_MASK_LOOSE  :: u64(0x0000_5903_5353_0000)

@(private = "file")
make_cdc_gear_table :: proc "contextless" () -> (tbl: [256]u64) {
	s: u64 = 0x9E37_79B9_7F4A_7C15
	for i in 0 ..< 256 {
		s += 0x9E37_79B9_7F4A_7C15
		z := s
		z = (z ~ (z >> 30)) * 0xBF58_476D_1CE4_E5B9
		z = (z ~ (z >> 27)) * 0x94D0_49BB_1331_11EB
		tbl[i] = z ~ (z >> 31)
	}
	return tbl
}

// CDC_GEAR_TABLE is initialized in init_lookup_tables.

fastcdc_cut :: proc(src: []u8) -> u32 {
	avail := u32(len(src))
	if avail <= CDC_MIN_CHUNK { return avail }
	sp := raw_data(src)
	limit := min(avail, CDC_MAX_CHUNK)
	normal := min(avail, CDC_AVG_CHUNK)
	fp: u64 = 0
	i := CDC_MIN_CHUNK
	for i + 4 <= normal {
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i]];     if (fp & CDC_MASK_STRICT) == 0 { return i + 1 }
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i + 1]]; if (fp & CDC_MASK_STRICT) == 0 { return i + 2 }
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i + 2]]; if (fp & CDC_MASK_STRICT) == 0 { return i + 3 }
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i + 3]]; if (fp & CDC_MASK_STRICT) == 0 { return i + 4 }
		i += 4
	}
	for i < normal {
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i]]
		if (fp & CDC_MASK_STRICT) == 0 { return i + 1 }
		i += 1
	}
	for i + 4 <= limit {
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i]];     if (fp & CDC_MASK_LOOSE) == 0 { return i + 1 }
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i + 1]]; if (fp & CDC_MASK_LOOSE) == 0 { return i + 2 }
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i + 2]]; if (fp & CDC_MASK_LOOSE) == 0 { return i + 3 }
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i + 3]]; if (fp & CDC_MASK_LOOSE) == 0 { return i + 4 }
		i += 4
	}
	for i < limit {
		fp = (fp << 1) + CDC_GEAR_TABLE[sp[i]]
		if (fp & CDC_MASK_LOOSE) == 0 { return i + 1 }
		i += 1
	}
	return limit
}
