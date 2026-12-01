// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// General-purpose lossless reversible pre-filters (AVX2 + scalar fallback).

package axz

import "base:intrinsics"
import "core:mem"
import "core:simd"
import x86 "core:simd/x86"

Transform :: enum u8 {
	None       = 0,  // No pre-filter
	Planes_2   = 1,  // 2-byte planar transpose (u16/i16/f16/bf16)
	Planes_4   = 2,  // 4-byte SIMD planar transpose (f32/u32/i32)
	Planes_8   = 3,  // 8-byte planar transpose (f64/u64/i64)
	Delta_U16  = 4,  // ZigZag delta + 2-byte planes (SIMD Kogge-Stone decode)
	Delta_U32  = 5,  // ZigZag delta + 4-byte planes (SIMD Kogge-Stone decode)
	Delta_U64  = 6,  // ZigZag delta + 8-byte planes
	Float4_Xor = 7,  // 32-bit XOR delta + 4-byte SIMD planes (f32 waveforms/tensors)
	RGBA8      = 8,  // Horizontal delta + Sub-Green (R-G, G, B-G, A) + 4 planes
	X86_Branch = 9,  // Bijective x86-64 E8 CALL rel32 <-> abs32 filter
	SoA        = 10, // Arbitrary-stride byte-plane transpose (transform_stride)
}

@(private = "file")
zz_enc16 :: #force_inline proc(d: i16) -> u16 {
	return (u16(d) << 1) ~ u16(d >> 15)
}

@(private = "file")
zz_dec16 :: #force_inline proc(z: u16) -> u16 {
	return (z >> 1) ~ (u16(0) - (z & 1))
}

@(private = "file")
zz_enc32 :: #force_inline proc(d: i32) -> u32 {
	return (u32(d) << 1) ~ u32(d >> 31)
}

@(private = "file")
zz_dec32 :: #force_inline proc(z: u32) -> u32 {
	return (z >> 1) ~ (u32(0) - (z & 1))
}

@(private = "file")
zz_enc64 :: #force_inline proc(d: i64) -> u64 {
	return (u64(d) << 1) ~ u64(d >> 63)
}

@(private = "file")
zz_dec64 :: #force_inline proc(z: u64) -> u64 {
	return (z >> 1) ~ (u64(0) - (z & 1))
}

transform_encode :: proc(transform: Transform, src, dst: []u8, stride: u32 = 0, base_addr: u32 = 0) {
	assert(len(src) == len(dst))
	if len(src) == 0 {
		return
	}
	switch transform {
	case .None:
		if raw_data(dst) != raw_data(src) { mem.copy(raw_data(dst), raw_data(src), len(src)) }
	case .Planes_2:
		planes2_encode(src, dst)
	case .Planes_4:
		planes4_encode(src, dst)
	case .Planes_8:
		planes8_encode(src, dst)
	case .Delta_U16:
		delta_u16_encode(src, dst)
	case .Delta_U32:
		delta_u32_encode(src, dst)
	case .Delta_U64:
		delta_u64_encode(src, dst)
	case .Float4_Xor:
		float4_xor_encode(src, dst)
	case .RGBA8:
		rgba8_encode(src, dst)
	case .X86_Branch:
		if raw_data(dst) != raw_data(src) { mem.copy(raw_data(dst), raw_data(src), len(src)) }
		x86_branch_encode_inplace(dst, base_addr)
	case .SoA:
		soa_encode(src, dst, int(stride))
	}
}

transform_decode :: proc(transform: Transform, src, dst: []u8, stride: u32 = 0, base_addr: u32 = 0) {
	assert(len(src) == len(dst))
	if len(src) == 0 {
		return
	}
	switch transform {
	case .None:
		if raw_data(dst) != raw_data(src) { mem.copy(raw_data(dst), raw_data(src), len(src)) }
	case .Planes_2:
		planes2_decode(src, dst)
	case .Planes_4:
		planes4_decode(src, dst)
	case .Planes_8:
		planes8_decode(src, dst)
	case .Delta_U16:
		delta_u16_decode(src, dst)
	case .Delta_U32:
		delta_u32_decode(src, dst)
	case .Delta_U64:
		delta_u64_decode(src, dst)
	case .Float4_Xor:
		float4_xor_decode(src, dst)
	case .RGBA8:
		rgba8_decode(src, dst)
	case .X86_Branch:
		if raw_data(dst) != raw_data(src) { mem.copy(raw_data(dst), raw_data(src), len(src)) }
		x86_branch_decode_inplace(dst, base_addr)
	case .SoA:
		soa_decode(src, dst, int(stride))
	}
}

// ---------------------------------------------------------------------------
// 1. Byte-Plane Transposes
// ---------------------------------------------------------------------------

@(private = "file")
planes2_encode :: proc(src, dst: []u8) {
	n := len(src) / 2
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	p0 := raw_data(dst)
	p1 := p0[n:]
	for i in 0 ..< n {
		p0[i] = sp[i * 2]
		p1[i] = sp[i * 2 + 1]
	}
	rem := len(src) - n * 2
	if rem > 0 { mem.copy(p1[n:], sp[n * 2:], rem) }
}

@(private = "file")
planes2_decode :: proc(src, dst: []u8) {
	n := len(src) / 2
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	p0 := raw_data(src)
	p1 := p0[n:]
	dp := raw_data(dst)
	zip_off16(p0, p1, dp, u32(n))
	rem := len(src) - n * 2
	if rem > 0 { mem.copy(dp[n * 2:], p1[n:], rem) }
}

@(private = "file")
planes4_encode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	p0 := raw_data(dst)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	for i in 0 ..< n {
		off := i * 4
		p0[i] = sp[off]
		p1[i] = sp[off + 1]
		p2[i] = sp[off + 2]
		p3[i] = sp[off + 3]
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(p3[n:], sp[n * 4:], rem) }
}

@(private = "file")
planes4_decode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	p0 := raw_data(src)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	dp := raw_data(dst)
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			planes4_decode_avx2(p0, p1, p2, p3, dp, n)
			rem := len(src) - n * 4
			if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
			return
		}
	}
	for i in 0 ..< n {
		off := i * 4
		dp[off] = p0[i]; dp[off + 1] = p1[i]; dp[off + 2] = p2[i]; dp[off + 3] = p3[i]
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	planes4_decode_avx2 :: proc(p0, p1, p2, p3, dp: [^]u8, n: int) {
		i := 0
		for i + 32 <= n {
			b0 := transmute(x86.__m256i)load_u8x32(p0[i:])
			b1 := transmute(x86.__m256i)load_u8x32(p1[i:])
			b2 := transmute(x86.__m256i)load_u8x32(p2[i:])
			b3 := transmute(x86.__m256i)load_u8x32(p3[i:])

			lo01 := avx2_unpacklo_epi8(b0, b1)
			hi01 := avx2_unpackhi_epi8(b0, b1)
			lo23 := avx2_unpacklo_epi8(b2, b3)
			hi23 := avx2_unpackhi_epi8(b2, b3)

			t0 := avx2_unpacklo_epi16(lo01, lo23)
			t1 := avx2_unpackhi_epi16(lo01, lo23)
			t2 := avx2_unpacklo_epi16(hi01, hi23)
			t3 := avx2_unpackhi_epi16(hi01, hi23)

			off := i * 4
			store_u8x32(dp[off:],      transmute(simd.u8x32)avx2_permute2x128_si256(t0, t1, 0x20))
			store_u8x32(dp[off + 32:], transmute(simd.u8x32)avx2_permute2x128_si256(t2, t3, 0x20))
			store_u8x32(dp[off + 64:], transmute(simd.u8x32)avx2_permute2x128_si256(t0, t1, 0x31))
			store_u8x32(dp[off + 96:], transmute(simd.u8x32)avx2_permute2x128_si256(t2, t3, 0x31))
			i += 32
		}
		for i < n {
			off := i * 4
			dp[off] = p0[i]; dp[off + 1] = p1[i]; dp[off + 2] = p2[i]; dp[off + 3] = p3[i]
			i += 1
		}
	}
}

@(private = "file")
planes8_encode :: proc(src, dst: []u8) {
	n := len(src) / 8
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	dp := raw_data(dst)
	for i in 0 ..< n {
		off := i * 8
		#unroll for k in 0 ..< 8 { dp[k * n + i] = sp[off + k] }
	}
	rem := len(src) - n * 8
	if rem > 0 { mem.copy(dp[n * 8:], sp[n * 8:], rem) }
}

@(private = "file")
planes8_decode :: proc(src, dst: []u8) {
	n := len(src) / 8
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	dp := raw_data(dst)
	for i in 0 ..< n {
		off := i * 8
		#unroll for k in 0 ..< 8 { dp[off + k] = sp[k * n + i] }
	}
	rem := len(src) - n * 8
	if rem > 0 { mem.copy(dp[n * 8:], sp[n * 8:], rem) }
}

@(private = "file")
soa_encode :: proc(src, dst: []u8, stride: int) {
	if stride <= 1 || len(src) < stride { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	count := len(src) / stride
	sp := raw_data(src)
	dp := raw_data(dst)
	for i in 0 ..< count {
		base := i * stride
		for k in 0 ..< stride { dp[k * count + i] = sp[base + k] }
	}
	used := count * stride
	if used < len(src) { mem.copy(dp[used:], sp[used:], len(src) - used) }
}

@(private = "file")
soa_decode :: proc(src, dst: []u8, stride: int) {
	if stride <= 1 || len(src) < stride { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	count := len(src) / stride
	sp := raw_data(src)
	dp := raw_data(dst)
	for i in 0 ..< count {
		base := i * stride
		for k in 0 ..< stride { dp[base + k] = sp[k * count + i] }
	}
	used := count * stride
	if used < len(src) { mem.copy(dp[used:], sp[used:], len(src) - used) }
}

// ---------------------------------------------------------------------------
// 2. ZigZag Delta + Byte-Planes (U16, U32, U64)
// ---------------------------------------------------------------------------

@(private = "file")
delta_u16_encode :: proc(src, dst: []u8) {
	n := len(src) / 2
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	p0 := raw_data(dst)
	p1 := p0[n:]
	prev: u16 = 0
	for i in 0 ..< n {
		cur := load_u16(sp[i * 2:])
		zz := zz_enc16(i16(cur - prev))
		prev = cur
		p0[i] = u8(zz)
		p1[i] = u8(zz >> 8)
	}
	rem := len(src) - n * 2
	if rem > 0 { mem.copy(p1[n:], sp[n * 2:], rem) }
}

@(private = "file")
delta_u16_decode :: proc(src, dst: []u8) {
	n := len(src) / 2
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	p0 := raw_data(src)
	p1 := p0[n:]
	dp := raw_data(dst)
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			delta_u16_decode_avx2(p0, p1, dp, n)
			rem := len(src) - n * 2
			if rem > 0 { mem.copy(dp[n * 2:], p1[n:], rem) }
			return
		}
	}
	prev: u16 = 0
	for i in 0 ..< n {
		zz := u16(p0[i]) | (u16(p1[i]) << 8)
		prev += zz_dec16(zz)
		store_u16(dp[i * 2:], prev)
	}
	rem := len(src) - n * 2
	if rem > 0 { mem.copy(dp[n * 2:], p1[n:], rem) }
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	zz_prefix_u16_avx2 :: #force_inline proc(z, prev_vec, zero, ones, bcast7, hi_mask: x86.__m256i) -> (out, next_prev: x86.__m256i) {
		half := avx2_srli_epi16(z, 1)
		mask := avx2_sub_epi16(zero, avx2_and_si256(z, ones))
		d := avx2_xor_si256(half, mask)
		w := avx2_add_epi16(d, avx2_slli_si256(d, 2))
		w = avx2_add_epi16(w, avx2_slli_si256(w, 4))
		w = avx2_add_epi16(w, avx2_slli_si256(w, 8))
		lane7 := avx2_shuffle_epi8(w, bcast7)
		swapped := avx2_permute2x128_si256(lane7, lane7, 0x01)
		tot := avx2_add_epi16(lane7, swapped)
		lo_hi := avx2_and_si256(swapped, hi_mask)
		out = avx2_add_epi16(w, avx2_add_epi16(lo_hi, prev_vec))
		next_prev = avx2_add_epi16(prev_vec, tot)
		return
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	delta_u16_decode_avx2 :: proc(p0, p1, dp: [^]u8, n: int) {
		zero := x86._mm256_setzero_si256()
		ones := x86._mm256_set1_epi16(1)
		bcast7 := x86._mm256_set1_epi16(0x0F0E)
		hi_mask := x86._mm256_set_epi64x(-1, -1, 0, 0)
		prev_v := zero
		i := 0
		for i + 32 <= n {
			b0 := transmute(x86.__m256i)load_u8x32(p0[i:])
			b1 := transmute(x86.__m256i)load_u8x32(p1[i:])
			lo := avx2_unpacklo_epi8(b0, b1)
			hi := avx2_unpackhi_epi8(b0, b1)
			o0, o1: x86.__m256i
			o0, prev_v = zz_prefix_u16_avx2(avx2_permute2x128_si256(lo, hi, 0x20), prev_v, zero, ones, bcast7, hi_mask)
			o1, prev_v = zz_prefix_u16_avx2(avx2_permute2x128_si256(lo, hi, 0x31), prev_v, zero, ones, bcast7, hi_mask)
			store_u8x32(dp[i * 2:],      transmute(simd.u8x32)o0)
			store_u8x32(dp[i * 2 + 32:], transmute(simd.u8x32)o1)
			i += 32
		}
		prev := u16(x86._mm256_cvtsi256_si32(prev_v))
		for i < n {
			zz := u16(p0[i]) | (u16(p1[i]) << 8)
			prev += zz_dec16(zz)
			store_u16(dp[i * 2:], prev)
			i += 1
		}
	}
}

@(private = "file")
delta_u32_encode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	p0 := raw_data(dst)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	prev: u32 = 0
	for i in 0 ..< n {
		cur := load_u32(sp[i * 4:])
		zz := zz_enc32(i32(cur - prev))
		prev = cur
		p0[i] = u8(zz)
		p1[i] = u8(zz >> 8)
		p2[i] = u8(zz >> 16)
		p3[i] = u8(zz >> 24)
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(p3[n:], sp[n * 4:], rem) }
}

@(private = "file")
delta_u32_decode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	p0 := raw_data(src)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	dp := raw_data(dst)
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			delta_u32_decode_avx2(p0, p1, p2, p3, dp, n)
			rem := len(src) - n * 4
			if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
			return
		}
	}
	prev: u32 = 0
	for i in 0 ..< n {
		zz := u32(p0[i]) | (u32(p1[i]) << 8) | (u32(p2[i]) << 16) | (u32(p3[i]) << 24)
		prev += zz_dec32(zz)
		store_u32(dp[i * 4:], prev)
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	zz_prefix_u32_avx2 :: #force_inline proc(z, prev_vec, zero, ones, hi_mask: x86.__m256i) -> (out, next_prev: x86.__m256i) {
		half := avx2_srli_epi32(z, 1)
		mask := avx2_sub_epi32(zero, avx2_and_si256(z, ones))
		d := avx2_xor_si256(half, mask)
		w := avx2_add_epi32(d, avx2_slli_si256(d, 4))
		w = avx2_add_epi32(w, avx2_slli_si256(w, 8))
		lane3 := avx2_shuffle_epi32(w, 0xFF)
		swapped := avx2_permute2x128_si256(lane3, lane3, 0x01)
		tot := avx2_add_epi32(lane3, swapped)
		lo_hi := avx2_and_si256(swapped, hi_mask)
		out = avx2_add_epi32(w, avx2_add_epi32(lo_hi, prev_vec))
		next_prev = avx2_add_epi32(prev_vec, tot)
		return
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	delta_u32_decode_avx2 :: proc(p0, p1, p2, p3, dp: [^]u8, n: int) {
		zero := x86._mm256_setzero_si256()
		ones := x86._mm256_set1_epi32(1)
		hi_mask := x86._mm256_set_epi64x(-1, -1, 0, 0)
		prev_v := zero
		i := 0
		for i + 32 <= n {
			b0 := transmute(x86.__m256i)load_u8x32(p0[i:])
			b1 := transmute(x86.__m256i)load_u8x32(p1[i:])
			b2 := transmute(x86.__m256i)load_u8x32(p2[i:])
			b3 := transmute(x86.__m256i)load_u8x32(p3[i:])

			lo01 := avx2_unpacklo_epi8(b0, b1)
			hi01 := avx2_unpackhi_epi8(b0, b1)
			lo23 := avx2_unpacklo_epi8(b2, b3)
			hi23 := avx2_unpackhi_epi8(b2, b3)

			t0 := avx2_unpacklo_epi16(lo01, lo23)
			t1 := avx2_unpackhi_epi16(lo01, lo23)
			t2 := avx2_unpacklo_epi16(hi01, hi23)
			t3 := avx2_unpackhi_epi16(hi01, hi23)

			o0, o1, o2, o3: x86.__m256i
			o0, prev_v = zz_prefix_u32_avx2(avx2_permute2x128_si256(t0, t1, 0x20), prev_v, zero, ones, hi_mask)
			o1, prev_v = zz_prefix_u32_avx2(avx2_permute2x128_si256(t2, t3, 0x20), prev_v, zero, ones, hi_mask)
			o2, prev_v = zz_prefix_u32_avx2(avx2_permute2x128_si256(t0, t1, 0x31), prev_v, zero, ones, hi_mask)
			o3, prev_v = zz_prefix_u32_avx2(avx2_permute2x128_si256(t2, t3, 0x31), prev_v, zero, ones, hi_mask)

			off := i * 4
			store_u8x32(dp[off:],      transmute(simd.u8x32)o0)
			store_u8x32(dp[off + 32:], transmute(simd.u8x32)o1)
			store_u8x32(dp[off + 64:], transmute(simd.u8x32)o2)
			store_u8x32(dp[off + 96:], transmute(simd.u8x32)o3)
			i += 32
		}
		prev := u32(x86._mm256_cvtsi256_si32(prev_v))
		for i < n {
			zz := u32(p0[i]) | (u32(p1[i]) << 8) | (u32(p2[i]) << 16) | (u32(p3[i]) << 24)
			prev += zz_dec32(zz)
			store_u32(dp[i * 4:], prev)
			i += 1
		}
	}
}

@(private = "file")
delta_u64_encode :: proc(src, dst: []u8) {
	n := len(src) / 8
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	dp := raw_data(dst)
	prev: u64 = 0
	for i in 0 ..< n {
		cur := load_u64(sp[i * 8:])
		zz := zz_enc64(i64(cur - prev))
		prev = cur
		#unroll for k in 0 ..< 8 { dp[k * n + i] = u8(zz >> u32(k * 8)) }
	}
	rem := len(src) - n * 8
	if rem > 0 { mem.copy(dp[n * 8:], sp[n * 8:], rem) }
}

@(private = "file")
delta_u64_decode :: proc(src, dst: []u8) {
	n := len(src) / 8
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	dp := raw_data(dst)
	prev: u64 = 0
	for i in 0 ..< n {
		zz: u64 = 0
		#unroll for k in 0 ..< 8 { zz |= u64(sp[k * n + i]) << u32(k * 8) }
		prev += zz_dec64(zz)
		store_u64(dp[i * 8:], prev)
	}
	rem := len(src) - n * 8
	if rem > 0 { mem.copy(dp[n * 8:], sp[n * 8:], rem) }
}

// ---------------------------------------------------------------------------
// 3. Float4 XOR + 4-Plane Transform
// ---------------------------------------------------------------------------

@(private = "file")
float4_xor_encode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	p0 := raw_data(dst)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	prev: u32 = 0
	for i in 0 ..< n {
		cur := load_u32(sp[i * 4:])
		x := cur ~ prev
		prev = cur
		p0[i] = u8(x); p1[i] = u8(x >> 8); p2[i] = u8(x >> 16); p3[i] = u8(x >> 24)
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(p3[n:], sp[n * 4:], rem) }
}

@(private = "file")
float4_xor_decode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	p0 := raw_data(src)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	dp := raw_data(dst)
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			float4_xor_decode_avx2(p0, p1, p2, p3, dp, n)
			rem := len(src) - n * 4
			if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
			return
		}
	}
	prev: u32 = 0
	for i in 0 ..< n {
		x := u32(p0[i]) | (u32(p1[i]) << 8) | (u32(p2[i]) << 16) | (u32(p3[i]) << 24)
		prev ~= x
		store_u32(dp[i * 4:], prev)
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	prefix_xor_u8x32_avx2 :: #force_inline proc(v_in, carry, bcast15, hi_mask: x86.__m256i) -> (out, next_carry: x86.__m256i) {
		v := avx2_xor_si256(v_in, avx2_slli_si256(v_in, 1))
		v = avx2_xor_si256(v, avx2_slli_si256(v, 2))
		v = avx2_xor_si256(v, avx2_slli_si256(v, 4))
		v = avx2_xor_si256(v, avx2_slli_si256(v, 8))
		lane15 := avx2_shuffle_epi8(v, bcast15)
		swapped := avx2_permute2x128_si256(lane15, lane15, 0x01)
		tot := avx2_xor_si256(lane15, swapped)
		lo_hi := avx2_and_si256(swapped, hi_mask)
		out = avx2_xor_si256(v, avx2_xor_si256(lo_hi, carry))
		next_carry = avx2_xor_si256(carry, tot)
		return
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	float4_xor_decode_avx2 :: proc(p0, p1, p2, p3, dp: [^]u8, n: int) {
		zero := x86._mm256_setzero_si256()
		bcast15 := x86._mm256_set1_epi8(15)
		hi_mask := x86._mm256_set_epi64x(-1, -1, 0, 0)
		c0, c1, c2, c3 := zero, zero, zero, zero
		i := 0
		for i + 32 <= n {
			d0, nc0 := prefix_xor_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p0[i:]), c0, bcast15, hi_mask)
			d1, nc1 := prefix_xor_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p1[i:]), c1, bcast15, hi_mask)
			d2, nc2 := prefix_xor_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p2[i:]), c2, bcast15, hi_mask)
			d3, nc3 := prefix_xor_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p3[i:]), c3, bcast15, hi_mask)
			c0, c1, c2, c3 = nc0, nc1, nc2, nc3

			lo01 := avx2_unpacklo_epi8(d0, d1)
			hi01 := avx2_unpackhi_epi8(d0, d1)
			lo23 := avx2_unpacklo_epi8(d2, d3)
			hi23 := avx2_unpackhi_epi8(d2, d3)

			t0 := avx2_unpacklo_epi16(lo01, lo23)
			t1 := avx2_unpackhi_epi16(lo01, lo23)
			t2 := avx2_unpacklo_epi16(hi01, hi23)
			t3 := avx2_unpackhi_epi16(hi01, hi23)

			off := i * 4
			store_u8x32(dp[off:],      transmute(simd.u8x32)avx2_permute2x128_si256(t0, t1, 0x20))
			store_u8x32(dp[off + 32:], transmute(simd.u8x32)avx2_permute2x128_si256(t2, t3, 0x20))
			store_u8x32(dp[off + 64:], transmute(simd.u8x32)avx2_permute2x128_si256(t0, t1, 0x31))
			store_u8x32(dp[off + 96:], transmute(simd.u8x32)avx2_permute2x128_si256(t2, t3, 0x31))
			i += 32
		}
		prev := u32(u8(x86._mm256_cvtsi256_si32(c0))) |
			(u32(u8(x86._mm256_cvtsi256_si32(c1))) << 8) |
			(u32(u8(x86._mm256_cvtsi256_si32(c2))) << 16) |
			(u32(u8(x86._mm256_cvtsi256_si32(c3))) << 24)
		for i < n {
			x := u32(p0[i]) | (u32(p1[i]) << 8) | (u32(p2[i]) << 16) | (u32(p3[i]) << 24)
			prev ~= x
			store_u32(dp[i * 4:], prev)
			i += 1
		}
	}
}

// ---------------------------------------------------------------------------
// 4. RGBA8 Sub-Green Horizontal Delta + 4-Plane
// ---------------------------------------------------------------------------

@(private = "file")
rgba8_encode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	sp := raw_data(src)
	p0 := raw_data(dst)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	prev_rg, prev_g, prev_bg, prev_a: u8 = 0, 0, 0, 0xFF
	for i in 0 ..< n {
		off := i * 4
		r, g, b, a := sp[off], sp[off + 1], sp[off + 2], sp[off + 3]
		rg := r - g
		bg := b - g
		p0[i] = rg - prev_rg
		p1[i] = g - prev_g
		p2[i] = bg - prev_bg
		p3[i] = a - prev_a
		prev_rg, prev_g, prev_bg, prev_a = rg, g, bg, a
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(p3[n:], sp[n * 4:], rem) }
}

@(private = "file")
rgba8_decode :: proc(src, dst: []u8) {
	n := len(src) / 4
	if n == 0 { mem.copy(raw_data(dst), raw_data(src), len(src)); return }
	p0 := raw_data(src)
	p1 := p0[n:]
	p2 := p1[n:]
	p3 := p2[n:]
	dp := raw_data(dst)
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			rgba8_decode_avx2(p0, p1, p2, p3, dp, n)
			rem := len(src) - n * 4
			if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
			return
		}
	}
	rg, g, bg, a: u8 = 0, 0, 0, 0xFF
	for i in 0 ..< n {
		rg += p0[i]; g += p1[i]; bg += p2[i]; a += p3[i]
		off := i * 4
		dp[off] = rg + g; dp[off + 1] = g; dp[off + 2] = bg + g; dp[off + 3] = a
	}
	rem := len(src) - n * 4
	if rem > 0 { mem.copy(dp[n * 4:], p3[n:], rem) }
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	prefix_sum_u8x32_avx2 :: #force_inline proc(v_in, carry, bcast15, hi_mask: x86.__m256i) -> (out, next_carry: x86.__m256i) {
		v := avx2_add_epi8(v_in, avx2_slli_si256(v_in, 1))
		v = avx2_add_epi8(v, avx2_slli_si256(v, 2))
		v = avx2_add_epi8(v, avx2_slli_si256(v, 4))
		v = avx2_add_epi8(v, avx2_slli_si256(v, 8))
		lane15 := avx2_shuffle_epi8(v, bcast15)
		swapped := avx2_permute2x128_si256(lane15, lane15, 0x01)
		tot := avx2_add_epi8(lane15, swapped)
		lo_hi := avx2_and_si256(swapped, hi_mask)
		out = avx2_add_epi8(v, avx2_add_epi8(lo_hi, carry))
		next_carry = avx2_add_epi8(carry, tot)
		return
	}

	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	rgba8_decode_avx2 :: proc(p0, p1, p2, p3, dp: [^]u8, n: int) {
		bcast15 := x86._mm256_set1_epi8(15)
		hi_mask := x86._mm256_set_epi64x(-1, -1, 0, 0)
		c_rg := x86._mm256_setzero_si256()
		c_g  := x86._mm256_setzero_si256()
		c_bg := x86._mm256_setzero_si256()
		c_a  := x86._mm256_set1_epi8(-1)
		i := 0
		for i + 32 <= n {
			rg, nrg := prefix_sum_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p0[i:]), c_rg, bcast15, hi_mask)
			g,  ng  := prefix_sum_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p1[i:]), c_g,  bcast15, hi_mask)
			bg, nbg := prefix_sum_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p2[i:]), c_bg, bcast15, hi_mask)
			a,  na  := prefix_sum_u8x32_avx2(transmute(x86.__m256i)load_u8x32(p3[i:]), c_a,  bcast15, hi_mask)
			c_rg, c_g, c_bg, c_a = nrg, ng, nbg, na

			r := avx2_add_epi8(rg, g)
			b := avx2_add_epi8(bg, g)
			lo_rg := avx2_unpacklo_epi8(r, g)
			hi_rg := avx2_unpackhi_epi8(r, g)
			lo_ba := avx2_unpacklo_epi8(b, a)
			hi_ba := avx2_unpackhi_epi8(b, a)

			t0 := avx2_unpacklo_epi16(lo_rg, lo_ba)
			t1 := avx2_unpackhi_epi16(lo_rg, lo_ba)
			t2 := avx2_unpacklo_epi16(hi_rg, hi_ba)
			t3 := avx2_unpackhi_epi16(hi_rg, hi_ba)

			off := i * 4
			store_u8x32(dp[off:],      transmute(simd.u8x32)avx2_permute2x128_si256(t0, t1, 0x20))
			store_u8x32(dp[off + 32:], transmute(simd.u8x32)avx2_permute2x128_si256(t2, t3, 0x20))
			store_u8x32(dp[off + 64:], transmute(simd.u8x32)avx2_permute2x128_si256(t0, t1, 0x31))
			store_u8x32(dp[off + 96:], transmute(simd.u8x32)avx2_permute2x128_si256(t2, t3, 0x31))
			i += 32
		}
		rg := u8(x86._mm256_cvtsi256_si32(c_rg))
		g  := u8(x86._mm256_cvtsi256_si32(c_g))
		bg := u8(x86._mm256_cvtsi256_si32(c_bg))
		a  := u8(x86._mm256_cvtsi256_si32(c_a))
		for i < n {
			rg += p0[i]; g += p1[i]; bg += p2[i]; a += p3[i]
			off := i * 4
			dp[off] = rg + g; dp[off + 1] = g; dp[off + 2] = bg + g; dp[off + 3] = a
			i += 1
		}
	}
}

// ---------------------------------------------------------------------------
// 5. Bijective x86-64 E8 CALL rel32 <-> abs32 Filter
// ---------------------------------------------------------------------------

@(private = "file")
x86_branch_encode_inplace :: proc(buf: []u8, base_addr: u32) {
	n := len(buf)
	if n < 5 { return }
	p := raw_data(buf)
	i := 0
	for i + 5 <= n {
		if p[i] == 0xE8 {
			rel := load_u32(p[i + 1:])
			store_u32(p[i + 1:], rel + base_addr + u32(i + 5))
			i += 5
		} else {
			i += 1
		}
	}
}

@(private = "file")
x86_branch_decode_inplace :: proc(buf: []u8, base_addr: u32) {
	when ODIN_ARCH == .amd64 {
		if g_has_avx2 {
			x86_branch_decode_avx2(buf, base_addr)
			return
		}
	}
	n := len(buf)
	if n < 5 { return }
	p := raw_data(buf)
	i := 0
	for i + 5 <= n {
		if p[i] == 0xE8 {
			abs_v := load_u32(p[i + 1:])
			store_u32(p[i + 1:], abs_v - (base_addr + u32(i + 5)))
			i += 5
		} else {
			i += 1
		}
	}
}

when ODIN_ARCH == .amd64 {
	@(private = "file", enable_target_feature = "avx,avx2,ssse3")
	x86_branch_decode_avx2 :: proc(buf: []u8, base_addr: u32) {
		n := len(buf)
		if n < 5 { return }
		p := raw_data(buf)
		v_e8 := x86._mm256_set1_epi8(transmute(i8)u8(0xE8))
		i := 0
		limit := n - 5
		for i + 64 <= limit {
			v0 := transmute(x86.__m256i)load_u8x32(p[i:])
			v1 := transmute(x86.__m256i)load_u8x32(p[i + 32:])
			m0 := u32(avx2_movemask_epi8(avx2_cmpeq_epi8(v0, v_e8)))
			m1 := u32(avx2_movemask_epi8(avx2_cmpeq_epi8(v1, v_e8)))
			m := u64(m0) | (u64(m1) << 32)
			if m == 0 { i += 64; continue }
			ov := m & ((m << 1) | (m << 2) | (m << 3) | (m << 4))
			if intrinsics.expect((ov | (m >> 59)) == 0, true) {
				for m != 0 {
					tz := u32(intrinsics.count_trailing_zeros(m))
					m &= m - 1
					pos := i + int(tz)
					abs_v := load_u32(p[pos + 1:])
					store_u32(p[pos + 1:], abs_v - (base_addr + u32(pos + 5)))
				}
				i += 64
				continue
			}
			block_end := i + 64
			for i < block_end && i + 5 <= n {
				if p[i] == 0xE8 {
					abs_v := load_u32(p[i + 1:])
					store_u32(p[i + 1:], abs_v - (base_addr + u32(i + 5)))
					i += 5
				} else {
					i += 1
				}
			}
		}
		for i + 5 <= n {
			if p[i] == 0xE8 {
				abs_v := load_u32(p[i + 1:])
				store_u32(p[i + 1:], abs_v - (base_addr + u32(i + 5)))
				i += 5
			} else {
				i += 1
			}
		}
	}
}
