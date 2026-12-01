// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// Self-contained AVX2 helpers for upstream Odin (Linux, macOS, Windows amd64).

#+build amd64
package axz

import "base:intrinsics"
import "core:simd"
import x86 "core:simd/x86"
import sysinfo "core:sys/info"

g_has_avx2: bool

@(private = "file", init)
init_avx2_detect :: proc "contextless" () {
	g_has_avx2 = .avx2 in sysinfo.cpu_features()
}

@(private = "file", default_calling_convention = "none")
foreign _ {
	@(link_name = "llvm.x86.avx2.pshuf.b")
	llvm_avx2_pshufb :: proc(a, b: simd.u8x32) -> simd.u8x32 ---
	@(link_name = "llvm.x86.avx2.pblendvb")
	llvm_avx2_pblendvb :: proc(a, b, m: simd.u8x32) -> simd.u8x32 ---
	@(link_name = "llvm.x86.avx2.pmovmskb")
	llvm_avx2_pmovmskb :: proc(a: simd.u8x32) -> i32 ---
}

@(enable_target_feature = "avx,avx2")
avx2_shuffle_epi8 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)llvm_avx2_pshufb(transmute(simd.u8x32)a, transmute(simd.u8x32)b)
}

@(enable_target_feature = "avx,avx2")
avx2_blendv_epi8 :: #force_inline proc(a, b, m: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)llvm_avx2_pblendvb(transmute(simd.u8x32)a, transmute(simd.u8x32)b, transmute(simd.u8x32)m)
}

@(enable_target_feature = "avx,avx2")
avx2_movemask_epi8 :: #force_inline proc(a: x86.__m256i) -> i32 {
	return llvm_avx2_pmovmskb(transmute(simd.u8x32)a)
}

@(enable_target_feature = "avx,avx2")
avx2_mul_epu32 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	mask := simd.u64x4(0x0000_0000_FFFF_FFFF)
	al := simd.bit_and(transmute(simd.u64x4)a, mask)
	bl := simd.bit_and(transmute(simd.u64x4)b, mask)
	return transmute(x86.__m256i)simd.mul(al, bl)
}

@(enable_target_feature = "avx,avx2")
avx2_xor_si256 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.bit_xor(transmute(simd.u64x4)a, transmute(simd.u64x4)b)
}

@(enable_target_feature = "avx,avx2")
avx2_and_si256 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.bit_and(transmute(simd.u64x4)a, transmute(simd.u64x4)b)
}

@(enable_target_feature = "avx,avx2")
avx2_add_epi8 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.add(transmute(simd.u8x32)a, transmute(simd.u8x32)b)
}

@(enable_target_feature = "avx,avx2")
avx2_add_epi16 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.add(transmute(simd.u16x16)a, transmute(simd.u16x16)b)
}

@(enable_target_feature = "avx,avx2")
avx2_sub_epi16 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.sub(transmute(simd.u16x16)a, transmute(simd.u16x16)b)
}

@(enable_target_feature = "avx,avx2")
avx2_add_epi32 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.add(transmute(simd.u32x8)a, transmute(simd.u32x8)b)
}

@(enable_target_feature = "avx,avx2")
avx2_sub_epi32 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.sub(transmute(simd.u32x8)a, transmute(simd.u32x8)b)
}

@(enable_target_feature = "avx,avx2")
avx2_add_epi64 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.add(transmute(simd.u64x4)a, transmute(simd.u64x4)b)
}

@(enable_target_feature = "avx,avx2")
avx2_srli_epi16 :: #force_inline proc(a: x86.__m256i, $N: u16) -> x86.__m256i {
	return transmute(x86.__m256i)simd.shr(transmute(simd.u16x16)a, simd.u16x16(N))
}

@(enable_target_feature = "avx,avx2")
avx2_srli_epi32 :: #force_inline proc(a: x86.__m256i, $N: u32) -> x86.__m256i {
	return transmute(x86.__m256i)simd.shr(transmute(simd.u32x8)a, simd.u32x8(N))
}

@(enable_target_feature = "avx,avx2")
avx2_srli_epi64 :: #force_inline proc(a: x86.__m256i, $N: u64) -> x86.__m256i {
	return transmute(x86.__m256i)simd.shr(transmute(simd.u64x4)a, simd.u64x4(N))
}

@(enable_target_feature = "avx,avx2")
avx2_cmpeq_epi8 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.lanes_eq(transmute(simd.u8x32)a, transmute(simd.u8x32)b)
}

@(enable_target_feature = "avx,avx2")
avx2_cmpeq_epi16 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	return transmute(x86.__m256i)simd.lanes_eq(transmute(simd.u16x16)a, transmute(simd.u16x16)b)
}

@(enable_target_feature = "avx,avx2")
avx2_broadcastsi128_si256 :: #force_inline proc(a: x86.__m128i) -> x86.__m256i {
	return x86._mm256_set_m128i(a, a)
}

@(enable_target_feature = "avx,avx2")
avx2_permute2x128_si256 :: #force_inline proc(a, b: x86.__m256i, $IMM8: u8) -> x86.__m256i {
	va := transmute(simd.u64x4)a
	vb := transmute(simd.u64x4)b
	return transmute(x86.__m256i)intrinsics.simd_shuffle(
		va, vb,
		2 * (IMM8 & 3), 2 * (IMM8 & 3) + 1,
		2 * ((IMM8 >> 4) & 3), 2 * ((IMM8 >> 4) & 3) + 1,
	)
}

@(enable_target_feature = "avx,avx2")
avx2_unpacklo_epi8 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	va := transmute(simd.u8x32)a
	vb := transmute(simd.u8x32)b
	return transmute(x86.__m256i)intrinsics.simd_shuffle(
		va, vb,
		0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39,
		16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55,
	)
}

@(enable_target_feature = "avx,avx2")
avx2_unpackhi_epi8 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	va := transmute(simd.u8x32)a
	vb := transmute(simd.u8x32)b
	return transmute(x86.__m256i)intrinsics.simd_shuffle(
		va, vb,
		8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47,
		24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63,
	)
}

@(enable_target_feature = "avx,avx2")
avx2_unpacklo_epi16 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	va := transmute(simd.u16x16)a
	vb := transmute(simd.u16x16)b
	return transmute(x86.__m256i)intrinsics.simd_shuffle(
		va, vb,
		0, 16, 1, 17, 2, 18, 3, 19,
		8, 24, 9, 25, 10, 26, 11, 27,
	)
}

@(enable_target_feature = "avx,avx2")
avx2_unpackhi_epi16 :: #force_inline proc(a, b: x86.__m256i) -> x86.__m256i {
	va := transmute(simd.u16x16)a
	vb := transmute(simd.u16x16)b
	return transmute(x86.__m256i)intrinsics.simd_shuffle(
		va, vb,
		4, 20, 5, 21, 6, 22, 7, 23,
		12, 28, 13, 29, 14, 30, 15, 31,
	)
}

@(enable_target_feature = "avx,avx2")
avx2_shuffle_epi32 :: #force_inline proc(a: x86.__m256i, $IMM8: u8) -> x86.__m256i {
	va := transmute(simd.u32x8)a
	return transmute(x86.__m256i)intrinsics.simd_shuffle(
		va, va,
		(IMM8 >> 0) & 3, (IMM8 >> 2) & 3, (IMM8 >> 4) & 3, (IMM8 >> 6) & 3,
		4 + ((IMM8 >> 0) & 3), 4 + ((IMM8 >> 2) & 3), 4 + ((IMM8 >> 4) & 3), 4 + ((IMM8 >> 6) & 3),
	)
}

@(enable_target_feature = "avx,avx2")
avx2_slli_si256 :: #force_inline proc(a: x86.__m256i, $N: u8) -> x86.__m256i {
	va := transmute(simd.u8x32)a
	z: simd.u8x32
	// Shift left by N bytes within each 128-bit lane (inserting zeros from z)
	return transmute(x86.__m256i)intrinsics.simd_shuffle(
		va, z,
		32 when  0 < N else  0 - N, 32 when  1 < N else  1 - N, 32 when  2 < N else  2 - N, 32 when  3 < N else  3 - N,
		32 when  4 < N else  4 - N, 32 when  5 < N else  5 - N, 32 when  6 < N else  6 - N, 32 when  7 < N else  7 - N,
		32 when  8 < N else  8 - N, 32 when  9 < N else  9 - N, 32 when 10 < N else 10 - N, 32 when 11 < N else 11 - N,
		32 when 12 < N else 12 - N, 32 when 13 < N else 13 - N, 32 when 14 < N else 14 - N, 32 when 15 < N else 15 - N,
		32 when  0 < N else 16 +  0 - N, 32 when  1 < N else 16 +  1 - N, 32 when  2 < N else 16 +  2 - N, 32 when  3 < N else 16 +  3 - N,
		32 when  4 < N else 16 +  4 - N, 32 when  5 < N else 16 +  5 - N, 32 when  6 < N else 16 +  6 - N, 32 when  7 < N else 16 +  7 - N,
		32 when  8 < N else 16 +  8 - N, 32 when  9 < N else 16 +  9 - N, 32 when 10 < N else 16 + 10 - N, 32 when 11 < N else 16 + 11 - N,
		32 when 12 < N else 16 + 12 - N, 32 when 13 < N else 16 + 13 - N, 32 when 14 < N else 16 + 14 - N, 32 when 15 < N else 16 + 15 - N,
	)
}
