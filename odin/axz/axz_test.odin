// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// Native Odin unit & fuzz test suite for package axz.

package axz

import "core:mem"
import "core:slice"
import "core:testing"

@(private = "file")
test_prng :: proc(s: ^u64) -> u64 {
	x := s^
	x ~= x >> 12
	x ~= x << 25
	x ~= x >> 27
	s^ = x
	return x * 0x2545_F491_4F6C_DD1D
}

@(private = "file")
test_make_text :: proc(n: int, allocator := context.allocator) -> []u8 {
	phrase := "{\"timestamp\":1733012345,\"service\":\"axz-gateway\",\"level\":\"info\",\"route\":\"/v1/compress/stream\",\"status\":200,\"latency_us\":42,\"region\":\"us-east-1\"}\n"
	pb := transmute([]u8)phrase
	out := make([]u8, n, allocator)
	for i in 0 ..< n { out[i] = pb[(i + (i / 1024) * 7) % len(pb)] }
	return out
}

@(private = "file")
test_make_random :: proc(n: int, seed: u64, allocator := context.allocator) -> []u8 {
	out := make([]u8, n, allocator)
	s := seed
	for i in 0 ..< n { out[i] = u8(test_prng(&s) >> 56) }
	return out
}

@(private = "file")
test_make_mixed :: proc(n: int, allocator := context.allocator) -> []u8 {
	out := make([]u8, n, allocator)
	s: u64 = 0xCAFE_BABE_1234_5678
	for i in 0 ..< n {
		switch (i / 4096) % 5 {
		case 0: out[i] = 0
		case 1: out[i] = u8((i * 3 + (i >> 5)) & 0x3F)
		case 2: out[i] = u8(test_prng(&s) >> 56)
		case 3: out[i] = u8('a' + (i % 13))
		case:   out[i] = 0xE8 if (i % 37) == 0 else u8((i * 17) & 0xFF)
		}
	}
	return out
}

@(test)
test_checksum_scalar_eq_simd :: proc(t: ^testing.T) {
	buf := test_make_random(4096, 0x9988_7766_5544_3322)
	defer delete(buf)
	for n in 0 ..= 512 {
		testing.expect_value(t, checksum64(buf[:n]), checksum64_scalar(buf[:n]))
	}
	testing.expect_value(t, checksum64(buf), checksum64_scalar(buf))
}

@(test)
test_all_levels_roundtrip :: proc(t: ^testing.T) {
	levels := [?]int{1, 2, 3, 4, 5}
	sizes := [?]int{0, 1, 7, 15, 24, 31, 32, 63, 64, 257, 4096, 65537, 300000}

	ctx, ok := ctx_create(4)
	testing.expect(t, ok)
	if !ok { return }
	defer ctx_destroy(ctx)

	for lvl in levels {
		for sz, si in sizes {
			src := test_make_text(sz) if (si % 3 == 0) else (test_make_mixed(sz) if (si % 3 == 1) else test_make_random(sz, 0x12345 + u64(sz)))
			defer delete(src)

			comp := make([]u8, compress_bound(sz, 4))
			defer delete(comp)
			dec := make([]u8, max(sz, 1))
			defer delete(dec)

			opts := options_default()
			opts.level = lvl
			opts.threads = 4 if sz > 100000 else 1

			clen, cst := ctx_compress(ctx, src, comp, opts)
			testing.expectf(t, cst == .Ok, "compress failed lvl=%v sz=%d st=%v", lvl, sz, cst)
			testing.expect(t, is_archive(comp[:clen]))
			info, ist := inspect(comp[:clen])
			testing.expect(t, ist == .Ok && info.raw_size == u64(sz))
			fsz, fst := frame_compressed_size(comp[:clen])
			testing.expect(t, fst == .Ok && fsz == clen)

			dlen, dst := ctx_decompress(ctx, comp[:clen], dec[:sz], nil, 3 if sz > 100000 else 1)
			testing.expectf(t, dst == .Ok && dlen == sz && slice.equal(src, dec[:dlen]),
				"decompress mismatch lvl=%v sz=%d st=%v", lvl, sz, dst)
		}
	}
}

@(test)
test_transforms_roundtrip :: proc(t: ^testing.T) {
	sizes := [?]int{0, 1, 13, 4096, 4111, 300017}
	ctx, ok := ctx_create(4)
	testing.expect(t, ok)
	if !ok { return }
	defer ctx_destroy(ctx)

	for sz in sizes {
		src := test_make_mixed(sz)
		defer delete(src)
		enc := make([]u8, max(sz, 1))
		defer delete(enc)
		dec := make([]u8, max(sz, 1))
		defer delete(dec)
		comp := make([]u8, compress_bound(sz, 4))
		defer delete(comp)

		for xf in Transform {
			stride: u32 = 12 if xf == .SoA else 0
			transform_encode(xf, src, enc[:sz], stride, 0x1000)
			transform_decode(xf, enc[:sz], dec[:sz], stride, 0x1000)
			testing.expectf(t, slice.equal(src, dec[:sz]), "direct transform %v mismatch sz=%d", xf, sz)

			opts := options_default()
			opts.level = 2
			opts.transform = xf
			opts.transform_stride = stride
			opts.threads = 4 if sz > 100000 else 1
			clen, cst := ctx_compress(ctx, src, comp, opts)
			testing.expect(t, cst == .Ok)
			dlen, dst := ctx_decompress(ctx, comp[:clen], dec[:sz], nil, 3)
			testing.expectf(t, dst == .Ok && dlen == sz && slice.equal(src, dec[:dlen]),
				"archive transform %v mismatch sz=%d", xf, sz)
		}
	}
}

@(test)
test_packets_dict_and_fastcdc :: proc(t: ^testing.T) {
	samples: [8][]u8
	for i in 0 ..< len(samples) { samples[i] = test_make_text(1024 + i * 256) }
	defer for s in samples { delete(s) }

	dict, dst := dict_train(samples[:], STATIC_DICT_SIZE)
	testing.expect(t, dst == .Ok && dict.id != 0 && dict.len > 0 && dict.has_lut)

	ser := make([]u8, dict_serialize_bound(&dict))
	defer delete(ser)
	slen, sst := dict_serialize(&dict, ser)
	testing.expect(t, sst == .Ok && slen > 0)

	dict2: Dict
	testing.expect(t, dict_deserialize(ser[:slen], &dict2) == .Ok)
	testing.expect_value(t, dict2.id, dict.id)
	testing.expect(t, slice.equal(dict.data[:dict.len], dict2.data[:dict2.len]))

	// Packet roundtrip with dict
	src := test_make_text(2048)
	defer delete(src)
	pbuf := make([]u8, packet_compress_bound(len(src)))
	defer delete(pbuf)
	pdec := make([]u8, len(src))
	defer delete(pdec)

	opts := Options{level = 3, dedup = true, checksum = true, dict = &dict}
	pn, pst := packet_compress(src, pbuf, opts)
	testing.expect(t, pst == .Ok && is_packet(pbuf[:pn]))
	dn, pdst := packet_decompress(pbuf[:pn], pdec, &dict)
	testing.expect(t, pdst == .Ok && dn == len(src) && slice.equal(src, pdec[:dn]))
	_, bad_st := packet_decompress(pbuf[:pn], pdec, nil)
	testing.expect(t, bad_st == .Dict_Mismatch)

	// FastCDC
	rbuf := test_make_random(256 * 1024, 0xABCD_EF01_2345_6789)
	defer delete(rbuf)
	c1 := fastcdc_cut(rbuf)
	c2 := fastcdc_cut(rbuf)
	testing.expect(t, c1 == c2 && c1 >= CDC_MIN_CHUNK && c1 <= CDC_MAX_CHUNK)
}

@(test)
test_corrupt_rejection :: proc(t: ^testing.T) {
	src := test_make_mixed(64 * 1024)
	defer delete(src)
	comp, cst := compress_alloc(src)
	testing.expect(t, cst == .Ok)
	defer delete(comp)
	dec := make([]u8, len(src))
	defer delete(dec)

	// Flipping a bit in payload must trigger Checksum error
	mut := slice.clone(comp)
	defer delete(mut)
	mut[len(mut) / 2] ~= 0x01
	_, st := decompress(mut, dec)
	testing.expect(t, st != .Ok)

	// Truncation must fail cleanly
	_, tst := decompress(comp[:len(comp) / 2], dec)
	testing.expect(t, tst != .Ok)
}
