// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// Minimal native Odin example demonstrating AXZ archives, transforms,
// and dictionary-assisted micro-packets.

package main

import axz "../odin/axz"
import "core:fmt"
import "core:slice"

main :: proc() {
	fmt.printf("AXZ Odin (hardware threads: %d)\n", axz.hardware_threads())

	raw := make([]u8, 512 * 1024)
	defer delete(raw)
	pattern := "{\"event\":\"tick\",\"entity\":42,\"ok\":true}\n"
	for i in 0 ..< len(raw) {
		raw[i] = pattern[i % len(pattern)]
	}

	ctx, ok := axz.ctx_create(4)
	if !ok { return }
	defer axz.ctx_destroy(ctx)

	comp := make([]u8, axz.compress_bound(len(raw), 4))
	defer delete(comp)

	opts := axz.options_default()
	opts.level = 3
	opts.threads = 4

	comp_len, st := axz.ctx_compress(ctx, raw, comp, opts)
	assert(st == .Ok)

	info, ist := axz.inspect(comp[:comp_len])
	assert(ist == .Ok)

	dec := make([]u8, len(raw))
	defer delete(dec)
	dec_len, dst := axz.ctx_decompress(ctx, comp[:comp_len], dec, nil, 4)
	assert(dst == .Ok && dec_len == len(raw) && slice.equal(raw, dec))

	fmt.printf("Archive: %d -> %d bytes (%.2fx), strips=%d\n",
		len(raw), comp_len, f64(len(raw)) / f64(comp_len), info.strip_count)

	// Static dictionary + micro-packet
	samples := [1][]u8{raw[:16384]}
	dict, tr_st := axz.dict_train(samples[:], 4096)
	assert(tr_st == .Ok)

	msg := transmute([]u8)string("{\"event\":\"tick\",\"entity\":42,\"ok\":true}\n{\"event\":\"tick\",\"entity\":43,\"ok\":true}\n")
	pkt: [512]u8
	pdec: [512]u8
	popts := axz.Options{level = 3, checksum = true, dict = &dict}
	pn, pst := axz.ctx_packet_compress(ctx, msg, pkt[:], popts)
	assert(pst == .Ok)
	dn, pdst := axz.ctx_packet_decompress(ctx, pkt[:pn], pdec[:], &dict, 0)
	assert(pdst == .Ok && dn == len(msg) && slice.equal(msg, pdec[:dn]))

	fmt.printf("Packet:  %d -> %d bytes (dict id=0x%016x)\n", len(msg), pn, dict.id)
}
