// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// C <-> Odin bi-directional wire-compatibility test runner.

package main

import axz "../odin/axz"
import "core:fmt"
import "core:os"
import "core:slice"

main :: proc() {
	if !run() {
		os.exit(1)
	}
}

run :: proc() -> bool {
	if len(os.args) != 3 {
		fmt.eprintln("usage: interop_odin <verify-c|dump-odin> <dir>")
		return false
	}
	mode := os.args[1]
	dir := os.args[2]

	raw_path := fmt.tprintf("%s/raw.bin", dir)
	raw, rerr := os.read_entire_file_from_path(raw_path, context.allocator)
	if rerr != nil { fmt.eprintln("cannot read raw.bin"); return false }
	defer delete(raw)

	ctx, cok := axz.ctx_create(4)
	if !cok { fmt.eprintln("ctx_create failed"); return false }
	defer axz.ctx_destroy(ctx)

	if mode == "verify-c" {
		dbytes, derr := os.read_entire_file_from_path(fmt.tprintf("%s/c.axzdict", dir), context.allocator)
		if derr != nil { fmt.eprintln("cannot read c.axzdict"); return false }
		defer delete(dbytes)
		dict: axz.Dict
		if st := axz.dict_deserialize(dbytes, &dict); st != .Ok {
			fmt.eprintf("INTEROP FAIL: Odin failed to deserialize c.axzdict: %v\n", st)
			return false
		}

		dec := make([]u8, len(raw))
		defer delete(dec)
		for i in 0 ..< 5 {
			cbytes, cerr := os.read_entire_file_from_path(fmt.tprintf("%s/c_case_%d.axz", dir, i), context.allocator)
			if cerr != nil { fmt.eprintf("cannot read c_case_%d.axz\n", i); return false }
			defer delete(cbytes)
			dptr := &dict if i == 1 else nil
			n, st := axz.ctx_decompress(ctx, cbytes, dec, dptr, 4)
			if st != .Ok || n != len(raw) || !slice.equal(raw, dec[:n]) {
				fmt.eprintf("INTEROP FAIL: Odin failed to decode c_case_%d.axz: %v\n", i, st)
				return false
			}
		}

		pbytes, perr := os.read_entire_file_from_path(fmt.tprintf("%s/c_pkt.axzp", dir), context.allocator)
		if perr != nil { fmt.eprintln("cannot read c_pkt.axzp"); return false }
		defer delete(pbytes)
		pn, pst := axz.ctx_packet_decompress(ctx, pbytes, dec[:2048], &dict, 0)
		if pst != .Ok || pn != 2048 || !slice.equal(raw[:2048], dec[:pn]) {
			fmt.eprintf("INTEROP FAIL: Odin failed to decode c_pkt.axzp: %v\n", pst)
			return false
		}
		fmt.println("INTEROP PASS: Odin successfully decoded all C archives, packets, transforms, and .axzdict!")
		return true
	}

	if mode == "dump-odin" {
		samples := [1][]u8{raw[:32768]}
		dict, dst := axz.dict_train(samples[:], 4096)
		if dst != .Ok { fmt.eprintln("dict_train failed"); return false }
		dser := make([]u8, axz.dict_serialize_bound(&dict))
		defer delete(dser)
		dn, dser_st := axz.dict_serialize(&dict, dser)
		if dser_st != .Ok || os.write_entire_file(fmt.tprintf("%s/odin.axzdict", dir), dser[:dn]) != nil {
			fmt.eprintln("write odin.axzdict failed"); return false
		}

		comp := make([]u8, axz.compress_bound(len(raw), 4))
		defer delete(comp)
		lvls := [5]int{1, 2, 3, 4, 5}
		xfs  := [5]axz.Transform{.None, .Delta_U32, .X86_Branch, .Float4_Xor, .RGBA8}
		for i in 0 ..< 5 {
			o := axz.options_default()
			o.level = lvls[i]
			o.transform = xfs[i]
			o.threads = 4
			o.dict = &dict if i == 1 else nil
			cn, cst := axz.ctx_compress(ctx, raw, comp, o)
			if cst != .Ok || os.write_entire_file(fmt.tprintf("%s/odin_case_%d.axz", dir, i), comp[:cn]) != nil {
				fmt.eprintf("write odin_case_%d.axz failed\n", i); return false
			}
		}

		pcomp := make([]u8, axz.packet_compress_bound(2048))
		defer delete(pcomp)
		po := axz.Options{level = 3, dedup = true, checksum = true, dict = &dict}
		pn, pst := axz.ctx_packet_compress(ctx, raw[:2048], pcomp, po)
		if pst != .Ok || os.write_entire_file(fmt.tprintf("%s/odin_pkt.axzp", dir), pcomp[:pn]) != nil {
			fmt.eprintln("write odin_pkt.axzp failed"); return false
		}
		return true
	}

	fmt.eprintln("unknown mode:", mode)
	return false
}
