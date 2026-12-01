// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// Native Odin benchmark matching bench/bench_axz.c for direct C vs Odin comparison.
//
// Build & run:
//   odin run bench/bench_axz.odin -file -o:speed

package main

import axz "../odin/axz"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:time"

prng_next :: proc(s: ^u64) -> u64 {
	x := s^
	x ~= x >> 12
	x ~= x << 25
	x ~= x >> 27
	s^ = x
	return x * 0x2545_F491_4F6C_DD1D
}

gen_json_logs :: proc(buf: []u8) {
	endpoints := [8]string{
		"/api/v2/orders/create", "/api/v2/orders/status", "/api/v2/users/profile",
		"/api/v2/inventory/sync", "/api/v2/metrics/ingest", "/api/v2/auth/refresh",
		"/api/v2/billing/invoice", "/api/v2/search/query",
	}
	regions := [4]string{"us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"}
	levels := [6]string{"INFO", "INFO", "INFO", "WARN", "DEBUG", "ERROR"}
	rng: u64 = 0x1122_3344_5566_7788
	pos := 0
	ts: u64 = 1770000000000
	seq: u32 = 1000
	tmp: [384]u8
	for pos < len(buf) {
		r := prng_next(&rng)
		ts += (r & 127) + 1
		seq += 1
		st_code: u32 = 500 if ((r >> 34) & 31) == 0 else 200
		cache_s := "true" if (r >> 63) != 0 else "false"
		line := fmt.bprintf(
			tmp[:],
			"{\"ts\":%d,\"seq\":%d,\"lvl\":\"%s\",\"region\":\"%s\",\"ep\":\"%s\",\"uid\":%d,\"status\":%d,\"lat_us\":%d,\"bytes\":%d,\"cache\":%s,\"trace\":\"%08x%08x\"}\n",
			ts, seq, levels[(r >> 8) % 6], regions[(r >> 12) & 3],
			endpoints[(r >> 16) & 7], (r >> 20) & 0x3FFF, st_code,
			120 + ((r >> 40) & 2047), 256 + ((r >> 51) & 4095), cache_s,
			u32(r), u32(r >> 32),
		)
		take := min(len(line), len(buf) - pos)
		mem.copy(&buf[pos], raw_data(line), take)
		pos += take
	}
}

gen_source_code :: proc(buf: []u8) {
	types := [6]string{"uint32_t", "uint64_t", "size_t", "int32_t", "double", "float"}
	ops := [8]string{"update", "encode", "decode", "verify", "dispatch", "transform", "flush", "parse"}
	objs := [8]string{"chunk", "strip", "packet", "frame", "header", "buffer", "window", "stream"}
	rng: u64 = 0xAABB_CCDD_EEFF_0011
	pos := 0
	fn_id: u32 = 0
	tmp: [640]u8
	for pos < len(buf) {
		r := prng_next(&rng)
		fn_id += 1
		ty := types[(r >> 6) % 6]
		op := ops[r & 7]
		ob := objs[(r >> 3) & 7]
		blk := fmt.bprintf(
			tmp[:],
			"/* Auto-generated kernel %d for %s %s */\nstatic inline %s axz_%s_%s_%d(const uint8_t *src, size_t len, uint32_t flags) {\n    if (!src || len < %d) return 0;\n    %s acc = (%s)(flags ^ 0x%04xu);\n    for (size_t i = 0; i < len; i += %d) {\n        acc += (%s)src[i] * %du;\n        if ((acc & 0xFFu) == %du) acc ^= (acc >> 7);\n    }\n    return acc;\n}\n\n",
			fn_id, op, ob, ty, op, ob, fn_id & 255, 8 + ((r >> 12) & 31),
			ty, ty, (r >> 18) & 0xFFFF, u32(1) << ((r >> 34) & 3),
			ty, 3 + ((r >> 38) & 63), (r >> 44) & 255,
		)
		take := min(len(blk), len(buf) - pos)
		mem.copy(&buf[pos], raw_data(blk), take)
		pos += take
	}
}

gen_mixed_binary :: proc(buf: []u8) {
	idioms := [8][8]u8{
		{0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20},
		{0x48, 0x8B, 0x45, 0xF8, 0x48, 0x89, 0xC7, 0x90},
		{0x48, 0x83, 0xC4, 0x20, 0x5D, 0xC3, 0x0F, 0x1F},
		{0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54},
		{0x48, 0x85, 0xFF, 0x74, 0x14, 0x48, 0x8B, 0x07},
		{0x0F, 0xB6, 0x04, 0x0A, 0x88, 0x04, 0x0B, 0x48},
		{0x89, 0xF8, 0xC1, 0xE8, 0x04, 0x83, 0xE0, 0x0F},
		{0xC5, 0xFE, 0x6F, 0x06, 0xC5, 0xFE, 0x7F, 0x07},
	}
	rng: u64 = 0xCAFE_BABE_1234_5678
	pos := 0
	for pos < len(buf) {
		r := prng_next(&rng)
		if (r & 7) == 0 && pos + 5 <= len(buf) {
			buf[pos] = 0xE8
			target := u32((r >> 8) & 0x1F) * 0x1200 + 0x401000
			rel := target - u32(pos + 5)
			mem.copy(&buf[pos + 1], &rel, 4)
			pos += 5
		} else {
			take := min(8, len(buf) - pos)
			mem.copy(&buf[pos], &idioms[(r >> 3) & 7][0], take)
			if take >= 4 && ((r >> 16) & 3) == 0 {
				buf[pos + 3] ~= u8((r >> 24) & 0x3F)
			}
			pos += take
		}
	}
}

gen_mixed_corpus :: proc(buf: []u8) {
	s1 := (len(buf) * 40) / 100
	s2 := (len(buf) * 35) / 100
	gen_json_logs(buf[:s1])
	gen_source_code(buf[s1:s1 + s2])
	gen_mixed_binary(buf[s1 + s2:])
}

gen_float32_wave :: proc(buf: []u8) {
	cnt := len(buf) / 4
	rng: u64 = 0x55AA_33CC_1199_7755
	for i in 0 ..< cnt {
		t := f64(i) * 0.004
		v := f32(math.sin(t) * 120.0 + math.cos(t * 0.17) * 45.0 + f64(int(prng_next(&rng) & 15) - 8) * 0.002)
		mem.copy(&buf[i * 4], &v, 4)
	}
}

bench_case :: proc(ctx: ^axz.Context, label: string, src, comp, dec: []u8, level: int, xf: axz.Transform, threads: u32) {
	opts := axz.options_default()
	opts.level = level
	opts.transform = xf
	opts.threads = threads

	csz, cst := axz.ctx_compress(ctx, src, comp, opts)
	dsz, dst := axz.ctx_decompress(ctx, comp[:csz], dec, nil, threads)
	assert(cst == .Ok && dst == .Ok && dsz == len(src) && slice.equal(src, dec))

	c_mbs: [7]f64
	d_mbs: [7]f64
	for r in 0 ..< 7 {
		reps := 0
		t0 := time.tick_now()
		dt := 0.0
		for dt < 0.06 && reps < 64 {
			csz, _ = axz.ctx_compress(ctx, src, comp, opts)
			reps += 1
			dt = time.duration_seconds(time.tick_since(t0))
		}
		c_mbs[r] = (f64(len(src)) * f64(reps)) / (dt * 1024.0 * 1024.0)
	}
	for r in 0 ..< 7 {
		reps := 0
		t0 := time.tick_now()
		dt := 0.0
		for dt < 0.06 && reps < 256 {
			dsz, _ = axz.ctx_decompress(ctx, comp[:csz], dec, nil, threads)
			reps += 1
			dt = time.duration_seconds(time.tick_since(t0))
		}
		d_mbs[r] = (f64(len(src)) * f64(reps)) / (dt * 1024.0 * 1024.0)
	}
	slice.sort(c_mbs[:])
	slice.sort(d_mbs[:])
	ratio_s := fmt.tprintf("%.2fx", f64(len(src)) / f64(csz))
	pct_s   := fmt.tprintf("%.1f%%", 100.0 * f64(csz) / f64(len(src)))
	c_s     := fmt.tprintf("%.1f", c_mbs[3])
	d_s     := fmt.tprintf("%.1f", d_mbs[3])
	fmt.printf("  %-26s | %7s (%6s) | %8s MiB/s | %8s MiB/s\n",
		label, ratio_s, pct_s, c_s, d_s)
}

run_suite :: proc(ctx: ^axz.Context, title: string, src: []u8, threads: u32, extra_xf: axz.Transform = .None, extra_name: string = "") {
	comp := make([]u8, axz.compress_bound(len(src), threads))
	dec := make([]u8, len(src))
	defer delete(comp)
	defer delete(dec)

	fmt.printf("\n=== %s (%.2f MiB, %d threads, Native Odin) ===\n", title, f64(len(src)) / (1024.0 * 1024.0), threads)
	fmt.printf("  %-26s | %-15s | %-14s | %-14s\n", "Codec / Mode", "Ratio (Size)", "Compress", "Decompress")
	fmt.println("  ---------------------------+-----------------+----------------+----------------")
	bench_case(ctx, "AXZ Odin -1", src, comp, dec, 1, .None, threads)
	bench_case(ctx, "AXZ Odin -2", src, comp, dec, 2, .None, threads)
	bench_case(ctx, "AXZ Odin -3", src, comp, dec, 3, .None, threads)
	bench_case(ctx, "AXZ Odin -4", src, comp, dec, 4, .None, threads)
	bench_case(ctx, "AXZ Odin -5", src, comp, dec, 5, .None, threads)
	if extra_xf != .None {
		bench_case(ctx, fmt.tprintf("AXZ Odin -3 + %s", extra_name), src, comp, dec, 3, extra_xf, threads)
	}
}

main :: proc() {
	hw := axz.hardware_threads()
	fmt.printf("AXZ Native Odin Benchmark | Hardware threads: %d\n", hw)
	ctx, ok := axz.ctx_create(hw)
	assert(ok)
	defer axz.ctx_destroy(ctx)

	if len(os.args) == 3 && os.args[1] == "--file" {
		raw, err := os.read_entire_file_from_path(os.args[2], context.allocator)
		assert(err == nil)
		defer delete(raw)
		run_suite(ctx, os.args[2], raw, 1)
		if hw > 1 { run_suite(ctx, os.args[2], raw, hw) }
		return
	}

	n := 16 * 1024 * 1024
	buf := make([]u8, n)
	defer delete(buf)

	gen_mixed_corpus(buf)
	t0 := time.tick_now()
	sink: u64 = 0
	for _ in 0 ..< 64 { sink ~= axz.checksum64(buf) }
	cks_gbs := (f64(n) * 64.0) / (time.duration_seconds(time.tick_since(t0)) * 1024.0 * 1024.0 * 1024.0)
	fmt.printf("Primitives (1T): checksum64 = %.2f GiB/s (sink=%x)\n", cks_gbs, sink & 0xFFFF)

	run_suite(ctx, "Mixed General (JSON+Code+Bin)", buf, 1)
	if hw > 1 { run_suite(ctx, "Mixed General (JSON+Code+Bin)", buf, hw) }

	gen_float32_wave(buf)
	run_suite(ctx, "Float32 Telemetry/Tensors", buf, 1, .Float4_Xor, "Float4_Xor")
}
