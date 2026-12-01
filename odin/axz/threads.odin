// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// Reusable per-lane staggered scratch arenas and persistent worker thread pool
// for parallel AXZ strip compression and decompression.

package axz

import "core:mem"
import "core:os"
import "core:sync"
import "core:thread"

Lane_Scratch :: struct {
	slab:            []u8,
	ht64:            [^]u64,
	hc_head:         []u32,
	hc_prev:         []u32,
	dp_price:        []u32,
	dp_mlen:         []u32,
	dp_moff:         []u32,
	dp_rep0:         []u32,
	work:            [^]u8,
	xform_tile:      [^]u8,
	tokens:          [^]u8,
	offsets:         [^]u8,
	off_lo:          [^]u8,
	off_hi:          [^]u8,
	literals:        [^]u8,
	tmp_tok:         [^]u8,
	tmp_offh:        [^]u8,
	tmp_lit:         [^]u8,
	tmp_esc:         [^]u8,
	ext_l:           [^]u8,
	ext_m:           [^]u8,
	ext_off:         [^]u8,
	dec_tok:         [^]u8,
	dec_off_hi:      [^]u8,
	dec_off16:       [^]u8,
	dec_lit:         [^]u8,
	dec_pad:         [^]u8,
	cached_dict_id:  u64,
	cached_dict_len: u32,
	strip_buf:       []u8,
	dedup_keys:      []u64,
	dedup_vals:      []u32,
	allocator:       mem.Allocator,
}

@(private = "file")
align_up :: #force_inline proc(v, a: int) -> int {
	return (v + a - 1) & ~(a - 1)
}

lane_scratch_init :: proc(s: ^Lane_Scratch, allocator := context.allocator) -> bool {
	s^ = {allocator = allocator}
	cs := int(CHUNK_SIZE)
	off := 0
	o_ht64      := off; off = align_up(off + int(PEAK_HASH_SIZE) * 2 * size_of(u64) + 64, 64)
	o_work      := off; off = align_up(off + cs + 320, 64)
	o_xform     := off; off = align_up(off + cs + 192, 64)
	o_tokens    := off; off = align_up(off + cs / 4 + 192, 64)
	o_offsets   := off; off = align_up(off + cs / 2 + 320, 64)
	o_off_lo    := off; off = align_up(off + cs / 4 + 448, 64)
	o_off_hi    := off; off = align_up(off + cs / 4 + 576, 64)
	o_literals  := off; off = align_up(off + cs + 704, 64)
	o_tmp_tok   := off; off = align_up(off + cs / 4 + 512, 64)
	o_tmp_offh  := off; off = align_up(off + cs / 4 + 512, 64)
	o_tmp_lit   := off; off = align_up(off + cs + 512, 64)
	o_tmp_esc   := off; off = align_up(off + cs + 512, 64)
	o_ext_l     := off; off = align_up(off + cs / 4 + 256, 64)
	o_ext_m     := off; off = align_up(off + cs / 4 + 384, 64)
	o_ext_off   := off; off = align_up(off + cs / 4 + 512, 64)
	o_dec_tok   := off; off = align_up(off + cs / 4 + 192, 64)
	o_dec_offh  := off; off = align_up(off + cs / 4 + 320, 64)
	o_dec_off16 := off; off = align_up(off + cs / 2 + 448, 64)
	o_dec_lit   := off; off = align_up(off + cs + 576, 64)
	o_dec_pad   := off; off = align_up(off + cs + 320, 64)

	slab, err := mem.make_aligned([]u8, off, 64, allocator)
	if err != nil {
		return false
	}
	base := raw_data(slab)
	s.slab       = slab
	s.ht64       = cast([^]u64)(base[o_ht64:])
	s.work       = base[o_work:]
	s.xform_tile = base[o_xform:]
	s.tokens     = base[o_tokens:]
	s.offsets    = base[o_offsets:]
	s.off_lo     = base[o_off_lo:]
	s.off_hi     = base[o_off_hi:]
	s.literals   = base[o_literals:]
	s.tmp_tok    = base[o_tmp_tok:]
	s.tmp_offh   = base[o_tmp_offh:]
	s.tmp_lit    = base[o_tmp_lit:]
	s.tmp_esc    = base[o_tmp_esc:]
	s.ext_l      = base[o_ext_l:]
	s.ext_m      = base[o_ext_m:]
	s.ext_off    = base[o_ext_off:]
	s.dec_tok    = base[o_dec_tok:]
	s.dec_off_hi = base[o_dec_offh:]
	s.dec_off16  = base[o_dec_off16:]
	s.dec_lit    = base[o_dec_lit:]
	s.dec_pad    = base[o_dec_pad:]
	return true
}

lane_scratch_ensure_hc :: proc(s: ^Lane_Scratch) -> bool {
	if len(s.hc_head) >= int(HC_HASH_SIZE) && len(s.hc_prev) >= int(CHUNK_SIZE) {
		return true
	}
	if len(s.hc_head) == 0 {
		h, err := mem.make_aligned([]u32, int(HC_HASH_SIZE), 64, s.allocator)
		if err != nil { return false }
		s.hc_head = h
	}
	if len(s.hc_prev) == 0 {
		p, err := mem.make_aligned([]u32, int(CHUNK_SIZE), 64, s.allocator)
		if err != nil { return false }
		s.hc_prev = p
	}
	return true
}

lane_scratch_ensure_dp :: proc(s: ^Lane_Scratch) -> bool {
	if !lane_scratch_ensure_hc(s) { return false }
	n := int(CHUNK_SIZE) + 1
	if len(s.dp_price) >= n && len(s.dp_mlen) >= n && len(s.dp_moff) >= n && len(s.dp_rep0) >= n {
		return true
	}
	if len(s.dp_price) == 0 {
		p, err := mem.make_aligned([]u32, n, 64, s.allocator)
		if err != nil { return false }
		s.dp_price = p
	}
	if len(s.dp_mlen) == 0 {
		p, err := mem.make_aligned([]u32, n, 64, s.allocator)
		if err != nil { return false }
		s.dp_mlen = p
	}
	if len(s.dp_moff) == 0 {
		p, err := mem.make_aligned([]u32, n, 64, s.allocator)
		if err != nil { return false }
		s.dp_moff = p
	}
	if len(s.dp_rep0) == 0 {
		p, err := mem.make_aligned([]u32, n, 64, s.allocator)
		if err != nil { return false }
		s.dp_rep0 = p
	}
	return true
}

lane_scratch_ensure_strip :: proc(s: ^Lane_Scratch, need_bytes: int, need_dedup: int) -> bool {
	if need_bytes > len(s.strip_buf) {
		if len(s.strip_buf) > 0 { delete(s.strip_buf, s.allocator) }
		buf, err := mem.make_aligned([]u8, need_bytes, 64, s.allocator)
		if err != nil { s.strip_buf = nil; return false }
		s.strip_buf = buf
	}
	if need_dedup > len(s.dedup_keys) {
		if len(s.dedup_keys) > 0 { delete(s.dedup_keys, s.allocator) }
		if len(s.dedup_vals) > 0 { delete(s.dedup_vals, s.allocator) }
		k, err1 := make([]u64, need_dedup, s.allocator)
		v, err2 := make([]u32, need_dedup, s.allocator)
		if err1 != nil || err2 != nil {
			if len(k) > 0 { delete(k, s.allocator) }
			if len(v) > 0 { delete(v, s.allocator) }
			s.dedup_keys = nil; s.dedup_vals = nil
			return false
		}
		s.dedup_keys = k
		s.dedup_vals = v
	}
	return true
}

lane_scratch_free :: proc(s: ^Lane_Scratch) {
	if len(s.slab) > 0       { delete(s.slab, s.allocator) }
	if len(s.hc_head) > 0    { delete(s.hc_head, s.allocator) }
	if len(s.hc_prev) > 0    { delete(s.hc_prev, s.allocator) }
	if len(s.dp_price) > 0   { delete(s.dp_price, s.allocator) }
	if len(s.dp_mlen) > 0    { delete(s.dp_mlen, s.allocator) }
	if len(s.dp_moff) > 0    { delete(s.dp_moff, s.allocator) }
	if len(s.dp_rep0) > 0    { delete(s.dp_rep0, s.allocator) }
	if len(s.strip_buf) > 0  { delete(s.strip_buf, s.allocator) }
	if len(s.dedup_keys) > 0 { delete(s.dedup_keys, s.allocator) }
	if len(s.dedup_vals) > 0 { delete(s.dedup_vals, s.allocator) }
	s^ = {}
}

lane_dict_prepare :: #force_inline proc(s: ^Lane_Scratch, dict: ^Dict) -> [^]u8 {
	if s.cached_dict_id != dict.id || s.cached_dict_len != dict.len {
		mem.copy(s.work, &dict.data[0], int(dict.len))
		s.cached_dict_id = dict.id
		s.cached_dict_len = dict.len
	}
	return s.work
}

// ---------------------------------------------------------------------------
// Reusable Persistent Thread Pool (`Context`)
// ---------------------------------------------------------------------------

Job_Proc :: #type proc(arg: rawptr, lane_idx, lane_cnt: u32, sc: ^Lane_Scratch)

@(private = "file")
Worker_Arg :: struct {
	ctx:      ^Context,
	lane_idx: u32,
}

Context :: struct {
	max_threads:  u32,
	lanes:        []Lane_Scratch,
	workers:      []^thread.Thread,
	worker_args:  []Worker_Arg,
	mu:           sync.Mutex,
	cv_start:     sync.Cond,
	cv_done:      sync.Cond,
	generation:   u64,
	active_lanes: u32,
	done_workers: u32,
	shutdown:     bool,
	job_fn:       Job_Proc,
	job_arg:      rawptr,
	allocator:    mem.Allocator,
}

hardware_threads :: proc() -> u32 {
	n := os.get_processor_core_count()
	if n < 1 { return 1 }
	if n > int(MAX_STRIPS) { return MAX_STRIPS }
	return u32(n)
}

@(private = "file")
worker_main :: proc(t: ^thread.Thread) {
	wa := cast(^Worker_Arg)t.data
	ctx := wa.ctx
	li := wa.lane_idx
	seen_gen: u64 = 0
	for {
		sync.mutex_lock(&ctx.mu)
		for !ctx.shutdown && ctx.generation == seen_gen {
			sync.cond_wait(&ctx.cv_start, &ctx.mu)
		}
		if ctx.shutdown {
			sync.mutex_unlock(&ctx.mu)
			break
		}
		seen_gen = ctx.generation
		active := ctx.active_lanes
		fn := ctx.job_fn
		arg := ctx.job_arg
		sync.mutex_unlock(&ctx.mu)

		if li < active {
			fn(arg, li, active, &ctx.lanes[li])
		}

		sync.mutex_lock(&ctx.mu)
		ctx.done_workers += 1
		if ctx.done_workers == ctx.max_threads - 1 {
			sync.cond_signal(&ctx.cv_done)
		}
		sync.mutex_unlock(&ctx.mu)
	}
}

ctx_create :: proc(max_threads: u32 = 1, allocator := context.allocator) -> (^Context, bool) {
	mt := hardware_threads() if max_threads == THREADS_AUTO else max_threads
	mt = clamp(mt, u32(1), u32(MAX_STRIPS))

	ctx, err := new(Context, allocator)
	if err != nil { return nil, false }
	ctx.max_threads = mt
	ctx.allocator = allocator

	lanes, lerr := make([]Lane_Scratch, int(mt), allocator)
	if lerr != nil { free(ctx, allocator); return nil, false }
	ctx.lanes = lanes
	for i in 0 ..< int(mt) {
		if !lane_scratch_init(&ctx.lanes[i], allocator) {
			for j in 0 ..< i { lane_scratch_free(&ctx.lanes[j]) }
			delete(ctx.lanes, allocator)
			free(ctx, allocator)
			return nil, false
		}
	}

	if mt > 1 {
		workers, werr := make([]^thread.Thread, int(mt - 1), allocator)
		wargs, aerr := make([]Worker_Arg, int(mt - 1), allocator)
		if werr != nil || aerr != nil {
			if len(workers) > 0 { delete(workers, allocator) }
			if len(wargs) > 0 { delete(wargs, allocator) }
			ctx_destroy(ctx)
			return nil, false
		}
		ctx.workers = workers
		ctx.worker_args = wargs
		for i: u32 = 1; i < mt; i += 1 {
			ctx.worker_args[i - 1] = {ctx = ctx, lane_idx = i}
			th := thread.create(worker_main)
			if th == nil {
				ctx.max_threads = i
				ctx_destroy(ctx)
				return nil, false
			}
			th.data = &ctx.worker_args[i - 1]
			ctx.workers[i - 1] = th
			thread.start(th)
		}
	}
	return ctx, true
}

ctx_destroy :: proc(ctx: ^Context) {
	if ctx == nil { return }
	alloc := ctx.allocator
	if len(ctx.workers) > 0 && ctx.max_threads > 1 {
		sync.mutex_lock(&ctx.mu)
		ctx.shutdown = true
		sync.cond_broadcast(&ctx.cv_start)
		sync.mutex_unlock(&ctx.mu)
		for i in 0 ..< int(ctx.max_threads - 1) {
			if ctx.workers[i] != nil {
				thread.join(ctx.workers[i])
				thread.destroy(ctx.workers[i])
			}
		}
		delete(ctx.workers, alloc)
		delete(ctx.worker_args, alloc)
	}
	for &l in ctx.lanes {
		lane_scratch_free(&l)
	}
	delete(ctx.lanes, alloc)
	free(ctx, alloc)
}

ctx_run_parallel :: proc(ctx: ^Context, lanes: u32, fn: Job_Proc, arg: rawptr) {
	active := min(lanes, ctx.max_threads)
	if active <= 1 || ctx.max_threads <= 1 {
		fn(arg, 0, 1, &ctx.lanes[0])
		return
	}
	sync.mutex_lock(&ctx.mu)
	ctx.job_fn = fn
	ctx.job_arg = arg
	ctx.active_lanes = active
	ctx.done_workers = 0
	ctx.generation += 1
	sync.cond_broadcast(&ctx.cv_start)
	sync.mutex_unlock(&ctx.mu)

	fn(arg, 0, active, &ctx.lanes[0])

	sync.mutex_lock(&ctx.mu)
	for ctx.done_workers < ctx.max_threads - 1 {
		sync.cond_wait(&ctx.cv_done, &ctx.mu)
	}
	sync.mutex_unlock(&ctx.mu)
}
