// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 José Ignacio Aragón
//
// Static dictionary trainer and portable .axzdict serializer (wire-identical to C).

package axz

import "core:mem"

DICT_MAGIC   :: u32(0x445A5841) // "AXZD"
DICT_VERSION :: u32(1)

Dict_File_Header :: struct {
	magic:        u32,
	version:      u32,
	id:           u64,
	dict_len:     u32,
	anchor_count: u32,
	flags:        u32,
	checksum:     u32,
}
#assert(size_of(Dict_File_Header) == 32)

build_static_lut_maps :: proc(lut: ^Static_LUT) {
	for s in 0 ..< 256 {
		lut.encode_map4[s] = 15
		lut.encode_map5[s] = 31
		lut.encode_map6[s] = 63
	}
	for k in 0 ..< 15 { lut.encode_map4[lut.decode_lut[k]] = u8(k) }
	for k in 0 ..< 31 { lut.encode_map5[lut.decode_lut[k]] = u8(k) }
	for k in 0 ..< 63 { lut.encode_map6[lut.decode_lut[k]] = u8(k) }
}

@(private = "file")
Dict_Cand :: struct {
	hash:       u64,
	sample_idx: u32,
	offset:     u32,
	count:      u32,
}

dict_train :: proc(samples: [][]u8, target_size: u32 = STATIC_DICT_SIZE, allocator := context.temp_allocator) -> (dict: Dict, st: Status) {
	if len(samples) == 0 {
		return {}, .Invalid_Arg
	}
	tgt := clamp(target_size, u32(256), u32(STATIC_DICT_SIZE))

	freqs: [256]u64
	total_sampled := 0
	for s in samples {
		if len(s) == 0 { continue }
		lim := min(len(s), 65536)
		for i in 0 ..< lim { freqs[s[i]] += 1 }
		total_sampled += lim
	}
	if total_sampled == 0 {
		return {}, .Invalid_Arg
	}

	TAB_SIZE :: 16384
	SEG_LEN  :: 32
	tab, err := make([]Dict_Cand, TAB_SIZE, allocator)
	if err != nil {
		return {}, .OOM
	}
	defer delete(tab, allocator)

	for s, si in samples {
		if len(s) < SEG_LEN { continue }
		lim := min(len(s), 65536)
		step := 4 if lim > 4096 else 2
		for pos := 0; pos + SEG_LEN <= lim; pos += step {
			h := checksum64(s[pos:pos + SEG_LEN])
			if h == 0 { h = 1 }
			slot := u32(h & (TAB_SIZE - 1))
			for probe: u32 = 0; probe < 16; probe += 1 {
				idx := (slot + probe) & (TAB_SIZE - 1)
				if tab[idx].hash == 0 {
					tab[idx] = {hash = h, sample_idx = u32(si), offset = u32(pos), count = 1}
					break
				}
				if tab[idx].hash == h {
					tab[idx].count += 1
					break
				}
			}
		}
	}

	out_pos: u32 = 0
	for out_pos + SEG_LEN <= tgt {
		best := -1
		best_c: u32 = 1
		for i in 0 ..< TAB_SIZE {
			if tab[i].count > best_c {
				best_c = tab[i].count
				best = i
			}
		}
		if best < 0 { break }
		c := tab[best]
		seg := samples[c.sample_idx][c.offset:c.offset + SEG_LEN]
		mem.copy(&dict.data[out_pos], raw_data(seg), SEG_LEN)
		out_pos += SEG_LEN
		tab[best].count = 0
	}

	for s in samples {
		if out_pos >= tgt { break }
		if len(s) == 0 { continue }
		take := min(int(tgt - out_pos), len(s))
		mem.copy(&dict.data[out_pos], raw_data(s), take)
		out_pos += u32(take)
	}
	dict.len = out_pos

	used: [256]bool
	for k in 0 ..< 63 {
		best_s := 0
		best_c: u64 = 0
		for s in 0 ..< 256 {
			if !used[s] && freqs[s] > best_c {
				best_c = freqs[s]
				best_s = s
			}
		}
		used[best_s] = true
		dict.lut.decode_lut[k] = u8(best_s)
	}
	dict.lut.decode_lut[63] = 0
	build_static_lut_maps(&dict.lut)
	dict.has_lut = true

	a_cnt: u32 = 0
	if dict.len >= 8 {
		lim := dict.len - 8
		step := max(u32(2), (lim / STATIC_DICT_ANCHORS) + 1)
		for pos: u32 = 0; pos < lim && a_cnt < STATIC_DICT_ANCHORS; pos += step {
			bucket, tag := peak_hash6_tag(load_u64(&dict.data[pos]))
			dict.anchors[a_cnt] = {bucket = u16(bucket), pos = u16(pos), tag = u8(tag)}
			a_cnt += 1
		}
	}
	dict.anchor_count = a_cnt

	id := checksum64(dict.data[:dict.len]) ~ (checksum64(dict.lut.decode_lut[:]) * 0x9E37_79B9_7F4A_7C15)
	dict.id = 1 if id == 0 else id
	return dict, .Ok
}

dict_serialize_bound :: proc(dict: ^Dict) -> int {
	if dict == nil { return 0 }
	dlen := min(dict.len, u32(STATIC_DICT_SIZE))
	acnt := min(dict.anchor_count, u32(STATIC_DICT_ANCHORS))
	return size_of(Dict_File_Header) + int(dlen) + int(acnt) * size_of(Dict_Anchor) + (64 if dict.has_lut else 0)
}

dict_serialize :: proc(dict: ^Dict, dst: []u8) -> (n: int, st: Status) {
	if dict == nil || dict.len == 0 || dict.len > STATIC_DICT_SIZE || dict.anchor_count > STATIC_DICT_ANCHORS {
		return 0, .Invalid_Arg
	}
	need := dict_serialize_bound(dict)
	if len(dst) < need {
		return 0, .Dst_Too_Small
	}
	p := raw_data(dst)
	hdr := Dict_File_Header {
		magic        = DICT_MAGIC,
		version      = DICT_VERSION,
		id           = dict.id,
		dict_len     = dict.len,
		anchor_count = dict.anchor_count,
		flags        = 1 if dict.has_lut else 0,
		checksum     = 0,
	}
	mem.copy(p, &hdr, size_of(hdr))
	off := size_of(hdr)
	mem.copy(p[off:], &dict.data[0], int(dict.len))
	off += int(dict.len)
	if dict.anchor_count > 0 {
		abytes := int(dict.anchor_count) * size_of(Dict_Anchor)
		mem.copy(p[off:], &dict.anchors[0], abytes)
		off += abytes
	}
	if dict.has_lut {
		mem.copy(p[off:], &dict.lut.decode_lut[0], 64)
		off += 64
	}
	crc := checksum32(dst[:off])
	store_u32(p[28:], crc)
	return off, .Ok
}

dict_deserialize :: proc(src: []u8, out_dict: ^Dict, allocator := context.temp_allocator) -> Status {
	if out_dict == nil || len(src) < size_of(Dict_File_Header) {
		return .Corrupt
	}
	hdr: Dict_File_Header
	mem.copy(&hdr, raw_data(src), size_of(hdr))
	if hdr.magic != DICT_MAGIC || hdr.version != DICT_VERSION {
		return .Corrupt
	}
	if hdr.dict_len == 0 || hdr.dict_len > STATIC_DICT_SIZE || hdr.anchor_count > STATIC_DICT_ANCHORS {
		return .Corrupt
	}
	has_lut := (hdr.flags & 1) != 0
	expected := size_of(hdr) + int(hdr.dict_len) + int(hdr.anchor_count) * size_of(Dict_Anchor) + (64 if has_lut else 0)
	if len(src) != expected {
		return .Corrupt
	}

	tmp, err := make([]u8, expected, allocator)
	if err != nil {
		return .OOM
	}
	defer delete(tmp, allocator)
	mem.copy(raw_data(tmp), raw_data(src), expected)
	store_u32(raw_data(tmp)[28:], 0)
	if checksum32(tmp) != hdr.checksum {
		return .Checksum
	}

	out_dict^ = {}
	out_dict.id = hdr.id
	out_dict.len = hdr.dict_len
	out_dict.anchor_count = hdr.anchor_count
	out_dict.has_lut = has_lut

	p := raw_data(src)
	off := size_of(hdr)
	mem.copy(&out_dict.data[0], p[off:], int(hdr.dict_len))
	off += int(hdr.dict_len)
	if hdr.anchor_count > 0 {
		abytes := int(hdr.anchor_count) * size_of(Dict_Anchor)
		mem.copy(&out_dict.anchors[0], p[off:], abytes)
		off += abytes
		for i: u32 = 0; i < hdr.anchor_count; i += 1 {
			if u32(out_dict.anchors[i].bucket) >= PEAK_HASH_SIZE || out_dict.anchors[i].pos >= u16(hdr.dict_len) {
				return .Corrupt
			}
		}
	}
	if has_lut {
		mem.copy(&out_dict.lut.decode_lut[0], p[off:], 64)
		build_static_lut_maps(&out_dict.lut)
	}
	return .Ok
}
