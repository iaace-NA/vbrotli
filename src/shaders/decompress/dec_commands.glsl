// GPU RFC 7932 decoder (Milestone 1): meta-block body (block switches, literals, distances,
// static-dictionary words, back-references). Line-by-line port of the "Meta-block body" section
// of src/refdec/brotli_refdec.cpp. Requires dec_globals.glsl, dec_huffman.glsl and
// dec_metablock.glsl.

#ifndef VBR_DEC_COMMANDS_GLSL
#define VBR_DEC_COMMANDS_GLSL

// libbrotli DecodeBlockTypeAndLength for category t (0 = L, 1 = I, 2 = D).
void decode_block_switch(uint t) {
  uint max_block_type = s.num_block_types[t];
  if (max_block_type <= 1u) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_BLOCK_SWITCH);
    return;
  }
  uint block_type = read_symbol(VBR_SCR_OFF_BTYPE_TREES + t * VBR_REFDEC_BTYPE_TREE_WORDS);
  if (s.status != VBR_DEC_OK) return;
  uint len = read_block_length(VBR_SCR_OFF_BLEN_TREES + t * VBR_REFDEC_BLEN_TREE_WORDS);
  if (s.status != VBR_DEC_OK) return;
  s.block_length[t] = len;
  if (block_type == 1u) {
    block_type = s.block_type_rb[2u * t + 1u] + 1u;
  } else if (block_type == 0u) {
    block_type = s.block_type_rb[2u * t];
  } else {
    block_type -= 2u;
  }
  if (block_type >= max_block_type) block_type -= max_block_type;
  s.block_type_rb[2u * t] = s.block_type_rb[2u * t + 1u];
  s.block_type_rb[2u * t + 1u] = block_type;
}

// Decodes the remaining g_lit_rem literals of the current command (count <= mb_remaining <=
// out_capacity - total, checked by the caller). Resumable: every iteration starts with the
// dispatch work-budget check (g_suspend, see dec_driver.glsl), before anything is consumed.
//
// M1 mode: p1 / p2 are re-read from out[] on (re-)entry, exactly as the refdec does once per call
// (out[] holds every byte produced so far), and literals go to out[].
// Token mode: literals go to LiteralBuf (lit_push), p1 / p2 come from g_p1 / g_p2. When the
// context of the next literal needs a byte that is still unknown (it was produced by a
// back-reference), the loop stops BEFORE reading that literal's symbol (after its block switch, if
// any, which leaves block_length[0] >= 1 so it is not redone) and requests a chase (g_chase);
// parse_tokens.comp resolves the bytes with the whole subgroup and the loop resumes here. Trivial
// context maps never need p1 / p2 (no chase), and the LSB6 / MSB6 modes (0 / 1) never need p2:
// their p2 half of context_lut is all zero.
void decode_literals() {
#ifndef VBR_DEC_TOKENS
  uint p1 = s.total >= 1u ? ctx_byte(s.total - 1u) : 0u;
  uint p2 = s.total >= 2u ? ctx_byte(s.total - 2u) : 0u;
#endif
  while (g_lit_rem != 0u) {
    if (g_budget == 0u) {
      g_suspend = 1u;
      return;
    }
    if (s.block_length[0] == 0u) {
      decode_block_switch(0u);
      if (s.status != VBR_DEC_OK) return;
      prepare_literal_decoding();
    }
    uint tree = s.lit_tree;
    if (s.lit_trivial == 0u) {
#ifdef VBR_DEC_TOKENS
      uint need = (s.lit_lut_off >> 9) >= 2u ? 3u : 1u;
      uint missing = need & ~g_pok;
      if (missing != 0u) {
        g_chase = missing;
        return;
      }
      uint p1 = g_p1;
      uint p2 = (need & 2u) != 0u ? g_p2 : 0u;
#endif
      uint context = lds_context(s.lit_lut_off, p1, p2);
      tree = lit_tree_of_context(context);
    }
    uint literal = read_symbol(tree);
    if (s.status != VBR_DEC_OK) return;
#ifdef VBR_DEC_TOKENS
    lit_push(literal);
#else
    out_set(s.total, literal);
    p2 = p1;
    p1 = literal;
#endif
    s.total += 1u;
    s.block_length[0] -= 1u;
    g_lit_rem -= 1u;
    g_budget -= 1u;
  }
}

// libbrotli TakeDistanceFromRingBuffer for distance codes 0..15 (RFC 7932 section 4).
void take_distance_from_ring_buffer(uint code) {
  if (code <= 3u) {
    s.dist_context = 1u >> code;
    s.distance = s.dist_rb[(s.dist_rb_idx + 3u - code) & 3u];
    s.dist_rb_idx -= s.dist_context;
  } else {
    uint index_delta = 3u;
    uint base = code - 10u;
    if (code < 10u) {
      base = code - 4u;
    } else {
      index_delta = 2u;
    }
    int delta = int((0x605142u >> (4u * base)) & 0xFu) - 3;
    int d = int(s.dist_rb[(s.dist_rb_idx + index_delta) & 3u]) + delta;
    s.distance = d <= 0 ? VBR_REFDEC_INVALID_DISTANCE : uint(d);
  }
}

// libbrotli ReadDistanceInternal: distance tree of the current block type and context.
void read_distance() {
  uint tree = scr(VBR_SCR_OFF_HTREE_DIST + scr(s.dist_cmap_off + s.dist_context));
  uint code = read_symbol(tree);
  if (s.status != VBR_DEC_OK) return;
  s.block_length[2] -= 1u;
  s.dist_context = 0u;
  if (code < 16u) {
    take_distance_from_ring_buffer(code);
  } else if (code < 16u + s.ndirect) {
    s.distance = code - 15u;  // direct distance codes 1..NDIRECT
  } else {
    uint dcode = code - s.ndirect - 16u;
    uint postfix = dcode & ((1u << s.npostfix) - 1u);
    uint hcode = dcode >> s.npostfix;
    uint ndistbits = 1u + (hcode >> 1);  // 1..24
    uint offs = ((2u + (hcode & 1u)) << ndistbits) - 4u;
    uint extra = br_read(ndistbits);
    s.distance = ((offs + extra) << s.npostfix) + postfix + s.ndirect + 1u;
  }
}

// Static dictionary reference (RFC 7932 section 8; mirrors static_dict.glsl).
void copy_dictionary_word(uint max_distance) {
  if (s.distance > VBR_REFDEC_MAX_ALLOWED_DISTANCE) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_DISTANCE);
    return;
  }
  uint word_len = s.copy_length;
  if (word_len < uint(VBR_DICT_MIN_LEN) || word_len > uint(VBR_DICT_MAX_LEN)) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_DICTIONARY);
    return;
  }
  uint shift = g_dlut.lut.size_bits_by_length[word_len];
  if (shift == 0u) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_DICTIONARY);
    return;
  }
  uint address = s.distance - max_distance - 1u;
  uint word_idx = address & ((1u << shift) - 1u);
  uint transform_idx = address >> shift;
  s.dist_rb_idx += s.dist_context;  // compensate the code-0 pre-decrement (no push)
  if (transform_idx >= uint(VBR_NUM_TRANSFORMS)) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_TRANSFORM);
    return;
  }
  uint word = g_dlut.lut.offsets_by_length[word_len] + word_idx * word_len;
  uint te_prefix_off = uint(g_tr.e[transform_idx].prefix_off);
  uint te_prefix_len = uint(g_tr.e[transform_idx].prefix_len);
  uint te_op = uint(g_tr.e[transform_idx].op);
  uint te_suffix_off = uint(g_tr.e[transform_idx].suffix_off);
  uint te_suffix_len = uint(g_tr.e[transform_idx].suffix_len);

  int len = int(word_len);
  uint op = te_op;
  if (op <= 9u) {
    len -= int(op);  // identity / OMIT_LAST_1..9 (len may become <= 0)
  } else if (op >= 12u && op <= 20u) {
    uint skip = op - 11u;  // OMIT_FIRST_1..9
    word += skip;
    len -= int(skip);
  }
  uint wlen = len > 0 ? uint(len) : 0u;
  // The refdec builds prefix + word + suffix in a zero-filled local buffer and then checks the
  // length; the GPU computes the same length first and transforms directly in out[] (a 64-entry
  // dynamically indexed register array is very expensive on GPUs). Identical output: see the
  // uppercase note below.
  uint n = te_prefix_len + wlen + te_suffix_len;

  if (n == 0u && s.distance <= 120u) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_TRANSFORM);
    return;
  }
  if (n > s.mb_remaining) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH);
    return;
  }
  uint o = s.total;
  for (uint k = 0u; k < te_prefix_len; ++k) out_set(o + k, uint(g_aff.b[te_prefix_off + k]));
  uint wbeg = o + te_prefix_len;
  uint wend = wbeg + wlen;
  for (uint i = 0u; i < wlen; ++i) out_set(wbeg + i, uint(g_dict.b[word + i]));
  if (op == 10u || op == 11u) {
    // UPPERCASE_FIRST / UPPERCASE_ALL (libbrotli ToUpperCase over UTF-8-ish bytes). Every byte
    // READ lies inside the word; an XOR of a rune's 2nd / 3rd byte may fall past the word end:
    // in the refdec that byte is overwritten by the suffix or lies beyond the returned length,
    // so it is simply skipped here.
    uint p = wbeg;
    int remaining = op == 10u ? 1 : len;
    while (remaining > 0) {
      uint ch = out_at(p);
      int stp = 1;
      if (ch < 0xC0u) {
        if (ch >= 0x61u && ch <= 0x7Au) out_set(p, ch ^ 32u);
      } else if (ch < 0xE0u) {
        if (p + 1u < wend) out_set(p + 1u, out_at(p + 1u) ^ 32u);
        stp = 2;
      } else {
        if (p + 2u < wend) out_set(p + 2u, out_at(p + 2u) ^ 5u);
        stp = 3;
      }
      p += uint(stp);
      remaining -= stp;
    }
  }
  for (uint k = 0u; k < te_suffix_len; ++k) out_set(wend + k, uint(g_aff.b[te_suffix_off + k]));
#ifdef VBR_DEC_TOKENS
  // The word stays in out[] (Pass 2 rewrites the same bytes from the static tables): chases read
  // dictionary bytes there. One token (pending literals + word); an empty word emits nothing.
  if (n != 0u) {
    tok_emit(n, 0x80000000u | (transform_idx << 24) | (word_len << 16) | word_idx);
    uint last = out_at(o + n - 1u);
    if (n >= 2u) {
      g_p2 = out_at(o + n - 2u);
      g_pok = 3u;
    } else {
      g_p2 = g_p1;
      g_pok = ((g_pok & 1u) << 1) | 1u;
    }
    g_p1 = last;
  }
#endif
  s.total += n;
  s.mb_remaining -= n;
}

#ifndef VBR_DEC_TOKENS
// LZ77 back-reference: distance <= min(total, window - 16). The byte copy is deferred to the
// whole subgroup (DEC_PEND_BACKREF); the state is updated exactly as in the refdec. (Measured:
// even 2..16-byte copies are faster as one cooperative round than as serial loads on the leader.)
void copy_back_reference() {
  uint len = s.copy_length;
  if (len > s.mb_remaining) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH);
    return;
  }
  s.dist_rb[s.dist_rb_idx & 3u] = s.distance;
  s.dist_rb_idx += 1u;
  s.mb_remaining -= len;
  uint src = s.total - s.distance;
  g_pend_kind = DEC_PEND_BACKREF;
  g_pend_dst = s.total;
  g_pend_src = src;
  g_pend_len = len;
  g_pend_dist = s.distance;
  s.total += len;
  g_budget -= min(g_budget, 8u + (len >> 6));
}
#else   // VBR_DEC_TOKENS
// Token mode: the back-reference becomes token(s) {pending literals, len, distance}; nothing is
// copied. Lengths > 65535 are split into several tokens with the same distance (each piece's
// distance still reaches only bytes produced before it). Both context bytes become unknown.
void copy_back_reference() {
  uint len = s.copy_length;
  if (len > s.mb_remaining) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH);
    return;
  }
  s.dist_rb[s.dist_rb_idx & 3u] = s.distance;
  s.dist_rb_idx += 1u;
  s.mb_remaining -= len;
  uint rem = len;
  while (rem != 0u) {  // len >= 2 (insert&copy lengths start at 2)
    uint piece = min(rem, 65535u);
    tok_emit(piece, s.distance);
    rem -= piece;
  }
  g_pok = 0u;
  s.total += len;
  g_budget -= min(g_budget, 8u + (len >> 6));
}
#endif  // VBR_DEC_TOKENS

// libbrotli ProcessCommandsInternal: insert&copy commands until MLEN bytes are produced.
// Resumable (all loop state is in `s`, g_cmd_stage and g_lit_rem): returns
//   - after every back-reference in M1 mode (g_pend_len != 0) so the subgroup performs the copy,
//   - inside the literal loop in token mode when a chase is needed (g_chase != 0),
//   - at a command boundary or inside the literal loop when the dispatch work budget is used up
//     (g_suspend != 0; the state is then saved and the job continues in the next dispatch);
// calling it again continues exactly where it stopped. Same reads / checks / order as the refdec.
void process_commands() {
  for (;;) {
    if (s.status != VBR_DEC_OK) return;
    if (g_cmd_stage == DEC_CMD_READ) {
      if (s.mb_remaining == 0u) return;
      if (g_budget == 0u) {
        g_suspend = 1u;
        return;
      }
      if (s.block_length[1] == 0u) {
        decode_block_switch(1u);
        if (s.status != VBR_DEC_OK) return;
        s.cmd_tree = scr(VBR_SCR_OFF_HTREE_CMD + s.block_type_rb[3]);
      }
      uint cmd_code = read_symbol(s.cmd_tree);
      if (s.status != VBR_DEC_OK) return;
      uint cmd_insert_extra = uint(g_pre.lut.cmd[cmd_code].insert_extra);
      uint cmd_copy_extra = uint(g_pre.lut.cmd[cmd_code].copy_extra);
      uint cmd_dist_code = uint(g_pre.lut.cmd[cmd_code].dist_code);
      uint cmd_context = uint(g_pre.lut.cmd[cmd_code].context);
      uint cmd_insert_off = uint(g_pre.lut.cmd[cmd_code].insert_off);
      uint cmd_copy_off = uint(g_pre.lut.cmd[cmd_code].copy_off);
      uint insert_len = cmd_insert_off + br_read(cmd_insert_extra);
      s.copy_length = cmd_copy_off + br_read(cmd_copy_extra);
      if (s.status != VBR_DEC_OK) return;
      s.dist_context = cmd_context;
      s.block_length[1] -= 1u;
      g_budget -= min(g_budget, 2u);
      // Bit 2 of g_cmd_stage carries "explicit distance code" across a yield in the literals.
      uint dist_flag = cmd_dist_code == 0u ? 0u : 4u;
      g_cmd_stage = DEC_CMD_COPY | dist_flag;
      if (insert_len != 0u) {
        if (insert_len > s.mb_remaining) {
          fail_format(VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH);
          return;
        }
        s.mb_remaining -= insert_len;
        g_lit_rem = insert_len;
        g_cmd_stage = DEC_CMD_LITS | dist_flag;
      }
    }
    if ((g_cmd_stage & 3u) == DEC_CMD_LITS) {
      decode_literals();
      if (s.status != VBR_DEC_OK) return;
      if (g_lit_rem != 0u) return;  // yield (chase / budget), resumed in the literal loop
      if (s.mb_remaining == 0u) {   // the meta-block ends after the literals
        g_cmd_stage = DEC_CMD_READ;
        return;
      }
      g_cmd_stage = DEC_CMD_COPY | (g_cmd_stage & 4u);
    }
    // DEC_CMD_COPY
    bool explicit_dist = (g_cmd_stage & 4u) != 0u;
    g_cmd_stage = DEC_CMD_READ;
    if (!explicit_dist) {
      // Implicit distance code 0: reuse the last distance without pushing it.
      s.dist_context = 1u;
      s.dist_rb_idx -= 1u;
      s.distance = s.dist_rb[s.dist_rb_idx & 3u];
    } else {
      if (s.block_length[2] == 0u) {
        decode_block_switch(2u);
        if (s.status != VBR_DEC_OK) return;
        s.dist_cmap_off = VBR_SCR_OFF_DIST_CMAP + (s.block_type_rb[5] << 2);
      }
      read_distance();
      if (s.status != VBR_DEC_OK) return;
    }

    uint max_distance = s.total < s.max_backward_distance ? s.total : s.max_backward_distance;
    if (s.distance > max_distance) {
      copy_dictionary_word(max_distance);
    } else {
      // Block jobs (Tier 1): the bytes before g_out_start belong to another job. Never true for
      // whole streams (g_out_start == 0, distance <= max_distance <= total).
      if (s.distance > s.total - g_out_start) {
        fail_format(VBR_DEC_DETAIL_BLOCK_REF);
        return;
      }
      copy_back_reference();
#ifndef VBR_DEC_TOKENS
      if (g_pend_len != 0u) return;  // yield: the subgroup performs the copy
#endif
    }
  }
}

#endif  // VBR_DEC_COMMANDS_GLSL
