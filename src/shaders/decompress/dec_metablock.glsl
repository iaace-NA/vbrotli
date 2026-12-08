// GPU RFC 7932 decoder (Milestone 1): stream / meta-block headers and the compressed meta-block
// header (context maps, tree groups). Line-by-line port of the "Stream and meta-block headers"
// and "Compressed meta-block header" sections of src/refdec/brotli_refdec.cpp.
// Requires dec_globals.glsl and dec_huffman.glsl.

#ifndef VBR_DEC_METABLOCK_GLSL
#define VBR_DEC_METABLOCK_GLSL

// libbrotli DecodeWindowBits with large windows disabled.
void decode_window_bits() {
  if (br_read(1u) == 0u) {
    s.window_bits = 16u;
    return;
  }
  uint n = br_read(3u);
  if (n != 0u) {
    s.window_bits = 17u + n;
    return;
  }
  n = br_read(3u);
  if (n == 1u) {  // 0x11: large-window escape
    fail_format(VBR_REFDEC_DETAIL_FORMAT_WINDOW_BITS);
    return;
  }
  s.window_bits = n != 0u ? 8u + n : 17u;
}

// libbrotli BrotliDecoderStateMetablockBegin.
void metablock_begin() {
  s.mb_remaining = 0u;
  for (uint t = 0u; t < 3u; ++t) {
    s.block_length[t] = VBR_REFDEC_BLOCK_SIZE_CAP;
    s.num_block_types[t] = 1u;
    s.block_type_rb[2u * t] = 1u;
    s.block_type_rb[2u * t + 1u] = 0u;
  }
}

// libbrotli DecodeMetaBlockLength: ISLAST, ISLASTEMPTY, MNIBBLES, MLEN - 1 or the metadata
// MSKIPBYTES / MSKIPLEN - 1, ISUNCOMPRESSED.
void decode_metablock_header() {
  s.is_last = br_read(1u);
  s.mb_remaining = 0u;
  s.is_uncompressed = 0u;
  s.is_metadata = 0u;
  if (s.is_last != 0u) {
    if (br_read(1u) != 0u) return;  // ISLASTEMPTY
  }
  uint mnibbles = br_read(2u) + 4u;
  if (s.status != VBR_DEC_OK) return;
  if (mnibbles == 7u) {
    // Metadata block: reserved bit, MSKIPBYTES, MSKIPLEN - 1.
    s.is_metadata = 1u;
    if (br_read(1u) != 0u) {
      fail_format(VBR_REFDEC_DETAIL_FORMAT_RESERVED);
      return;
    }
    uint nbytes = br_read(2u);
    if (nbytes == 0u) return;  // empty metadata block
    uint len = 0u;
    for (uint i = 0u; i < nbytes; ++i) {
      uint b = br_read(8u);
      if (s.status != VBR_DEC_OK) return;
      if (i + 1u == nbytes && nbytes > 1u && b == 0u) {
        fail_format(VBR_REFDEC_DETAIL_FORMAT_EXUBERANT_META_NIBBLE);
        return;
      }
      len |= b << (i * 8u);
    }
    s.mb_remaining = len + 1u;
    return;
  }
  uint len = 0u;
  for (uint i = 0u; i < mnibbles; ++i) {
    uint nib = br_read(4u);
    if (s.status != VBR_DEC_OK) return;
    if (i + 1u == mnibbles && mnibbles > 4u && nib == 0u) {
      fail_format(VBR_REFDEC_DETAIL_FORMAT_EXUBERANT_NIBBLE);
      return;
    }
    len |= nib << (i * 4u);
  }
  if (s.is_last == 0u) s.is_uncompressed = br_read(1u);
  s.mb_remaining = len + 1u;
}

// libbrotli SkipMetadataBlock (the reader is byte aligned).
void skip_metadata_block() {
  while (s.mb_remaining > 0u && s.br_bits >= 8u) {
    br_drop(8u);
    s.mb_remaining -= 1u;
  }
  if (s.mb_remaining > s.in_size - s.br_next) {
    s.br_next = s.in_size;
    fail_truncated();
    return;
  }
  s.br_next += s.mb_remaining;
  s.mb_remaining = 0u;
}

// libbrotli CopyUncompressedBlockToOutput (the reader is byte aligned; capacity was checked).
// The bulk copy from the input is deferred to the whole subgroup (DEC_PEND_INPUT); the state is
// updated exactly as the refdec's inline copy does.
// Token mode: the bytes are literals (LiteralBuf, literal-only tokens) instead of out[] bytes.
void copy_uncompressed_block() {
  while (s.mb_remaining > 0u && s.br_bits >= 8u) {
#ifdef VBR_DEC_TOKENS
    lit_push(uint(s.br_val & uint64_t(0xFFu)));
#else
    out_set(s.total, uint(s.br_val & uint64_t(0xFFu)));
#endif
    s.total += 1u;
    br_drop(8u);
    s.mb_remaining -= 1u;
  }
  uint n = s.mb_remaining;
  uint avail = s.in_size - s.br_next;
  if (n > avail) n = avail;
  if (n != 0u) {
    g_pend_kind = DEC_PEND_INPUT;
#ifdef VBR_DEC_TOKENS
    g_pend_dst = g_lit_base + g_nlit;  // global LiteralBuf offset
    if (n >= 2u) {
      g_p2 = in_byte(s.br_next + n - 2u);
      g_pok = 3u;
    } else {
      g_p2 = g_p1;
      g_pok = ((g_pok & 1u) << 1) | 1u;
    }
    g_p1 = in_byte(s.br_next + n - 1u);
    lit_advance(n);
#else
    g_pend_dst = s.total;
#endif
    g_pend_src = s.br_next;
    g_pend_len = n;
    g_pend_dist = 0u;
  }
  g_budget -= min(g_budget, n >> 6);
  s.total += n;
  s.br_next += n;
  s.mb_remaining -= n;
  if (s.mb_remaining != 0u) fail_truncated();
}

// ================================================================================================
// Compressed meta-block header
// ================================================================================================

// libbrotli InverseMoveToFrontTransform over scratch[map, map + size).
void inverse_move_to_front(uint map, uint size) {
  for (uint k = 0u; k < 256u; ++k) scr_set(VBR_SCR_OFF_MTF + k, k);
  for (uint i = 0u; i < size; ++i) {
    uint index = scr(map + i);  // < 256
    uint value = scr(VBR_SCR_OFF_MTF + index);
    scr_set(map + i, value);
    for (uint k = index; k > 0u; --k) {
      scr_set(VBR_SCR_OFF_MTF + k, scr(VBR_SCR_OFF_MTF + k - 1u));
    }
    scr_set(VBR_SCR_OFF_MTF, value);
  }
}

// libbrotli DecodeContextMap: fills scratch[map, map + size) and returns NTREES.
uint decode_context_map(uint map, uint size) {
  g_budget -= min(g_budget, size >> 1);  // dispatch work budget (dec_driver.glsl)
  uint num_trees = decode_var_len_uint8() + 1u;
  if (s.status != VBR_DEC_OK) return 0u;
  if (num_trees <= 1u) {
    for (uint i = 0u; i < size; ++i) scr_set(map + i, 0u);
    return num_trees;
  }
  // RLEMAX: libbrotli peeks 5 bits even when only 1 is used.
  if (s.br_bits < 5u) br_fill();
  if (s.br_bits < 5u) {
    fail_truncated();
    return 0u;
  }
  uint max_run_length_prefix = 0u;
  uint bits = br_peek(5u);
  if ((bits & 1u) != 0u) {
    max_run_length_prefix = (bits >> 1) + 1u;
    br_drop(5u);
  } else {
    br_drop(1u);
  }
  uint alphabet_size = num_trees + max_run_length_prefix;
  read_huffman_code(alphabet_size, alphabet_size, VBR_SCR_OFF_CMAP_TREE,
                    VBR_SCR_OFF_CMAP_TREE + VBR_SCR_WORDS_CMAP_TREE);
  if (s.status != VBR_DEC_OK) return 0u;
  uint i = 0u;
  while (i < size) {  // every iteration writes >= 1 entry
    uint code = read_symbol(VBR_SCR_OFF_CMAP_TREE);
    if (s.status != VBR_DEC_OK) return 0u;
    if (code == 0u) {
      scr_set(map + i, 0u);
      i += 1u;
    } else if (code > max_run_length_prefix) {
      scr_set(map + i, code - max_run_length_prefix);
      i += 1u;
    } else {
      // Run of (1 << code) + extra zeros.
      uint reps = (1u << code) + br_read(code);
      if (s.status != VBR_DEC_OK) return 0u;
      if (i + reps > size) {
        fail_format(VBR_REFDEC_DETAIL_FORMAT_CONTEXT_MAP_REPEAT);
        return 0u;
      }
      for (uint k = 0u; k < reps; ++k) scr_set(map + i + k, 0u);
      i += reps;
    }
  }
  if (br_read(1u) != 0u) {  // IMTF
    inverse_move_to_front(map, size);
  }
  return num_trees;
}

// libbrotli HuffmanTreeGroupDecode: num_trees codes packed into scratch [codes, codes_end);
// the root offset of tree i goes to scratch[roots + i].
void decode_tree_group(uint alphabet_size, uint num_trees, uint roots, uint codes,
                       uint codes_end) {
  uint next = codes;
  for (uint i = 0u; i < num_trees; ++i) {
    uint size = read_huffman_code(alphabet_size, alphabet_size, next, codes_end);
    if (s.status != VBR_DEC_OK) return;
    scr_set(roots + i, next);
    next += size;
  }
}

// libbrotli DetectTrivialLiteralBlockTypes.
void detect_trivial_literal_block_types() {
  for (uint i = 0u; i < 8u; ++i) scr_set(VBR_SCR_OFF_TRIVIAL_LIT + i, 0u);
  for (uint bt = 0u; bt < s.num_block_types[0]; ++bt) {
    uint slice = VBR_SCR_OFF_LIT_CMAP + (bt << 6);
    uint first = scr(slice);
    uint diff = 0u;
    for (uint k = 0u; k < 64u; ++k) diff |= scr(slice + k) ^ first;
    if (diff == 0u) {
      scr_set(VBR_SCR_OFF_TRIVIAL_LIT + (bt >> 5),
              scr(VBR_SCR_OFF_TRIVIAL_LIT + (bt >> 5)) | (1u << (bt & 31u)));
    }
  }
}

// libbrotli PrepareLiteralDecoding for the current literal block type.
void prepare_literal_decoding() {
  uint bt = s.block_type_rb[1];
  s.lit_cmap_off = VBR_SCR_OFF_LIT_CMAP + (bt << 6);
  s.lit_trivial = (scr(VBR_SCR_OFF_TRIVIAL_LIT + (bt >> 5)) >> (bt & 31u)) & 1u;
  s.lit_tree = scr(VBR_SCR_OFF_HTREE_LIT + scr(s.lit_cmap_off));
  s.lit_lut_off = (scr(VBR_SCR_OFF_CONTEXT_MODES + bt) & 3u) << 9;
  // New block type / meta-block: invalidate the shared tree-root cache (dec_globals.glsl).
  g_root_gen = (g_root_gen + 1u) & 0xFFFu;
  if (g_root_gen == 0u) {
    for (uint k = 0u; k < 64u; ++k) s_lit_root[k] = 0u;
    g_root_gen = 1u;
  }
}

// Tree root of the current literal block type for context id `context` (refdec:
// scratch[HTREE_LIT + scratch[lit_cmap_off + context]]), through the shared-memory cache.
uint lit_tree_of_context(uint context) {
  uint e = s_lit_root[context];
  if ((e >> 20) == g_root_gen) return e & 0xFFFFFu;
  uint tree = scr(VBR_SCR_OFF_HTREE_LIT + scr(s.lit_cmap_off + context));
  s_lit_root[context] = (g_root_gen << 20) | tree;
  return tree;
}

// Everything between MLEN / ISUNCOMPRESSED and the first command (RFC 7932 section 9.2).
// Same reads in the same order as the refdec; the repeated calls of the big prefix-code readers
// are folded into [[dont_unroll]] loops so the GPU compiler (which inlines every function)
// instantiates read_huffman_code three times instead of eleven.
void decode_compressed_header() {
  [[dont_unroll]] for (uint t = 0u; t < 3u; ++t) {
    uint n = decode_var_len_uint8() + 1u;  // NBLTYPES
    if (s.status != VBR_DEC_OK) return;
    s.num_block_types[t] = n;
    if (n < 2u) continue;
    uint type_tree = VBR_SCR_OFF_BTYPE_TREES + t * VBR_REFDEC_BTYPE_TREE_WORDS;
    uint len_tree = VBR_SCR_OFF_BLEN_TREES + t * VBR_REFDEC_BLEN_TREE_WORDS;
    // j = 0: block type code (n + 2 symbols), j = 1: block length code (26 symbols).
    [[dont_unroll]] for (uint j = 0u; j < 2u; ++j) {
      uint alphabet = j == 0u ? n + 2u : 26u;
      uint root = j == 0u ? type_tree : len_tree;
      uint words = j == 0u ? VBR_REFDEC_BTYPE_TREE_WORDS : VBR_REFDEC_BLEN_TREE_WORDS;
      read_huffman_code(alphabet, alphabet, root, root + words);
      if (s.status != VBR_DEC_OK) return;
    }
    s.block_length[t] = read_block_length(len_tree);
    if (s.status != VBR_DEC_OK) return;
  }

  uint bits = br_read(6u);
  s.npostfix = bits & 3u;
  s.ndirect = (bits >> 2) << s.npostfix;
  for (uint bt = 0u; bt < s.num_block_types[0]; ++bt) {
    scr_set(VBR_SCR_OFF_CONTEXT_MODES + bt, br_read(2u));
  }
  if (s.status != VBR_DEC_OK) return;

  // m = 0: literal context map, m = 1: distance context map. (The refdec runs
  // detect_trivial_literal_block_types and sets dist_alphabet_size between the two maps; both
  // read no bits and only feed later steps, so they follow the loop here.)
  [[dont_unroll]] for (uint m = 0u; m < 2u; ++m) {
    uint map = m == 0u ? VBR_SCR_OFF_LIT_CMAP : VBR_SCR_OFF_DIST_CMAP;
    uint size = m == 0u ? s.num_block_types[0] << 6 : s.num_block_types[2] << 2;
    uint num_trees = decode_context_map(map, size);
    if (s.status != VBR_DEC_OK) return;
    if (m == 0u) {
      s.num_lit_trees = num_trees;
    } else {
      s.num_dist_trees = num_trees;
    }
  }
  detect_trivial_literal_block_types();
  s.dist_alphabet_size = 16u + s.ndirect + (24u << (s.npostfix + 1u));

  // g = 0: literal trees, 1: insert&copy trees, 2: distance trees.
  [[dont_unroll]] for (uint g = 0u; g < 3u; ++g) {
    uint alphabet = g == 0u ? 256u : (g == 1u ? 704u : s.dist_alphabet_size);
    uint num_trees = g == 0u ? s.num_lit_trees : (g == 1u ? s.num_block_types[1] : s.num_dist_trees);
    uint roots = g == 0u ? VBR_SCR_OFF_HTREE_LIT
                         : (g == 1u ? VBR_SCR_OFF_HTREE_CMD : VBR_SCR_OFF_HTREE_DIST);
    uint codes = g == 0u ? VBR_SCR_OFF_LIT_CODES
                         : (g == 1u ? VBR_SCR_OFF_CMD_CODES : VBR_SCR_OFF_DIST_CODES);
    uint codes_end = g == 0u ? VBR_SCR_OFF_LIT_CODES + VBR_SCR_WORDS_LIT_CODES
                             : (g == 1u ? VBR_SCR_OFF_CMD_CODES + VBR_SCR_WORDS_CMD_CODES
                                        : VBR_SCR_OFF_DIST_CODES + VBR_SCR_WORDS_DIST_CODES);
    decode_tree_group(alphabet, num_trees, roots, codes, codes_end);
    if (s.status != VBR_DEC_OK) return;
  }

  // libbrotli BROTLI_STATE_BEFORE_COMPRESSED_METABLOCK_BODY.
  prepare_literal_decoding();
  s.dist_cmap_off = VBR_SCR_OFF_DIST_CMAP;
  s.cmd_tree = scr(VBR_SCR_OFF_HTREE_CMD);
}

#endif  // VBR_DEC_METABLOCK_GLSL
