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

// libbrotli InverseMoveToFrontTransform over scratch[map, map + size), done by the WHOLE subgroup
// (security audit: the refdec's serial version does up to 255 shift steps per entry, i.e. ~4.2 M
// dependent scratch accesses on one lane for a crafted 16,384-entry map, far past the dispatch time
// bound; the leader cannot be interrupted inside it). The leader requests it with DEC_PEND_IMTF
// (decode_context_map) and yields; every lane of the subgroup calls this with the same arguments.
// The 256-entry MTF list lives in shared memory; lane `rank` of `lanes` owns the K = ceil(256 /
// lanes) consecutive positions [rank * K, rank * K + K). Per entry with MTF index `index` (read
// from a staged chunk of the map in shared memory, so the loop is uniform):
//   value = mtf[index]; every lane reads the element just below its range (its new first
//   element); barrier; every lane whose range starts <= index shifts its part of [1, index] up by
//   one in place (top-down) and stores the carried element (lane 0: value) at its first position;
//   barrier. index 0 changes nothing.
// Cost per entry: <= K + 2 shared-memory reads / writes per lane and two subgroup barriers, i.e.
// O(256 / lanes) instead of O(index) global-memory steps (K = 32 / 8 / 4 for 8 / 32 / 64 lanes).
// Same values as the refdec for every map (bit-exact). The map words written by the leader are
// read by other lanes after the caller's subgroup memory barrier; the results are written by the
// rank-0 lane, which is the leader (subgroupElect = lowest active lane).
shared uint s_mtf[256];
shared uint s_mtf_idx[256];

void dec_imtf_coop(uint map, uint size, uint rank, uint lanes) {
  for (uint p = rank; p < 256u; p += lanes) s_mtf[p] = p;
  const uint K = (256u + lanes - 1u) / lanes;
  const uint lo = rank * K;
  const uint hi = min(lo + K, 256u);
  for (uint base = 0u; base < size; base += 256u) {
    const uint n = min(256u, size - base);
    for (uint j = rank; j < n; j += lanes) s_mtf_idx[j] = scr(map + base + j) & 0xFFu;
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    for (uint j = 0u; j < n; ++j) {
      const uint index = s_mtf_idx[j];  // < 256, the same on every lane
      const uint value = s_mtf[index];
      if (index != 0u) {
        const bool mine = lo <= index;  // my range intersects [0, index]
        const uint carry = lo == 0u ? value : (mine ? s_mtf[lo - 1u] : 0u);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        if (mine) {
          for (uint p = min(hi - 1u, index); p > lo; --p) s_mtf[p] = s_mtf[p - 1u];
          s_mtf[lo] = carry;
        }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
      }
      if (rank == 0u) scr_set(map + base + j, value);
    }
    subgroupMemoryBarrierShared();
    subgroupBarrier();  // every lane is done with s_mtf_idx before the next chunk is staged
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
  if (br_read(1u) != 0u) {  // IMTF: yield; the whole subgroup transforms the map (dec_imtf_coop)
    g_pend_kind = DEC_PEND_IMTF;
    g_pend_dst = map;
    g_pend_src = 0u;
    g_pend_len = size;
    g_pend_dist = 0u;
    g_budget -= min(g_budget, VBR_DEC_IMTF_UNITS(size));  // dispatch work budget
  }
  return num_trees;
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

// Resumable steps of decode_compressed_header (g_hdr bits 0..3).
#define DEC_HS_BLOCKS 0u     // NBLTYPES / block codes / first block lengths, NPOSTFIX / NDIRECT,
                             // context modes
#define DEC_HS_LIT_CMAP 1u   // literal context map
#define DEC_HS_DIST_CMAP 2u  // distance context map
#define DEC_HS_TREES 3u      // tree groups: group (bits 4..5) and tree index (bits 8..16)

// Tree group g (0 = literal, 1 = insert&copy, 2 = distance): alphabet, tree count, root table,
// code region.
uint tree_group_alphabet(uint g) {
  return g == 0u ? 256u : (g == 1u ? 704u : s.dist_alphabet_size);
}
uint tree_group_count(uint g) {
  return g == 0u ? s.num_lit_trees : (g == 1u ? s.num_block_types[1] : s.num_dist_trees);
}
uint tree_group_roots(uint g) {
  return g == 0u ? VBR_SCR_OFF_HTREE_LIT : (g == 1u ? VBR_SCR_OFF_HTREE_CMD : VBR_SCR_OFF_HTREE_DIST);
}
uint tree_group_codes(uint g) {
  return g == 0u ? VBR_SCR_OFF_LIT_CODES : (g == 1u ? VBR_SCR_OFF_CMD_CODES : VBR_SCR_OFF_DIST_CODES);
}
uint tree_group_codes_end(uint g) {
  return g == 0u ? VBR_SCR_OFF_LIT_CODES + VBR_SCR_WORDS_LIT_CODES
                 : (g == 1u ? VBR_SCR_OFF_CMD_CODES + VBR_SCR_WORDS_CMD_CODES
                            : VBR_SCR_OFF_DIST_CODES + VBR_SCR_WORDS_DIST_CODES);
}

// Everything between MLEN / ISUNCOMPRESSED and the first command (RFC 7932 section 9.2). Same
// reads in the same order as the refdec, but resumable (security audit: a crafted header with 256
// block types and 3 x 256 complex prefix codes is far more work than one dispatch should do):
//   - the two context maps' inverse move-to-front transforms are yields (DEC_PEND_IMTF) to the
//     whole subgroup;
//   - the dispatch work budget is checked before each context map and before every tree of the
//     tree groups (all state is then in `s`, g_hdr / g_hdr_next and the scratch tables), so the
//     header can be suspended there and resumed in the next dispatch.
// Called with g_hdr = DEC_HS_BLOCKS at the start of the header, and again after every yield.
// Returns true when the header is complete; false when it failed, yielded or suspended.
// The repeated calls of the big prefix-code readers stay folded into [[dont_unroll]] loops / one
// call site each so the GPU compiler (which inlines every function) instantiates
// read_huffman_code three times instead of eleven.
bool decode_compressed_header() {
  [[dont_unroll]] for (;;) {
    if (s.status != VBR_DEC_OK) return false;
    const uint step = g_hdr & 0xFu;
    if (step == DEC_HS_BLOCKS) {
      [[dont_unroll]] for (uint t = 0u; t < 3u; ++t) {
        uint n = decode_var_len_uint8() + 1u;  // NBLTYPES
        if (s.status != VBR_DEC_OK) return false;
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
          if (s.status != VBR_DEC_OK) return false;
        }
        s.block_length[t] = read_block_length(len_tree);
        if (s.status != VBR_DEC_OK) return false;
      }

      uint bits = br_read(6u);
      s.npostfix = bits & 3u;
      s.ndirect = (bits >> 2) << s.npostfix;
      for (uint bt = 0u; bt < s.num_block_types[0]; ++bt) {
        scr_set(VBR_SCR_OFF_CONTEXT_MODES + bt, br_read(2u));
      }
      if (s.status != VBR_DEC_OK) return false;
      g_hdr = DEC_HS_LIT_CMAP;
      continue;
    }
    if (step == DEC_HS_LIT_CMAP || step == DEC_HS_DIST_CMAP) {
      if (g_budget == 0u) {
        g_suspend = 1u;
        return false;
      }
      // The refdec runs detect_trivial_literal_block_types and sets dist_alphabet_size between
      // the two maps; both read no bits and only feed later steps, so they follow the distance
      // map's decode here (the literal map's IMTF yield has completed by then).
      const bool lit = step == DEC_HS_LIT_CMAP;
      uint map = lit ? VBR_SCR_OFF_LIT_CMAP : VBR_SCR_OFF_DIST_CMAP;
      uint size = lit ? s.num_block_types[0] << 6 : s.num_block_types[2] << 2;
      uint num_trees = decode_context_map(map, size);
      if (s.status != VBR_DEC_OK) return false;
      if (lit) {
        s.num_lit_trees = num_trees;
        g_hdr = DEC_HS_DIST_CMAP;
      } else {
        s.num_dist_trees = num_trees;
        detect_trivial_literal_block_types();
        g_budget -= min(g_budget, s.num_block_types[0] << 4);
        s.dist_alphabet_size = 16u + s.ndirect + (24u << (s.npostfix + 1u));
        g_hdr = DEC_HS_TREES;
        g_hdr_next = tree_group_codes(0u);
      }
      if (g_pend_len != 0u) return false;  // yield: the subgroup runs the IMTF of this map
      continue;
    }
    // DEC_HS_TREES
    uint g = (g_hdr >> 4) & 3u;
    uint i = g_hdr >> 8;
    if (g == 3u) break;
    if (i >= tree_group_count(g)) {
      g += 1u;
      g_hdr = DEC_HS_TREES | (g << 4);
      if (g < 3u) g_hdr_next = tree_group_codes(g);
      continue;
    }
    if (g_budget == 0u) {
      g_suspend = 1u;
      return false;
    }
    // libbrotli HuffmanTreeGroupDecode, one tree: packed into scratch [codes, codes_end); the root
    // offset of tree i goes to scratch[roots + i].
    uint alphabet = tree_group_alphabet(g);
    uint size = read_huffman_code(alphabet, alphabet, g_hdr_next, tree_group_codes_end(g));
    if (s.status != VBR_DEC_OK) return false;
    scr_set(tree_group_roots(g) + i, g_hdr_next);
    g_hdr_next += size;
    g_hdr = DEC_HS_TREES | (g << 4) | ((i + 1u) << 8);
  }

  // libbrotli BROTLI_STATE_BEFORE_COMPRESSED_METABLOCK_BODY.
  prepare_literal_decoding();
  s.dist_cmap_off = VBR_SCR_OFF_DIST_CMAP;
  s.cmd_tree = scr(VBR_SCR_OFF_HTREE_CMD);
  return true;
}

#endif  // VBR_DEC_METABLOCK_GLSL
