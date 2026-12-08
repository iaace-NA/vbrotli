// GPU RFC 7932 decoder (Milestone 1): Huffman tables and prefix-code reading.
// Line-by-line port of the "Huffman tables" and "Prefix code reading" sections of
// src/refdec/brotli_refdec.cpp (libbrotli huffman.c / decode.c ReadHuffmanCode). Table entries:
// refdec_layout.h. Requires dec_globals.glsl.

#ifndef VBR_DEC_HUFFMAN_GLSL
#define VBR_DEC_HUFFMAN_GLSL

uint huff_entry(uint value, uint bits) { return value | (bits << 16); }
uint huff_subtable(uint offs, uint bits) { return offs | (bits << 16) | (1u << 20); }
uint huff_value(uint e) { return e & 0xFFFFu; }
uint huff_bits(uint e) { return (e >> 16) & 0xFu; }

// Decodes one symbol with the tree rooted at scratch word `tree` (libbrotli SafeReadSymbol).
uint read_symbol(uint tree) {
  if (s.br_bits < 15u) br_fill();
  uint v = uint(s.br_val);
  uint e = scr(tree + (v & 0xFFu));
  uint n = huff_bits(e);
  if (n > 8u) {
    e = scr(tree + huff_value(e) + ((v >> 8) & ((1u << (n - 8u)) - 1u)));
    n = 8u + huff_bits(e);
  }
  if (n > s.br_bits) {
    fail_truncated();
    return 0u;
  }
  br_drop(n);
  return huff_value(e);
}

// libbrotli ReplicateValue: tree[at + end - step], tree[at + end - 2 step], ..., tree[at] = code.
void replicate(uint at, uint stp, uint end, uint code) {
  do {
    end -= stp;
    scr_set(at + end, code);
  } while (end > 0u);
}

uint reverse8(uint key) { return uint(g_pre.lut.reverse_bits[key & 0xFFu]); }

// libbrotli BrotliBuildCodeLengthsHuffmanTable: 32-entry table of the code-length code from
// CL_LENGTHS[0..17] and CL_HISTO[1..5].
void build_code_length_tree() {
  int sorted_syms[18];  // symbols sorted by code length
  int offs[6];          // per code length: last slot in `sorted_syms`
  int symbol = -1;
  for (uint bits = 1u; bits <= 5u; ++bits) {
    symbol += int(scr(VBR_SCR_OFF_CL_HISTO + bits));
    offs[bits] = symbol;
  }
  offs[0] = 17;  // symbols with code length 0 go last
  for (int sym = 17; sym >= 0; --sym) {
    uint len = scr(VBR_SCR_OFF_CL_LENGTHS + uint(sym));
    sorted_syms[offs[len]] = sym;
    offs[len] -= 1;
  }
  if (offs[0] == 0) {
    // All symbols but one have code length 0: a 0-bit code.
    uint code = huff_entry(uint(sorted_syms[0]), 0u);
    for (uint key = 0u; key < 32u; ++key) scr_set(VBR_SCR_OFF_CL_TREE + key, code);
    return;
  }
  uint key = 0u;
  uint key_step = 128u;
  uint stp = 2u;
  symbol = 0;
  for (uint bits = 1u; bits <= 5u; ++bits) {
    for (uint n = scr(VBR_SCR_OFF_CL_HISTO + bits); n != 0u; --n) {
      uint code = huff_entry(uint(sorted_syms[symbol]), bits);
      symbol += 1;
      replicate(VBR_SCR_OFF_CL_TREE + reverse8(key), stp, 32u, code);
      key += key_step;
    }
    stp <<= 1;
    key_step >>= 1;
  }
}

// libbrotli NextTableBitSize: index bits of the 2nd-level table that starts with code length len.
uint next_table_bit_size(uint len) {
  int left = 1 << (len - 8u);
  while (len < 15u) {
    left -= int(scr(VBR_SCR_OFF_CL_HISTO + len));
    if (left <= 0) break;
    len += 1u;
    left <<= 1;
  }
  return len - 8u;
}

// libbrotli BrotliBuildHuffmanTable with root_bits = 8, from SYMBOL_LISTS and CL_HISTO
// (consumed). Builds at scratch [root, end). Returns the table size in entries.
uint build_huffman_tree(uint root, uint end) {
  uint max_length = 15u;
  while (max_length > 1u && scr(VBR_SCR_OFF_SYMBOL_LISTS + max_length) == 0xFFFFu) {
    max_length -= 1u;
  }
  if (root + 256u > end) {
    fail(VBR_DEC_ERR_SCRATCH, VBR_REFDEC_DETAIL_SCRATCH_TABLE);
    return 0u;
  }
  uint table = root;
  uint table_bits = 8u;
  uint table_size = 256u;
  uint total_size = 256u;
  if (table_bits > max_length) {
    table_bits = max_length;
    table_size = 1u << table_bits;
  }
  // Root table: codes of length <= table_bits.
  uint key = 0u;
  uint key_step = 128u;
  uint stp = 2u;
  for (uint bits = 1u; bits <= table_bits; ++bits) {
    uint lnk = bits;  // chain head of this code length
    for (uint n = scr(VBR_SCR_OFF_CL_HISTO + bits); n != 0u; --n) {
      uint sym = scr(VBR_SCR_OFF_SYMBOL_LISTS + lnk);
      lnk = 16u + sym;
      replicate(table + reverse8(key), stp, table_size, huff_entry(sym, bits));
      key += key_step;
    }
    stp <<= 1;
    key_step >>= 1;
  }
  // Replicate a reduced root table up to 256 entries.
  while (total_size != table_size) {
    for (uint i = 0u; i < table_size; ++i) scr_set(table + table_size + i, scr(table + i));
    table_size <<= 1;
  }
  // 2nd-level tables for codes longer than 8 bits, plus the root pointers to them.
  key_step = 1u;
  uint sub_key = 256u;  // "no current subtable"
  uint sub_key_step = 128u;
  stp = 2u;
  for (uint len = 9u; len <= max_length; ++len) {
    uint lnk = len;
    for (; scr(VBR_SCR_OFF_CL_HISTO + len) != 0u;
         scr_set(VBR_SCR_OFF_CL_HISTO + len, scr(VBR_SCR_OFF_CL_HISTO + len) - 1u)) {
      if (sub_key == 256u) {
        table += table_size;
        table_bits = next_table_bit_size(len);
        table_size = 1u << table_bits;
        if (table + table_size > end) {
          fail(VBR_DEC_ERR_SCRATCH, VBR_REFDEC_DETAIL_SCRATCH_TABLE);
          return 0u;
        }
        total_size += table_size;
        sub_key = reverse8(key);
        key += key_step;
        scr_set(root + sub_key, huff_subtable(table - root, table_bits + 8u));
        sub_key = 0u;
      }
      uint sym = scr(VBR_SCR_OFF_SYMBOL_LISTS + lnk);
      lnk = 16u + sym;
      replicate(table + reverse8(sub_key), stp, table_size, huff_entry(sym, len - 8u));
      sub_key += sub_key_step;
    }
    stp <<= 1;
    sub_key_step >>= 1;
  }
  return total_size;
}

// libbrotli BrotliBuildSimpleHuffmanTable (root_bits = 8) from the 1..4 symbols at
// SYMBOL_LISTS[0..3]. num_symbols: 0..3 = NSYM - 1, 4 = four symbols with lengths 1,2,3,3.
void build_simple_tree(uint root, uint num_symbols) {
  const uint v = VBR_SCR_OFF_SYMBOL_LISTS;
  uint table_size = 1u;
  if (num_symbols == 0u) {
    scr_set(root + 0u, huff_entry(scr(v + 0u), 0u));
  } else if (num_symbols == 1u) {
    uint a = scr(v + 0u);
    uint b = scr(v + 1u);
    scr_set(root + 0u, huff_entry(b > a ? a : b, 1u));
    scr_set(root + 1u, huff_entry(b > a ? b : a, 1u));
    table_size = 2u;
  } else if (num_symbols == 2u) {
    uint a = scr(v + 1u);
    uint b = scr(v + 2u);
    scr_set(root + 0u, huff_entry(scr(v + 0u), 1u));
    scr_set(root + 2u, huff_entry(scr(v + 0u), 1u));
    scr_set(root + 1u, huff_entry(b > a ? a : b, 2u));
    scr_set(root + 3u, huff_entry(b > a ? b : a, 2u));
    table_size = 4u;
  } else if (num_symbols == 3u) {
    for (uint i = 0u; i < 3u; ++i) {  // sort all four symbols ascending
      for (uint k = i + 1u; k < 4u; ++k) {
        if (scr(v + k) < scr(v + i)) {
          uint tmp = scr(v + k);
          scr_set(v + k, scr(v + i));
          scr_set(v + i, tmp);
        }
      }
    }
    scr_set(root + 0u, huff_entry(scr(v + 0u), 2u));
    scr_set(root + 2u, huff_entry(scr(v + 1u), 2u));
    scr_set(root + 1u, huff_entry(scr(v + 2u), 2u));
    scr_set(root + 3u, huff_entry(scr(v + 3u), 2u));
    table_size = 4u;
  } else {
    if (scr(v + 3u) < scr(v + 2u)) {  // only the two 3-bit symbols are ordered
      uint tmp = scr(v + 3u);
      scr_set(v + 3u, scr(v + 2u));
      scr_set(v + 2u, tmp);
    }
    scr_set(root + 0u, huff_entry(scr(v + 0u), 1u));
    scr_set(root + 1u, huff_entry(scr(v + 1u), 2u));
    scr_set(root + 2u, huff_entry(scr(v + 0u), 1u));
    scr_set(root + 3u, huff_entry(scr(v + 2u), 3u));
    scr_set(root + 4u, huff_entry(scr(v + 0u), 1u));
    scr_set(root + 5u, huff_entry(scr(v + 1u), 2u));
    scr_set(root + 6u, huff_entry(scr(v + 0u), 1u));
    scr_set(root + 7u, huff_entry(scr(v + 3u), 3u));
    table_size = 8u;
  }
  while (table_size != 256u) {
    for (uint i = 0u; i < table_size; ++i) scr_set(root + table_size + i, scr(root + i));
    table_size <<= 1;
  }
}

// ================================================================================================
// Prefix code reading (libbrotli ReadHuffmanCode and helpers)
// ================================================================================================

// libbrotli ProcessSingleCodeLength.
void process_single_code_length(uint code_len) {
  s.h_repeat = 0u;
  if (code_len != 0u) {  // 1..15: append h_symbol to the chain of this length
    uint tail = scr(VBR_SCR_OFF_NEXT_SYMBOL + code_len);
    scr_set(VBR_SCR_OFF_SYMBOL_LISTS + tail, s.h_symbol);
    scr_set(VBR_SCR_OFF_NEXT_SYMBOL + code_len, 16u + s.h_symbol);
    s.h_prev_code_len = code_len;
    s.h_space -= 32768u >> code_len;
    scr_set(VBR_SCR_OFF_CL_HISTO + code_len, scr(VBR_SCR_OFF_CL_HISTO + code_len) + 1u);
  }
  s.h_symbol += 1u;
}

// libbrotli ProcessRepeatedCodeLength; code_len is 16 or 17.
void process_repeated_code_length(uint code_len, uint repeat_delta, uint alphabet_size) {
  uint extra_bits = 3u;
  uint new_len = 0u;
  if (code_len == 16u) {
    new_len = s.h_prev_code_len;
    extra_bits = 2u;
  }
  if (s.h_repeat_code_len != new_len) {
    s.h_repeat = 0u;
    s.h_repeat_code_len = new_len;
  }
  uint old_repeat = s.h_repeat;
  if (s.h_repeat > 0u) {
    s.h_repeat -= 2u;
    s.h_repeat <<= extra_bits;
  }
  s.h_repeat += repeat_delta + 3u;
  repeat_delta = s.h_repeat - old_repeat;
  if (s.h_symbol + repeat_delta > alphabet_size) {
    // Run past the alphabet: end the loop; h_space != 0 then rejects the code.
    s.h_symbol = alphabet_size;
    s.h_space = 0xFFFFFu;
    return;
  }
  if (s.h_repeat_code_len != 0u) {
    uint last = s.h_symbol + repeat_delta;
    uint tail = scr(VBR_SCR_OFF_NEXT_SYMBOL + s.h_repeat_code_len);
    for (; s.h_symbol != last; s.h_symbol += 1u) {
      scr_set(VBR_SCR_OFF_SYMBOL_LISTS + tail, s.h_symbol);
      tail = 16u + s.h_symbol;
    }
    scr_set(VBR_SCR_OFF_NEXT_SYMBOL + s.h_repeat_code_len, tail);
    s.h_space -= repeat_delta << (15u - s.h_repeat_code_len);
    scr_set(VBR_SCR_OFF_CL_HISTO + s.h_repeat_code_len,
            scr(VBR_SCR_OFF_CL_HISTO + s.h_repeat_code_len) + repeat_delta);
  } else {
    s.h_symbol += repeat_delta;
  }
}

// libbrotli SafeReadSymbolCodeLengths. Every iteration advances h_symbol (<= alphabet_size).
void read_symbol_code_lengths(uint alphabet_size) {
  while (s.h_symbol < alphabet_size && s.h_space > 0u) {
    if (s.br_bits < 8u) br_fill();
    uint v = uint(s.br_val);
    uint e = scr(VBR_SCR_OFF_CL_TREE + (v & 31u));
    uint n = huff_bits(e);
    uint code_len = huff_value(e);  // 0..17
    if (code_len < 16u) {
      if (n > s.br_bits) {
        fail_truncated();
        return;
      }
      br_drop(n);
      process_single_code_length(code_len);
    } else {
      uint extra_bits = code_len - 14u;
      if (n + extra_bits > s.br_bits) {
        fail_truncated();
        return;
      }
      uint repeat_delta = (v >> n) & ((1u << extra_bits) - 1u);
      br_drop(n + extra_bits);
      process_repeated_code_length(code_len, repeat_delta, alphabet_size);
    }
  }
}

// libbrotli Log2Floor (the bit width of x).
uint bit_width(uint x) {
  uint r = 0u;
  while (x != 0u) {
    x >>= 1;
    r += 1u;
  }
  return r;
}

// libbrotli ReadHuffmanCode: reads one prefix code and builds its table at scratch [root, end).
// Returns the table size in entries.
uint read_huffman_code(uint alphabet_size_max, uint alphabet_size_limit, uint root, uint end) {
  // Dispatch work budget (dec_driver.glsl): code lengths + table build ~ alphabet size.
  g_budget -= min(g_budget, 64u + alphabet_size_limit);
  uint hskip = br_read(2u);
  if (s.status != VBR_DEC_OK) return 0u;

  if (hskip == 1u) {
    // ---- simple prefix code: NSYM - 1, then NSYM symbols of max_bits each ----
    uint num_symbols = br_read(2u);
    uint max_bits = bit_width(alphabet_size_max - 1u);
    for (uint i = 0u; i <= num_symbols; ++i) {
      uint v = br_read(max_bits);
      if (s.status != VBR_DEC_OK) return 0u;
      if (v >= alphabet_size_limit) {
        fail_format(VBR_REFDEC_DETAIL_FORMAT_SIMPLE_ALPHABET);
        return 0u;
      }
      scr_set(VBR_SCR_OFF_SYMBOL_LISTS + i, v);
    }
    for (uint i = 0u; i < num_symbols; ++i) {
      for (uint k = i + 1u; k <= num_symbols; ++k) {
        if (scr(VBR_SCR_OFF_SYMBOL_LISTS + i) == scr(VBR_SCR_OFF_SYMBOL_LISTS + k)) {
          fail_format(VBR_REFDEC_DETAIL_FORMAT_SIMPLE_SAME);
          return 0u;
        }
      }
    }
    if (num_symbols == 3u) num_symbols += br_read(1u);  // tree-select bit
    if (s.status != VBR_DEC_OK) return 0u;
    if (root + 256u > end) {
      fail(VBR_DEC_ERR_SCRATCH, VBR_REFDEC_DETAIL_SCRATCH_TABLE);
      return 0u;
    }
    build_simple_tree(root, num_symbols);
    return 256u;
  }

  // ---- complex prefix code: code lengths of the code-length code (libbrotli
  //      ReadCodeLengthCodeLengths); HSKIP = 0, 2 or 3 leading entries are implicitly 0 ----
  uint space = 32u;
  uint num_codes = 0u;
  for (uint i = 0u; i < 16u; ++i) scr_set(VBR_SCR_OFF_CL_HISTO + i, 0u);
  for (uint i = 0u; i < 18u; ++i) scr_set(VBR_SCR_OFF_CL_LENGTHS + i, 0u);
  for (uint i = hskip; i < 18u; ++i) {
    if (s.br_bits < 4u) br_fill();
    uint ix = br_peek(4u);  // zero padded at the end of input, like libbrotli
    uint len = uint(g_pre.lut.code_length_prefix_len[ix]);
    if (len > s.br_bits) {
      fail_truncated();
      return 0u;
    }
    uint v = uint(g_pre.lut.code_length_prefix_value[ix]);
    br_drop(len);
    scr_set(VBR_SCR_OFF_CL_LENGTHS + uint(g_pre.lut.code_length_code_order[i]), v);
    if (v != 0u) {
      space -= 32u >> v;
      num_codes += 1u;
      scr_set(VBR_SCR_OFF_CL_HISTO + v, scr(VBR_SCR_OFF_CL_HISTO + v) + 1u);
      if (space - 1u >= 32u) break;  // space is 0 or wrapped around
    }
  }
  if (!(num_codes == 1u || space == 0u)) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_CL_SPACE);
    return 0u;
  }
  build_code_length_tree();

  // ---- symbol code lengths ----
  for (uint i = 0u; i < 16u; ++i) {
    scr_set(VBR_SCR_OFF_CL_HISTO + i, 0u);
    scr_set(VBR_SCR_OFF_NEXT_SYMBOL + i, i);           // chain of length i is empty ...
    scr_set(VBR_SCR_OFF_SYMBOL_LISTS + i, 0xFFFFu);    // ... its head is the 0xFFFF sentinel
  }
  s.h_symbol = 0u;
  s.h_prev_code_len = 8u;  // BROTLI_INITIAL_REPEATED_CODE_LENGTH
  s.h_repeat = 0u;
  s.h_repeat_code_len = 0u;
  s.h_space = 32768u;
  read_symbol_code_lengths(alphabet_size_limit);
  if (s.status != VBR_DEC_OK) return 0u;
  if (s.h_space != 0u) {
    fail_format(VBR_REFDEC_DETAIL_FORMAT_HUFFMAN_SPACE);
    return 0u;
  }
  return build_huffman_tree(root, end);
}

// libbrotli ReadBlockLength (RFC 7932 section 6): prefix code + 2..24 extra bits.
uint read_block_length(uint tree) {
  uint code = read_symbol(tree);  // 0..25
  if (s.status != VBR_DEC_OK) return 0u;
  return uint(g_pre.lut.block_len_offset[code]) + br_read(uint(g_pre.lut.block_len_nbits[code]));
}

// libbrotli DecodeVarLenUint8: 0..255 in 1..11 bits.
uint decode_var_len_uint8() {
  if (br_read(1u) == 0u) return 0u;
  uint nbits = br_read(3u);
  if (nbits == 0u) return 1u;
  return (1u << nbits) + br_read(nbits);
}

#endif  // VBR_DEC_HUFFMAN_GLSL
