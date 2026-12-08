// CPU reference decoder for RFC 7932 Brotli: shader-shaped core + host wrapper.
//
// Port of libbrotli c/dec/decode.c + huffman.c (MIT license, Copyright 2013 Google Inc.), restricted
// to the subset that maps 1:1 to GLSL (see brotli_refdec.h). Porting notes for the GLSL version:
//   - `Ctx& c` holds the four top-level arrays; in GLSL they are global buffer references
//     (in words, out bytes, scratch words, tables), so the parameter disappears.
//   - `DecState& s` is the one state struct; in GLSL a global (registers / shared memory).
//   - Errors are sticky in s.status: a routine that fails sets it and returns; every caller
//     checks s.status after a call that can fail and returns too. Values returned alongside a
//     failure are meaningless (0) and never used to index memory.
//   - Local arrays are <= 64 elements; all larger state is in scratch (refdec_layout.h).
//
// Differences from libbrotli (all semantics-preserving; acceptance and output are identical):
//   - No streaming: libbrotli's resumable sub-states collapse to straight-line code, and the
//     "safe" (input-bounded) paths are the only paths. Any read past in_size is TRUNCATED
//     (libbrotli: NEEDS_MORE_INPUT at end of input, which its one-shot users reject).
//   - No ring buffer: out[] holds the whole output, so a back-reference reads out[total - d].
//     libbrotli's max_distance is min(pos, max_backward_distance), frozen at
//     max_backward_distance once the ring buffer wraps; the ring buffer only wraps when it has
//     reached the window size, and before the first wrap pos == total_out, so at every distance
//     resolution max_distance == min(total_out, max_backward_distance). Likewise the literal
//     context bytes p1/p2 (ring[pos-1], ring[pos-2], zero-initialised) are out[total-1],
//     out[total-2] or 0.
//   - Meta-block length overruns are rejected when they would happen (insert, copy or word
//     longer than the remaining MLEN) instead of after the write (libbrotli writes into its ring
//     buffer slack, then always fails with BLOCK_LENGTH_1/2). This plus one capacity check per
//     meta-block bounds every out[] write by out_capacity without per-byte checks.
//   - Huffman subtable pointers store the subtable offset from the tree root (libbrotli: from
//     the root entry), see refdec_layout.h.
//   - The distance code -> (extra bits, offset) table (libbrotli CalculateDistanceLut) is
//     computed on the fly with the RFC 7932 section 4 formula (identical values).
//   - The inverse move-to-front list is fully re-initialised per context map (libbrotli
//     re-initialises only the prefix it may have touched; the list is the identity either way).
//   - Only the RFC 7932 dictionary: no compound / shared dictionaries, no large windows.
//
// Loop bounds: every loop is bounded by a constant, by the alphabet / map sizes (each iteration
// advances an index), by MLEN, or by the input size. The command loop terminates because every
// command either produces >= 1 output byte, consumes >= 1 input bit, or fails: only a dictionary
// word can be empty, and only with a transform id >= 1, i.e. address = distance - max_distance - 1
// >= 32. Ring-buffer distance codes cannot get there (they yield <= max(max_distance, 16) + 3:
// address <= 18), direct codes yield distance <= 120 (rejected by libbrotli's
// "len == 0 && distance <= 120" check), and every other distance code reads >= 1 extra bit.

#include "brotli_refdec.h"

#include "rfc7932_tables.h"

#include <cstring>

namespace vbr::refdec {
namespace {

// The four top-level arrays (GLSL: global buffer references).
struct Ctx {
  const uint32_t* in;  // input words (zero padded, see decode())
  uint8_t* out;        // output bytes = the sliding window
  uint32_t* scr;       // scratch arena words (refdec_layout.h)
  const Tables* t;     // read-only tables
};

#define VBR_REFDEC_BLOCK_SIZE_CAP (1u << 24)      // BROTLI_BLOCK_SIZE_CAP
#define VBR_REFDEC_MAX_ALLOWED_DISTANCE 0x7FFFFFFCu
#define VBR_REFDEC_INVALID_DISTANCE 0x7FFFFFFFu

// ================================================================================================
// Status
// ================================================================================================

void fail(DecState& s, uint32_t status, uint32_t detail) {
  if (s.status == VBR_DEC_OK) {
    s.status = status;
    s.detail = detail;
  }
}

void fail_format(DecState& s, uint32_t detail) { fail(s, VBR_DEC_ERR_FORMAT, detail); }

void fail_truncated(DecState& s) {
  fail(s, VBR_DEC_ERR_TRUNCATED, VBR_REFDEC_DETAIL_TRUNCATED);
}

// ================================================================================================
// Bit reader (libbrotli bit_reader.h): LSB-first, 64-bit accumulator, bytes < in_size only.
// ================================================================================================

uint32_t in_byte(const Ctx& c, uint32_t i) {
  return (c.in[i >> 2] >> ((i & 3u) << 3)) & 0xFFu;
}

// Tops the accumulator up with the next 1..4 input bytes if it holds <= 32 bits. Afterwards
// br_bits >= 33 unless the input is exhausted. Reads in words q and q + 1, which are always
// inside the readable (zero padded) region because br_next < in_size.
void br_fill(const Ctx& c, DecState& s) {
  if (s.br_bits > 32u || s.br_next >= s.in_size) return;
  uint32_t q = s.br_next >> 2;
  uint32_t sh = (s.br_next & 3u) << 3;
  uint64_t pair = (uint64_t)c.in[q] | ((uint64_t)c.in[q + 1u] << 32);
  uint32_t word = (uint32_t)(pair >> sh);
  uint32_t take = s.in_size - s.br_next;
  if (take >= 4u) {
    take = 4u;
  } else {
    word &= (1u << (take << 3)) - 1u;  // bytes >= in_size are not part of the stream
  }
  s.br_val |= (uint64_t)word << s.br_bits;
  s.br_bits += take << 3;
  s.br_next += take;
}

// Low n bits of the accumulator (n <= 24); bits beyond br_bits read as 0.
uint32_t br_peek(const DecState& s, uint32_t n) {
  return (uint32_t)s.br_val & ((1u << n) - 1u);
}

void br_drop(DecState& s, uint32_t n) {
  s.br_val >>= n;
  s.br_bits -= n;
}

// Reads n bits (0 <= n <= 24) (libbrotli BrotliSafeReadBits).
uint32_t br_read(const Ctx& c, DecState& s, uint32_t n) {
  if (s.br_bits < n) {
    br_fill(c, s);
    if (s.br_bits < n) {
      fail_truncated(s);
      return 0u;
    }
  }
  uint32_t v = br_peek(s, n);
  br_drop(s, n);
  return v;
}

// libbrotli BrotliJumpToByteBoundary: the skipped bits must be zero. Loads are whole bytes, so
// br_bits & 7 is the number of bits left in the current byte.
void br_jump_to_byte_boundary(DecState& s, uint32_t detail) {
  uint32_t pad = s.br_bits & 7u;
  uint32_t v = br_peek(s, pad);
  br_drop(s, pad);
  if (v != 0u) fail_format(s, detail);
}

// Input bytes consumed so far (whole bytes still in the accumulator are not consumed).
uint32_t br_consumed(const DecState& s) { return s.br_next - (s.br_bits >> 3); }

// ================================================================================================
// Huffman tables (libbrotli huffman.c). Entries: see refdec_layout.h.
// ================================================================================================

uint32_t huff_entry(uint32_t value, uint32_t bits) { return value | (bits << 16); }
uint32_t huff_subtable(uint32_t offset, uint32_t bits) {
  return offset | (bits << 16) | (1u << 20);
}
uint32_t huff_value(uint32_t e) { return e & 0xFFFFu; }
uint32_t huff_bits(uint32_t e) { return (e >> 16) & 0xFu; }

// Decodes one symbol with the tree rooted at scratch word `tree` (libbrotli SafeReadSymbol:
// fails only if the code is longer than the remaining input).
uint32_t read_symbol(const Ctx& c, DecState& s, uint32_t tree) {
  if (s.br_bits < 15u) br_fill(c, s);
  uint32_t v = (uint32_t)s.br_val;
  uint32_t e = c.scr[tree + (v & 0xFFu)];
  uint32_t n = huff_bits(e);
  if (n > 8u) {
    e = c.scr[tree + huff_value(e) + ((v >> 8) & ((1u << (n - 8u)) - 1u))];
    n = 8u + huff_bits(e);
  }
  if (n > s.br_bits) {
    fail_truncated(s);
    return 0u;
  }
  br_drop(s, n);
  return huff_value(e);
}

// libbrotli ReplicateValue: tree[at + end - step], tree[at + end - 2 step], ..., tree[at] = code.
void replicate(const Ctx& c, uint32_t at, uint32_t step, uint32_t end, uint32_t code) {
  do {
    end -= step;
    c.scr[at + end] = code;
  } while (end > 0u);
}

uint32_t reverse8(const Ctx& c, uint32_t key) { return c.t->prefix->reverse_bits[key & 0xFFu]; }

// libbrotli BrotliBuildCodeLengthsHuffmanTable: 32-entry table of the code-length code from
// CL_LENGTHS[0..17] and CL_HISTO[1..5].
void build_code_length_tree(const Ctx& c) {
  int32_t sorted[18];  // symbols sorted by code length
  int32_t offset[6];   // per code length: last slot in `sorted`
  int32_t symbol = -1;
  for (uint32_t bits = 1u; bits <= 5u; ++bits) {
    symbol += (int32_t)c.scr[VBR_SCR_OFF_CL_HISTO + bits];
    offset[bits] = symbol;
  }
  offset[0] = 17;  // symbols with code length 0 go last
  for (int32_t sym = 17; sym >= 0; --sym) {
    uint32_t len = c.scr[VBR_SCR_OFF_CL_LENGTHS + (uint32_t)sym];
    sorted[offset[len]] = sym;
    offset[len] -= 1;
  }
  if (offset[0] == 0) {
    // All symbols but one have code length 0: a 0-bit code.
    uint32_t code = huff_entry((uint32_t)sorted[0], 0u);
    for (uint32_t key = 0u; key < 32u; ++key) c.scr[VBR_SCR_OFF_CL_TREE + key] = code;
    return;
  }
  uint32_t key = 0u;
  uint32_t key_step = 128u;
  uint32_t step = 2u;
  symbol = 0;
  for (uint32_t bits = 1u; bits <= 5u; ++bits) {
    for (uint32_t n = c.scr[VBR_SCR_OFF_CL_HISTO + bits]; n != 0u; --n) {
      uint32_t code = huff_entry((uint32_t)sorted[symbol], bits);
      symbol += 1;
      replicate(c, VBR_SCR_OFF_CL_TREE + reverse8(c, key), step, 32u, code);
      key += key_step;
    }
    step <<= 1;
    key_step >>= 1;
  }
}

// libbrotli NextTableBitSize: index bits of the 2nd-level table that starts with code length len.
uint32_t next_table_bit_size(const Ctx& c, uint32_t len) {
  int32_t left = 1 << (len - 8u);
  while (len < 15u) {
    left -= (int32_t)c.scr[VBR_SCR_OFF_CL_HISTO + len];
    if (left <= 0) break;
    len += 1u;
    left <<= 1;
  }
  return len - 8u;
}

// libbrotli BrotliBuildHuffmanTable with root_bits = 8, from the symbol chains (SYMBOL_LISTS)
// and the length histogram (CL_HISTO, consumed). Builds at scratch [root, end). Returns the
// table size in entries (0 on a scratch-region overflow, which a complete code cannot cause).
uint32_t build_huffman_tree(const Ctx& c, DecState& s, uint32_t root, uint32_t end) {
  uint32_t max_length = 15u;
  while (max_length > 1u && c.scr[VBR_SCR_OFF_SYMBOL_LISTS + max_length] == 0xFFFFu) {
    max_length -= 1u;
  }
  if (root + 256u > end) {
    fail(s, VBR_DEC_ERR_SCRATCH, VBR_REFDEC_DETAIL_SCRATCH_TABLE);
    return 0u;
  }
  uint32_t table = root;
  uint32_t table_bits = 8u;
  uint32_t table_size = 256u;
  uint32_t total_size = 256u;
  if (table_bits > max_length) {
    table_bits = max_length;
    table_size = 1u << table_bits;
  }
  // Root table: codes of length <= table_bits.
  uint32_t key = 0u;
  uint32_t key_step = 128u;
  uint32_t step = 2u;
  for (uint32_t bits = 1u; bits <= table_bits; ++bits) {
    uint32_t link = bits;  // chain head of this code length
    for (uint32_t n = c.scr[VBR_SCR_OFF_CL_HISTO + bits]; n != 0u; --n) {
      uint32_t sym = c.scr[VBR_SCR_OFF_SYMBOL_LISTS + link];
      link = 16u + sym;
      replicate(c, table + reverse8(c, key), step, table_size, huff_entry(sym, bits));
      key += key_step;
    }
    step <<= 1;
    key_step >>= 1;
  }
  // Replicate a reduced root table up to 256 entries.
  while (total_size != table_size) {
    for (uint32_t i = 0u; i < table_size; ++i) c.scr[table + table_size + i] = c.scr[table + i];
    table_size <<= 1;
  }
  // 2nd-level tables for codes longer than 8 bits, plus the root pointers to them.
  key_step = 1u;
  uint32_t sub_key = 256u;  // "no current subtable"
  uint32_t sub_key_step = 128u;
  step = 2u;
  for (uint32_t len = 9u; len <= max_length; ++len) {
    uint32_t link = len;
    for (; c.scr[VBR_SCR_OFF_CL_HISTO + len] != 0u; c.scr[VBR_SCR_OFF_CL_HISTO + len] -= 1u) {
      if (sub_key == 256u) {
        table += table_size;
        table_bits = next_table_bit_size(c, len);
        table_size = 1u << table_bits;
        if (table + table_size > end) {
          fail(s, VBR_DEC_ERR_SCRATCH, VBR_REFDEC_DETAIL_SCRATCH_TABLE);
          return 0u;
        }
        total_size += table_size;
        sub_key = reverse8(c, key);
        key += key_step;
        c.scr[root + sub_key] = huff_subtable(table - root, table_bits + 8u);
        sub_key = 0u;
      }
      uint32_t sym = c.scr[VBR_SCR_OFF_SYMBOL_LISTS + link];
      link = 16u + sym;
      replicate(c, table + reverse8(c, sub_key), step, table_size, huff_entry(sym, len - 8u));
      sub_key += sub_key_step;
    }
    step <<= 1;
    sub_key_step >>= 1;
  }
  return total_size;
}

// libbrotli BrotliBuildSimpleHuffmanTable (root_bits = 8) from the 1..4 symbols at
// SYMBOL_LISTS[0..3]. num_symbols: 0..3 = NSYM - 1, 4 = four symbols with lengths 1,2,3,3.
void build_simple_tree(const Ctx& c, uint32_t root, uint32_t num_symbols) {
  const uint32_t v = VBR_SCR_OFF_SYMBOL_LISTS;
  uint32_t table_size = 1u;
  if (num_symbols == 0u) {
    c.scr[root + 0u] = huff_entry(c.scr[v + 0u], 0u);
  } else if (num_symbols == 1u) {
    uint32_t a = c.scr[v + 0u];
    uint32_t b = c.scr[v + 1u];
    c.scr[root + 0u] = huff_entry(b > a ? a : b, 1u);
    c.scr[root + 1u] = huff_entry(b > a ? b : a, 1u);
    table_size = 2u;
  } else if (num_symbols == 2u) {
    uint32_t a = c.scr[v + 1u];
    uint32_t b = c.scr[v + 2u];
    c.scr[root + 0u] = huff_entry(c.scr[v + 0u], 1u);
    c.scr[root + 2u] = huff_entry(c.scr[v + 0u], 1u);
    c.scr[root + 1u] = huff_entry(b > a ? a : b, 2u);
    c.scr[root + 3u] = huff_entry(b > a ? b : a, 2u);
    table_size = 4u;
  } else if (num_symbols == 3u) {
    for (uint32_t i = 0u; i < 3u; ++i) {  // sort all four symbols ascending
      for (uint32_t k = i + 1u; k < 4u; ++k) {
        if (c.scr[v + k] < c.scr[v + i]) {
          uint32_t tmp = c.scr[v + k];
          c.scr[v + k] = c.scr[v + i];
          c.scr[v + i] = tmp;
        }
      }
    }
    c.scr[root + 0u] = huff_entry(c.scr[v + 0u], 2u);
    c.scr[root + 2u] = huff_entry(c.scr[v + 1u], 2u);
    c.scr[root + 1u] = huff_entry(c.scr[v + 2u], 2u);
    c.scr[root + 3u] = huff_entry(c.scr[v + 3u], 2u);
    table_size = 4u;
  } else {
    if (c.scr[v + 3u] < c.scr[v + 2u]) {  // only the two 3-bit symbols are ordered
      uint32_t tmp = c.scr[v + 3u];
      c.scr[v + 3u] = c.scr[v + 2u];
      c.scr[v + 2u] = tmp;
    }
    c.scr[root + 0u] = huff_entry(c.scr[v + 0u], 1u);
    c.scr[root + 1u] = huff_entry(c.scr[v + 1u], 2u);
    c.scr[root + 2u] = huff_entry(c.scr[v + 0u], 1u);
    c.scr[root + 3u] = huff_entry(c.scr[v + 2u], 3u);
    c.scr[root + 4u] = huff_entry(c.scr[v + 0u], 1u);
    c.scr[root + 5u] = huff_entry(c.scr[v + 1u], 2u);
    c.scr[root + 6u] = huff_entry(c.scr[v + 0u], 1u);
    c.scr[root + 7u] = huff_entry(c.scr[v + 3u], 3u);
    table_size = 8u;
  }
  while (table_size != 256u) {
    for (uint32_t i = 0u; i < table_size; ++i) c.scr[root + table_size + i] = c.scr[root + i];
    table_size <<= 1;
  }
}

// ================================================================================================
// Prefix code reading (libbrotli ReadHuffmanCode and helpers)
// ================================================================================================

// libbrotli ProcessSingleCodeLength.
void process_single_code_length(const Ctx& c, DecState& s, uint32_t code_len) {
  s.h_repeat = 0u;
  if (code_len != 0u) {  // 1..15: append h_symbol to the chain of this length
    uint32_t tail = c.scr[VBR_SCR_OFF_NEXT_SYMBOL + code_len];
    c.scr[VBR_SCR_OFF_SYMBOL_LISTS + tail] = s.h_symbol;
    c.scr[VBR_SCR_OFF_NEXT_SYMBOL + code_len] = 16u + s.h_symbol;
    s.h_prev_code_len = code_len;
    s.h_space -= 32768u >> code_len;
    c.scr[VBR_SCR_OFF_CL_HISTO + code_len] += 1u;
  }
  s.h_symbol += 1u;
}

// libbrotli ProcessRepeatedCodeLength; code_len is 16 (repeat previous non-zero length, 2 extra
// bits) or 17 (repeat zero, 3 extra bits). Consecutive repeat codes of the same kind extend the
// previous run: repeat = (repeat - 2) << extra_bits + delta + 3.
void process_repeated_code_length(const Ctx& c, DecState& s, uint32_t code_len,
                                  uint32_t repeat_delta, uint32_t alphabet_size) {
  uint32_t extra_bits = 3u;
  uint32_t new_len = 0u;
  if (code_len == 16u) {
    new_len = s.h_prev_code_len;
    extra_bits = 2u;
  }
  if (s.h_repeat_code_len != new_len) {
    s.h_repeat = 0u;
    s.h_repeat_code_len = new_len;
  }
  uint32_t old_repeat = s.h_repeat;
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
    uint32_t last = s.h_symbol + repeat_delta;
    uint32_t tail = c.scr[VBR_SCR_OFF_NEXT_SYMBOL + s.h_repeat_code_len];
    for (; s.h_symbol != last; s.h_symbol += 1u) {
      c.scr[VBR_SCR_OFF_SYMBOL_LISTS + tail] = s.h_symbol;
      tail = 16u + s.h_symbol;
    }
    c.scr[VBR_SCR_OFF_NEXT_SYMBOL + s.h_repeat_code_len] = tail;
    s.h_space -= repeat_delta << (15u - s.h_repeat_code_len);
    c.scr[VBR_SCR_OFF_CL_HISTO + s.h_repeat_code_len] += repeat_delta;
  } else {
    s.h_symbol += repeat_delta;
  }
}

// libbrotli SafeReadSymbolCodeLengths. Every iteration advances h_symbol, so at most
// alphabet_size iterations.
void read_symbol_code_lengths(const Ctx& c, DecState& s, uint32_t alphabet_size) {
  while (s.h_symbol < alphabet_size && s.h_space > 0u) {
    if (s.br_bits < 8u) br_fill(c, s);
    uint32_t v = (uint32_t)s.br_val;
    uint32_t e = c.scr[VBR_SCR_OFF_CL_TREE + (v & 31u)];
    uint32_t n = huff_bits(e);
    uint32_t code_len = huff_value(e);  // 0..17
    if (code_len < 16u) {
      if (n > s.br_bits) {
        fail_truncated(s);
        return;
      }
      br_drop(s, n);
      process_single_code_length(c, s, code_len);
    } else {
      uint32_t extra_bits = code_len - 14u;
      if (n + extra_bits > s.br_bits) {
        fail_truncated(s);
        return;
      }
      uint32_t repeat_delta = (v >> n) & ((1u << extra_bits) - 1u);
      br_drop(s, n + extra_bits);
      process_repeated_code_length(c, s, code_len, repeat_delta, alphabet_size);
    }
  }
}

// libbrotli Log2Floor (despite the name: the bit width of x).
uint32_t bit_width(uint32_t x) {
  uint32_t r = 0u;
  while (x != 0u) {
    x >>= 1;
    r += 1u;
  }
  return r;
}

// libbrotli ReadHuffmanCode: reads one prefix code (RFC 7932 section 3.4 simple or 3.5 complex)
// and builds its table at scratch [root, end). Returns the table size in entries.
uint32_t read_huffman_code(const Ctx& c, DecState& s, uint32_t alphabet_size_max,
                           uint32_t alphabet_size_limit, uint32_t root, uint32_t end) {
  uint32_t hskip = br_read(c, s, 2u);
  if (s.status != VBR_DEC_OK) return 0u;

  if (hskip == 1u) {
    // ---- simple prefix code: NSYM - 1, then NSYM symbols of max_bits each ----
    s.st_simple_codes += 1u;
    uint32_t num_symbols = br_read(c, s, 2u);
    uint32_t max_bits = bit_width(alphabet_size_max - 1u);
    for (uint32_t i = 0u; i <= num_symbols; ++i) {
      uint32_t v = br_read(c, s, max_bits);
      if (s.status != VBR_DEC_OK) return 0u;
      if (v >= alphabet_size_limit) {
        fail_format(s, VBR_REFDEC_DETAIL_FORMAT_SIMPLE_ALPHABET);
        return 0u;
      }
      c.scr[VBR_SCR_OFF_SYMBOL_LISTS + i] = v;
    }
    for (uint32_t i = 0u; i < num_symbols; ++i) {
      for (uint32_t k = i + 1u; k <= num_symbols; ++k) {
        if (c.scr[VBR_SCR_OFF_SYMBOL_LISTS + i] == c.scr[VBR_SCR_OFF_SYMBOL_LISTS + k]) {
          fail_format(s, VBR_REFDEC_DETAIL_FORMAT_SIMPLE_SAME);
          return 0u;
        }
      }
    }
    if (num_symbols == 3u) num_symbols += br_read(c, s, 1u);  // tree-select bit
    if (s.status != VBR_DEC_OK) return 0u;
    if (root + 256u > end) {
      fail(s, VBR_DEC_ERR_SCRATCH, VBR_REFDEC_DETAIL_SCRATCH_TABLE);
      return 0u;
    }
    build_simple_tree(c, root, num_symbols);
    return 256u;
  }

  // ---- complex prefix code: code lengths of the code-length code (libbrotli
  //      ReadCodeLengthCodeLengths); HSKIP = 0, 2 or 3 leading entries are implicitly 0 ----
  s.st_complex_codes += 1u;
  uint32_t space = 32u;
  uint32_t num_codes = 0u;
  for (uint32_t i = 0u; i < 16u; ++i) c.scr[VBR_SCR_OFF_CL_HISTO + i] = 0u;
  for (uint32_t i = 0u; i < 18u; ++i) c.scr[VBR_SCR_OFF_CL_LENGTHS + i] = 0u;
  for (uint32_t i = hskip; i < 18u; ++i) {
    if (s.br_bits < 4u) br_fill(c, s);
    uint32_t ix = br_peek(s, 4u);  // zero padded at the end of input, like libbrotli
    uint32_t len = c.t->prefix->code_length_prefix_len[ix];
    if (len > s.br_bits) {
      fail_truncated(s);
      return 0u;
    }
    uint32_t v = c.t->prefix->code_length_prefix_value[ix];
    br_drop(s, len);
    c.scr[VBR_SCR_OFF_CL_LENGTHS + c.t->prefix->code_length_code_order[i]] = v;
    if (v != 0u) {
      space -= 32u >> v;
      num_codes += 1u;
      c.scr[VBR_SCR_OFF_CL_HISTO + v] += 1u;
      if (space - 1u >= 32u) break;  // space is 0 or wrapped around
    }
  }
  if (!(num_codes == 1u || space == 0u)) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_CL_SPACE);
    return 0u;
  }
  build_code_length_tree(c);

  // ---- symbol code lengths ----
  for (uint32_t i = 0u; i < 16u; ++i) {
    c.scr[VBR_SCR_OFF_CL_HISTO + i] = 0u;
    c.scr[VBR_SCR_OFF_NEXT_SYMBOL + i] = i;      // chain of length i is empty ...
    c.scr[VBR_SCR_OFF_SYMBOL_LISTS + i] = 0xFFFFu;  // ... its head is the 0xFFFF sentinel
  }
  s.h_symbol = 0u;
  s.h_prev_code_len = 8u;  // BROTLI_INITIAL_REPEATED_CODE_LENGTH
  s.h_repeat = 0u;
  s.h_repeat_code_len = 0u;
  s.h_space = 32768u;
  read_symbol_code_lengths(c, s, alphabet_size_limit);
  if (s.status != VBR_DEC_OK) return 0u;
  if (s.h_space != 0u) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_HUFFMAN_SPACE);
    return 0u;
  }
  return build_huffman_tree(c, s, root, end);
}

// libbrotli ReadBlockLength (RFC 7932 section 6): prefix code + 2..24 extra bits.
uint32_t read_block_length(const Ctx& c, DecState& s, uint32_t tree) {
  uint32_t code = read_symbol(c, s, tree);  // 0..25
  if (s.status != VBR_DEC_OK) return 0u;
  return (uint32_t)c.t->prefix->block_len_offset[code] +
         br_read(c, s, c.t->prefix->block_len_nbits[code]);
}

// libbrotli DecodeVarLenUint8: 0..255 in 1..11 bits.
uint32_t decode_var_len_uint8(const Ctx& c, DecState& s) {
  if (br_read(c, s, 1u) == 0u) return 0u;
  uint32_t nbits = br_read(c, s, 3u);
  if (nbits == 0u) return 1u;
  return (1u << nbits) + br_read(c, s, nbits);
}

// ================================================================================================
// Stream and meta-block headers
// ================================================================================================

// libbrotli DecodeWindowBits with large windows disabled.
void decode_window_bits(const Ctx& c, DecState& s) {
  if (br_read(c, s, 1u) == 0u) {
    s.window_bits = 16u;
    return;
  }
  uint32_t n = br_read(c, s, 3u);
  if (n != 0u) {
    s.window_bits = 17u + n;
    return;
  }
  n = br_read(c, s, 3u);
  if (n == 1u) {  // 0x11: large-window escape
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_WINDOW_BITS);
    return;
  }
  s.window_bits = n != 0u ? 8u + n : 17u;
}

// libbrotli BrotliDecoderStateMetablockBegin.
void metablock_begin(DecState& s) {
  s.mb_remaining = 0u;
  for (uint32_t t = 0u; t < 3u; ++t) {
    s.block_length[t] = VBR_REFDEC_BLOCK_SIZE_CAP;
    s.num_block_types[t] = 1u;
    s.block_type_rb[2u * t] = 1u;
    s.block_type_rb[2u * t + 1u] = 0u;
  }
}

// libbrotli DecodeMetaBlockLength: ISLAST, ISLASTEMPTY, MNIBBLES, MLEN - 1 or the metadata
// MSKIPBYTES / MSKIPLEN - 1, ISUNCOMPRESSED.
void decode_metablock_header(const Ctx& c, DecState& s) {
  s.is_last = br_read(c, s, 1u);
  s.mb_remaining = 0u;
  s.is_uncompressed = 0u;
  s.is_metadata = 0u;
  if (s.is_last != 0u) {
    if (br_read(c, s, 1u) != 0u) return;  // ISLASTEMPTY
  }
  uint32_t mnibbles = br_read(c, s, 2u) + 4u;
  if (s.status != VBR_DEC_OK) return;
  if (mnibbles == 7u) {
    // Metadata block: reserved bit, MSKIPBYTES, MSKIPLEN - 1.
    s.is_metadata = 1u;
    if (br_read(c, s, 1u) != 0u) {
      fail_format(s, VBR_REFDEC_DETAIL_FORMAT_RESERVED);
      return;
    }
    uint32_t nbytes = br_read(c, s, 2u);
    if (nbytes == 0u) return;  // empty metadata block
    uint32_t len = 0u;
    for (uint32_t i = 0u; i < nbytes; ++i) {
      uint32_t b = br_read(c, s, 8u);
      if (s.status != VBR_DEC_OK) return;
      if (i + 1u == nbytes && nbytes > 1u && b == 0u) {
        fail_format(s, VBR_REFDEC_DETAIL_FORMAT_EXUBERANT_META_NIBBLE);
        return;
      }
      len |= b << (i * 8u);
    }
    s.mb_remaining = len + 1u;
    return;
  }
  uint32_t len = 0u;
  for (uint32_t i = 0u; i < mnibbles; ++i) {
    uint32_t nib = br_read(c, s, 4u);
    if (s.status != VBR_DEC_OK) return;
    if (i + 1u == mnibbles && mnibbles > 4u && nib == 0u) {
      fail_format(s, VBR_REFDEC_DETAIL_FORMAT_EXUBERANT_NIBBLE);
      return;
    }
    len |= nib << (i * 4u);
  }
  if (s.is_last == 0u) s.is_uncompressed = br_read(c, s, 1u);
  s.mb_remaining = len + 1u;
}

// libbrotli SkipMetadataBlock (the reader is byte aligned).
void skip_metadata_block(const Ctx& c, DecState& s) {
  (void)c;
  while (s.mb_remaining > 0u && s.br_bits >= 8u) {
    br_drop(s, 8u);
    s.mb_remaining -= 1u;
  }
  // The accumulator is empty now unless the block ended inside it.
  if (s.mb_remaining > s.in_size - s.br_next) {
    s.br_next = s.in_size;
    fail_truncated(s);
    return;
  }
  s.br_next += s.mb_remaining;
  s.mb_remaining = 0u;
}

// libbrotli CopyUncompressedBlockToOutput (the reader is byte aligned; capacity was checked).
void copy_uncompressed_block(const Ctx& c, DecState& s) {
  while (s.mb_remaining > 0u && s.br_bits >= 8u) {
    c.out[s.total] = (uint8_t)(s.br_val & 0xFFu);
    s.total += 1u;
    br_drop(s, 8u);
    s.mb_remaining -= 1u;
  }
  uint32_t n = s.mb_remaining;
  uint32_t avail = s.in_size - s.br_next;
  if (n > avail) n = avail;
  for (uint32_t i = 0u; i < n; ++i) {
    c.out[s.total] = (uint8_t)in_byte(c, s.br_next);
    s.total += 1u;
    s.br_next += 1u;
  }
  s.mb_remaining -= n;
  if (s.mb_remaining != 0u) fail_truncated(s);
}

// ================================================================================================
// Compressed meta-block header
// ================================================================================================

// libbrotli InverseMoveToFrontTransform over scratch[map, map + size).
void inverse_move_to_front(const Ctx& c, uint32_t map, uint32_t size) {
  for (uint32_t k = 0u; k < 256u; ++k) c.scr[VBR_SCR_OFF_MTF + k] = k;
  for (uint32_t i = 0u; i < size; ++i) {
    uint32_t index = c.scr[map + i];  // < 256
    uint32_t value = c.scr[VBR_SCR_OFF_MTF + index];
    c.scr[map + i] = value;
    for (uint32_t k = index; k > 0u; --k) {
      c.scr[VBR_SCR_OFF_MTF + k] = c.scr[VBR_SCR_OFF_MTF + k - 1u];
    }
    c.scr[VBR_SCR_OFF_MTF] = value;
  }
}

// libbrotli DecodeContextMap: fills scratch[map, map + size) and returns NTREES.
uint32_t decode_context_map(const Ctx& c, DecState& s, uint32_t map, uint32_t size) {
  uint32_t num_trees = decode_var_len_uint8(c, s) + 1u;
  if (s.status != VBR_DEC_OK) return 0u;
  if (num_trees <= 1u) {
    for (uint32_t i = 0u; i < size; ++i) c.scr[map + i] = 0u;
    return num_trees;
  }
  s.st_nontrivial_cmaps += 1u;
  // RLEMAX: libbrotli peeks 5 bits even when only 1 is used.
  if (s.br_bits < 5u) br_fill(c, s);
  if (s.br_bits < 5u) {
    fail_truncated(s);
    return 0u;
  }
  uint32_t max_run_length_prefix = 0u;
  uint32_t bits = br_peek(s, 5u);
  if ((bits & 1u) != 0u) {
    max_run_length_prefix = (bits >> 1) + 1u;
    br_drop(s, 5u);
    s.st_cmap_rle += 1u;
  } else {
    br_drop(s, 1u);
  }
  uint32_t alphabet_size = num_trees + max_run_length_prefix;
  read_huffman_code(c, s, alphabet_size, alphabet_size, VBR_SCR_OFF_CMAP_TREE,
                    VBR_SCR_OFF_CMAP_TREE + VBR_SCR_WORDS_CMAP_TREE);
  if (s.status != VBR_DEC_OK) return 0u;
  uint32_t i = 0u;
  while (i < size) {  // every iteration writes >= 1 entry
    uint32_t code = read_symbol(c, s, VBR_SCR_OFF_CMAP_TREE);
    if (s.status != VBR_DEC_OK) return 0u;
    if (code == 0u) {
      c.scr[map + i] = 0u;
      i += 1u;
    } else if (code > max_run_length_prefix) {
      c.scr[map + i] = code - max_run_length_prefix;
      i += 1u;
    } else {
      // Run of (1 << code) + extra zeros.
      uint32_t reps = (1u << code) + br_read(c, s, code);
      if (s.status != VBR_DEC_OK) return 0u;
      if (i + reps > size) {
        fail_format(s, VBR_REFDEC_DETAIL_FORMAT_CONTEXT_MAP_REPEAT);
        return 0u;
      }
      for (uint32_t k = 0u; k < reps; ++k) c.scr[map + i + k] = 0u;
      i += reps;
    }
  }
  if (br_read(c, s, 1u) != 0u) {  // IMTF
    inverse_move_to_front(c, map, size);
    s.st_cmap_imtf += 1u;
  }
  return num_trees;
}

// libbrotli HuffmanTreeGroupDecode: num_trees codes packed into scratch [codes, codes_end);
// the root offset of tree i goes to scratch[roots + i].
void decode_tree_group(const Ctx& c, DecState& s, uint32_t alphabet_size, uint32_t num_trees,
                       uint32_t roots, uint32_t codes, uint32_t codes_end) {
  uint32_t next = codes;
  for (uint32_t i = 0u; i < num_trees; ++i) {
    uint32_t size = read_huffman_code(c, s, alphabet_size, alphabet_size, next, codes_end);
    if (s.status != VBR_DEC_OK) return;
    c.scr[roots + i] = next;
    next += size;
  }
}

// libbrotli DetectTrivialLiteralBlockTypes.
void detect_trivial_literal_block_types(const Ctx& c, DecState& s) {
  for (uint32_t i = 0u; i < 8u; ++i) c.scr[VBR_SCR_OFF_TRIVIAL_LIT + i] = 0u;
  for (uint32_t bt = 0u; bt < s.num_block_types[0]; ++bt) {
    uint32_t slice = VBR_SCR_OFF_LIT_CMAP + (bt << 6);
    uint32_t sample = c.scr[slice];
    uint32_t diff = 0u;
    for (uint32_t k = 0u; k < 64u; ++k) diff |= c.scr[slice + k] ^ sample;
    if (diff == 0u) c.scr[VBR_SCR_OFF_TRIVIAL_LIT + (bt >> 5)] |= 1u << (bt & 31u);
  }
}

// libbrotli PrepareLiteralDecoding for the current literal block type.
void prepare_literal_decoding(const Ctx& c, DecState& s) {
  uint32_t bt = s.block_type_rb[1];
  s.lit_cmap_off = VBR_SCR_OFF_LIT_CMAP + (bt << 6);
  s.lit_trivial = (c.scr[VBR_SCR_OFF_TRIVIAL_LIT + (bt >> 5)] >> (bt & 31u)) & 1u;
  s.lit_tree = c.scr[VBR_SCR_OFF_HTREE_LIT + c.scr[s.lit_cmap_off]];
  s.lit_lut_off = (c.scr[VBR_SCR_OFF_CONTEXT_MODES + bt] & 3u) << 9;
}

// Everything between MLEN / ISUNCOMPRESSED and the first command (RFC 7932 section 9.2).
void decode_compressed_header(const Ctx& c, DecState& s) {
  for (uint32_t t = 0u; t < 3u; ++t) {
    uint32_t n = decode_var_len_uint8(c, s) + 1u;  // NBLTYPES
    if (s.status != VBR_DEC_OK) return;
    s.num_block_types[t] = n;
    if (n > s.st_max_block_types) s.st_max_block_types = n;
    if (n < 2u) continue;
    uint32_t type_tree = VBR_SCR_OFF_BTYPE_TREES + t * VBR_REFDEC_BTYPE_TREE_WORDS;
    uint32_t len_tree = VBR_SCR_OFF_BLEN_TREES + t * VBR_REFDEC_BLEN_TREE_WORDS;
    read_huffman_code(c, s, n + 2u, n + 2u, type_tree, type_tree + VBR_REFDEC_BTYPE_TREE_WORDS);
    if (s.status != VBR_DEC_OK) return;
    read_huffman_code(c, s, 26u, 26u, len_tree, len_tree + VBR_REFDEC_BLEN_TREE_WORDS);
    if (s.status != VBR_DEC_OK) return;
    s.block_length[t] = read_block_length(c, s, len_tree);
    if (s.status != VBR_DEC_OK) return;
  }

  uint32_t bits = br_read(c, s, 6u);
  s.npostfix = bits & 3u;
  s.ndirect = (bits >> 2) << s.npostfix;
  if (s.npostfix > s.st_max_npostfix) s.st_max_npostfix = s.npostfix;
  if (s.ndirect > s.st_max_ndirect) s.st_max_ndirect = s.ndirect;
  for (uint32_t bt = 0u; bt < s.num_block_types[0]; ++bt) {
    c.scr[VBR_SCR_OFF_CONTEXT_MODES + bt] = br_read(c, s, 2u);
  }
  if (s.status != VBR_DEC_OK) return;

  s.num_lit_trees = decode_context_map(c, s, VBR_SCR_OFF_LIT_CMAP, s.num_block_types[0] << 6);
  if (s.status != VBR_DEC_OK) return;
  detect_trivial_literal_block_types(c, s);
  s.dist_alphabet_size = 16u + s.ndirect + (24u << (s.npostfix + 1u));
  s.num_dist_trees = decode_context_map(c, s, VBR_SCR_OFF_DIST_CMAP, s.num_block_types[2] << 2);
  if (s.status != VBR_DEC_OK) return;

  decode_tree_group(c, s, 256u, s.num_lit_trees, VBR_SCR_OFF_HTREE_LIT, VBR_SCR_OFF_LIT_CODES,
                    VBR_SCR_OFF_LIT_CODES + VBR_SCR_WORDS_LIT_CODES);
  if (s.status != VBR_DEC_OK) return;
  decode_tree_group(c, s, 704u, s.num_block_types[1], VBR_SCR_OFF_HTREE_CMD,
                    VBR_SCR_OFF_CMD_CODES, VBR_SCR_OFF_CMD_CODES + VBR_SCR_WORDS_CMD_CODES);
  if (s.status != VBR_DEC_OK) return;
  decode_tree_group(c, s, s.dist_alphabet_size, s.num_dist_trees, VBR_SCR_OFF_HTREE_DIST,
                    VBR_SCR_OFF_DIST_CODES, VBR_SCR_OFF_DIST_CODES + VBR_SCR_WORDS_DIST_CODES);
  if (s.status != VBR_DEC_OK) return;

  // libbrotli BROTLI_STATE_BEFORE_COMPRESSED_METABLOCK_BODY.
  prepare_literal_decoding(c, s);
  s.dist_cmap_off = VBR_SCR_OFF_DIST_CMAP;
  s.cmd_tree = c.scr[VBR_SCR_OFF_HTREE_CMD];
}

// ================================================================================================
// Meta-block body
// ================================================================================================

// libbrotli DecodeBlockTypeAndLength for category t (0 = L, 1 = I, 2 = D).
void decode_block_switch(const Ctx& c, DecState& s, uint32_t t) {
  uint32_t max_block_type = s.num_block_types[t];
  if (max_block_type <= 1u) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_BLOCK_SWITCH);
    return;
  }
  uint32_t block_type =
      read_symbol(c, s, VBR_SCR_OFF_BTYPE_TREES + t * VBR_REFDEC_BTYPE_TREE_WORDS);
  if (s.status != VBR_DEC_OK) return;
  uint32_t len = read_block_length(c, s, VBR_SCR_OFF_BLEN_TREES + t * VBR_REFDEC_BLEN_TREE_WORDS);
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

// Decodes `count` literals (count <= mb_remaining <= out_capacity - total, checked).
void decode_literals(const Ctx& c, DecState& s, uint32_t count) {
  uint32_t p1 = s.total >= 1u ? (uint32_t)c.out[s.total - 1u] : 0u;
  uint32_t p2 = s.total >= 2u ? (uint32_t)c.out[s.total - 2u] : 0u;
  for (uint32_t k = 0u; k < count; ++k) {
    if (s.block_length[0] == 0u) {
      decode_block_switch(c, s, 0u);
      if (s.status != VBR_DEC_OK) return;
      prepare_literal_decoding(c, s);
      s.st_lit_switches += 1u;
    }
    uint32_t tree = s.lit_tree;
    if (s.lit_trivial == 0u) {
      uint32_t context = (uint32_t)c.t->prefix->context_lut[s.lit_lut_off + p1] |
                         (uint32_t)c.t->prefix->context_lut[s.lit_lut_off + 256u + p2];
      tree = c.scr[VBR_SCR_OFF_HTREE_LIT + c.scr[s.lit_cmap_off + context]];
    }
    uint32_t literal = read_symbol(c, s, tree);
    if (s.status != VBR_DEC_OK) return;
    c.out[s.total] = (uint8_t)literal;
    s.total += 1u;
    p2 = p1;
    p1 = literal;
    s.block_length[0] -= 1u;
  }
}

// libbrotli TakeDistanceFromRingBuffer for distance codes 0..15 (RFC 7932 section 4).
void take_distance_from_ring_buffer(DecState& s, uint32_t code) {
  if (code <= 3u) {
    // Codes 0..3: last, 2nd, 3rd, 4th last distance. Code 0 does not push a new entry: the
    // index is pre-decremented here and re-incremented by the push (or the dictionary path).
    s.dist_context = 1u >> code;
    s.distance = s.dist_rb[(s.dist_rb_idx + 3u - code) & 3u];
    s.dist_rb_idx -= s.dist_context;
  } else {
    // Codes 4..9: last distance -1, +1, -2, +2, -3, +3; codes 10..15: same on the 2nd last.
    uint32_t index_delta = 3u;
    uint32_t base = code - 10u;
    if (code < 10u) {
      base = code - 4u;
    } else {
      index_delta = 2u;
    }
    int32_t delta = (int32_t)((0x605142u >> (4u * base)) & 0xFu) - 3;
    int32_t d = (int32_t)s.dist_rb[(s.dist_rb_idx + index_delta) & 3u] + delta;
    s.distance = d <= 0 ? VBR_REFDEC_INVALID_DISTANCE : (uint32_t)d;
  }
}

// libbrotli ReadDistanceInternal: distance tree of the current block type and context.
void read_distance(const Ctx& c, DecState& s) {
  uint32_t tree = c.scr[VBR_SCR_OFF_HTREE_DIST + c.scr[s.dist_cmap_off + s.dist_context]];
  uint32_t code = read_symbol(c, s, tree);
  if (s.status != VBR_DEC_OK) return;
  s.block_length[2] -= 1u;
  s.dist_context = 0u;
  if (code < 16u) {
    take_distance_from_ring_buffer(s, code);
  } else if (code < 16u + s.ndirect) {
    s.distance = code - 15u;  // direct distance codes 1..NDIRECT
  } else {
    uint32_t dcode = code - s.ndirect - 16u;
    uint32_t postfix = dcode & ((1u << s.npostfix) - 1u);
    uint32_t hcode = dcode >> s.npostfix;
    uint32_t ndistbits = 1u + (hcode >> 1);  // 1..24
    uint32_t offset = ((2u + (hcode & 1u)) << ndistbits) - 4u;
    uint32_t extra = br_read(c, s, ndistbits);
    s.distance = ((offset + extra) << s.npostfix) + postfix + s.ndirect + 1u;
  }
}

// Static dictionary reference (RFC 7932 section 8; libbrotli ProcessCommandsInternal +
// BrotliTransformDictionaryWord, mirroring src/shaders/common/static_dict.glsl).
void copy_dictionary_word(const Ctx& c, DecState& s, uint32_t max_distance) {
  if (s.distance > VBR_REFDEC_MAX_ALLOWED_DISTANCE) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_DISTANCE);
    return;
  }
  uint32_t word_len = s.copy_length;
  if (word_len < VBR_DICT_MIN_LEN || word_len > VBR_DICT_MAX_LEN) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_DICTIONARY);
    return;
  }
  uint32_t shift = c.t->dict_lut->size_bits_by_length[word_len];
  if (shift == 0u) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_DICTIONARY);
    return;
  }
  uint32_t address = s.distance - max_distance - 1u;
  uint32_t word_idx = address & ((1u << shift) - 1u);
  uint32_t transform_idx = address >> shift;
  s.dist_rb_idx += s.dist_context;  // compensate the code-0 pre-decrement (no push)
  if (transform_idx >= VBR_NUM_TRANSFORMS) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_TRANSFORM);
    return;
  }
  uint32_t word = c.t->dict_lut->offsets_by_length[word_len] + word_idx * word_len;
  TransformEntry te = c.t->transforms[transform_idx];

  // Transform into a zero-filled local buffer (prefix, word, uppercase, suffix).
  uint32_t tmp[VBR_TRANSFORM_OUT_STRIDE];
  for (uint32_t i = 0u; i < VBR_TRANSFORM_OUT_STRIDE; ++i) tmp[i] = 0u;
  uint32_t n = 0u;
  for (uint32_t k = 0u; k < (uint32_t)te.prefix_len; ++k) {
    tmp[n] = c.t->affixes[(uint32_t)te.prefix_off + k];
    n += 1u;
  }
  int32_t len = (int32_t)word_len;
  uint32_t op = te.op;
  if (op <= 9u) {
    len -= (int32_t)op;  // identity / OMIT_LAST_1..9 (len may become <= 0)
  } else if (op >= 12u && op <= 20u) {
    uint32_t skip = op - 11u;  // OMIT_FIRST_1..9
    word += skip;
    len -= (int32_t)skip;
  }
  for (int32_t i = 0; i < len; ++i) {
    tmp[n] = c.t->dict[word + (uint32_t)i];
    n += 1u;
  }
  if (op == 10u || op == 11u) {
    // UPPERCASE_FIRST / UPPERCASE_ALL (libbrotli ToUpperCase over UTF-8-ish bytes). The word
    // part is tmp[n - len, n); a rune may touch up to 2 bytes past it (overwritten by the
    // suffix or beyond the returned length, exactly as in libbrotli).
    uint32_t p = n - (uint32_t)len;
    int32_t remaining = op == 10u ? 1 : len;
    while (remaining > 0) {
      uint32_t ch = tmp[p];
      int32_t step = 1;
      if (ch < 0xC0u) {
        if (ch >= 0x61u && ch <= 0x7Au) tmp[p] = ch ^ 32u;
      } else if (ch < 0xE0u) {
        tmp[p + 1u] ^= 32u;
        step = 2;
      } else {
        tmp[p + 2u] ^= 5u;
        step = 3;
      }
      p += (uint32_t)step;
      remaining -= step;
    }
  }
  for (uint32_t k = 0u; k < (uint32_t)te.suffix_len; ++k) {
    tmp[n] = c.t->affixes[(uint32_t)te.suffix_off + k];
    n += 1u;
  }

  if (n == 0u && s.distance <= 120u) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_TRANSFORM);
    return;
  }
  if (n > s.mb_remaining) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH);
    return;
  }
  for (uint32_t k = 0u; k < n; ++k) c.out[s.total + k] = (uint8_t)tmp[k];
  s.total += n;
  s.mb_remaining -= n;
  s.st_dict_refs += 1u;
}

// LZ77 back-reference: distance <= min(total, window - 16).
void copy_back_reference(const Ctx& c, DecState& s) {
  uint32_t len = s.copy_length;
  if (len > s.mb_remaining) {
    fail_format(s, VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH);
    return;
  }
  s.dist_rb[s.dist_rb_idx & 3u] = s.distance;
  s.dist_rb_idx += 1u;
  s.mb_remaining -= len;
  uint32_t src = s.total - s.distance;
  for (uint32_t k = 0u; k < len; ++k) c.out[s.total + k] = c.out[src + k];  // overlap = RLE
  s.total += len;
}

// libbrotli ProcessCommandsInternal: insert&copy commands until MLEN bytes are produced.
void process_commands(const Ctx& c, DecState& s) {
  while (s.status == VBR_DEC_OK && s.mb_remaining != 0u) {
    if (s.block_length[1] == 0u) {
      decode_block_switch(c, s, 1u);
      if (s.status != VBR_DEC_OK) return;
      s.cmd_tree = c.scr[VBR_SCR_OFF_HTREE_CMD + s.block_type_rb[3]];
      s.st_cmd_switches += 1u;
    }
    uint32_t cmd_code = read_symbol(c, s, s.cmd_tree);
    if (s.status != VBR_DEC_OK) return;
    CmdLutEntry cmd = c.t->prefix->cmd[cmd_code];
    uint32_t insert_len = (uint32_t)cmd.insert_off + br_read(c, s, cmd.insert_extra);
    s.copy_length = (uint32_t)cmd.copy_off + br_read(c, s, cmd.copy_extra);
    if (s.status != VBR_DEC_OK) return;
    s.dist_context = cmd.context;
    s.block_length[1] -= 1u;
    s.st_commands += 1u;

    if (insert_len != 0u) {
      if (insert_len > s.mb_remaining) {
        fail_format(s, VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH);
        return;
      }
      s.mb_remaining -= insert_len;
      decode_literals(c, s, insert_len);
      if (s.status != VBR_DEC_OK) return;
      if (s.mb_remaining == 0u) return;  // the meta-block ends after the literals
    }

    if (cmd.dist_code == 0u) {
      // Implicit distance code 0: reuse the last distance without pushing it.
      s.dist_context = 1u;
      s.dist_rb_idx -= 1u;
      s.distance = s.dist_rb[s.dist_rb_idx & 3u];
    } else {
      if (s.block_length[2] == 0u) {
        decode_block_switch(c, s, 2u);
        if (s.status != VBR_DEC_OK) return;
        s.dist_cmap_off = VBR_SCR_OFF_DIST_CMAP + (s.block_type_rb[5] << 2);
        s.st_dist_switches += 1u;
      }
      read_distance(c, s);
      if (s.status != VBR_DEC_OK) return;
    }

    uint32_t max_distance =
        s.total < s.max_backward_distance ? s.total : s.max_backward_distance;
    if (s.distance > max_distance) {
      copy_dictionary_word(c, s, max_distance);
    } else {
      copy_back_reference(c, s);
    }
  }
}

}  // namespace

// ================================================================================================
// Entry point (libbrotli BrotliDecoderDecompressStream's state machine, straight line)
// ================================================================================================

DecodeResult decode(const uint32_t* in_words, uint32_t in_size, uint8_t* out,
                    uint32_t out_capacity, uint32_t* scratch, const Tables& t,
                    DecStats* stats) {
  Ctx c{in_words, out, scratch, &t};
  DecState s{};  // GLSL: zero-initialise every field
  s.in_size = in_size;
  s.out_capacity = out_capacity;
  s.status = VBR_DEC_OK;
  s.dist_rb[0] = 16u;
  s.dist_rb[1] = 15u;
  s.dist_rb[2] = 11u;
  s.dist_rb[3] = 4u;
  s.dist_rb_idx = 0u;

  decode_window_bits(c, s);
  s.max_backward_distance = (1u << s.window_bits) - 16u;  // BROTLI_WINDOW_GAP

  // One meta-block per iteration; each header consumes >= 2 bits, so <= 4 * in_size iterations.
  while (s.status == VBR_DEC_OK) {
    metablock_begin(s);
    decode_metablock_header(c, s);
    if (s.status != VBR_DEC_OK) break;
    s.st_metablocks += 1u;
    if (s.is_metadata != 0u || s.is_uncompressed != 0u) {
      br_jump_to_byte_boundary(s, VBR_REFDEC_DETAIL_FORMAT_PADDING);
      if (s.status != VBR_DEC_OK) break;
    }
    if (s.is_metadata != 0u) {
      s.st_metadata_blocks += 1u;
      skip_metadata_block(c, s);
    } else if (s.mb_remaining != 0u) {
      if (s.mb_remaining > s.out_capacity - s.total) {
        fail(s, VBR_DEC_ERR_OUTPUT_OVERFLOW, VBR_REFDEC_DETAIL_OUTPUT_OVERFLOW);
        break;
      }
      if (s.is_uncompressed != 0u) {
        s.st_uncompressed_blocks += 1u;
        copy_uncompressed_block(c, s);
      } else {
        decode_compressed_header(c, s);
        if (s.status != VBR_DEC_OK) break;
        process_commands(c, s);
      }
    }
    if (s.status != VBR_DEC_OK) break;
    if (s.is_last != 0u) {
      br_jump_to_byte_boundary(s, VBR_REFDEC_DETAIL_FORMAT_PADDING);
      break;
    }
  }

  DecodeResult r;
  r.status = s.status;
  r.out_size = s.total;
  r.in_consumed = br_consumed(s);
  r.detail = s.detail;
  if (r.status == VBR_DEC_OK && r.in_consumed < in_size) {
    r.status = VBR_DEC_ERR_TRAILING_DATA;
    r.detail = in_size - r.in_consumed;
  }
  if (stats != nullptr) {
    stats->metablocks += s.st_metablocks;
    stats->metadata_blocks += s.st_metadata_blocks;
    stats->uncompressed_blocks += s.st_uncompressed_blocks;
    stats->commands += s.st_commands;
    stats->dict_ref_commands += s.st_dict_refs;
    stats->literal_block_switches += s.st_lit_switches;
    stats->command_block_switches += s.st_cmd_switches;
    stats->distance_block_switches += s.st_dist_switches;
    stats->context_maps_nontrivial += s.st_nontrivial_cmaps;
    stats->context_map_rle += s.st_cmap_rle;
    stats->context_map_imtf += s.st_cmap_imtf;
    stats->complex_prefix_codes += s.st_complex_codes;
    stats->simple_prefix_codes += s.st_simple_codes;
    if (s.st_max_block_types > stats->max_num_block_types) {
      stats->max_num_block_types = s.st_max_block_types;
    }
    if (s.window_bits > stats->window_bits) stats->window_bits = s.window_bits;
    if (s.st_max_npostfix > stats->max_npostfix) stats->max_npostfix = s.st_max_npostfix;
    if (s.st_max_ndirect > stats->max_ndirect) stats->max_ndirect = s.st_max_ndirect;
  }
  return r;
}

// ================================================================================================
// Host-side helpers (outside the shader-shaped core)
// ================================================================================================

namespace {
struct DefaultTables {
  StaticTables st;
  PrefixCodeLUT lut;
  Tables t;
  DefaultTables() : st(build_static_tables()), lut(build_prefix_code_lut()) {
    t.dict = st.dict.data();
    t.dict_lut = &st.lut;
    t.transforms = st.transforms.data();
    t.affixes = st.affixes.data();
    t.prefix = &lut;
  }
};
}  // namespace

const Tables& default_tables() {
  static const DefaultTables tables;
  return tables.t;
}

std::optional<std::vector<uint8_t>> decode_bytes(std::span<const uint8_t> in, size_t cap) {
  if (in.size() > 0xFFFFFFF0u || cap > 0xFFFFFFFFu) return std::nullopt;
  std::vector<uint32_t> in_words((in.size() + 3u) / 4u + 2u, 0u);
  if (!in.empty()) std::memcpy(in_words.data(), in.data(), in.size());
  std::vector<uint32_t> scratch(VBR_DEC_SCRATCH_BYTES / 4u);
  std::vector<uint8_t> out(cap);
  DecodeResult r = decode(in_words.data(), static_cast<uint32_t>(in.size()), out.data(),
                          static_cast<uint32_t>(cap), scratch.data(), default_tables());
  if (r.status != VBR_DEC_OK) return std::nullopt;
  out.resize(r.out_size);
  return out;
}

}  // namespace vbr::refdec
