// CPU side of the prefix-code serializer test: libbrotli oracle, bit writer, RFC 7932 reader,
// test-case generators. See treeser_ref.h.
#include "treeser_ref.h"

#include "enc/brotli_bit_stream.h"  // BrotliStoreHuffmanTree (libbrotli internal)
#include "enc/entropy_encode.h"     // BrotliCreateHuffmanTree, BrotliOptimizeHuffmanCountsForRle

#include <algorithm>
#include <cmath>
#include <iterator>
#include <tuple>
#include <cstring>
#include <random>

namespace treeser {

// ---- bit writer ----------------------------------------------------------------------------------
void BitWriter::put(uint32_t nbits, uint64_t bits) {
  if (nbits == 0) return;
  if (nbits < 64) bits &= (uint64_t(1) << nbits) - 1;
  const uint64_t end = bit_pos + nbits;
  bytes.resize(size_t((end + 7) / 8), 0);
  for (uint32_t i = 0; i < nbits; ++i, ++bit_pos)
    if ((bits >> i) & 1u) bytes[size_t(bit_pos >> 3)] |= uint8_t(1u << (bit_pos & 7));
}

void pack_entries(const vbr::BitpackEntry* entries, uint32_t count, BitWriter* w) {
  for (uint32_t i = 0; i < count; ++i) w->put(std::min(entries[i].nbits, 32u), entries[i].bits);
}

// ---- oracle --------------------------------------------------------------------------------------
// Port of StoreSimpleHuffmanTree (c/enc/brotli_bit_stream.c, file-static there).
static void store_simple_tree(const uint8_t* depths, size_t symbols[4], size_t num_symbols,
                              size_t max_bits, BitWriter* w) {
  w->put(2, 1);
  w->put(2, num_symbols - 1);
  for (size_t i = 0; i < num_symbols; i++)
    for (size_t j = i + 1; j < num_symbols; j++)
      if (depths[symbols[j]] < depths[symbols[i]]) std::swap(symbols[j], symbols[i]);
  for (size_t i = 0; i < num_symbols; ++i) w->put(uint32_t(max_bits), symbols[i]);
  if (num_symbols == 4) w->put(1, depths[symbols[0]] == 1 ? 1 : 0);
}

void libbrotli_store_tree(const std::vector<uint8_t>& lengths, uint32_t alphabet_bits,
                          uint32_t single_symbol, BitWriter* w) {
  // BuildAndStoreHuffmanTree's symbol scan (on lengths instead of the histogram: a symbol is used
  // iff its count is non-zero iff its depth is non-zero, for >= 2 used symbols).
  size_t count = 0;
  size_t s4[4] = {single_symbol, 0, 0, 0};
  for (size_t i = 0; i < lengths.size(); i++) {
    if (lengths[i]) {
      if (count < 4) {
        s4[count] = i;
      } else if (count > 4) {
        break;
      }
      count++;
    }
  }
  if (count <= 1) {
    w->put(4, 1);
    w->put(alphabet_bits, s4[0]);
    return;
  }
  if (count <= 4) {
    store_simple_tree(lengths.data(), s4, count, alphabet_bits, w);
    return;
  }
  // libbrotli itself, writing straight into the stream at the current bit position.
  HuffmanTree pool[2 * BROTLI_CODE_LENGTH_CODES + 1];
  size_t storage_ix = size_t(w->bit_pos);
  w->bytes.resize(size_t(w->bit_pos / 8) + 2048, 0);  // <= 19*4+2 + 704*8 bits, + 8 B slack
  BrotliStoreHuffmanTree(lengths.data(), lengths.size(), pool, &storage_ix, w->bytes.data());
  w->bit_pos = storage_ix;
  w->bytes.resize(size_t((w->bit_pos + 7) / 8));
}

// ---- reader --------------------------------------------------------------------------------------
namespace {

struct BitReader {
  const std::vector<uint8_t>& b;
  uint64_t pos;
  uint64_t end;
  bool overrun = false;
  uint32_t get(uint32_t n) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < n; ++i, ++pos) {
      if (pos >= end) {
        overrun = true;
        continue;
      }
      v |= uint32_t((b[size_t(pos >> 3)] >> (pos & 7)) & 1u) << i;
    }
    return v;
  }
  uint32_t peek(uint32_t n) {
    const uint64_t save = pos;
    const bool ov = overrun;
    const uint32_t v = get(n);
    pos = save;
    overrun = ov;
    return v;
  }
};

// Canonical prefix code over `lengths` (RFC 7932 §3.2), decoded bit by bit (MSB of the canonical
// code first, which is the order the bits appear in the stream).
struct Canonical {
  std::vector<uint32_t> code;  // canonical code value per symbol
  std::vector<uint8_t> len;
  explicit Canonical(const std::vector<uint8_t>& l) : code(l.size(), 0), len(l) {
    uint32_t bl_count[16] = {0}, next_code[16] = {0};
    for (uint8_t d : l) ++bl_count[d];
    bl_count[0] = 0;
    uint32_t c = 0;
    for (int b = 1; b < 16; ++b) {
      c = (c + bl_count[b - 1]) << 1;
      next_code[b] = c;
    }
    for (size_t s = 0; s < l.size(); ++s)
      if (l[s]) code[s] = next_code[l[s]]++;
  }
  // Returns the decoded symbol or -1.
  int read(BitReader& r) const {
    uint32_t acc = 0;
    for (uint32_t n = 1; n <= 15; ++n) {
      acc = (acc << 1) | r.get(1);
      for (size_t s = 0; s < len.size(); ++s)
        if (len[s] == n && code[s] == acc) return int(s);
    }
    return -1;
  }
};

}  // namespace

bool read_prefix_code(const std::vector<uint8_t>& bytes, uint64_t bit_pos, uint64_t bit_end,
                      uint32_t alphabet_size, uint32_t alphabet_bits, ParsedCode* out,
                      std::string* err) {
  BitReader r{bytes, bit_pos, std::min<uint64_t>(bit_end, uint64_t(bytes.size()) * 8)};
  *out = ParsedCode{};
  out->lengths.assign(alphabet_size, 0);
  const uint32_t hskip = r.get(2);
  if (hskip == 1) {  // §3.4 simple prefix code
    out->simple = true;
    out->nsym = r.get(2) + 1;
    for (uint32_t i = 0; i < out->nsym; ++i) {
      const uint32_t s = r.get(alphabet_bits);
      if (s >= alphabet_size) { *err = "simple: symbol >= alphabet size"; return false; }
      for (uint32_t p : out->symbols)
        if (p == s) { *err = "simple: duplicate symbol"; return false; }
      out->symbols.push_back(s);
    }
    static const uint8_t kShapes[5][4] = {{0}, {0}, {1, 1}, {1, 2, 2}, {2, 2, 2, 2}};
    const uint8_t* shape = kShapes[out->nsym];
    static const uint8_t kShape4b[4] = {1, 2, 3, 3};
    if (out->nsym == 4 && r.get(1)) shape = kShape4b;
    for (uint32_t i = 0; i < out->nsym; ++i) out->lengths[out->symbols[i]] = shape[i];
  } else {  // §3.5 complex prefix code
    // Code lengths of the code-length code, in kCodeLengthCodeOrder, with the RFC's static code
    // (bits parsed right to left: 0:"00" 1:"0111" 2:"011" 3:"10" 4:"01" 5:"1111").
    static const uint8_t kOrder[18] = {1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static const uint32_t kVal[6] = {0x0, 0x7, 0x3, 0x2, 0x1, 0xF};
    static const uint32_t kLen[6] = {2, 4, 3, 2, 2, 4};
    std::vector<uint8_t> cl(18, 0);
    int space = 32, num_codes = 0;
    for (uint32_t i = hskip; i < 18; ++i) {
      const uint32_t p = r.peek(4);
      int v = -1;
      for (int s = 0; s < 6; ++s)
        if ((p & ((1u << kLen[s]) - 1)) == kVal[s]) v = s;
      r.get(kLen[v]);
      cl[kOrder[i]] = uint8_t(v);
      if (v != 0) {
        space -= 32 >> v;
        ++num_codes;
        if (space <= 0) break;
      }
    }
    if (!(num_codes == 1 || space == 0)) { *err = "complex: code-length code not complete"; return false; }
    int single = -1;
    if (num_codes == 1)
      for (int s = 0; s < 18; ++s)
        if (cl[s]) single = s;
    const Canonical clc(cl);
    // ReadSymbolCodeLengths.
    uint32_t symbol = 0, prev_code_len = 8, repeat = 0, repeat_code_len = 0;
    int32_t sp = 32768;
    while (symbol < alphabet_size && sp > 0) {
      const int c = single >= 0 ? single : clc.read(r);  // a single code is read with 0 bits
      if (c < 0) { *err = "complex: bad code-length symbol"; return false; }
      if (c < 16) {
        repeat = 0;
        out->lengths[symbol] = uint8_t(c);
        if (c != 0) {
          prev_code_len = uint32_t(c);
          sp -= 32768 >> c;
        }
        ++symbol;
      } else {
        const uint32_t extra_bits = c == 16 ? 2 : 3;
        const uint32_t new_len = c == 16 ? prev_code_len : 0;
        if (repeat_code_len != new_len) {
          repeat = 0;
          repeat_code_len = new_len;
        }
        const uint32_t old_repeat = repeat;
        if (repeat > 0) {
          repeat -= 2;
          repeat <<= extra_bits;
        }
        repeat += r.get(extra_bits) + 3;
        const uint32_t delta = repeat - old_repeat;
        if (symbol + delta > alphabet_size) { *err = "complex: repeat past alphabet"; return false; }
        for (uint32_t k = 0; k < delta; ++k) out->lengths[symbol + k] = uint8_t(repeat_code_len);
        symbol += delta;
        if (repeat_code_len != 0) sp -= int32_t(delta << (15 - repeat_code_len));
      }
    }
    if (sp != 0) { *err = "complex: code space not exactly filled"; return false; }
  }
  if (r.overrun) { *err = "read past the end of the code's bits"; return false; }
  out->bits_consumed = r.pos - bit_pos;
  return true;
}

bool parsed_matches(const std::vector<uint8_t>& lengths, uint32_t single_symbol,
                    const ParsedCode& parsed, std::string* err) {
  uint32_t used = 0, first = single_symbol;
  for (size_t i = 0; i < lengths.size(); ++i)
    if (lengths[i] && used++ == 0) first = uint32_t(i);
  if (used <= 1) {
    if (!parsed.simple || parsed.nsym != 1 || parsed.symbols[0] != first) {
      *err = "expected a 1-symbol simple code for symbol " + std::to_string(first);
      return false;
    }
    return true;
  }
  if (parsed.simple != (used <= 4)) { *err = "simple/complex choice differs"; return false; }
  if (parsed.lengths != lengths) { *err = "decoded code lengths differ"; return false; }
  return true;
}

// ---- test inputs ---------------------------------------------------------------------------------
std::vector<uint8_t> libbrotli_depths(const std::vector<uint32_t>& counts, int tree_limit) {
  std::vector<uint8_t> depth(counts.size(), 0);
  std::vector<HuffmanTree> pool(2 * counts.size() + 1);
  bool any = false;
  for (uint32_t c : counts) any |= c != 0;
  if (any) BrotliCreateHuffmanTree(counts.data(), counts.size(), tree_limit, pool.data(), depth.data());
  return depth;
}

namespace {

void add(std::vector<TreeCase>* v, std::vector<uint8_t> lengths, std::string kind,
         uint32_t single_symbol = 0, uint32_t abits = 0xFFFFFFFFu) {
  TreeCase c;
  c.alphabet_bits = abits != 0xFFFFFFFFu ? abits : vbr::treeser_alphabet_bits(uint32_t(lengths.size()));
  c.lengths = std::move(lengths);
  c.single_symbol = single_symbol;
  c.kind = std::move(kind);
  v->push_back(std::move(c));
}

// Random complete code with `n` leaves (n >= 2): split random leaves until n leaves, depth <= 15.
std::vector<uint8_t> random_complete_lengths(uint32_t n, std::mt19937_64& rng) {
  std::vector<uint8_t> d = {1, 1};
  while (d.size() < n) {
    std::vector<size_t> cand;
    for (size_t i = 0; i < d.size(); ++i)
      if (d[i] < 15) cand.push_back(i);
    const size_t i = cand[rng() % cand.size()];
    ++d[i];
    d.push_back(d[i]);
  }
  return d;
}

}  // namespace

std::vector<TreeCase> make_cases(uint32_t random_count, uint64_t seed) {
  std::vector<TreeCase> v;
  std::mt19937_64 rng(seed);
  const uint32_t kSizes[] = {256, 704, 64, 26, 258, 18, 50, 51, 520, 16, 5, 1, 2, 3, 4, 703, 100};

  // 0 / 1 used symbols (all-zero lengths use single_symbol; one non-zero length is libbrotli's
  // single-symbol depth 1).
  for (uint32_t a : {1u, 2u, 26u, 256u, 704u}) {
    add(&v, std::vector<uint8_t>(a, 0), "zero_used", 0);
    add(&v, std::vector<uint8_t>(a, 0), "zero_used_single", a - 1);
    std::vector<uint8_t> l(a, 0);
    l[a / 2] = 1;
    add(&v, l, "one_used");
  }
  // 2..4 used symbols: every shape, symbol orders permuted.
  {
    const std::vector<std::vector<uint8_t>> shapes = {{1, 1}, {1, 2, 2}, {2, 2, 2, 2}, {1, 2, 3, 3}};
    for (uint32_t a : {4u, 26u, 256u, 704u}) {
      for (const auto& sh : shapes) {
        std::vector<uint8_t> perm = sh;
        std::sort(perm.begin(), perm.end());
        do {
          std::vector<uint8_t> l(a, 0);
          std::vector<uint32_t> syms;
          while (syms.size() < perm.size()) {
            const uint32_t s = uint32_t(rng() % a);
            if (std::find(syms.begin(), syms.end(), s) == syms.end()) syms.push_back(s);
          }
          std::sort(syms.begin(), syms.end());
          for (size_t i = 0; i < perm.size(); ++i) l[syms[i]] = perm[i];
          add(&v, l, "simple" + std::to_string(perm.size()));
        } while (std::next_permutation(perm.begin(), perm.end()));
      }
    }
  }
  // All-equal lengths (code-length code with a single used symbol for A > 50 via repeat codes,
  // or a single literal length for small A).
  for (auto [a, n, d] : std::initializer_list<std::tuple<uint32_t, uint32_t, uint8_t>>{
           {256, 256, 8}, {704, 512, 9}, {704, 256, 8}, {64, 64, 6}, {32, 32, 5}, {16, 16, 4},
           {8, 8, 3}, {26, 16, 4}, {704, 32, 5}, {51, 32, 5}, {50, 32, 5}, {700, 512, 9}}) {
    std::vector<uint8_t> l(a, 0);
    for (uint32_t i = 0; i < n; ++i) l[i] = d;
    add(&v, l, "all_equal");
    std::vector<uint8_t> r(a, 0);  // same at the end of the alphabet
    for (uint32_t i = 0; i < n; ++i) r[a - n + i] = d;
    add(&v, r, "all_equal_tail");
  }
  // Crafted runs: zero runs of exactly 3..30 (incl. 11), nonzero runs 1..30 (incl. 7, 8), with a
  // complete code laid out in runs.
  for (uint32_t zr = 1; zr <= 30; ++zr) {
    for (uint32_t a : {60u, 256u, 704u}) {
      std::vector<uint8_t> l(a, 0);
      // 64 symbols of depth 6 in groups of 8 separated by `zr` zeros (if they fit).
      uint32_t pos = 0, placed = 0;
      while (placed < 64 && pos + 8 <= a) {
        for (uint32_t k = 0; k < 8 && placed < 64; ++k) l[pos++] = 6, ++placed;
        pos += zr;
      }
      if (placed == 64) add(&v, l, "zero_runs");
    }
    // Nonzero runs of length zr+? : runs of depth-d symbols of length zr separated by one zero.
    {
      std::vector<uint8_t> l(704, 0);
      uint32_t pos = 0, placed = 0;
      while (placed < 128 && pos < 704) {
        for (uint32_t k = 0; k < zr && placed < 128 && pos < 704; ++k) l[pos++] = 7, ++placed;
        ++pos;
      }
      if (placed == 128) add(&v, l, "nz_runs");
    }
  }
  // Random histograms through libbrotli's Huffman builder.
  for (uint32_t it = 0; it < random_count; ++it) {
    const uint32_t a = (it % 3 == 0) ? 1 + uint32_t(rng() % 704) : kSizes[rng() % std::size(kSizes)];
    std::vector<uint32_t> counts(a, 0);
    const uint32_t kind = uint32_t(rng() % 6);
    std::string name;
    switch (kind) {
      case 0: {  // uniform random counts, dense
        name = "hist_dense";
        for (auto& c : counts) c = uint32_t(rng() % 1000);
        break;
      }
      case 1: {  // geometric / Zipf-like skew
        name = "hist_skewed";
        const double s = 0.5 + double(rng() % 200) / 100.0;
        for (uint32_t i = 0; i < a; ++i)
          counts[i] = uint32_t(1e6 / std::pow(double(i + 1), s));
        std::shuffle(counts.begin(), counts.end(), rng);
        break;
      }
      case 2: {  // sparse
        name = "hist_sparse";
        const uint32_t used = 1 + uint32_t(rng() % std::min<uint32_t>(a, 40));
        for (uint32_t k = 0; k < used; ++k) counts[rng() % a] = 1 + uint32_t(rng() % 5000);
        break;
      }
      case 3: {  // extreme skew -> depth-limited to 15
        name = "hist_deep";
        uint64_t w = 1;
        for (uint32_t i = 0; i < a; ++i) {
          counts[i] = uint32_t(std::min<uint64_t>(w, 1u << 20));  // sums stay < 2^30
          if (rng() % 2) w = w * 2 + 1;
        }
        break;
      }
      case 4: {  // RLE-optimised (libbrotli BrotliOptimizeHuffmanCountsForRle)
        name = "hist_rle_opt";
        for (uint32_t i = 0; i < a; ++i) counts[i] = (rng() % 4 == 0) ? 0 : uint32_t(rng() % 200);
        std::vector<uint8_t> good(a + 1, 0);
        BrotliOptimizeHuffmanCountsForRle(a, counts.data(), good.data());
        break;
      }
      default: {  // random complete code laid out with random zero gaps (not from a histogram)
        name = "random_complete";
        const uint32_t n = 2 + uint32_t(rng() % std::min<uint32_t>(a > 1 ? a - 1 : 1, 300));
        if (n > a) break;
        std::vector<uint8_t> d = random_complete_lengths(n, rng);
        if (rng() % 2) std::sort(d.begin(), d.end());
        std::vector<uint8_t> l(a, 0);
        std::vector<uint32_t> pos(a);
        for (uint32_t i = 0; i < a; ++i) pos[i] = i;
        std::shuffle(pos.begin(), pos.end(), rng);
        std::sort(pos.begin(), pos.begin() + n);
        for (uint32_t i = 0; i < n; ++i) l[pos[i]] = d[i];
        add(&v, l, name);
        continue;
      }
    }
    add(&v, libbrotli_depths(counts), name);
  }
  return v;
}

}  // namespace treeser
