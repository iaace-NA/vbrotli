// Hand-built adversarial Brotli streams (see crafted.h). RFC 7932 section numbers in comments.
#include "crafted.h"

#include "brotli_oracle.h"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>

namespace vbr::crafted {
namespace {

struct Rng {  // splitmix64
  uint64_t state;
  uint64_t next() {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return n == 0 ? 0 : static_cast<uint32_t>(next() % n); }
};

// LSB-first bit writer (RFC 7932 section 2).
class BitWriter {
 public:
  void put(uint64_t v, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
      if (used_ == 0) buf_.push_back(0);
      if ((v >> i) & 1u) buf_.back() |= static_cast<uint8_t>(1u << used_);
      used_ = (used_ + 1) & 7u;
    }
  }
  std::vector<uint8_t> finish() { return std::move(buf_); }

 private:
  std::vector<uint8_t> buf_;
  uint32_t used_ = 0;
};

uint32_t bit_width(uint32_t x) {
  uint32_t r = 0;
  while (x != 0) {
    x >>= 1;
    ++r;
  }
  return r;
}

// A prefix code as written: code length and canonical code of every symbol (section 3.2: codes
// are assigned in order of (length, symbol), and packed starting with the code's MSB).
struct Code {
  std::vector<uint32_t> len;
  std::vector<uint32_t> code;
  void write(BitWriter& bw, uint32_t sym) const {
    const uint32_t n = len.at(sym);
    if (n == 0 && code.size() > 1) {
      // Only a one-symbol code has 0-bit symbols.
      bool single = std::count_if(len.begin(), len.end(), [](uint32_t l) { return l != 0; }) == 0;
      if (!single) throw std::logic_error("crafted: symbol without a code");
    }
    for (uint32_t i = 0; i < n; ++i) bw.put((code[sym] >> (n - 1 - i)) & 1u, 1);
  }
};

Code canonical(std::vector<uint32_t> len) {
  Code c;
  c.code.assign(len.size(), 0);
  uint32_t bl_count[16] = {0};
  for (uint32_t l : len) {
    if (l > 15) throw std::logic_error("crafted: code length > 15");
    if (l != 0) bl_count[l]++;
  }
  uint32_t next[16] = {0};
  uint32_t code = 0;
  for (uint32_t b = 1; b < 16; ++b) {
    code = (code + bl_count[b - 1]) << 1;
    if (b == 1) code = 0;
    next[b] = code;
  }
  for (size_t s = 0; s < len.size(); ++s) {
    if (len[s] != 0) c.code[s] = next[len[s]]++;
  }
  c.len = std::move(len);
  return c;
}

// Lengths of a complete code over `k` leaves (k >= 2): 2^L - k leaves of length L - 1, the rest L.
std::vector<uint32_t> complete_lengths(uint32_t k) {
  uint32_t L = 0;
  while ((1u << L) < k) ++L;
  std::vector<uint32_t> out(k);
  const uint32_t shorter = (1u << L) - k;
  for (uint32_t i = 0; i < k; ++i) out[i] = i < shorter ? L - 1 : L;
  return out;
}

// Simple prefix code (section 3.4) of 1..4 distinct symbols; with 4 symbols, tree-select 0
// (all lengths 2). Returns the code over [0, alphabet).
Code write_simple(BitWriter& bw, uint32_t alphabet, std::vector<uint32_t> syms) {
  const uint32_t n = static_cast<uint32_t>(syms.size());
  if (n < 1 || n > 4) throw std::logic_error("crafted: simple code needs 1..4 symbols");
  bw.put(1, 2);  // HSKIP = 1: simple code
  bw.put(n - 1, 2);
  const uint32_t max_bits = bit_width(alphabet - 1);
  for (uint32_t s : syms) bw.put(s, max_bits);
  if (n == 4) bw.put(0, 1);  // tree-select: lengths 2, 2, 2, 2
  std::vector<uint32_t> len(alphabet, 0);
  if (n == 1) {
    return canonical(len);  // 0-bit code
  }
  if (n == 2) {
    len[syms[0]] = len[syms[1]] = 1;
  } else if (n == 3) {
    len[syms[0]] = 1;
    len[syms[1]] = len[syms[2]] = 2;
  } else {
    for (uint32_t s : syms) len[s] = 2;
  }
  return canonical(len);
}

// Complex prefix code (section 3.5) with the given code lengths (a complete code over >= 2
// symbols). No repeat codes; lengths after the last used symbol are implicit.
Code write_complex(BitWriter& bw, const std::vector<uint32_t>& len) {
  static const uint8_t kOrder[18] = {1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  static const uint8_t kPrefixLen[16] = {2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4};
  static const uint8_t kPrefixVal[16] = {0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5};
  size_t last = 0;
  for (size_t s = 0; s < len.size(); ++s) {
    if (len[s] != 0) last = s;
  }
  std::vector<uint32_t> used;  // distinct code lengths (code-length alphabet symbols) in use
  for (size_t s = 0; s <= last; ++s) {
    if (std::find(used.begin(), used.end(), len[s]) == used.end()) used.push_back(len[s]);
  }
  std::sort(used.begin(), used.end());
  std::vector<uint32_t> cl_len(18, 0);
  if (used.size() == 1) {
    cl_len[used[0]] = 1;  // a single code-length symbol: 0-bit code (num_codes == 1)
  } else {
    const std::vector<uint32_t> l = complete_lengths(static_cast<uint32_t>(used.size()));
    for (size_t i = 0; i < used.size(); ++i) cl_len[used[i]] = l[i];
  }
  bw.put(0, 2);  // HSKIP = 0
  uint32_t space = 32;
  for (uint32_t i = 0; i < 18; ++i) {
    const uint32_t v = cl_len[kOrder[i]];
    uint32_t ix = 0;
    while (kPrefixVal[ix] != v) ++ix;
    bw.put(ix, kPrefixLen[ix]);
    if (v != 0) {
      space -= 32u >> v;
      if (space == 0) break;  // the reader stops here
    }
  }
  const Code cl = used.size() == 1 ? canonical(std::vector<uint32_t>(18, 0)) : canonical(cl_len);
  if (used.size() != 1) {
    for (size_t s = 0; s <= last; ++s) cl.write(bw, len[s]);
  }
  return canonical(len);
}

// Writes a prefix code for the symbol frequencies `freq` over [0, alphabet): simple if <= 4
// symbols are used, else complex with complete-tree lengths.
Code write_code_for(BitWriter& bw, uint32_t alphabet, const std::vector<uint32_t>& freq) {
  std::vector<uint32_t> syms;
  for (uint32_t s = 0; s < alphabet; ++s) {
    if (freq[s] != 0) syms.push_back(s);
  }
  if (syms.empty()) syms.push_back(0);
  if (syms.size() <= 4) return write_simple(bw, alphabet, syms);
  const std::vector<uint32_t> l = complete_lengths(static_cast<uint32_t>(syms.size()));
  std::vector<uint32_t> len(alphabet, 0);
  for (size_t i = 0; i < syms.size(); ++i) len[syms[i]] = l[i];
  return write_complex(bw, len);
}

void write_varlen_uint8(BitWriter& bw, uint32_t v) {  // section 9.2
  if (v == 0) {
    bw.put(0, 1);
    return;
  }
  bw.put(1, 1);
  const uint32_t nbits = bit_width(v) - 1;
  bw.put(nbits, 3);
  if (nbits != 0) bw.put(v - (1u << nbits), nbits);
}

void write_metablock_header(BitWriter& bw, bool last, uint32_t mlen) {
  bw.put(last ? 1 : 0, 1);
  if (last) bw.put(0, 1);  // ISLASTEMPTY
  const uint32_t m = mlen - 1;
  uint32_t nibbles = 4;
  while (nibbles < 6 && (m >> (4 * nibbles)) != 0) ++nibbles;
  bw.put(nibbles - 4, 2);
  bw.put(m, 4 * nibbles);
  if (!last) bw.put(0, 1);  // ISUNCOMPRESSED
}

// libbrotli InverseMoveToFrontTransform.
std::vector<uint32_t> imtf(const std::vector<uint32_t>& idx) {
  std::array<uint32_t, 256> mtf;
  for (uint32_t k = 0; k < 256; ++k) mtf[k] = k;
  std::vector<uint32_t> out(idx.size());
  for (size_t i = 0; i < idx.size(); ++i) {
    const uint32_t index = idx[i];
    const uint32_t value = mtf[index];
    out[i] = value;
    for (uint32_t k = index; k > 0; --k) mtf[k] = mtf[k - 1];
    mtf[0] = value;
  }
  return out;
}

// Context map (section 7.3): NTREES, RLEMAX, prefix code, symbols, IMTF bit. `symbols` are the
// values before IMTF. Returns the decoded map.
std::vector<uint32_t> write_context_map(BitWriter& bw, uint32_t ntrees, uint32_t rlemax,
                                        const std::vector<uint32_t>& symbols, bool use_imtf) {
  write_varlen_uint8(bw, ntrees - 1);
  if (ntrees < 2) return std::vector<uint32_t>(symbols.size(), 0);
  if (rlemax == 0) {
    bw.put(0, 1);
  } else {
    bw.put(1, 1);
    bw.put(rlemax - 1, 4);
  }
  // Tokenise: runs of >= 2 zeros become run codes when RLEMAX allows.
  struct Tok { uint32_t sym, extra, nextra; };
  std::vector<Tok> toks;
  for (size_t i = 0; i < symbols.size();) {
    if (symbols[i] == 0 && rlemax != 0) {
      size_t r = 0;
      while (i + r < symbols.size() && symbols[i + r] == 0) ++r;
      while (r != 0) {
        if (r == 1) {
          toks.push_back({0, 0, 0});
          ++i;
          r = 0;
          break;
        }
        uint32_t k = std::min<uint32_t>(bit_width(static_cast<uint32_t>(std::min<size_t>(r, 1u << 20))) - 1,
                                        rlemax);
        const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(r), (2u << k) - 1);
        toks.push_back({k, take - (1u << k), k});
        i += take;
        r -= take;
      }
      continue;
    }
    toks.push_back({symbols[i] == 0 ? 0 : symbols[i] + rlemax, 0, 0});
    ++i;
  }
  const uint32_t alphabet = ntrees + rlemax;
  std::vector<uint32_t> freq(alphabet, 0);
  for (const Tok& t : toks) freq.at(t.sym)++;
  const Code c = write_code_for(bw, alphabet, freq);
  for (const Tok& t : toks) {
    c.write(bw, t.sym);
    bw.put(t.extra, t.nextra);
  }
  bw.put(use_imtf ? 1 : 0, 1);
  return use_imtf ? imtf(symbols) : symbols;
}

std::vector<uint32_t> map_symbols(Rng& r, size_t n, uint32_t ntrees, uint32_t rlemax, Pattern p) {
  std::vector<uint32_t> s(n, 0);
  const uint32_t top = ntrees - 1;
  for (size_t i = 0; i < n; ++i) {
    switch (p) {
      case Pattern::kMax: s[i] = top; break;
      case Pattern::kRandom: s[i] = r.below(ntrees); break;
      case Pattern::kRuns: {
        // ~half the entries in zero runs of 1 .. 2^(rlemax + 1) + 3.
        if (r.below(2) == 0) {
          const uint32_t len = 1 + r.below((2u << rlemax) + 3);
          for (uint32_t k = 0; k < len && i < n; ++k, ++i) s[i] = 0;
          if (i < n) s[i] = top;
        } else {
          s[i] = top;
        }
        break;
      }
    }
  }
  return s;
}

// Insert&copy command codes (section 5): insert code / copy code -> command code.
uint32_t cmd_code(uint32_t ins, uint32_t copy, bool implicit_dist) {
  if (implicit_dist) {
    if (ins > 7 || copy > 15) throw std::logic_error("crafted: no implicit-distance cell");
    return (copy < 8 ? 0 : 64) + ins * 8 + (copy & 7);
  }
  static const uint32_t kCellBase[3][3] = {{128, 192, 384}, {256, 320, 512}, {448, 576, 640}};
  return kCellBase[ins >> 3][copy >> 3] + (ins & 7) * 8 + (copy & 7);
}

}  // namespace

Stream cmap_stream(const std::string& name, const CmapParams& p) {
  Rng rng{p.seed * 0x9E3779B97F4A7C15ull + 12345};
  BitWriter bw;
  bw.put(0, 1);  // WBITS = 16
  const uint32_t ntl = p.lit_trees, ntd = p.dist_trees, nbl = p.lit_types, nbd = p.dist_types;
  const uint32_t nbi = p.cmd_types;
  const uint32_t npostfix = p.complex_trees ? 3 : 0;
  const uint32_t ndirect = p.complex_trees ? 120 : 0;
  const uint32_t dist_alphabet = 16 + ndirect + (48u << npostfix);

  for (uint32_t mb = 0; mb < p.metablocks; ++mb) {
    const bool last = mb + 1 == p.metablocks;
    // ---- plan the body (it determines MLEN) ----
    // Simple-tree streams: command 0 = insert 4, copy 2; then insert 1 + copy 3 / 4 / 5, explicit
    // distance (distance 1 or 3: every copy reads produced bytes). Complex-tree streams: one
    // command, insert 6210 .. 22593 literals.
    std::vector<uint32_t> cmds;  // command codes
    const uint32_t c_first = cmd_code(4, 0, false);  // insert 4, copy 2
    const uint32_t c_copy[3] = {cmd_code(1, 1, false), cmd_code(1, 2, false), cmd_code(1, 3, false)};
    uint32_t mlen = 0;
    uint32_t big_insert = 0;
    if (p.complex_trees) {
      big_insert = 6210 + rng.below(4000);
      cmds.push_back(cmd_code(22, 0, false));
      mlen = big_insert;
    } else {
      cmds.push_back(c_first);
      mlen = 6;
      for (uint32_t k = 1; k < p.commands; ++k) {
        const uint32_t j = rng.below(3);
        cmds.push_back(c_copy[j]);
        mlen += 1 + 3 + j;
      }
    }
    write_metablock_header(bw, last, mlen);

    // ---- block types and lengths (section 6 / 9.2) ----
    const uint32_t ntypes[3] = {nbl, nbi, nbd};
    for (uint32_t t = 0; t < 3; ++t) {
      write_varlen_uint8(bw, ntypes[t] - 1);
      if (ntypes[t] < 2) continue;
      write_simple(bw, ntypes[t] + 2, {1});          // block type code: always "last + 1"
      if (t == 1) {
        write_simple(bw, 26, {25});                  // insert&copy: one huge block
        bw.put((1u << 24) - 1, 24);                  // 16625 + 2^24 - 1
      } else {
        write_simple(bw, 26, {0});                   // length code 0: 1 + 2 extra bits
        bw.put(0, 2);                                // first block: 1
      }
    }
    bw.put(npostfix | ((ndirect >> npostfix) << 2), 6);
    for (uint32_t bt = 0; bt < nbl; ++bt) bw.put(bt & 3u, 2);  // context modes: all four kinds

    // ---- context maps ----
    const std::vector<uint32_t> lmap = write_context_map(
        bw, ntl, p.rlemax, map_symbols(rng, size_t(nbl) * 64, ntl, p.rlemax, p.pattern), p.imtf);
    const std::vector<uint32_t> dmap = write_context_map(
        bw, ntd, p.rlemax, map_symbols(rng, size_t(nbd) * 4, ntd, p.rlemax, p.pattern), p.imtf);
    (void)lmap;

    // ---- tree groups ----
    if (p.complex_trees) {
      std::vector<uint32_t> llen(256, 8);
      for (uint32_t t = 0; t < ntl; ++t) write_complex(bw, llen);
    } else {
      for (uint32_t t = 0; t < ntl; ++t) write_simple(bw, 256, {(t * 37u + 11u) & 255u});
    }
    Code cmd;
    if (p.complex_trees) {
      std::vector<uint32_t> clen(704, 0);
      for (uint32_t s = 0; s < 704; ++s) clen[s] = s < 320 ? 9 : 10;  // 320/512 + 384/1024 = 1
      for (uint32_t t = 0; t < nbi; ++t) cmd = write_complex(bw, clen);
    } else {
      std::vector<uint32_t> syms = {c_first, c_copy[0], c_copy[1], c_copy[2]};
      for (uint32_t t = 0; t < nbi; ++t) cmd = write_simple(bw, 704, syms);
    }
    if (p.complex_trees) {
      std::vector<uint32_t> dlen(dist_alphabet, 0);
      for (uint32_t s = 0; s < dist_alphabet; ++s) dlen[s] = s < 504 ? 9 : 10;  // 504/512+16/1024
      for (uint32_t t = 0; t < ntd; ++t) write_complex(bw, dlen);
    } else {
      // Tree t: distance code 16 (distance 1 + 1 extra bit) or 17 (3 + 1 extra bit).
      for (uint32_t t = 0; t < ntd; ++t) write_simple(bw, dist_alphabet, {16u + (t & 1u)});
    }

    // ---- commands ----
    uint32_t lit_left = 1, dist_left = 1;  // current block lengths (all start at 1)
    uint32_t dist_bt = 0, dist_cmds = 0;
    for (size_t k = 0; k < cmds.size(); ++k) {
      const uint32_t c = cmds[k];
      cmd.write(bw, c);
      uint32_t ins = 0, copy = 2;
      if (p.complex_trees) {
        bw.put(big_insert - 6210, 14);  // insert code 22 extra bits; copy code 0: none
        ins = big_insert;
      } else {
        ins = c == c_first ? 4 : 1;
        copy = c == c_first ? 2 : (c == c_copy[0] ? 3 : (c == c_copy[1] ? 4 : 5));
      }
      for (uint32_t i = 0; i < ins; ++i) {
        if (nbl >= 2 && lit_left == 0) {
          bw.put(0, 2);  // block switch: type (0 bits), length code 0 (0 bits) + 2 extra bits
          lit_left = 1;
        }
        if (nbl >= 2) --lit_left;
        if (p.complex_trees) bw.put(rng.below(256), 8);  // any 8 bits: a literal
      }
      if (p.complex_trees) break;  // the meta-block ends after the literals
      // Explicit distance.
      if (nbd >= 2 && dist_left == 0) {
        bw.put(0, 2);
        dist_left = 1;
        dist_bt = (dist_bt + 1) % nbd;
      }
      if (nbd >= 2) --dist_left;
      const uint32_t dctx = copy > 4 ? 3 : copy - 2;
      const uint32_t tree = ntd >= 2 ? dmap[dist_bt * 4 + dctx] : 0;
      (void)tree;
      bw.put(0, 1);  // one extra bit: distance 1 (code 16) or 3 (code 17), <= 4 bytes produced
      ++dist_cmds;
    }
  }
  Stream s;
  s.name = name;
  s.compressed = bw.finish();
  auto out = vbr::oracle::decompress(s.compressed, size_t(1) << 26);
  if (!out) throw std::runtime_error("crafted stream rejected by libbrotli: " + name);
  s.expected = std::move(*out);
  return s;
}

Stream chase_stream(const std::string& name, uint32_t copies) {
  BitWriter bw;
  bw.put(0, 1);  // WBITS = 16
  const uint64_t mlen = 7ull + 2ull * copies;
  if (mlen > (1u << 24)) throw std::logic_error("crafted: chase stream longer than one meta-block");
  write_metablock_header(bw, true, static_cast<uint32_t>(mlen));
  for (int t = 0; t < 3; ++t) write_varlen_uint8(bw, 0);  // one block type each
  bw.put(0, 6);                                            // NPOSTFIX 0, NDIRECT 0
  bw.put(0, 2);                                            // context mode LSB6
  // Literal context map: 2 trees, context c -> c & 1 (non-trivial: needs p1).
  std::vector<uint32_t> lsyms(64);
  for (uint32_t c = 0; c < 64; ++c) lsyms[c] = c & 1u;
  write_context_map(bw, 2, 0, lsyms, false);
  write_varlen_uint8(bw, 0);  // NTREESD = 1
  write_simple(bw, 256, {'a'});
  write_simple(bw, 256, {'b'});
  // Insert&copy (implicit distance = last distance, initially 4): B = copy 2 (1 bit, listed
  // first), A = insert 4 + copy 2, C = insert 1 (+ copy 2, cut off by the meta-block end).
  const uint32_t B = cmd_code(0, 0, true), A = cmd_code(4, 0, true), C = cmd_code(1, 0, true);
  const Code cmd = write_simple(bw, 704, {B, A, C});
  write_simple(bw, 64, {16});  // distance tree (never read)
  cmd.write(bw, A);            // 4 literals (no bits), copy 2 from distance 4
  for (uint32_t k = 0; k < copies; ++k) cmd.write(bw, B);
  cmd.write(bw, C);            // 1 literal whose context byte is the end of the copy chain
  Stream s;
  s.name = name;
  s.compressed = bw.finish();
  auto out = vbr::oracle::decompress(s.compressed, size_t(1) << 26);
  if (!out) throw std::runtime_error("crafted stream rejected by libbrotli: " + name);
  if (out->size() != mlen) throw std::runtime_error("crafted chase stream: unexpected size");
  s.expected = std::move(*out);
  return s;
}

std::vector<Stream> standard_set(uint32_t max_types, uint32_t chase_copies) {
  const uint32_t T = std::clamp<uint32_t>(max_types, 1, 256);
  const std::string sz = "/t" + std::to_string(T);
  std::vector<Stream> v;
  auto add = [&](const std::string& n, CmapParams p) {
    p.lit_types = std::min(p.lit_types, T);
    p.dist_types = std::min(p.dist_types, T);
    p.cmd_types = std::min(p.cmd_types, T);
    if (p.complex_trees) {
      p.lit_trees = std::min(p.lit_trees, T);
      p.dist_trees = std::min(p.dist_trees, T);
    }
    v.push_back(cmap_stream(n + sz, p));
  };
  CmapParams p;
  add("cmap/max-n256-rle0", p);  // the worst case: 16,384 + 1,024 entries, all MTF index 255
  p.imtf = false;
  add("cmap/max-n256-noimtf", p);  // the same maps without IMTF (cost baseline)
  p.imtf = true;
  p.rlemax = 16;
  add("cmap/max-n256-rle16", p);
  p = {};
  p.lit_trees = p.dist_trees = 128;
  p.rlemax = 5;
  p.pattern = Pattern::kRuns;
  add("cmap/runs-n128-rle5", p);
  p = {};
  p.lit_trees = p.dist_trees = 2;
  add("cmap/max-n2", p);
  p = {};
  p.rlemax = 3;
  p.pattern = Pattern::kRandom;
  add("cmap/random-n256-rle3", p);
  p.imtf = false;
  add("cmap/random-n256-noimtf", p);
  p = {};
  p.lit_trees = 256;
  p.dist_trees = 64;
  p.metablocks = 4;
  p.commands = 300;
  add("cmap/max-4mb", p);
  p = {};
  p.complex_trees = true;
  p.cmd_types = 256;
  add("hdr/max", p);
  if (chase_copies != 0) v.push_back(chase_stream("chase/" + std::to_string(chase_copies), chase_copies));
  return v;
}

}  // namespace vbr::crafted
