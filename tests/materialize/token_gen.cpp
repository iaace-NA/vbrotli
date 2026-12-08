// Implementation of token_gen.h. Straightforward CPU code.
#include "token_gen.h"

#include "common/transform.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace vbr::matgen {
namespace {

struct Rng {  // SplitMix64
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return n == 0 ? 0 : uint32_t(next() % n); }
};

BrotliToken tok(uint32_t lit_offset, uint32_t lit_len, uint32_t copy_len, uint32_t dist_or_dict) {
  if (lit_len > 65535 || copy_len > 65535) throw std::logic_error("token length > 65535");
  BrotliToken t{};
  t.lit_offset = lit_offset;
  t.lit_len = uint16_t(lit_len);
  t.copy_len = uint16_t(copy_len);
  t.dist_or_dict = dist_or_dict;
  return t;
}

int transform_word(const StaticTables& tables, uint32_t dd, uint8_t* dst) {
  const uint32_t transform_id = (dd >> 24) & 0x7Fu;
  const uint32_t word_len = (dd >> 16) & 0x1Fu;
  const uint32_t word_idx = dd & 0xFFFFu;
  if (transform_id >= VBR_NUM_TRANSFORMS || word_len < VBR_DICT_MIN_LEN ||
      word_len > VBR_DICT_MAX_LEN || word_idx >= (1u << tables.lut.size_bits_by_length[word_len])) {
    throw std::runtime_error("reference: invalid dictionary token");
  }
  const uint8_t* word =
      tables.dict.data() + tables.lut.offsets_by_length[word_len] + size_t(word_idx) * word_len;
  return BrotliTransformDictionaryWord(dst, word, int(word_len), BrotliGetTransforms(),
                                       int(transform_id));
}

BrotliToken random_dict_token(const StaticTables& tables, Rng& rng) {
  const uint32_t word_len = 4 + rng.below(21);
  const uint32_t bits = tables.lut.size_bits_by_length[word_len];
  const uint32_t dd = (1u << 31) | (rng.below(VBR_NUM_TRANSFORMS) << 24) | (word_len << 16) |
                      uint32_t(rng.next() & ((1ull << bits) - 1));
  uint8_t scratch[VBR_TRANSFORM_OUT_STRIDE];
  return tok(0, 0, uint32_t(transform_word(tables, dd, scratch)), dd);
}

// Appends `len` random literal bytes and returns their offset.
uint32_t add_literals(Generated& g, size_t len, Rng& rng) {
  const uint32_t off = uint32_t(g.literals.size());
  for (size_t i = 0; i < len; ++i) g.literals.push_back(uint8_t(rng.next()));
  return off;
}

Generated finish(Generated g, const StaticTables& tables) {
  g.expected = reference_materialize(g.tokens, g.literals, tables);
  return g;
}

}  // namespace

std::vector<uint8_t> reference_materialize(const std::vector<BrotliToken>& tokens,
                                           const std::vector<uint8_t>& literals,
                                           const StaticTables& tables) {
  size_t total = 0;
  for (const BrotliToken& t : tokens) total += size_t(t.lit_len) + t.copy_len;
  std::vector<uint8_t> out(total);
  size_t p = 0;
  for (const BrotliToken& t : tokens) {
    if (size_t(t.lit_offset) + t.lit_len > literals.size()) {
      throw std::runtime_error("reference: literal run outside LiteralBuf");
    }
    std::copy_n(literals.begin() + t.lit_offset, t.lit_len, out.begin() + p);
    p += t.lit_len;
    if (t.copy_len == 0) continue;
    if (t.dist_or_dict & (1u << 31)) {
      uint8_t scratch[VBR_TRANSFORM_OUT_STRIDE];
      const int n = transform_word(tables, t.dist_or_dict, scratch);
      if (n != int(t.copy_len)) throw std::runtime_error("reference: dict copy_len mismatch");
      std::copy_n(scratch, n, out.begin() + p);
      p += size_t(n);
    } else {
      const size_t d = t.dist_or_dict;
      if (d == 0 || d > p) throw std::runtime_error("reference: invalid distance");
      for (uint32_t k = 0; k < t.copy_len; ++k, ++p) out[p] = out[p - d];
    }
  }
  return out;
}

Generated greedy_lz77(const std::string& name, const std::vector<uint8_t>& data,
                      const StaticTables& tables, uint64_t seed, uint64_t dict_every) {
  Rng rng(seed);
  const size_t n = data.size();
  constexpr uint32_t kBits = 20;
  constexpr int kProbes = 8;
  std::vector<int64_t> head(size_t(1) << kBits, -1);
  std::vector<int64_t> prev(std::max<size_t>(n, 1), -1);
  auto hash4 = [&](size_t i) {
    uint32_t k;
    std::memcpy(&k, &data[i], 4);
    return (k * 0x9E3779B1u) >> (32 - kBits);
  };
  auto insert = [&](size_t i) {
    if (i + 4 > n) return;
    const uint32_t h = hash4(i);
    prev[i] = head[h];
    head[h] = int64_t(i);
  };

  Generated g;
  g.name = name;
  g.literals = data;
  size_t run_start = 0;
  auto emit = [&](size_t upto, uint32_t copy_len, uint32_t dist) {
    do {  // literal runs > 65535 are split; the last chunk carries the copy
      const uint32_t ll = uint32_t(std::min<size_t>(upto - run_start, 65535));
      const bool last = run_start + ll == upto;
      g.tokens.push_back(tok(uint32_t(run_start), ll, last ? copy_len : 0, last ? dist : 1));
      run_start += ll;
    } while (run_start < upto);
  };

  uint64_t next_dict = dict_every;
  size_t i = 0;
  while (i < n) {
    size_t best_len = 0, best_dist = 0;
    if (i + 4 <= n) {
      int64_t cand = head[hash4(i)];
      const size_t max_len = std::min<size_t>(65535, n - i);
      for (int probe = 0; probe < kProbes && cand >= 0; ++probe) {
        const size_t dist = i - size_t(cand);
        if (dist > (1u << 24)) break;
        size_t len = 0;
        while (len < max_len && data[size_t(cand) + len] == data[i + len]) ++len;
        if (len > best_len) {
          best_len = len;
          best_dist = dist;
        }
        cand = prev[size_t(cand)];
      }
    }
    if (best_len >= 4) {
      emit(i, uint32_t(best_len), uint32_t(best_dist));
      for (size_t k = 0; k < best_len; ++k) insert(i + k);
      i += best_len;
      run_start = i;
      if (dict_every != 0 && i >= next_dict) {
        g.tokens.push_back(random_dict_token(tables, rng));
        next_dict = i + dict_every;
      }
    } else {
      insert(i);
      ++i;
    }
  }
  if (run_start < n) emit(n, 0, 1);
  return finish(std::move(g), tables);
}

std::vector<uint8_t> synth_text(size_t bytes, uint64_t seed) {
  Rng rng(seed);
  std::vector<std::string> vocab(8000);
  for (auto& w : vocab) {
    const uint32_t len = 2 + rng.below(9);
    for (uint32_t k = 0; k < len; ++k) w.push_back(char('a' + rng.below(26)));
  }
  std::vector<uint8_t> out;
  out.reserve(bytes + 16);
  while (out.size() < bytes) {
    const double u = double(rng.next() >> 11) / double(1ull << 53);
    const std::string& w = vocab[size_t(u * u * u * double(vocab.size()))];
    out.insert(out.end(), w.begin(), w.end());
    const uint32_t r = rng.below(100);
    out.push_back(r < 85 ? ' ' : r < 93 ? ',' : r < 98 ? '.' : '\n');
  }
  out.resize(bytes);
  return out;
}

std::vector<uint8_t> synth_binary(size_t bytes, uint64_t seed) {
  Rng rng(seed);
  std::vector<uint8_t> out;
  out.reserve(bytes + 65536);
  uint32_t counter = 0;
  while (out.size() < bytes) {
    const uint32_t kind = rng.below(4);
    const uint32_t len = 64 + rng.below(8192);
    for (uint32_t k = 0; k < len; ++k) {
      switch (kind) {
        case 0: out.push_back(uint8_t(rng.next())); break;                // noise
        case 1: out.push_back(0); break;                                   // zeros
        case 2: out.push_back(uint8_t((counter + k / 32) >> ((k % 4) * 8))); break;  // records
        default: out.push_back(uint8_t("HEADERfield=value;"[k % 18])); break;
      }
    }
    counter += len;
  }
  out.resize(bytes);
  return out;
}

Generated gen_rle(uint32_t dist, size_t total_len, uint64_t seed, const StaticTables& tables) {
  Rng rng(seed);
  Generated g;
  g.name = "rle dist " + std::to_string(dist);
  g.tokens.push_back(tok(add_literals(g, dist, rng), dist, 0, 1));
  for (size_t produced = dist; produced < total_len;) {
    const uint32_t c = uint32_t(std::min<size_t>(65535, total_len - produced));
    g.tokens.push_back(tok(0, 0, c, dist));
    produced += c;
  }
  return finish(std::move(g), tables);
}

Generated gen_rle_mix(size_t total_len, uint64_t seed, const StaticTables& tables) {
  Rng rng(seed);
  Generated g;
  g.name = "rle mix dist 1..15";
  g.tokens.push_back(tok(add_literals(g, 16, rng), 16, 0, 1));
  for (size_t produced = 16; produced < total_len;) {
    const uint32_t ll = rng.below(4) == 0 ? rng.below(33) : 0;
    const uint32_t d = 1 + rng.below(15);
    const uint32_t c = rng.below(2) ? 65535 : 1 + rng.below(65535);
    g.tokens.push_back(tok(add_literals(g, ll, rng), ll, c, d));
    produced += ll + c;
  }
  return finish(std::move(g), tables);
}

Generated gen_chain(int depth, const StaticTables& tables) {
  Generated g;
  g.name = "chain depth " + std::to_string(depth) + " (8-byte copies)";
  g.literals = {'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'};
  g.tokens.push_back(tok(0, 8, 0, 1));
  for (int i = 0; i < depth; ++i) g.tokens.push_back(tok(0, 0, 8, 8));
  return finish(std::move(g), tables);
}

Generated gen_long_chain(int depth, uint64_t seed, const StaticTables& tables) {
  Rng rng(seed);
  Generated g;
  g.name = "chain depth " + std::to_string(depth) + " across tiles";
  g.tokens.push_back(tok(add_literals(g, 64, rng), 64, 0, 1));
  size_t produced = 64, prev_start = 0;
  for (int i = 0; i < depth; ++i) {
    const uint32_t filler = rng.below(4096);
    const uint32_t off = add_literals(g, filler, rng);
    produced += filler;
    const uint32_t len = 16 + rng.below(2032);
    g.tokens.push_back(tok(off, filler, len, uint32_t(produced - prev_start)));
    prev_start = produced;
    produced += len;
  }
  return finish(std::move(g), tables);
}

Generated gen_cross_boundary(const StaticTables& tables) {
  Generated g;
  g.name = "cross-token copies";
  for (uint8_t b = 0; b < 21; ++b) g.literals.push_back(b < 16 ? b : uint8_t(184 + b));
  g.tokens.push_back(tok(0, 16, 8, 16));    // seed + copy of the seed
  g.tokens.push_back(tok(0, 0, 24, 8));     // spans copy + seed
  g.tokens.push_back(tok(16, 5, 12, 20));   // literals, copy spanning copy + literals
  g.tokens.push_back(tok(0, 0, 100, 1));    // RLE
  g.tokens.push_back(tok(0, 0, 37, 37));    // dist == len, spans 3 tokens
  g.tokens.push_back(tok(0, 0, 300, 150));  // overlapping, period spans tokens
  for (int i = 0; i < 40; ++i) g.tokens.push_back(tok(3 + i % 10, 7, 1 + i * 97, 3 + i * 31));
  return finish(std::move(g), tables);
}

Generated gen_all_dict(size_t count, uint64_t seed, const StaticTables& tables) {
  Rng rng(seed);
  Generated g;
  g.name = "all dictionary";
  for (size_t i = 0; i < count; ++i) g.tokens.push_back(random_dict_token(tables, rng));
  return finish(std::move(g), tables);
}

Generated gen_degenerate(const StaticTables& tables) {
  Rng rng(7);
  Generated g;
  g.name = "degenerate / empty tokens";
  for (int i = 0; i < 300; ++i) g.tokens.push_back(tok(0, 0, 0, 1 + i));  // leading empties
  g.tokens.push_back(tok(add_literals(g, 4090, rng), 4090, 0, 1));
  for (int i = 0; i < 1000; ++i) g.tokens.push_back(tok(0, 0, 0, 5));  // > 3 batches
  g.tokens.push_back(tok(add_literals(g, 6, rng), 6, 0, 1));          // ends exactly at 4096
  for (int i = 0; i < 600; ++i) g.tokens.push_back(tok(0, 0, 0, 1));
  g.tokens.push_back(tok(0, 0, 1, 1));       // copy_len 1, dist 1
  g.tokens.push_back(tok(0, 0, 0, 3));       // copy_len 0 with a dist
  g.tokens.push_back(tok(0, 0, 5, 2));       // overlap
  g.tokens.push_back(tok(0, 0, 0, 1u << 31));  // copy_len 0 "dictionary" token
  g.tokens.push_back(tok(0, 0, 4000, 4100));   // crosses the tile boundary
  for (int i = 0; i < 257; ++i) g.tokens.push_back(tok(0, 0, 0, 1));
  g.tokens.push_back(tok(0, 0, 9000, 1));
  for (int i = 0; i < 300; ++i) g.tokens.push_back(tok(0, 0, 0, 1));  // trailing empties
  return finish(std::move(g), tables);
}

Generated gen_max_lengths(uint64_t seed, const StaticTables& tables) {
  Rng rng(seed);
  Generated g;
  g.name = "max-length runs";
  for (int round = 0; round < 4; ++round) {
    g.tokens.push_back(tok(add_literals(g, 65535, rng), 65535, 0, 1));
    g.tokens.push_back(tok(0, 0, 65535, 65535));
    g.tokens.push_back(tok(add_literals(g, 65535, rng), 65535, 65535, 1));
    g.tokens.push_back(tok(add_literals(g, 65535, rng), 65535, 65535, 131070));
    g.tokens.push_back(tok(0, 0, 65535, 3 * 65535 + 17));
  }
  return finish(std::move(g), tables);
}

Generated gen_random(size_t token_count, uint64_t seed, const StaticTables& tables) {
  Rng rng(seed);
  Generated g;
  g.name = "random mix";
  size_t produced = 0;
  for (size_t t = 0; t < token_count; ++t) {
    const uint32_t r = rng.below(100);
    if (r < 30 || produced == 0) {
      const uint32_t ll = rng.below(50) == 0 ? 65535 : 1 + rng.below(1024);
      g.tokens.push_back(tok(add_literals(g, ll, rng), ll, 0, 1));
      produced += ll;
    } else if (r < 88) {
      const uint32_t ll = r < 60 ? 0 : rng.below(256);
      const uint32_t off = add_literals(g, ll, rng);
      const size_t avail = produced + ll;
      // Mostly short distances (chains inside a tile), some far ones.
      const uint32_t dmax = uint32_t(std::min<size_t>(avail, rng.below(4) ? 4096 : 1u << 20));
      const uint32_t d = 1 + rng.below(dmax);
      const uint32_t cl = rng.below(30) == 0 ? 65535 : 1 + rng.below(rng.below(2) ? 64 : 4096);
      g.tokens.push_back(tok(off, ll, cl, d));
      produced += ll + cl;
    } else {
      g.tokens.push_back(random_dict_token(tables, rng));
      produced += g.tokens.back().copy_len;
    }
  }
  return finish(std::move(g), tables);
}

}  // namespace vbr::matgen
