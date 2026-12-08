// CPU token-stream generators + sequential reference materializer for the
// materializer tests. The GPU result is always compared with
// reference_materialize().
//
// Token semantics: see the BrotliToken comment in src/common/vbr_shared.h.
#pragma once

#include "rfc7932_tables.h"
#include "vbr_shared.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vbr::matgen {

// Sequential CPU reference: literals, then byte-by-byte backward copy
// (overlap allowed) or brotli's own BrotliTransformDictionaryWord. Aborts
// (assert/throw) on invalid streams. out_offset fields are ignored.
std::vector<uint8_t> reference_materialize(const std::vector<BrotliToken>& tokens,
                                           const std::vector<uint8_t>& literals,
                                           const StaticTables& tables);

struct Generated {
  std::string name;
  std::vector<BrotliToken> tokens;
  std::vector<uint8_t> literals;
  std::vector<uint8_t> expected;  // reference_materialize(tokens, literals, tables)
};

// (a) Greedy hash-chain LZ77 tokenizer over `data` (copy_len <= 65535,
// dist <= 2^24), with one random static-dictionary token spliced in roughly
// every `dict_every` output bytes (0 = none).
Generated greedy_lz77(const std::string& name, const std::vector<uint8_t>& data,
                      const StaticTables& tables, uint64_t seed, uint64_t dict_every);

// Synthetic test data for the tokenizer: word-salad text with a Zipf-like
// vocabulary (compressible like prose) and a structured binary mix.
std::vector<uint8_t> synth_text(size_t bytes, uint64_t seed);
std::vector<uint8_t> synth_binary(size_t bytes, uint64_t seed);

// (b) Adversarial generators.
// RLE: `dist`-byte literal seed, then max-length (65535) copies with that dist.
Generated gen_rle(uint32_t dist, size_t total_len, uint64_t seed, const StaticTables& tables);
// Many RLE runs with random dist 1..15 and lengths up to 65535, separated by
// short literal runs; total about `total_len`.
Generated gen_rle_mix(size_t total_len, uint64_t seed, const StaticTables& tables);
// `depth` 8-byte copies, each reading the previous copy's output (dense, local).
Generated gen_chain(int depth, const StaticTables& tables);
// `depth` copies of 16..2047 bytes separated by literal filler (0..4095 bytes),
// each copy's source starts at the previous copy's start: a chain of `depth`
// tokens spread over many tiles (cross-tile pointer jumping).
Generated gen_long_chain(int depth, uint64_t seed, const StaticTables& tables);
// Copies whose source spans several tokens / literal runs / copies.
Generated gen_cross_boundary(const StaticTables& tables);
// Only static-dictionary tokens (random words x all transforms), then copies of them.
Generated gen_all_dict(size_t count, uint64_t seed, const StaticTables& tables);
// Empty tokens (lit_len = copy_len = 0), zero-length runs, copy_len 0 with any
// dist, and runs of > 256 consecutive empty tokens (token batch boundaries).
Generated gen_degenerate(const StaticTables& tables);
// 65535-byte literal runs, 65535-byte copies, tokens with both maximal.
Generated gen_max_lengths(uint64_t seed, const StaticTables& tables);
// Random valid mix of literals, copies (dist up to 2^20) and dictionary tokens.
Generated gen_random(size_t token_count, uint64_t seed, const StaticTables& tables);

}  // namespace vbr::matgen
