// q9 parallel lazy parser — CPU reference, token expander and cost estimates (tests/q9parse).
// The reference applies exactly the rules of src/common/vbr_parse_abi.h (same shared scoring
// functions) but walks the parse SEQUENTIALLY and emits tokens/literals in one forward pass,
// an independent formulation of what the GPU computes with pointer doubling and scans.
#pragma once

#include "vbr_parse_abi.h"
#include "vbr_shared.h"

#include <cstdint>
#include <string>
#include <vector>

struct BrotliTransforms;  // libbrotli common/transform.h

namespace vbr {

struct Q9CandInputs {
  const uint8_t* data = nullptr;          // n input bytes
  uint32_t n = 0;
  const MatchCandidate* cands = nullptr;  // n * K backward candidates
  uint32_t K = 0;
  const uint8_t* counts = nullptr;        // n per-position candidate counts
  const MatchCandidate* dcands = nullptr; // n dictionary candidates, or nullptr
  uint32_t window = (1u << 22) - 16;
};

struct Q9ParseResult {
  std::vector<BrotliToken> tokens;
  std::vector<uint8_t> literals;
  std::vector<int32_t> best_score;  // per position
  std::vector<uint32_t> best_len;
  std::vector<uint32_t> best_key;
  std::vector<uint8_t> take;        // n + 1
  std::vector<uint8_t> reached;     // n + 1 (reached[n] = 0)
  uint32_t num_copies = 0;
};

void q9_parse_ref(const Q9CandInputs& in, uint32_t delta, Q9ParseResult& out);

// Expands tokens + LiteralBuf; dictionary tokens via BrotliTransformDictionaryWord. Returns
// false with *err on the first inconsistency (out_offset, literal range, distance, dictionary).
bool q9_expand(const std::vector<BrotliToken>& tokens, const std::vector<uint8_t>& lits,
               const uint8_t* dict, const DictLUT& lut, const BrotliTransforms* bt,
               std::vector<uint8_t>& out, std::string* err);

// Structural checks the command encoder relies on: absolute contiguous out_offsets, literals
// contiguous in LiteralBuf in stream order, copy_len >= 2 for copies, dist <= min(pos, window).
bool q9_check_contract(const std::vector<BrotliToken>& tokens, size_t num_lits, uint32_t n,
                       uint32_t window, std::string* err);

// Rough bit-cost model of a token stream: 8 bits per literal; per copy 10 (command) +
// floor(log2(copy_len)) (length extra) + 6 + floor(log2(distance)) bits, the dictionary
// distance being the one the command encoder emits. All-literal baseline: 8 * n.
double q9_rough_bits(const std::vector<BrotliToken>& tokens, uint32_t window);

}  // namespace vbr
