// Brute-force reference for the static-dictionary matcher: every (word_len, word_idx,
// transform) output of BrotliTransformDictionaryWord() over all 13,504 words x 121
// transforms, compared byte-for-byte at each queried position. The only filter is bucketing
// outputs by their first one/two bytes, which cannot drop a match.
#pragma once

#include "vbr_shared.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace vbr_test {

class BruteDict {
 public:
  BruteDict();  // ~1.63M transformed outputs

  // Best candidate at position i of data[0..n) under the dict_match tie-break rule.
  vbr::MatchCandidate best(const uint8_t* data, size_t n, size_t i) const;

  size_t num_outputs() const { return recs1_.size() + recs2_.size(); }

  // Transformed output of (word_len, word_idx, tid); returns its length.
  static int transform(uint8_t* dst, uint32_t word_len, uint32_t word_idx, uint32_t tid);

 private:
  struct Rec {
    uint32_t off;  // into pool_
    uint8_t len;
    uint8_t tid;
    uint8_t wlen;
    uint8_t pad;
    uint16_t widx;
  };
  std::vector<uint8_t> pool_;
  std::vector<Rec> recs1_;        // outputs of length 1, bucketed by byte 0
  std::vector<uint32_t> start1_;  // 257
  std::vector<Rec> recs2_;        // outputs of length >= 2, bucketed by bytes 0..1
  std::vector<uint32_t> start2_;  // 65537
};

// Runs fn(i) for every i in [0, count) on all hardware threads.
void parallel_for(size_t count, const std::function<void(size_t)>& fn);

}  // namespace vbr_test
