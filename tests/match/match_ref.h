// CPU reference for the GPU match finder (tests/match), and a brute-force longest-match oracle.
//
// The reference implements the same algorithm as match_finder.cpp/match_find.comp but through an
// independent formulation: instead of a radix-sorted (key, position) index it builds, in one
// sequential pass, a hash chain prev[i] = the most recent earlier position with the same 4-byte
// key (little-endian, zero padding past n). Walking prev[] from i visits exactly the "R most recent
// earlier occurrences" that the GPU finds as the R preceding entries of its stable sort.
// Per position: nearest first, stop at distance > window; a candidate (len, dist) is kept iff
// len >= min_len and len > every kept length, at most K of them; len is capped at
// min(max_len, n - i). Positions with n - i < 4 get none.
#pragma once

#include "match_finder.h"  // vbr::MatchFindParams
#include "vbr_shared.h"    // vbr::MatchCandidate

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace vbr_test {

constexpr uint32_t kNone = 0xFFFFFFFFu;

// data must have n + 8 readable bytes (zero padded).
inline uint32_t load_le32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

// Common prefix of data[a..] and data[b..], capped at cap (reads at most 7 bytes past a + cap).
inline uint32_t ref_match_len(const uint8_t* data, uint32_t a, uint32_t b, uint32_t cap) {
  uint32_t len = 0;
  while (len < cap) {
    uint64_t x, y;
    std::memcpy(&x, data + a + len, 8);
    std::memcpy(&y, data + b + len, 8);
    if (x != y) return std::min(cap, len + uint32_t(__builtin_ctzll(x ^ y) >> 3));
    len += 8;
  }
  return cap;
}

// prev[i]: most recent j < i with the same 4-byte key (kNone if none, or n - i < 4).
inline std::vector<uint32_t> build_prev_chain(const uint8_t* data, uint32_t n) {
  std::vector<uint32_t> prev(n, kNone);
  if (n < 4) return prev;
  // Open-addressing map key -> last position + 1, grown at load factor 1/2.
  uint32_t bits = 16;
  std::vector<uint64_t> table(size_t(1) << bits, 0);
  size_t used = 0;
  auto slot_of = [&](std::vector<uint64_t>& t, uint32_t b, uint32_t key) -> uint64_t& {
    size_t mask = (size_t(1) << b) - 1;
    size_t h = (uint32_t(key * 0x9E3779B1u) >> (32 - b)) & mask;
    while (t[h] != 0 && uint32_t(t[h] >> 32) != key) h = (h + 1) & mask;
    return t[h];
  };
  for (uint32_t i = 0; i + 4 <= n; ++i) {
    const uint32_t key = load_le32(data + i);
    uint64_t& s = slot_of(table, bits, key);
    if (s == 0) {
      ++used;
    } else {
      prev[i] = uint32_t(s) - 1;
    }
    s = (uint64_t(key) << 32) | (i + 1);
    if (used * 2 > table.size()) {
      std::vector<uint64_t> bigger(table.size() * 2, 0);
      for (uint64_t e : table) {
        if (e != 0) slot_of(bigger, bits + 1, uint32_t(e >> 32)) = e;
      }
      table.swap(bigger);
      ++bits;
    }
  }
  return prev;
}

// Candidates of positions [begin, end): out[(i - begin) * K + k], counts[i - begin].
inline void ref_candidates_range(const uint8_t* data, uint32_t n, const uint32_t* prev,
                                 const vbr::MatchFindParams& p, uint32_t begin, uint32_t end,
                                 vbr::MatchCandidate* out, uint8_t* counts) {
  for (uint32_t i = begin; i < end; ++i) {
    vbr::MatchCandidate* c = out + size_t(i - begin) * p.K;
    std::memset(c, 0, sizeof(vbr::MatchCandidate) * p.K);
    uint32_t kept = 0;
    if (n - i >= 4) {
      const uint32_t cap = std::min(p.max_len, n - i);
      uint32_t best = 0;
      uint32_t j = prev[i];
      for (uint32_t step = 0; step < p.R && j != kNone; ++step, j = prev[j]) {
        const uint32_t dist = i - j;
        if (dist > p.window) break;
        const uint32_t len = ref_match_len(data, i, j, cap);
        if (len >= p.min_len && len > best && kept < p.K) {
          c[kept].length_and_flags = len;
          c[kept].distance_or_word = dist;
          ++kept;
          best = len;
        }
        if (len >= cap) break;  // output-neutral: nothing farther can be strictly longer
      }
    }
    counts[i - begin] = uint8_t(kept);
  }
}

// Multi-threaded ref_candidates_range.
inline void ref_candidates(const uint8_t* data, uint32_t n, const uint32_t* prev,
                           const vbr::MatchFindParams& p, uint32_t begin, uint32_t end,
                           vbr::MatchCandidate* out, uint8_t* counts, unsigned threads = 8) {
  const uint32_t total = end - begin;
  if (total < 65536 || threads <= 1) {
    ref_candidates_range(data, n, prev, p, begin, end, out, counts);
    return;
  }
  std::vector<std::thread> pool;
  const uint32_t step = (total + threads - 1) / threads;
  for (uint32_t b = begin; b < end; b += step) {
    const uint32_t e = std::min(end, b + step);
    pool.emplace_back([=] {
      ref_candidates_range(data, n, prev, p, b, e, out + size_t(b - begin) * p.K,
                           counts + (b - begin));
    });
  }
  for (auto& t : pool) t.join();
}

// True longest match at i: max over j in [i - window, i) of the common prefix length, capped at
// min(max_len, n - i); 0 if below min_len or n - i < 4.
inline uint32_t brute_longest(const uint8_t* data, uint32_t n, uint32_t i,
                              const vbr::MatchFindParams& p) {
  if (n - i < 4) return 0;
  const uint32_t cap = std::min(p.max_len, n - i);
  const uint32_t key = load_le32(data + i);
  const uint32_t lo = i > p.window ? i - p.window : 0;
  uint32_t best = 0;
  for (uint32_t j = i; j-- > lo;) {
    if (load_le32(data + j) != key) continue;
    const uint32_t len = ref_match_len(data, i, j, cap);
    if (len > best) {
      best = len;
      if (best == cap) break;
    }
  }
  return best >= p.min_len ? best : 0;
}

}  // namespace vbr_test
