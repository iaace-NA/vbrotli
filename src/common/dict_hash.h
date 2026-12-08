// Host-side builder for the static-dictionary matcher tables (dict_match.comp).
// See vbr_dictmatch_abi.h for the matching scheme and the candidate encoding.
#pragma once

#include "rfc7932_tables.h"
#include "vbr_dictmatch_abi.h"
#include "vbr_shared.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vbr {

struct DictHashTables {
  DictMatchMeta meta{};
  std::vector<DictHashSlot> slots;  // power-of-two capacity, load factor <= 0.5
  std::vector<uint32_t> terms;      // 2 words per terminal (see vbr_dictmatch_abi.h), per node

  // Build statistics.
  uint32_t num_nodes = 0;
  uint32_t num_terms = 0;
  uint32_t max_terms_per_node = 0;
  uint32_t max_affix_window = 0;  // max |prefix| + 24 + max |suffix| (<= VBR_DM_TILE_PAD)
};

// Builds the hash tables from the RFC 7932 static tables. Throws std::runtime_error if the
// tables violate a limit of the ABI (affix > 8 bytes, > 16 prefixes, terminal list overflow).
DictHashTables build_dict_hash(const StaticTables& tables);

// Best-candidate order: longer out_len, then lower transform id, shorter word_len, lower idx.
// Returns true if a is strictly better than b. Zero candidates (no match) lose to everything.
bool dict_candidate_better(const MatchCandidate& a, const MatchCandidate& b);

// CPU model of dict_match.comp for position i (same tables, same algorithm). Used by tests to
// localise GPU-vs-reference differences; not a hot path.
MatchCandidate dict_match_cpu(const StaticTables& st, const DictHashTables& ht,
                              const uint8_t* data, size_t n, size_t i);

// Candidate field helpers.
inline uint32_t dict_cand_len(const MatchCandidate& c) { return c.length_and_flags & 0xFFFFu; }
inline uint32_t dict_cand_transform(const MatchCandidate& c) {
  return (c.length_and_flags >> 17) & 0x7Fu;
}
inline uint32_t dict_cand_word_len(const MatchCandidate& c) { return c.distance_or_word >> 16; }
inline uint32_t dict_cand_word_idx(const MatchCandidate& c) {
  return c.distance_or_word & 0xFFFFu;
}
inline MatchCandidate make_dict_candidate(uint32_t out_len, uint32_t tid, uint32_t word_len,
                                          uint32_t word_idx) {
  MatchCandidate c;
  c.length_and_flags = out_len | (1u << 16) | (tid << 17);
  c.distance_or_word = (word_len << 16) | word_idx;
  return c;
}

}  // namespace vbr
