// Static-dictionary matcher ABI (PLAN.md §5 stage 2, dict_match.comp), compiled by BOTH C++20
// and GLSL 460. Include vbr_shared.h first.
//
// GLSL side: the includer must enable GL_EXT_shader_explicit_arithmetic_types (uint32_t/uint64_t).
//
// ---------------------------------------------------------------------------------------------
// MatchCandidate encoding produced by dict_match.comp (one candidate per input position i):
//   length_and_flags = out_len | (1 << 16) /* is_dict */ | (transform_id << 17)
//   distance_or_word = (word_len << 16) | word_idx
// where out_len (1..~37) is the length of the RFC 7932 transformed output
//   prefix(transform_id) + T(word) + suffix(transform_id) == data[i .. i + out_len),
// word_len in 4..24 and word_idx < (1 << size_bits_by_length[word_len]) name the base
// dictionary word, transform_id in 0..120. Both words are 0 when no reference matches.
// "Best" = longest out_len; ties -> lower transform_id -> shorter word_len -> lower word_idx.
//
// ---------------------------------------------------------------------------------------------
// Exact matching scheme ("fold trie in a hash table"):
//
// fold() maps a byte string to a case-insensitive key using EXACTLY the character parse of
// brotli's ToUpperCase(): a lead byte c < 0xC0 is one char (ASCII 'A'..'Z' folded to
// 'a'..'z'); c in [0xC0,0xE0) spans 2 bytes and uppercase XORs the 2nd byte with 32; c >= 0xE0
// spans 3 bytes and uppercase XORs the 3rd byte with 5. fold() clears exactly the bits
// uppercase toggles (bit 5 / bits 0,2 of the char's last byte), so
//   fold(UppercaseFirst(w)) == fold(UppercaseAll(w)) == fold(w),
// and fold is prefix-consistent (fold(x[0..m)) == fold(x)[0..m)) because the parse only
// depends on lead bytes, whose class uppercase never changes.
//
// The host inserts a NODE for every fold(w[k .. k+m)), m >= 1, for every dictionary word w
// and every start offset k in {0} U {omit-first counts used by some transform}. Nodes are keyed
// by a 32-bit hash of (folded bytes, m). A node carries a list of TERMINALS: base words whose
// transformed word T(w) (identity / uppercase-first / uppercase-all at k = 0, m = len;
// omit-last-n at k = 0, m = len - n; omit-first-n at k = n, m = len - n) has exactly this fold.
//
// The kernel, for each input position i and each distinct transform prefix P matching at i,
// walks m = 1, 2, ... over the folded input starting at s = i + |P|, probing node(m). The walk
// stops at the first absent node: every terminal of length m' >= m has all its fold prefixes
// inserted as nodes, so none can exist past an absent node. Each terminal is then validated
// byte-exactly against the input and every transform (P, op) is tried with its suffix.
// Hash collisions can only ADD false-positive nodes/terminals (merged by key on the host,
// rejected by exact validation) - they can never hide a match, so the result is exact.
//
// Work reductions (all exact):
//  - omit terminals are deduplicated per (op, word_len, transformed bytes) keeping the lowest
//    word_idx (equal outputs, the lower index wins the tie-break);
//  - omit terminals with identical transformed bytes form a group validated once; the group's
//    transforms with the empty prefix and an empty suffix are collapsed into one precomputed
//    PLAIN candidate (all have output length m, so only the tie-break order matters);
//  - each (prefix, op) transform list is split by the first byte of the suffix ("suffix
//    class") and sorted longest-suffix-first, so the first full suffix match is the best.
// ---------------------------------------------------------------------------------------------

#ifndef VBR_DICTMATCH_ABI_H
#define VBR_DICTMATCH_ABI_H

#ifdef __cplusplus
#include <cstdint>
#define VBR_DM_FN inline
#define VBR_DM_INOUT(T) T&
#else
#define VBR_DM_FN
#define VBR_DM_INOUT(T) inout T
#endif

#define VBR_DM_WG 256          // positions (threads) per workgroup
#define VBR_DM_TILE_PAD 64     // extra input bytes staged after the workgroup's positions
#define VBR_DM_MAX_PREFIXES 16 // distinct transform prefix strings
#define VBR_DM_OP_STRIDE 32    // list_info is indexed [prefix * VBR_DM_OP_STRIDE + op]
#define VBR_DM_MAX_LISTS 48    // distinct non-empty (prefix, op) transform lists
#define VBR_DM_SUFFIX_CLASSES 32  // 0 = empty suffix, 1.. = distinct suffix first bytes
#define VBR_DM_MAX_AFFIX 8     // prefix / suffix strings are stored inline (2 x uint32)
#define VBR_DM_MAX_DISPATCH_GROUPS 65535u

// Terminal = 2 x uint32. Word 1 holds the first min(m, 4) bytes of the transformed word (raw
// word bytes for the fold class), little-endian, zero padded, so short terminals validate
// without dictionary reads. Word 0: bits 0..10 word_idx, 11..15 word_len, 16..20 op,
// 21..27 transform id (PLAIN only), bit 30 PLAIN, bit 31 SAME_CONTENT.
//   op 0 = "fold class": try identity, uppercase-first and uppercase-all; m == word_len.
//   op 1..9 = omit-last-n (m = len - n, word prefix); 12..20 = omit-first-(op-11) (suffix).
// Omit terminals of one node are grouped by their exact transformed bytes; every terminal
// after the first of a group has SAME_CONTENT (the group is validated at most once).
// A PLAIN terminal (first of its group) is the precomputed best (tid, word) over the group's
// transforms with the empty prefix (meta.empty_prefix) and an empty suffix: output length m.
// The group's other terminals are only those whose op also has transforms with a prefix or
// suffix; they go through the per-(prefix, op) transform lists.
#define VBR_DM_TERM_IDX_MASK 0x7FFu
#define VBR_DM_TERM_LEN_SHIFT 11
#define VBR_DM_TERM_OP_SHIFT 16
#define VBR_DM_TERM_TID_SHIFT 21
#define VBR_DM_TERM_PLAIN 0x40000000u
#define VBR_DM_TERM_SAME_CONTENT 0x80000000u

// DictHashSlot.info: bits 0..7 terminal count, bits 8..31 offset into the terminal array.
#define VBR_DM_INFO_COUNT_MASK 0xFFu
#define VBR_DM_INFO_OFF_SHIFT 8

#define VBR_DM_HASH_SEED 0x811C9DC5u

#ifdef __cplusplus
namespace vbr {
#endif

// Open-addressed (linear probing) slot. key == 0 marks an empty slot.
struct DictHashSlot {
  uint32_t key;
  uint32_t info;
};  // 8 bytes

// Small read-only parameter block (all uint32, std430 == C++ layout).
struct DictMatchMeta {
  uint32_t slot_mask;     // capacity - 1 (capacity is a power of two)
  uint32_t max_probe;     // longest probe distance of any inserted key (loop bound)
  uint32_t num_prefixes;  // distinct prefix strings
  uint32_t empty_prefix;  // index of the empty prefix string (PLAIN terminals), or 0xFFFFFFFF
  // prefix j: length; bytes in prefix_bytes[j*2 .. j*2+1] (little-endian)
  VBR_ARRAY(uint32_t, prefix_len, VBR_DM_MAX_PREFIXES);
  VBR_ARRAY(uint32_t, prefix_bytes, VBR_DM_MAX_PREFIXES * 2);
  // Transform lists. list_info[prefix * VBR_DM_OP_STRIDE + op] = 0 when no transform has
  // this (prefix, op), else (list id + 1) | (longest suffix in the list) << 24.
  VBR_ARRAY(uint32_t, list_info, VBR_DM_MAX_PREFIXES * VBR_DM_OP_STRIDE);
  // Same for the transforms that turn EVERY word of length 4 into an empty string
  // (omit n >= 4), per prefix; their best word is (len 4, idx 0).
  VBR_ARRAY(uint32_t, empty_info, VBR_DM_MAX_PREFIXES);
  // sub_range[list * VBR_DM_SUFFIX_CLASSES + class] = start | count << 16 into list_tid.
  // Class 0: transforms with an empty suffix, tid ascending. Class c >= 1: transforms whose
  // suffix starts with a byte of class c, sorted by suffix length descending, then tid
  // ascending - so the first full suffix match is the best transform of that class.
  VBR_ARRAY(uint32_t, sub_range, VBR_DM_MAX_LISTS * VBR_DM_SUFFIX_CLASSES);
  // byte b -> suffix class in bits 8*(b&3) .. of suffix_class[b >> 2] (0: no suffix starts
  // with b)
  VBR_ARRAY(uint32_t, suffix_class, 64);
  VBR_ARRAY(uint32_t, list_tid, 256);
  // transform t: suffix len in bits 0..7; bytes in suffix_bytes[t*2 .. t*2+1]
  VBR_ARRAY(uint32_t, suffix_len, 128);
  VBR_ARRAY(uint32_t, suffix_bytes, 256);
  VBR_ARRAY(uint32_t, len_offset, 32);  // DictLUT.offsets_by_length
};

// Push constants of dict_match.comp (56 bytes).
struct DictMatchPush {
  uint64_t data_addr;   // input bytes [n]
  uint64_t out_addr;    // MatchCandidate[n]
  uint64_t dict_addr;   // RFC 7932 dictionary bytes
  uint64_t meta_addr;   // DictMatchMeta
  uint64_t slots_addr;  // DictHashSlot[slot_mask + 1]
  uint64_t terms_addr;  // uint32_t terminals
  uint32_t n;           // input length
  uint32_t base;        // first position of this dispatch
};

#ifdef __cplusplus
static_assert(sizeof(DictHashSlot) == 8, "DictHashSlot must be 8 bytes");
static_assert(sizeof(DictMatchMeta) ==
                  4 * (4 + 16 + 32 + 16 * 32 + 16 + 48 * 32 + 64 + 256 + 128 + 256 + 32),
              "DictMatchMeta layout");
static_assert(sizeof(DictMatchPush) == 56, "DictMatchPush must be 56 bytes");
}  // namespace vbr
#endif

// --- shared hashing / folding (bit-identical in C++ and GLSL) -------------------------------

// One fold step. st carries the char parse: 0 at a char boundary, else
// (bytes left in char) | (bits to clear on the char's last byte) << 8.
VBR_DM_FN uint32_t vbr_dm_fold(uint32_t c, VBR_DM_INOUT(uint32_t) st) {
  uint32_t r = st & 0xFFu;
  if (r == 0u) {
    if (c < 0xC0u) {
      return (c >= 0x41u && c <= 0x5Au) ? (c | 0x20u) : c;
    }
    st = (c < 0xE0u) ? (1u | (32u << 8)) : (2u | (5u << 8));
    return c;
  }
  uint32_t clr = st >> 8;
  r -= 1u;
  st = (r == 0u) ? 0u : (r | (clr << 8));
  return (r == 0u) ? (c & ~clr) : c;
}

VBR_DM_FN uint32_t vbr_dm_hash_step(uint32_t h, uint32_t b) { return (h ^ b) * 0x01000193u; }

// Final node key for a folded string of length m with running hash h. Never 0.
VBR_DM_FN uint32_t vbr_dm_hash_key(uint32_t h, uint32_t m) {
  uint32_t x = h ^ (m * 0x9E3779B1u);
  x ^= x >> 16;
  x *= 0x85EBCA6Bu;
  x ^= x >> 13;
  x *= 0xC2B2AE35u;
  x ^= x >> 16;
  return (x == 0u) ? 1u : x;
}

#endif  // VBR_DICTMATCH_ABI_H
