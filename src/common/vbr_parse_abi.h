// q9 parallel lazy parser ABI (PLAN.md §5 stage 3), compiled by BOTH C++20 and GLSL 460.
// Include vbr_shared.h first. GLSL: the includer enables GL_EXT_shader_explicit_arithmetic_types.
//
// Input : backward MatchCandidate[n * K] + count bytes (vbr::MatchFinder), optionally one
//         static-dictionary MatchCandidate per position (vbr::DictMatcher), the input bytes.
// Output: BrotliToken[] (absolute out_offset, literals contiguous in LiteralBuf in stream
//         order, copy_len >= 4) + LiteralBuf + Q9Counts. Feeds vbr::CmdEncoder directly.
// ---------------------------------------------------------------------------------------------
// Scoring — libbrotli's BackwardReferenceScore (c/enc/hash.h), int32, higher is better
// (units of 1/16 bit of "saving" versus literals):
//   score(len, d) = 1920 + 135 * len - 30 * floor(log2(d))
//   backward reference: len >= 4, 1 <= d, i + len <= n, d = distance;
//   dictionary reference: out_len >= 4 (transformed output length = bytes covered),
//     d = min(i, window) + 1 + ((transform << NDBITS(word_len)) | word_idx)
//     — exactly the distance libbrotli (TestStaticDictionaryItem) scores and the distance the
//     command encoder emits (max_distance + 1 + ...), so dictionary references pay their real
//     (large) distance cost; most short dictionary hits are rejected by the threshold.
//   accepted iff score > 1920 + 100 (libbrotli's kMinScore).
// best(i) = highest score; tie -> longer len; tie -> lower key (key = backward distance, or the
// BrotliToken dictionary encoding (1 << 31) | (transform << 24) | (word_len << 16) | word_idx,
// so best_key is copied straight into dist_or_dict). best_len(i) == 0: no reference.
//
// Lazy rule (libbrotli cost_diff_lazy = 175):
//   take(i) = best_len(i) != 0 AND NOT (i + 1 < n AND score(i + 1) > score(i) + delta)
//   next(i) = take(i) ? i + best_len(i) : i + 1;   next(n) = n (sink)
// The parse visits the orbit 0, next(0), next(next(0)), ... < n: a visited i with take(i) is a
// copy; a visited i without take(i) is a literal. Copy interiors are never visited.
//
// GPU passes (grid-stride loops, 256 threads per workgroup):
//   q9_score      i in [begin, end)   best_score / best_len / best_key   (per candidate range)
//   q9_take       i in [0, n]         take[i], next[i]; node flags nodef[i] = (i == 0 || i == n);
//                                     exit[n] = n; reached[n] = 0
// The parse walk (the orbit of 0 under next) in O(log) passes, hierarchically, with tiles of
// B = 4096 positions (one workgroup each):
//   q9_tile MODE 0  per tile, in LDS: exit(i) = first orbit point of i at or beyond the tile
//                   end (12 doubling rounds of next, absorbing at the tile end); writes exit[i]
//                   and nodef[exit(i)] = 1 (all writers store 1).
//   GpuScan        nodef -> nidx (n + 1, in place); node(i) <=> i == n || nidx[i+1] != nidx[i];
//                   M = nidx[n] + 1 nodes: 0, n and every exit target.
//   q9_link        node i -> succ[nidx[i]] = nidx[exit(i)], rn[nidx[i]] = (i == 0)
//   q9_walk x R2   pointer doubling over the M nodes (M read on the GPU):
//                   rn[S(k)] |= rn[k]; S <- S o S. R2 = ceil(log2(tiles + 1)): exit() moves
//                   to a later tile, so the exit-orbit of 0 has at most tiles + 1 nodes.
//                   Afterwards rn marks exactly the exit-orbit of 0 = the first orbit point
//                   of every tile the parse visits ("tile entries", at most one per tile).
//   q9_tile MODE 1  per tile, in LDS: mark the entry (node with rn set), 12 doubling rounds
//                   propagating marks along next inside the tile -> reached[i] for the tile.
//   Work is O(n) for the tile passes plus O(M log tiles) for the node doubling; M is small in
//   practice (walks from different starts merge quickly) and at most n + 1.
//   q9_flags      i in [0, n]         copyf[i] = reached & take, litf[i] = reached & !take
//   GpuScan x2    copyf -> toff (copy rank), litf -> litidx (LiteralBuf index), in place, n + 1
//   q9_tokpos     i in [0, n)         copy start i -> slot t = toff[i]: slot_pos/len/key/li[t] =
//                                     i, best_len[i], best_key[i], litidx[i]
//   q9_slotinfo   t in [0, S]         cnt[t] = tokens emitted by slot t (S = n / 4 + 2 slots)
//   GpuScan       cnt -> out_off, S + 1
//   q9_emit       t in [0, S)         BrotliToken[out_off[t] ..], Q9Counts
//   q9_litcopy    j in [0, n)         LiteralBuf[litidx[j]] = data[j] for literal bytes
// Slot t < T = toff[n] is the t-th copy (at p = slot_pos[t]) with the literal run before it,
// [end of copy t-1, p); slot T is the trailing literal run [end of last copy, n) if non-empty.
// A slot emits ceil(litlen / 65535) tokens (at least 1): literal-only chunks of 65535, then the
// last token with the remaining literals plus the copy. The run's first LiteralBuf index is
// litidx[p] - (p - run start) (the run's bytes are exactly the literals right before p).
// T <= n / 4 (copies cover >= 4 bytes), so S = n / 4 + 2 slots suffice.
// ---------------------------------------------------------------------------------------------

#ifndef VBR_PARSE_ABI_H
#define VBR_PARSE_ABI_H

#ifdef __cplusplus
#include <cstdint>
#define VBR_Q9_FN inline
#else
#define VBR_Q9_FN
#endif

#define VBR_Q9_WG 256  // threads per workgroup of every q9_*.comp
#define VBR_Q9_TILE 4096  // positions per q9_tile workgroup (16 per thread)
#define VBR_Q9_TILE_LOG 12

#define VBR_Q9_SCORE_BASE 1920
#define VBR_Q9_LITERAL_SCORE 135
#define VBR_Q9_DIST_PENALTY 30
#define VBR_Q9_MIN_SCORE (VBR_Q9_SCORE_BASE + 100)
#define VBR_Q9_LAZY_DELTA 175
#define VBR_Q9_MIN_BACKWARD_LEN 4
#define VBR_Q9_MIN_DICT_LEN 4
#define VBR_Q9_MAX_RUN 65535  // lit_len is 16-bit: longer literal runs are split

// "No reference" score (INT32_MIN, written so GLSL does not see an overflowing literal).
#define VBR_Q9_NO_SCORE (-2147483647 - 1)

// Q9ScorePush::flags
#define VBR_Q9_F_DICT 1u  // dcands is valid

#ifdef __cplusplus
namespace vbr {
#endif

// floor(log2(x)), x >= 1.
VBR_Q9_FN uint32_t vbr_q9_ilog2(uint32_t x) {
#ifdef __cplusplus
  return 31u - uint32_t(__builtin_clz(x));
#else
  return uint32_t(findMSB(x));
#endif
}

// RFC 7932 NDBITS (size_bits_by_length) for word_len 4..24, 4-bit nibbles. The test checks this
// against DictLUT::size_bits_by_length.
VBR_Q9_FN uint32_t vbr_q9_ndbits(uint32_t word_len) {
  const uint32_t k = word_len - 4u;  // 0..20
  const uint32_t w = (k < 8u) ? 0xAAAABBAAu : ((k < 16u) ? 0x7877899Au : 0x00055667u);
  return (w >> (4u * (k & 7u))) & 0xFu;
}

VBR_Q9_FN int32_t vbr_q9_score(uint32_t len, uint32_t dist) {
  return int32_t(VBR_Q9_SCORE_BASE) + int32_t(VBR_Q9_LITERAL_SCORE) * int32_t(len) -
         int32_t(VBR_Q9_DIST_PENALTY) * int32_t(vbr_q9_ilog2(dist));
}

// Distance libbrotli / the command encoder use for a dictionary reference at position pos.
// key = (1 << 31) | (transform << 24) | (word_len << 16) | word_idx.
VBR_Q9_FN uint32_t vbr_q9_dict_distance(uint32_t key, uint32_t pos, uint32_t window) {
  const uint32_t tid = (key >> 24u) & 0x7Fu;
  const uint32_t wl = (key >> 16u) & 0x1Fu;
  const uint32_t idx = key & 0xFFFFu;
  return (pos < window ? pos : window) + 1u + ((tid << vbr_q9_ndbits(wl)) | idx);
}

// True if candidate a beats candidate b (score desc, len desc, key asc).
VBR_Q9_FN bool vbr_q9_better(int32_t score_a, uint32_t len_a, uint32_t key_a, int32_t score_b,
                             uint32_t len_b, uint32_t key_b) {
  if (score_a != score_b) return score_a > score_b;
  if (len_a != len_b) return len_a > len_b;
  return key_a < key_b;
}

// Written by q9_emit (global thread 0).
struct Q9Counts {
  uint32_t num_tokens;
  uint32_t num_literals;  // LiteralBuf bytes
  uint32_t num_copies;    // copy / dictionary tokens
  uint32_t walk_nodes;    // M: nodes of the walk's node graph (diagnostics)
};

#ifdef __cplusplus
// --- push-constant mirrors (byte-for-byte with the shaders' push blocks) ----------------------
struct Q9ScorePush {     // q9_score.comp
  uint64_t cands;        // MatchCandidate[(end - begin) * K] for positions [begin, end)
  uint64_t counts;       // uint8[end - begin]
  uint64_t dcands;       // MatchCandidate[n] (dictionary, indexed by absolute position)
  uint64_t best_score;   // int32[n]
  uint64_t best_len;     // uint32[n]
  uint64_t best_key;     // uint32[n]
  uint32_t n;
  uint32_t K;
  uint32_t begin;
  uint32_t end;
  uint32_t window;       // max backward distance, (1 << lgwin) - 16
  uint32_t flags;        // VBR_Q9_F_*
};
static_assert(sizeof(Q9ScorePush) == 72);

struct Q9TakePush {  // q9_take.comp, i in [0, n]
  uint64_t best_score;
  uint64_t best_len;
  uint64_t take;     // uint8[n + 1]
  uint64_t next;     // uint32[n + 1]
  uint64_t reached;  // uint8[n + 1] (only reached[n] = 0 here)
  uint64_t nodef;    // uint32[n + 1]
  uint64_t exit;     // uint32[n + 1] (only exit[n] = n here)
  uint32_t n;
  uint32_t delta;
};
static_assert(sizeof(Q9TakePush) == 64);

struct Q9TilePush {  // q9_tile.comp (MODE 0: exits, MODE 1: marks), one workgroup per tile
  uint64_t next;     // uint32[n + 1]
  uint64_t exit;     // MODE 0 out: uint32[n + 1]
  uint64_t nodef;    // MODE 0 out: node flags; MODE 1 in: nidx (scanned)
  uint64_t rn;       // MODE 1 in: uint8 node-reached flags
  uint64_t reached;  // MODE 1 out: uint8[n + 1]
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(Q9TilePush) == 48);

struct Q9LinkPush {  // q9_link.comp, i in [0, n]
  uint64_t exit;
  uint64_t nidx;
  uint64_t succ;  // uint32[M]
  uint64_t rn;    // uint8[M]
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(Q9LinkPush) == 40);

struct Q9WalkPush {  // q9_walk.comp, one doubling round over the M = nidx[n] + 1 nodes
  uint64_t rn;
  uint64_t jump_in;
  uint64_t jump_out;
  uint64_t nidx;
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(Q9WalkPush) == 40);

struct Q9FlagsPush {  // q9_flags.comp, i in [0, n]
  uint64_t reached;
  uint64_t take;
  uint64_t copyf;  // uint32[n + 1] -> toff after the scan
  uint64_t litf;   // uint32[n + 1] -> litidx after the scan
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(Q9FlagsPush) == 40);

struct Q9TokPosPush {  // q9_tokpos.comp, i in [0, n): per-copy slot arrays
  uint64_t toff;
  uint64_t litidx;
  uint64_t best_len;
  uint64_t best_key;
  uint64_t slot_pos;  // uint32[n / 4 + 2] each
  uint64_t slot_len;
  uint64_t slot_key;
  uint64_t slot_li;   // litidx at the copy position
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(Q9TokPosPush) == 72);

struct Q9SlotPush {  // q9_slotinfo.comp, t in [0, slots]
  uint64_t toff;
  uint64_t slot_pos;
  uint64_t slot_len;
  uint64_t cnt;  // uint32[slots + 1]; cnt[slots] = 0
  uint32_t n;
  uint32_t slots;
};
static_assert(sizeof(Q9SlotPush) == 40);

struct Q9EmitPush {  // q9_emit.comp, t in [0, slots)
  uint64_t toff;
  uint64_t slot_pos;
  uint64_t slot_len;
  uint64_t slot_key;
  uint64_t slot_li;
  uint64_t litidx;
  uint64_t out_off;  // exclusive scan of cnt (slots + 1 entries)
  uint64_t tokens;   // BrotliToken[q9_token_cap(n)], 16-byte aligned
  uint64_t counts;   // Q9Counts
  uint64_t nidx;     // walk node index (Q9Counts::walk_nodes = nidx[n] + 1)
  uint32_t n;
  uint32_t slots;
};
static_assert(sizeof(Q9EmitPush) == 88);

struct Q9LitCopyPush {  // q9_litcopy.comp, j in [0, n)
  uint64_t data;
  uint64_t lits;    // uint8[n]
  uint64_t litidx;  // uint32[n + 1]
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(Q9LitCopyPush) == 32);
static_assert(sizeof(Q9Counts) == 16);

inline uint32_t q9_slots(uint32_t n) { return n / 4u + 2u; }
// Upper bound on emitted tokens: one per slot plus one per 65535 literal bytes.
inline uint32_t q9_token_cap(uint32_t n) { return q9_slots(n) + n / VBR_Q9_MAX_RUN + 1u; }
#endif  // __cplusplus

#ifdef __cplusplus
}  // namespace vbr
#endif

#endif  // VBR_PARSE_ABI_H
