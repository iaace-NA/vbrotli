// q10/q11 optimal-parse ABI (PLAN.md §5 stage 3, "Zopfli" shortest path, single-file tiled
// mode), compiled by BOTH C++20 and GLSL 460. Include vbr_shared.h first.
// GLSL: the includer enables GL_EXT_buffer_reference and GL_EXT_shader_explicit_arithmetic_types
// (this header includes vbr_cmdenc_abi.h for the RFC 7932 length / distance code functions).
//
// Input : backward MatchCandidate[n * K] (vbr::MatchFinder: per position up to K Pareto
//         candidates, nearest first, lengths strictly increasing, unused slots zero; every length
//         4..len at that distance is also available), optionally one static-dictionary
//         MatchCandidate per position (vbr::DictMatcher), the input bytes.
// Output: BrotliToken[] (absolute out_offset, literals contiguous in LiteralBuf in stream order,
//         copy_len >= 4, lit_len <= 32768) + LiteralBuf + ZopfliCounts. Feeds vbr::CmdEncoder.
// ---------------------------------------------------------------------------------------------
// COST MODEL (fixed point, 1/256 bit units, all uint32; identical on CPU and GPU).
//   literal edge  i -> i+1 : lit[data[i]]
//   copy edge     i -> i+l : cmd[sym] + 256 * (insext(ic) + copyext(cc)) + distance part
//     ic  = insert code of ins(i) (the literal run length on the chosen path into i, saturated
//           at 32767 - still exact for the insert code), cc = copy code of lc (lc = l for
//           backward copies, word_len for dictionary words).
//     Last distance: every node also carries ld(i) = distance of the last backward copy on the
//     chosen path into i (0 at a tile root and after a dictionary word; literals keep it).
//     A backward copy is classified like libbrotli ComputeDistanceCode restricted to ring[0]:
//     d == ld -> short code 0: sym = CombineLengthCodes(ic, cc, true) and no distance when that
//     is < 128 (ic < 8, cc < 16), else CombineLengthCodes(ic, cc, false) + dist[0];
//     d == ld -1,+1,-2,+2,-3,+3 -> short code 4..9: CombineLengthCodes(ic, cc, false) +
//     dist[code], no extra bits; otherwise CombineLengthCodes(ic, cc, false) + dist[dsym] +
//     256 * dnb (prefix code + extra bits of the intermediate code d + 15, NPOSTFIX = NDIRECT =
//     0). Codes 1..3 and 10..15 (older ring entries) are NOT modelled (vbr_zp_copy_syms).
//     Ring probes: from node i with ld(i) != 0, the match lengths L_r at distances ld + off_r,
//     off = 0, -1, +1, -2, +2, -3, +3 (r = 0..6, capped at min(D - i, max_zopfli_len)) add ring
//     edges (cand 9 + r) of lengths prev+1..L_r, prev = max earlier L (from 3), like libbrotli's
//     short-code loop in UpdateNodes (best_len carried across the codes).
//   Tables per cost "region" (VBR_ZP_TAB_SIZE uints: lit[256] | cmd[704] | dist[64]):
//   pass 1 (static, libbrotli ZopfliCostModelSetFromLiteralCosts): cmd[i] = log2(11 + i),
//     dist[s] = log2(20 + s); lit[c] per TILE from the byte histogram h of the window
//     [tile_start - 2048, tile_end + 2048) clipped to [0, n): log2(total) - log2(max(h[c], 1))
//     + 0.029 bits, then x < 1 bit -> (x + 1) / 2 (libbrotli's estimator with one histogram per
//     tile instead of a per-byte sliding window, and no UTF-8 / prologue terms).
//   pass 2 (q11, libbrotli ZopfliCostModelSetFromCommands / SetCost): histograms of the pass-1
//     tokens per region of region_tiles tiles (literal bytes by position, command and distance
//     symbols of copy tokens by copy position, vbr_zp_copy_syms with ld = distance of the
//     nearest earlier copy token, 0 if that is a dictionary word or there is none); cost =
//     log2(sum) - log2(h), at least 1 bit; an
//     absent symbol costs log2(sum + #absent) + 2 bits (literals: log2(sum) + 2).
//   log2 is vbr_zp_log2_q16: floor(log2(x) * 65536) by exact integer squaring.
//
// TILED DP (zopfli_dp.comp, one 256-thread workgroup per tile t; CPU reference identical):
//   tile t owns [T*t, b_t), b_t = min(n, T*(t+1)), T = VBR_ZP_TILE. Its DP domain is
//   [a_t, b_t], a_t = max(0, T*t - W) (W = VBR_ZP_WARM warm-up prefix), root a_t with cost 0 and
//   ins 0. Domain node j (position a_t + j), D = b_t - a_t:
//     copyin(j) = lexicographic min over copy edges into j of (cost, key),
//       key = ((0x7FFF - (src >> 2)) << 17) | (l << 4) | cand   (src = source node index;
//       cand 0..7 = backward candidate slot, 8 = dictionary, 9..15 = ring probes): equal
//       costs prefer the newest
//       4-node chunk, then the shorter edge, then the lower slot;
//     node(j) = copy edge if copyin.cost <= cost(j-1) + lit, else literal edge from j-1.
//   Copy edges from node j (all must end <= D, so a tile's path ends exactly at b_t; ring edges
//   last, see the cost model):
//     backward candidates k = 0.. in order, L = min(len_k, D - j); skip unless L > prev
//     (prev starts at 3): lengths prev+1..L, or only L when L > max_zopfli_len (libbrotli
//     UpdateNodes; 150 for q10, 325 for q11); prev = L. Dictionary: one edge, l = out_len when
//     4 <= out_len <= D - j. Every copy edge has l >= 4, so the 4 nodes of a chunk only receive
//     copy edges from earlier chunks: the GPU resolves a chunk (redundantly in every thread, the
//     literal chain is 4 sequential steps), then relaxes its edges with shared atomicMin on the
//     cost (phase A) and, for edges that hit the minimum, atomicMin on the key (phase B).
//     Older keys that lost on cost always carry a larger tag, so the result is exactly the
//     lexicographic min; phase C: the edge that won (cost and key equal) stores its distance
//     (dictionary token for words) for the target, giving ld of the resolved node and the
//     output distance. Ring probe lengths are computed by the node's 64 lanes in parallel
//     (first mismatch by shared atomicMin) before phase A: 4 barriers per chunk of 4 positions.
//   Backtrack from D marks the tile's path. Output per domain position p (uvec2: info, dist):
//     main[p] for p in [T*t, b_t), warm[t*W + p - (T*t - W)] for p in [T*t - W, T*t) (t >= 1);
//     info = VBR_ZP_NODE | cand << 16 | len for path nodes (literal: cand 15 AND len 1, copies
//     have len >= 4), else 0;
//     dist = backward distance or the BrotliToken dictionary encoding.
//
// SEAM RULE (zopfli_seam.comp, boundary t >= 1 between tile t-1 and tile t):
//   tile t-1's path always has a node at T*t (its forced end). x_t = the LAST position in
//   [T*t - W, T*t] that is a node of both tile t-1's path (main) and tile t's path (warm, or main
//   at T*t): the final path follows tile t-1 up to x_t and tile t from x_t (y_t = x_t). If there
//   is no common node (typically one long copy of tile t jumps over T*t): x_t = T*t and
//   y_t = first node of tile t's path in (T*t, b_t] (b_t if none). The gap [T*t, y_t) is the
//   tail of tile t's crossing edge s -> y_t (s = its last warm node); if that edge is a backward
//   copy and y_t - T*t >= 4, the gap becomes ONE copy at T*t with the same distance (valid: a
//   suffix of a valid copy), else literals. join[t] = (x_t, y_t, info, dist) with (info, dist)
//   the gap edge at T*t (0 when y_t == x_t); join[0] = 0.
//   Final edge at p (zopfli_final.comp), t = p / T:
//     p >= x_{t+1} (t+1 < tiles) -> warm of tile t+1;
//     T*t <= p < y_t -> gap: copy (info, dist) at p == T*t and interior after it, or literal;
//     else main[p].
//   Exactness across seams is not claimed (each tile's DP is rooted at its own warm-up start);
//   validity is: the final path is a chain of edges from 0 to n.
//
// TOKENS: markers p in [0, n]: copy nodes, literal nodes at p % 32768 == 0 (p > 0) and p == n.
//   Token k at marker p covers the literal run since the previous token's end plus the copy
//   (copy_len 0 for the split / final markers). tokidx = exclusive scan of the marker flags,
//   litidx = exclusive scan of the literal-node flags (vbr::GpuScan).
// GPU passes (all 256 threads per workgroup; one dispatch each):
//   zopfli_dp      tile t in [tile_begin, tile_end)             main / warm
//   zopfli_seam    boundary t in [0, tiles)                      join (uvec4)
//   zopfli_final   p in [0, n]                                   fin (uvec2), mark, litf
//   GpuScan x2     mark -> tokidx, litf -> litidx (in place, n + 1)
//   zopfli_tokpos  p in [0, n]                                   tokpos[tokidx[p]] = p
//   zopfli_emit    k in [0, tokens)                              BrotliToken, counts, cmd/dist hist
//   zopfli_litcopy p in [0, n)                                   LiteralBuf, literal hist
//   zopfli_costs   region r (q11, between the passes)            cost tables from the histograms
// ---------------------------------------------------------------------------------------------

#ifndef VBR_ZOPFLI_ABI_H
#define VBR_ZOPFLI_ABI_H

#include "vbr_cmdenc_abi.h"

#ifdef __cplusplus
#include <cstdint>
#define VBR_ZP_FN inline
#else
#define VBR_ZP_FN
#endif

#define VBR_ZP_WG 256u          // threads per workgroup of every zopfli_*.comp
#define VBR_ZP_TILE 4096u       // tile size T
#define VBR_ZP_WARM 256u        // warm-up prefix W
#define VBR_ZP_DOMAIN 4352u     // T + W: largest DP domain (nodes 0..D)
#define VBR_ZP_MIN_LEN 4u       // shortest copy edge (= chunk size of the GPU DP)
#define VBR_ZP_MAX_K 8u         // backward candidates per position
#define VBR_ZP_LIT_MARGIN 2048u // pass-1 literal histogram window margin around a tile
#define VBR_ZP_SPLIT 32768u     // literal runs are split at positions p % 32768 == 0
#define VBR_ZP_ONE 256u         // cost of one bit
#define VBR_ZP_MAX_INS 32767u   // ins saturation (insert code 23 from 22594 on)
#define VBR_ZP_INF 0xFFFFFFFFu
#define VBR_ZP_MAXZ_Q10 150u
#define VBR_ZP_MAXZ_Q11 325u
#define VBR_ZP_DEFAULT_REGION_TILES 64u  // 256 KiB cost regions (libbrotli lgblock 18)

// cost table / histogram layout (per region, uint32)
#define VBR_ZP_TAB_LIT 0u
#define VBR_ZP_TAB_CMD 256u
#define VBR_ZP_TAB_DIST 960u
#define VBR_ZP_TAB_SIZE 1024u
#define VBR_ZP_NUM_CMD 704u
#define VBR_ZP_NUM_DIST 64u  // BROTLI_DISTANCE_ALPHABET_SIZE(0, 0, 24)

// path info word
#define VBR_ZP_NODE 0x80000000u
#define VBR_ZP_CAND_DICT 8u
#define VBR_ZP_CAND_RING 9u   // 9..15: ring probes r = 0..6
#define VBR_ZP_RING_PROBES 7u
#define VBR_ZP_CAND_LIT 15u
#define VBR_ZP_LIT_INFO (VBR_ZP_NODE | (VBR_ZP_CAND_LIT << 16) | 1u)
#define VBR_ZP_KEY_TAG_SHIFT 17u
#define VBR_ZP_KEY_TAG_MAX 0x7FFFu

#ifdef __cplusplus
namespace vbr {
#endif

VBR_ZP_FN uint32_t vbr_zp_log2floor(uint32_t x) { return vbr_ce_log2floor(x); }

// floor(log2(x) * 65536) for x >= 1 (exact integer squaring); 0 for x == 0 (as libbrotli's
// FastLog2(0)).
VBR_ZP_FN uint32_t vbr_zp_log2_q16(uint32_t x) {
  if (x <= 1u) return 0u;
  const uint32_t e = vbr_zp_log2floor(x);
  uint64_t m = uint64_t(x) << (31u - e);  // [2^31, 2^32): mantissa in Q31
  uint32_t r = e << 16u;
  for (uint32_t i = 0u; i < 16u; ++i) {
    m = (m * m) >> 31u;  // [2^31, 2^33)
    if (m >= (uint64_t(1u) << 32u)) {
      m >>= 1u;
      r |= 1u << (15u - i);
    }
  }
  return r;
}

// Q16 -> cost units (1/256 bit), rounded.
VBR_ZP_FN uint32_t vbr_zp_q16_to_cost(uint32_t q16) { return (q16 + 128u) >> 8u; }

// RFC 7932 insert / copy length extra bits by code.
VBR_ZP_FN uint32_t vbr_zp_ins_extra(uint32_t code) {
  if (code < 6u) return 0u;
  if (code < 16u) return (code - 4u) >> 1u;
  if (code < 21u) return code - 10u;
  return (code == 21u) ? 12u : ((code == 22u) ? 14u : 24u);
}
VBR_ZP_FN uint32_t vbr_zp_copy_extra(uint32_t code) {
  if (code < 8u) return 0u;
  if (code < 18u) return (code - 6u) >> 1u;
  if (code < 23u) return code - 12u;
  return 24u;
}

// Command symbol (explicit distance) and the extra-bit cost of an (ins, lc) pair.
VBR_ZP_FN uint32_t vbr_zp_cmd_sym(uint32_t ins, uint32_t lc) {
  return vbr_ce_combine(vbr_ce_insert_code(ins), vbr_ce_copy_code(lc), false);
}
VBR_ZP_FN uint32_t vbr_zp_cmd_extra_cost(uint32_t ins, uint32_t lc) {
  return VBR_ZP_ONE * (vbr_zp_ins_extra(vbr_ce_insert_code(ins)) +
                       vbr_zp_copy_extra(vbr_ce_copy_code(lc)));
}

// Distance prefix symbol (< 64) and extra bits of distance d >= 1, NPOSTFIX = NDIRECT = 0.
VBR_ZP_FN uint32_t vbr_zp_dist_sym(uint32_t d) { return vbr_ce_prefix_encode(d + 15u, 0u, 0u).sym; }
VBR_ZP_FN uint32_t vbr_zp_dist_nbits(uint32_t d) {
  return vbr_ce_prefix_encode(d + 15u, 0u, 0u).nbits;
}

// RFC 7932 NDBITS (size_bits_by_length) for word_len 4..24 (checked against DictLUT).
VBR_ZP_FN uint32_t vbr_zp_ndbits(uint32_t word_len) {
  const uint32_t k = word_len - 4u;
  const uint32_t w = (k < 8u) ? 0xAAAABBAAu : ((k < 16u) ? 0x7877899Au : 0x00055667u);
  return (w >> (4u * (k & 7u))) & 0xFu;
}

// Ring probe r = 0..6: distance offset from ld (0, -1, +1, -2, +2, -3, +3).
VBR_ZP_FN int32_t vbr_zp_ring_off(uint32_t r) {
  const int32_t m = int32_t((r + 1u) >> 1u);
  return ((r & 1u) != 0u) ? -m : m;
}

// Symbols of a copy (see COST MODEL). ld = last distance (0 = unknown); dict: dictionary word.
struct ZpCopySyms {
  uint32_t cmd;
  uint32_t dsym;
  uint32_t dnbits;
  uint32_t has_dist;
};
// Explicit distance code of distance d: dsym | nbits << 8.
VBR_ZP_FN uint32_t vbr_zp_dist_code(uint32_t d) {
  const CeDistEnc e = vbr_ce_prefix_encode(d + 15u, 0u, 0u);
  return (e.sym < VBR_ZP_NUM_DIST ? e.sym : VBR_ZP_NUM_DIST - 1u) | (e.nbits << 8u);
}
// As vbr_zp_copy_syms with the explicit code of d precomputed (dcode = vbr_zp_dist_code(d)).
VBR_ZP_FN ZpCopySyms vbr_zp_copy_syms_pre(uint32_t ins, uint32_t lc, uint32_t d, uint32_t ld,
                                          bool dict, uint32_t dcode) {
  ZpCopySyms r;
  const uint32_t ic = vbr_ce_insert_code(ins);
  const uint32_t cc = vbr_ce_copy_code(lc);
  r.dsym = 0u;
  r.dnbits = 0u;
  r.has_dist = 1u;
  if (!dict && ld != 0u) {
    if (d == ld) {
      r.cmd = vbr_ce_combine(ic, cc, true);
      if (r.cmd < 128u) r.has_dist = 0u;
      return r;
    }
    const uint32_t off = d + 3u - ld;  // wraps for d < ld - 3
    if (off < 7u) {
      r.cmd = vbr_ce_combine(ic, cc, false);
      r.dsym = (0x9750468u >> (4u * off)) & 0xFu;
      return r;
    }
  }
  r.cmd = vbr_ce_combine(ic, cc, false);
  r.dsym = dcode & 0xFFu;
  r.dnbits = dcode >> 8u;
  return r;
}
VBR_ZP_FN ZpCopySyms vbr_zp_copy_syms(uint32_t ins, uint32_t lc, uint32_t d, uint32_t ld,
                                      bool dict) {
  return vbr_zp_copy_syms_pre(ins, lc, d, ld, dict, vbr_zp_dist_code(d));
}

// Dictionary MatchCandidate (vbr_dictmatch_abi.h) -> BrotliToken dist_or_dict encoding.
VBR_ZP_FN uint32_t vbr_zp_dict_token(uint32_t length_and_flags, uint32_t distance_or_word) {
  const uint32_t tid = (length_and_flags >> 17u) & 0x7Fu;
  return 0x80000000u | (tid << 24u) | (distance_or_word & 0x1FFFFFu);
}
// Backward distance of a dictionary token at absolute position pos.
VBR_ZP_FN uint32_t vbr_zp_dict_distance(uint32_t token, uint32_t pos, uint32_t window) {
  const uint32_t tid = (token >> 24u) & 0x7Fu;
  const uint32_t wl = (token >> 16u) & 0x1Fu;
  const uint32_t idx = token & 0xFFFFu;
  return (pos < window ? pos : window) + 1u + ((tid << vbr_zp_ndbits(wl)) | idx);
}

// Static pass-1 tables.
VBR_ZP_FN uint32_t vbr_zp_static_cmd_cost(uint32_t sym) {
  return vbr_zp_q16_to_cost(vbr_zp_log2_q16(11u + sym));
}
VBR_ZP_FN uint32_t vbr_zp_static_dist_cost(uint32_t sym) {
  return vbr_zp_q16_to_cost(vbr_zp_log2_q16(20u + sym));
}
// Pass-1 literal estimate from the window histogram (total >= 1).
VBR_ZP_FN uint32_t vbr_zp_static_lit_cost(uint32_t total, uint32_t h) {
  const uint32_t lt = vbr_zp_log2_q16(total);
  const uint32_t lh = vbr_zp_log2_q16(h < 1u ? 1u : h);
  uint32_t c = vbr_zp_q16_to_cost(lt > lh ? lt - lh : 0u) + 7u;  // + 0.029 bits
  if (c < VBR_ZP_ONE) c = (c + VBR_ZP_ONE) >> 1u;
  return c;
}
// Pass-2 SetCost: log2sum = vbr_zp_log2_q16(sum), missing = cost of an absent symbol.
VBR_ZP_FN uint32_t vbr_zp_hist_cost(uint32_t log2sum, uint32_t h, uint32_t missing) {
  if (h == 0u) return missing;
  const uint32_t lh = vbr_zp_log2_q16(h);
  const uint32_t c = vbr_zp_q16_to_cost(log2sum > lh ? log2sum - lh : 0u);
  return c < VBR_ZP_ONE ? VBR_ZP_ONE : c;
}
VBR_ZP_FN uint32_t vbr_zp_missing_cost(uint32_t missing_sum) {
  return vbr_zp_q16_to_cost(vbr_zp_log2_q16(missing_sum)) + 2u * VBR_ZP_ONE;
}

// Relaxation key of a copy edge from domain node src.
VBR_ZP_FN uint32_t vbr_zp_key(uint32_t src, uint32_t len, uint32_t cand) {
  return ((VBR_ZP_KEY_TAG_MAX - (src >> 2u)) << VBR_ZP_KEY_TAG_SHIFT) | (len << 4u) | cand;
}

// Token marker at position p of the final path (info = final edge info at p, 0 for p == n).
VBR_ZP_FN bool vbr_zp_is_lit(uint32_t info) {
  return (info & (VBR_ZP_NODE | 0xFFFFFu)) == VBR_ZP_LIT_INFO;
}
VBR_ZP_FN bool vbr_zp_is_copy(uint32_t info) {
  return (info & VBR_ZP_NODE) != 0u && !vbr_zp_is_lit(info);
}
VBR_ZP_FN bool vbr_zp_is_mark(uint32_t info, uint32_t p, uint32_t n) {
  if (p == n) return true;
  if (vbr_zp_is_copy(info)) return true;
  return vbr_zp_is_lit(info) && p > 0u && (p & (VBR_ZP_SPLIT - 1u)) == 0u;
}

// Written by zopfli_emit (global thread 0).
struct ZopfliCounts {
  uint32_t num_tokens;
  uint32_t num_literals;
  uint32_t pad0;
  uint32_t pad1;
};

#ifdef __cplusplus
// --- push-constant mirrors (byte-for-byte with the shaders' push blocks) ----------------------
struct ZopfliDpPush {    // zopfli_dp.comp
  uint64_t data;         // input bytes [n] (+ >= 4 readable bytes)
  uint64_t cands;        // MatchCandidate[(cand_end - cand_base) * K]
  uint64_t dcands;       // MatchCandidate[n] dictionary (absolute positions), 0 = none
  uint64_t costs;        // uint32[regions * VBR_ZP_TAB_SIZE] (pass 2), 0 = static pass-1 costs
  uint64_t main_out;     // uvec2[n]
  uint64_t warm_out;     // uvec2[tiles * VBR_ZP_WARM]
  uint32_t n;
  uint32_t K;
  uint32_t cand_base;    // candidate array covers positions [cand_base, cand_end)
  uint32_t cand_end;
  uint32_t tile_begin;   // tiles [tile_begin, tile_end)
  uint32_t tile_end;
  uint32_t window;       // max backward distance (dictionary distances)
  uint32_t max_zopfli_len;
  uint32_t region_tiles;
  uint32_t pad;
};
static_assert(sizeof(ZopfliDpPush) == 88);

struct ZopfliSeamPush {  // zopfli_seam.comp
  uint64_t main_in;
  uint64_t warm_in;
  uint64_t join;         // uvec4[tiles]
  uint32_t n;
  uint32_t tiles;
};
static_assert(sizeof(ZopfliSeamPush) == 32);

struct ZopfliFinalPush {  // zopfli_final.comp
  uint64_t main_in;
  uint64_t warm_in;
  uint64_t join;
  uint64_t fin;          // uvec2[n + 1]
  uint64_t mark;         // uint32[n + 1]
  uint64_t litf;         // uint32[n + 1]
  uint32_t n;
  uint32_t tiles;
};
static_assert(sizeof(ZopfliFinalPush) == 56);

struct ZopfliTokposPush {  // zopfli_tokpos.comp
  uint64_t fin;
  uint64_t tokidx;       // scanned marks
  uint64_t tokpos;       // uint32[token cap]
  uint32_t n;
  uint32_t cap;
};
static_assert(sizeof(ZopfliTokposPush) == 32);

struct ZopfliEmitPush {  // zopfli_emit.comp
  uint64_t fin;
  uint64_t tokpos;
  uint64_t tokidx;
  uint64_t litidx;
  uint64_t tokens;       // BrotliToken[cap], 16-byte aligned
  uint64_t counts;       // ZopfliCounts
  uint64_t hist;         // uint32[regions * VBR_ZP_TAB_SIZE], 0 = no histograms
  uint32_t n;
  uint32_t cap;
  uint32_t region_tiles;
  uint32_t window;       // max backward distance (dictionary distance symbols)
};
static_assert(sizeof(ZopfliEmitPush) == 72);

struct ZopfliLitcopyPush {  // zopfli_litcopy.comp
  uint64_t data;
  uint64_t fin;
  uint64_t litidx;
  uint64_t lits;         // uint8[max(n, 1)]
  uint64_t hist;         // 0 = no histograms
  uint32_t n;
  uint32_t region_tiles;
};
static_assert(sizeof(ZopfliLitcopyPush) == 48);

struct ZopfliCostsPush {  // zopfli_costs.comp
  uint64_t hist;
  uint64_t costs;
  uint32_t regions;
  uint32_t pad;
};
static_assert(sizeof(ZopfliCostsPush) == 24);

static_assert(sizeof(ZopfliCounts) == 16);
}  // namespace vbr
#endif

#endif  // VBR_ZOPFLI_ABI_H
