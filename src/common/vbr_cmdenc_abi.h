// Command-encoder ABI (Milestone 3 piece: BrotliToken[] -> RFC 7932 insert-and-copy command
// symbols + distance symbols), compiled by BOTH C++20 and GLSL 460.
//
// GLSL side: the includer must enable
//   #extension GL_EXT_buffer_reference : require
//   #extension GL_EXT_shader_explicit_arithmetic_types : require
// before including this header (all members are 32/64-bit, no 8/16-bit storage needed).
//
// =============================================================================================
// Input: one meta-block's BrotliToken[n] (vbr_shared.h; out_offset filled = absolute output
// position of the token's first byte), meta-block parameters NPOSTFIX / NDIRECT, the window
// lgwin and the distance ring in effect before the first token ({4, 11, 15, 16} at the start
// of a stream; CmdEncState::ring_out of the previous meta-block otherwise).
// Output: one CmdEncResult per token (index-aligned) + CmdEncState.
//
// ---- commands (RFC 7932 §5; libbrotli enc/command.h) ----------------------------------------
// A Brotli command is "insert L literals, then copy C bytes"; C >= 2 always, except for the
// last command of a meta-block, whose copy part may be absent (the decoder stops when the
// meta-block length is reached). Tokens are classified:
//   copy token   : bit 31 of dist_or_dict clear and copy_len > 0 (backward reference);
//   dict token   : bit 31 set (static dictionary reference; always a command, even when the
//                  transform produced 0 bytes);
//   literal-only : bit 31 clear and copy_len == 0.
// Literal-only tokens cannot be commands mid-stream, so their literals are MERGED into the
// next command's insert length (they get VBR_CE_F_SKIP). The last token, if literal-only,
// becomes the final insert-only command (libbrotli InitInsertCommand: copy-length code for
// length 4, no distance), or SKIP when the trailing merged insert length is 0.
// The insert length of command token i is therefore
//   (out_offset[i] + lit_len[i]) - end(previous command token)      [end = out_offset+lit+copy]
// with end(none) = out_offset[0]; computed in parallel from an exclusive scan of the
// "is command" flags (command rank) + a scatter of command end positions by rank.
// Copy length: copy_len for backward copies, the WORD length for dictionary references
// (token.copy_len is the transformed length and only feeds out_offset).
// Command symbol = libbrotli CombineLengthCodes(GetInsertLengthCode(L),
//   GetCopyLengthCode(C), use_last = (intermediate distance code == 0)); symbols < 128 carry
// the implicit "last distance" (no distance symbol); symbols >= 128 are followed by an
// explicit distance symbol + extra bits (VBR_CE_F_HAS_DIST), even when that symbol is the
// short code 0 (length codes outside the implicit ranges).
//
// ---- distances (RFC 7932 §4, §8; libbrotli ComputeDistanceCode + PrefixEncodeCopyDistance)
// position p = out_offset + lit_len (where the copy starts);
// max_distance = min(p, (1 << lgwin) - 16)   (RFC 7932 §9.1 window minus BROTLI_WINDOW_GAP).
// Backward copy (needs 1 <= d <= max_distance), libbrotli's preference order:
//   d == ring[0] -> 0;  d == ring[1] -> 1;  d+3-ring[0] in [0,7) -> nibble of 0x9750468;
//   d+3-ring[1] in [0,7) -> nibble of 0xFDB1ACE;  d == ring[2] -> 2;  d == ring[3] -> 3;
//   else d + 15.
// Dictionary reference: distance = max_distance + 1 + ((transform << NDBITS) | word_idx),
//   NDBITS = size_bits_by_length[word_len]; intermediate code = distance + 15 (never short).
// The intermediate code becomes (symbol, nbits, extra) by PrefixEncodeCopyDistance.
//
// ---- distance ring, parallel formulation ----------------------------------------------------
// Sequential rule (libbrotli encoder backward_references_inc.h, identical to the decoder's
// dist_rb handling): a copy token pushes d iff its intermediate code != 0, i.e. iff
// d != ring[0]; dict tokens, literal-only tokens and implicit-distance commands never change
// the ring (the decoder's distance_context compensation makes code 0 ring-neutral).
// Lemma: before token i, ring[0] == distance of the most recent copy token before i
// (ring_init[0] if none). Induction: a copy with d == ring[0] leaves ring[0] == d; a copy with
// d != ring[0] pushes d; other tokens change nothing.
// Hence: push(i) <=> copy(i) && d_i != d_prevcopy(i), a purely LOCAL test in the compacted
// copy subsequence CD[] (CD[k] = distance of the k-th copy token; CD[-1] := ring_init[0]):
//   pf[k] = CD[k] != CD[k-1].
// With PR = exclusive scan of pf and PD[PR[k]] = CD[k] for pf[k] (the pushed distances in
// order), the ring before token i is the last four pushes before it:
//   q = PR[BR[i]]   (BR = exclusive scan of copy flags = copy rank; pushes among earlier copies)
//   ring[m] = q > m ? PD[q - 1 - m] : ring_init[m - q]       (m = 0..3, most recent first).
// This is exactly the sequential libbrotli state (not an approximation): pushes depend only on
// equality with the previous copy distance, which the lemma makes position-independent.
//
// GPU pipeline (cmd_encode.comp, pass selected by specialization constant 0; every pass is
// one thread per element, guarded, no subgroup assumptions; scans = vbr::GpuScan in place):
//   pass 0 FLAGS      i in [0,n]: CR[i] = is_command(i), BR[i] = is_copy(i); CR[n]=BR[n]=0;
//                     thread n zeroes CmdEncState::error_bits.
//   scan CR (n+1), scan BR (n+1)     -> command rank, copy rank; CR[n] / BR[n] = totals.
//   pass 1 SCATTER    i in [0,n): CMDEND[CR[i]] = end(i) for commands, CD[BR[i]] = d_i.
//   pass 2 PUSHFLAGS  k in [0,n]: PR[k] = (k < BR[n]) ? pf[k] : 0.
//   scan PR (n+1)
//   pass 3 PUSHSCATTER k in [0,BR[n]): pf[k] -> PD[PR[k]] = CD[k].
//   pass 4 ENCODE     i in [0,n): CmdEncResult; thread n: CmdEncState (ring_out, count).
// Scratch: six uint32 arrays of stride (n + 1): CR, BR, PR, CMDEND, CD, PD.
// =============================================================================================

#ifndef VBR_CMDENC_ABI_H
#define VBR_CMDENC_ABI_H

#ifdef __cplusplus
#include <cstdint>
#define VBR_CE_FN inline
#else
#define VBR_CE_FN
#endif

#define VBR_CE_WG 256  // threads per workgroup in cmd_encode.comp

// Passes (specialization constant 0 of cmd_encode.comp).
#define VBR_CE_PASS_FLAGS 0u
#define VBR_CE_PASS_SCATTER 1u
#define VBR_CE_PASS_PUSHFLAGS 2u
#define VBR_CE_PASS_PUSHSCATTER 3u
#define VBR_CE_PASS_ENCODE 4u
#define VBR_CE_NUM_PASSES 5u

// Scratch arrays (index k -> uint32 offset k * (n + 1)).
#define VBR_CE_SCR_CR 0u
#define VBR_CE_SCR_BR 1u
#define VBR_CE_SCR_PR 2u
#define VBR_CE_SCR_CMDEND 3u
#define VBR_CE_SCR_CD 4u
#define VBR_CE_SCR_PD 5u
#define VBR_CE_SCR_ARRAYS 6u

// CmdEncResult::cmd flags (bits 0..9 = command symbol 0..703).
#define VBR_CE_CMD_MASK 0x3FFu
#define VBR_CE_F_HAS_DIST (1u << 16)     // distance symbol + extra bits follow the command
#define VBR_CE_F_INSERT_ONLY (1u << 17)  // final insert-only command (no copy, no distance)
#define VBR_CE_F_DICT (1u << 18)         // static dictionary reference
#define VBR_CE_F_SKIP (1u << 30)         // token emits nothing (literals merged forward)
#define VBR_CE_F_ERROR (1u << 31)        // malformed token; bits 0..7 = VBR_CE_ERR_* bits

// CmdEncState::error_bits / error token detail bits.
#define VBR_CE_ERR_COPY_LEN 1u  // backward copy_len == 1 (no RFC 7932 copy code)
#define VBR_CE_ERR_DISTANCE 2u  // backward distance 0 or > max_distance
#define VBR_CE_ERR_DICT 4u      // bad dictionary word (length / index / transform)
#define VBR_CE_ERR_INSERT 8u    // insert length negative (inconsistent out_offset) or too long

#define VBR_CE_MAX_INSERT (22594u + (1u << 24) - 1u)  // insert code 23: base + 2^24 - 1

#ifdef __cplusplus
namespace vbr {
#endif

// Meta-block parameters (one small device buffer). The length tables are copies of
// PrefixCodeLUT's insert/copy base + extra arrays (uint32 so no 8/16-bit storage is needed).
struct CmdEncMeta {
  uint32_t lgwin;     // window bits 10..24; max backward distance = (1 << lgwin) - 16
  uint32_t npostfix;  // 0..3
  uint32_t ndirect;   // 0..120, multiple of 1 << npostfix
  uint32_t pad0;
  uint32_t ring_init[4];  // distance ring before token 0, most recent first
  uint32_t ins_base[24];
  uint32_t ins_extra[24];
  uint32_t copy_base[24];
  uint32_t copy_extra[24];
  uint32_t dict_size_bits[32];  // DictLUT::size_bits_by_length (NDBITS per word length)
};  // 544 bytes

// One encoded token. Bit packing order (RFC 7932 §9.3): command symbol, insert extra
// (ins nbits), copy extra (copy nbits), [literals], then if VBR_CE_F_HAS_DIST the distance
// symbol and its extra bits. SKIP and ERROR results have every other field 0.
struct CmdEncResult {
  uint32_t cmd;         // bits 0..9 symbol, VBR_CE_F_* flags
  uint32_t ins_extra;   // value of the insert-length extra bits
  uint32_t copy_extra;  // value of the copy-length extra bits
  uint32_t nbits;       // bits 0..7 insert nbits, 8..15 copy nbits, 16..23 distance nbits
  uint32_t dist_sym;    // distance symbol (0..15 short, 16..16+NDIRECT-1 direct, then prefix)
  uint32_t dist_extra;  // value of the distance extra bits
};  // 24 bytes

// Written by the ENCODE pass (thread n) / error_bits by every pass-4 thread (atomicOr).
struct CmdEncState {
  uint32_t ring_out[4];    // ring after the last token (ring_init of the next meta-block)
  uint32_t error_bits;     // OR of VBR_CE_ERR_* over all tokens
  uint32_t num_commands;   // results without VBR_CE_F_SKIP
  uint32_t num_pushes;     // ring pushes in this meta-block
  uint32_t pad0;
};  // 32 bytes

// Push constants of cmd_encode.comp (all passes; 48 bytes).
struct CmdEncPush {
  uint64_t tokens_addr;   // BrotliToken[n], 16-byte aligned (read as uvec4)
  uint64_t out_addr;      // CmdEncResult[n]
  uint64_t meta_addr;     // CmdEncMeta
  uint64_t scratch_addr;  // uint32[6 * (n + 1)]
  uint64_t state_addr;    // CmdEncState
  uint32_t n;
  uint32_t pad0;
};

#ifdef __cplusplus
static_assert(sizeof(CmdEncMeta) == 544, "CmdEncMeta must be 544 bytes");
static_assert(sizeof(CmdEncResult) == 24, "CmdEncResult must be 24 bytes");
static_assert(alignof(CmdEncResult) == 4, "CmdEncResult alignment");
static_assert(sizeof(CmdEncState) == 32, "CmdEncState must be 32 bytes");
static_assert(sizeof(CmdEncPush) == 48, "CmdEncPush must be 48 bytes");
#endif

// --- shared math (bit-identical in C++ and GLSL; all uint32 wraparound) ---------------------

// floor(log2(x)), x >= 1.
VBR_CE_FN uint32_t vbr_ce_log2floor(uint32_t x) {
#ifdef __cplusplus
  return 31u - uint32_t(__builtin_clz(x));
#else
  return uint32_t(findMSB(x));
#endif
}

// libbrotli GetInsertLengthCode (enc/command.h), insertlen <= VBR_CE_MAX_INSERT.
VBR_CE_FN uint32_t vbr_ce_insert_code(uint32_t len) {
  if (len < 6u) return len;
  if (len < 130u) {
    uint32_t nbits = vbr_ce_log2floor(len - 2u) - 1u;
    return (nbits << 1u) + ((len - 2u) >> nbits) + 2u;
  }
  if (len < 2114u) return vbr_ce_log2floor(len - 66u) + 10u;
  if (len < 6210u) return 21u;
  if (len < 22594u) return 22u;
  return 23u;
}

// libbrotli GetCopyLengthCode, copylen >= 2.
VBR_CE_FN uint32_t vbr_ce_copy_code(uint32_t len) {
  if (len < 10u) return len - 2u;
  if (len < 134u) {
    uint32_t nbits = vbr_ce_log2floor(len - 6u) - 1u;
    return (nbits << 1u) + ((len - 6u) >> nbits) + 4u;
  }
  if (len < 2118u) return vbr_ce_log2floor(len - 70u) + 12u;
  return 23u;
}

// libbrotli CombineLengthCodes: command symbol for (insert code, copy code).
VBR_CE_FN uint32_t vbr_ce_combine(uint32_t inscode, uint32_t copycode, bool use_last) {
  uint32_t bits64 = (copycode & 7u) | ((inscode & 7u) << 3u);
  if (use_last && inscode < 8u && copycode < 16u) {
    return (copycode < 8u) ? bits64 : (bits64 | 64u);
  }
  uint32_t offset = 2u * ((copycode >> 3u) + 3u * (inscode >> 3u));
  offset = (offset << 5u) + 0x40u + ((0x520D40u >> offset) & 0xC0u);
  return offset | bits64;
}

// libbrotli ComputeDistanceCode (enc/backward_references.c): intermediate distance code.
// r0..r3 = ring, most recent first. Wraparound of d + 3 - r is intentional (as size_t there).
VBR_CE_FN uint32_t vbr_ce_distance_code(uint32_t d, uint32_t max_distance, uint32_t r0,
                                        uint32_t r1, uint32_t r2, uint32_t r3) {
  if (d <= max_distance) {
    uint32_t off0 = d + 3u - r0;
    uint32_t off1 = d + 3u - r1;
    if (d == r0) return 0u;
    if (d == r1) return 1u;
    if (off0 < 7u) return (0x9750468u >> (4u * off0)) & 0xFu;
    if (off1 < 7u) return (0xFDB1ACEu >> (4u * off1)) & 0xFu;
    if (d == r2) return 2u;
    if (d == r3) return 3u;
  }
  return d + 15u;
}

// libbrotli PrefixEncodeCopyDistance (enc/prefix.h): intermediate code -> symbol/extra.
struct CeDistEnc {
  uint32_t sym;
  uint32_t nbits;
  uint32_t extra;
};

VBR_CE_FN CeDistEnc vbr_ce_prefix_encode(uint32_t code, uint32_t ndirect, uint32_t npostfix) {
  CeDistEnc e;
  if (code < 16u + ndirect) {
    e.sym = code;
    e.nbits = 0u;
    e.extra = 0u;
    return e;
  }
  uint32_t dist = (1u << (npostfix + 2u)) + (code - 16u - ndirect);
  uint32_t bucket = vbr_ce_log2floor(dist) - 1u;
  uint32_t postfix = dist & ((1u << npostfix) - 1u);
  uint32_t prefix = (dist >> bucket) & 1u;
  uint32_t offset = (2u + prefix) << bucket;
  uint32_t nbits = bucket - npostfix;
  e.sym = 16u + ndirect + (((2u * (nbits - 1u) + prefix) << npostfix) + postfix);
  e.nbits = nbits;
  e.extra = (dist - offset) >> npostfix;
  return e;
}

// Dictionary-reference distance (RFC 7932 §8): max_distance + 1 + (transform << ndbits | idx).
// Returns 0 (never a valid distance) for an invalid word reference.
VBR_CE_FN uint32_t vbr_ce_dict_distance(uint32_t dist_or_dict, uint32_t ndbits,
                                        uint32_t max_distance) {
  uint32_t word_len = (dist_or_dict >> 16u) & 0xFFu;
  uint32_t transform = (dist_or_dict >> 24u) & 0x7Fu;
  uint32_t word_idx = dist_or_dict & 0xFFFFu;
  if (word_len < 4u || word_len > 24u || ndbits == 0u || transform >= 121u ||
      word_idx >= (1u << ndbits)) {
    return 0u;
  }
  return max_distance + 1u + ((transform << ndbits) | word_idx);
}

#ifdef __cplusplus
}  // namespace vbr
#endif

#endif  // VBR_CMDENC_ABI_H
