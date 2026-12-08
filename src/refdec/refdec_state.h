// DecState: the ONE plain struct holding all scalar decoder state (Milestone 1).
// CONTRACT HEADER, compiled by C++20 and GLSL 460 (the includer enables
// GL_EXT_shader_explicit_arithmetic_types first, like vbr_shared.h).
//
// Everything libbrotli keeps in BrotliDecoderState that is not a large table lives here; the
// tables (Huffman trees, context maps, code-length temporaries) live in the scratch arena
// (refdec_layout.h). Only uint32_t / uint64_t fields and small fixed arrays: the GPU decoder keeps
// this struct in registers / shared memory. No pointers: every table is addressed by a word
// offset into scratch[].
//
// The decoder streams nothing: input and output are fully available, out[] IS the sliding window.
// Hence no ring-buffer state: libbrotli's max_distance always equals
// min(total_out, max_backward_distance) at the point a distance is resolved (see
// brotli_refdec.cpp), and the literal context bytes are out[total - 1], out[total - 2].

#ifndef VBR_REFDEC_STATE_H
#define VBR_REFDEC_STATE_H

#ifdef __cplusplus
#include <cstdint>
namespace vbr {
namespace refdec {
#endif

// ---- DecodeResult.detail codes (which check failed) --------------------------------------------
#define VBR_REFDEC_DETAIL_NONE 0u
#define VBR_REFDEC_DETAIL_TRUNCATED 1u                // needed bits at/after in_size
#define VBR_REFDEC_DETAIL_TRAILING_BYTES 2u           // (TRAILING_DATA uses the byte count instead)
#define VBR_REFDEC_DETAIL_FORMAT_WINDOW_BITS 3u       // large-window escape
#define VBR_REFDEC_DETAIL_FORMAT_EXUBERANT_NIBBLE 4u
#define VBR_REFDEC_DETAIL_FORMAT_RESERVED 5u
#define VBR_REFDEC_DETAIL_FORMAT_EXUBERANT_META_NIBBLE 6u
#define VBR_REFDEC_DETAIL_FORMAT_PADDING 7u           // non-zero pad bits before a byte boundary
#define VBR_REFDEC_DETAIL_FORMAT_BLOCK_LENGTH 8u      // insert/copy/word exceeds MLEN remainder
#define VBR_REFDEC_DETAIL_FORMAT_BLOCK_SWITCH 9u      // block switch with NBLTYPES == 1
#define VBR_REFDEC_DETAIL_FORMAT_SIMPLE_ALPHABET 10u
#define VBR_REFDEC_DETAIL_FORMAT_SIMPLE_SAME 11u
#define VBR_REFDEC_DETAIL_FORMAT_CL_SPACE 12u
#define VBR_REFDEC_DETAIL_FORMAT_HUFFMAN_SPACE 13u
#define VBR_REFDEC_DETAIL_FORMAT_CONTEXT_MAP_REPEAT 14u
#define VBR_REFDEC_DETAIL_FORMAT_DISTANCE 15u         // distance > BROTLI_MAX_ALLOWED_DISTANCE
#define VBR_REFDEC_DETAIL_FORMAT_DICTIONARY 16u       // dictionary reference with length 0..3/25+
#define VBR_REFDEC_DETAIL_FORMAT_TRANSFORM 17u        // transform id >= 121 or empty short word
#define VBR_REFDEC_DETAIL_SCRATCH_TABLE 18u           // Huffman table outgrew its region (bug)
#define VBR_REFDEC_DETAIL_OUTPUT_OVERFLOW 19u         // meta-block would exceed out_capacity

struct DecState {
  // ---- bit reader: LSB-first accumulator over the input bytes --------------------------------
  uint64_t br_val;   // valid bits are 0..br_bits-1 (next bit = bit 0); bits >= br_bits are 0
  uint32_t br_bits;  // number of valid bits in br_val (0..64)
  uint32_t br_next;  // index of the next input byte to load into br_val
  uint32_t in_size;  // stream size in bytes; bytes at index >= in_size are never loaded

  // ---- output / status -----------------------------------------------------------------------
  uint32_t out_capacity;
  uint32_t total;   // bytes produced so far (= libbrotli's position in the virtual output)
  uint32_t status;  // VBR_DEC_* ; sticky: once != VBR_DEC_OK every routine returns immediately
  uint32_t detail;  // VBR_REFDEC_DETAIL_*

  // ---- stream / meta-block header ------------------------------------------------------------
  uint32_t window_bits;            // WBITS (10..24)
  uint32_t max_backward_distance;  // (1 << WBITS) - 16
  uint32_t is_last;                // ISLAST
  uint32_t is_uncompressed;        // ISUNCOMPRESSED
  uint32_t is_metadata;            // MNIBBLES == 0
  uint32_t mb_remaining;           // MLEN bytes not yet produced (never negative: checked first)

  // ---- block switching (index 0 = literals, 1 = insert&copy, 2 = distances) ------------------
  uint32_t num_block_types[3];  // NBLTYPES
  uint32_t block_length[3];     // remaining length of the current block
  uint32_t block_type_rb[6];    // per category: [2t] = second-to-last type, [2t+1] = last type

  // ---- compressed meta-block header ----------------------------------------------------------
  uint32_t npostfix;           // NPOSTFIX (0..3)
  uint32_t ndirect;            // NDIRECT (0..120)
  uint32_t num_lit_trees;      // NTREESL
  uint32_t num_dist_trees;     // NTREESD
  uint32_t dist_alphabet_size; // 16 + NDIRECT + (24 << (NPOSTFIX + 1))

  // ---- literal decoding state (libbrotli PrepareLiteralDecoding) -----------------------------
  uint32_t lit_cmap_off;     // scratch word offset of the current block type's 64-entry slice
  uint32_t lit_lut_off;      // byte offset of the current context mode's LUT in context_lut
  uint32_t lit_trivial;      // 1: all 64 contexts of the block type map to the same tree
  uint32_t lit_tree;         // that tree's root (scratch word offset), valid if lit_trivial

  // ---- command / distance decoding state -----------------------------------------------------
  uint32_t cmd_tree;         // root of the current insert&copy tree
  uint32_t dist_cmap_off;    // scratch word offset of the current distance block type's slice
  uint32_t dist_context;     // distance context of the current command (0..3)
  uint32_t distance;         // resolved distance of the current command (0x7FFFFFFF: invalid)
  uint32_t copy_length;      // copy length of the current command
  uint32_t dist_rb[4];       // last distances, ring indexed by dist_rb_idx & 3
  uint32_t dist_rb_idx;      // wraps modulo 2^32 (libbrotli int; only & 3 is ever used)

  // ---- prefix-code-length decoding temporaries (libbrotli BrotliMetablockHeaderArena) --------
  uint32_t h_symbol;           // next symbol whose code length is decoded
  uint32_t h_repeat;           // current repeat count (codes 16 / 17)
  uint32_t h_space;            // remaining Kraft space (32768 = complete); wraps like libbrotli
  uint32_t h_prev_code_len;    // last non-zero code length (initially 8)
  uint32_t h_repeat_code_len;  // code length being repeated

  // ---- optional coverage counters (not part of the decoding; the GLSL port may drop them) ----
  uint32_t st_metablocks;
  uint32_t st_metadata_blocks;
  uint32_t st_uncompressed_blocks;
  uint32_t st_commands;
  uint32_t st_dict_refs;
  uint32_t st_lit_switches;
  uint32_t st_cmd_switches;
  uint32_t st_dist_switches;
  uint32_t st_nontrivial_cmaps;
  uint32_t st_cmap_rle;
  uint32_t st_cmap_imtf;
  uint32_t st_complex_codes;
  uint32_t st_simple_codes;
  uint32_t st_max_block_types;
  uint32_t st_max_npostfix;
  uint32_t st_max_ndirect;
};

#ifdef __cplusplus
static_assert(sizeof(DecState) <= 512, "DecState must stay small (registers / shared memory)");
}  // namespace refdec
}  // namespace vbr
#endif  // __cplusplus

#endif  // VBR_REFDEC_STATE_H
