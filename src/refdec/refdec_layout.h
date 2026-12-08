// Scratch arena layout of the RFC 7932 reference decoder (Milestone 1).
// CONTRACT HEADER, compiled by C++20 and GLSL 460 (constants only).
//
// Word offsets (1 word = uint32) of every region inside the per-worker scratch arena of
// VBR_DEC_SCRATCH_BYTES bytes (vbr_decode_abi.h). The CPU reference decoder
// (src/refdec/brotli_refdec.cpp) indexes `scratch[]` with these offsets; the GPU decoder uses the
// same layout, so intermediate state can be compared word for word. Every region is word-typed
// (no byte / 16-bit views), so the GLSL port needs a single uint32 buffer view of the arena.
//
// Huffman table entries (HuffEntry, vbr_shared.h), one word each:
//   bits 0..15  symbol, or (subtable pointer) offset of the 2nd-level table from the tree root
//   bits 16..19 code length in bits; for a subtable pointer: 8 + subtable index bits (9..15)
//   bit  20     is-subtable flag (equivalent to bits 16..19 > 8)
// Two-level tables with an 8-bit root (256 entries). Decoding:
//   e = tree[v & 0xFF]; if (bits(e) > 8) e = tree[value(e) + ((v >> 8) & mask(bits(e) - 8))],
//   and the code length is then 8 + bits(e). (libbrotli stores the subtable offset relative to
//   the root entry instead; we store it relative to the tree root, which saves one add.)
//
// Per-tree size bounds are libbrotli's (BrotliDecoderHuffmanTreeGroupInit: alphabet_size_limit +
// 376 entries, 376 = 256 + 4 + 7 + 15 + 31 + 63; huffman.h BROTLI_HUFFMAN_MAX_SIZE_*). Trees of a
// group are packed back to back, so a group region of ntrees_max * bound words always suffices;
// the decoder still checks every table write against the region end (VBR_DEC_ERR_SCRATCH).
//   literal tree        256 + 376 = 632
//   command tree        704 + 376 = 1080
//   distance tree       520 + 376 = 896   (alphabet <= 16 + 120 + (24 << 4) = 520)
//   block type tree     258 + 376 = 634 -> 632 (BROTLI_HUFFMAN_MAX_SIZE_258)
//   block length tree    26 + 376 -> 396       (BROTLI_HUFFMAN_MAX_SIZE_26)
//   context map tree    272 + 376 -> 646       (BROTLI_HUFFMAN_MAX_SIZE_272)
//   code-length tree    32 (5-bit codes, single level)
// Tree counts per group are <= 256 (NTREESL / NTREESD come from an 8-bit varint + 1; the command
// group has NBLTYPESI <= 256 trees).

#ifndef VBR_REFDEC_LAYOUT_H
#define VBR_REFDEC_LAYOUT_H

#define VBR_REFDEC_MAX_TREES 256u
#define VBR_REFDEC_LIT_TREE_WORDS 632u
#define VBR_REFDEC_CMD_TREE_WORDS 1080u
#define VBR_REFDEC_DIST_TREE_WORDS 896u
#define VBR_REFDEC_BTYPE_TREE_WORDS 632u
#define VBR_REFDEC_BLEN_TREE_WORDS 396u
#define VBR_REFDEC_CMAP_TREE_WORDS 646u
#define VBR_REFDEC_CL_TREE_WORDS 32u

// ---- Huffman tables for block switching: tree_type t (0 = L, 1 = I, 2 = D) at + t * size --------
#define VBR_SCR_OFF_BTYPE_TREES 0u
#define VBR_SCR_WORDS_BTYPE_TREES (3u * VBR_REFDEC_BTYPE_TREE_WORDS)
#define VBR_SCR_OFF_BLEN_TREES (VBR_SCR_OFF_BTYPE_TREES + VBR_SCR_WORDS_BTYPE_TREES)
#define VBR_SCR_WORDS_BLEN_TREES (3u * VBR_REFDEC_BLEN_TREE_WORDS)

// ---- header temporaries (libbrotli BrotliMetablockHeaderArena) ---------------------------------
// Context-map symbol tree.
#define VBR_SCR_OFF_CMAP_TREE (VBR_SCR_OFF_BLEN_TREES + VBR_SCR_WORDS_BLEN_TREES)
#define VBR_SCR_WORDS_CMAP_TREE VBR_REFDEC_CMAP_TREE_WORDS
// Code-length code tree (32 entries, 5-bit lookup).
#define VBR_SCR_OFF_CL_TREE (VBR_SCR_OFF_CMAP_TREE + VBR_SCR_WORDS_CMAP_TREE)
#define VBR_SCR_WORDS_CL_TREE VBR_REFDEC_CL_TREE_WORDS
// Code lengths of the 18 code-length code symbols (libbrotli code_length_code_lengths).
#define VBR_SCR_OFF_CL_LENGTHS (VBR_SCR_OFF_CL_TREE + VBR_SCR_WORDS_CL_TREE)
#define VBR_SCR_WORDS_CL_LENGTHS 18u
// Histogram of code lengths 0..15 (libbrotli code_length_histo).
#define VBR_SCR_OFF_CL_HISTO (VBR_SCR_OFF_CL_LENGTHS + VBR_SCR_WORDS_CL_LENGTHS)
#define VBR_SCR_WORDS_CL_HISTO 16u
// Tail of the symbol chain of each code length 0..15, as an index into SYMBOL_LISTS
// (libbrotli next_symbol, but biased by +16 so it is never negative).
#define VBR_SCR_OFF_NEXT_SYMBOL (VBR_SCR_OFF_CL_HISTO + VBR_SCR_WORDS_CL_HISTO)
#define VBR_SCR_WORDS_NEXT_SYMBOL 16u
// Symbol chains (libbrotli symbols_lists_array): words 0..15 are the chain heads of code
// lengths 0..15 (0xFFFF = empty), word 16 + sym links symbol sym to the next symbol of the same
// length. Also holds the 1..4 symbols of a simple prefix code at words 0..3.
#define VBR_SCR_OFF_SYMBOL_LISTS (VBR_SCR_OFF_NEXT_SYMBOL + VBR_SCR_WORDS_NEXT_SYMBOL)
#define VBR_SCR_WORDS_SYMBOL_LISTS (16u + 704u)
// Inverse move-to-front list (256 entries, re-initialised per context map). CPU refdec only: the
// GPU decoder keeps it in shared memory (dec_metablock.glsl dec_imtf_coop); the region stays.
#define VBR_SCR_OFF_MTF (VBR_SCR_OFF_SYMBOL_LISTS + VBR_SCR_WORDS_SYMBOL_LISTS)
#define VBR_SCR_WORDS_MTF 256u

// ---- per-meta-block tables ---------------------------------------------------------------------
// Word offset (absolute, into scratch) of the root of every tree of the three groups.
#define VBR_SCR_OFF_HTREE_LIT (VBR_SCR_OFF_MTF + VBR_SCR_WORDS_MTF)
#define VBR_SCR_OFF_HTREE_CMD (VBR_SCR_OFF_HTREE_LIT + VBR_REFDEC_MAX_TREES)
#define VBR_SCR_OFF_HTREE_DIST (VBR_SCR_OFF_HTREE_CMD + VBR_REFDEC_MAX_TREES)
#define VBR_SCR_WORDS_HTREE (3u * VBR_REFDEC_MAX_TREES)
// Literal context mode (0..3) of each literal block type.
#define VBR_SCR_OFF_CONTEXT_MODES (VBR_SCR_OFF_HTREE_LIT + VBR_SCR_WORDS_HTREE)
#define VBR_SCR_WORDS_CONTEXT_MODES 256u
// Bit set of literal block types whose 64 context-map entries are all equal (256 bits).
#define VBR_SCR_OFF_TRIVIAL_LIT (VBR_SCR_OFF_CONTEXT_MODES + VBR_SCR_WORDS_CONTEXT_MODES)
#define VBR_SCR_WORDS_TRIVIAL_LIT 8u
// Literal context map: block type b, context id k -> literal tree index, at + b * 64 + k.
#define VBR_SCR_OFF_LIT_CMAP (VBR_SCR_OFF_TRIVIAL_LIT + VBR_SCR_WORDS_TRIVIAL_LIT)
#define VBR_SCR_WORDS_LIT_CMAP (256u * 64u)
// Distance context map: block type b, context k -> distance tree index, at + b * 4 + k.
#define VBR_SCR_OFF_DIST_CMAP (VBR_SCR_OFF_LIT_CMAP + VBR_SCR_WORDS_LIT_CMAP)
#define VBR_SCR_WORDS_DIST_CMAP (256u * 4u)

// ---- tree groups (packed trees) ----------------------------------------------------------------
#define VBR_SCR_OFF_LIT_CODES (VBR_SCR_OFF_DIST_CMAP + VBR_SCR_WORDS_DIST_CMAP)
#define VBR_SCR_WORDS_LIT_CODES (VBR_REFDEC_MAX_TREES * VBR_REFDEC_LIT_TREE_WORDS)
#define VBR_SCR_OFF_CMD_CODES (VBR_SCR_OFF_LIT_CODES + VBR_SCR_WORDS_LIT_CODES)
#define VBR_SCR_WORDS_CMD_CODES (VBR_REFDEC_MAX_TREES * VBR_REFDEC_CMD_TREE_WORDS)
#define VBR_SCR_OFF_DIST_CODES (VBR_SCR_OFF_CMD_CODES + VBR_SCR_WORDS_CMD_CODES)
#define VBR_SCR_WORDS_DIST_CODES (VBR_REFDEC_MAX_TREES * VBR_REFDEC_DIST_TREE_WORDS)

#define VBR_SCR_TOTAL_WORDS (VBR_SCR_OFF_DIST_CODES + VBR_SCR_WORDS_DIST_CODES)  // 690876

#ifdef __cplusplus
#include "vbr_decode_abi.h"
static_assert(VBR_SCR_TOTAL_WORDS == 690876u, "scratch layout changed: update the comment");
static_assert(VBR_SCR_TOTAL_WORDS * 4u <= VBR_DEC_SCRATCH_BYTES,
              "scratch layout does not fit VBR_DEC_SCRATCH_BYTES");
#endif  // __cplusplus

#endif  // VBR_REFDEC_LAYOUT_H
