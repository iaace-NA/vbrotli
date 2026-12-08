// Shared device-state structures (PLAN.md §3), compiled by BOTH C++20 and GLSL 460.
//
// GLSL side: the including shader must enable, before including this header:
//   #extension GL_EXT_shader_explicit_arithmetic_types : require
// so that uint8_t / uint16_t / uint32_t are valid GLSL type names. Other
// extensions (GL_EXT_buffer_reference, GL_EXT_shader_8bit_storage) are enabled
// by the includer as needed.
//
// C++ side: <cstdint> and static asserts pin the sizes below.
//
// All layouts are std430-compatible with explicit pad fields — there is no
// implicit padding anywhere, so C++ and GLSL see identical bytes.

#ifndef VBR_SHARED_H
#define VBR_SHARED_H

#ifdef __cplusplus
#include <cstdint>
#endif

// --- RFC 7932 constants ---------------------------------------------------------------------
#define VBR_NUM_TRANSFORMS 121
#define VBR_DICT_SIZE 122784
#define VBR_DICT_MIN_LEN 4
#define VBR_DICT_MAX_LEN 24
#define VBR_TRANSFORM_OUT_STRIDE 64

// Fixed-size array member macro (valid in both C++ and GLSL).
#define VBR_ARRAY(type, name, n) type name[n]

#ifdef __cplusplus
namespace vbr {
#endif  // __cplusplus

// Compressor stage 2/3 -> stage 4, packed 64-bit (K = 8 candidates/byte max).
struct MatchCandidate {
  uint32_t length_and_flags;  // bits 0..15: len, bit 16: is_dict, bits 17..23: transform_id
  uint32_t distance_or_word;  // backward dist OR static dict word_id
};

// Shared command token (compressor stage 4->6, decompressor pass 1->2).
//
// A token produces lit_len + copy_len output bytes at out_offset:
//   1. lit_len literals copied from LiteralBuf[lit_offset ..];
//   2. copy_len bytes from one of
//      - a backward copy, dist_or_dict = dist (bit 31 clear, dist >= 1, at most
//        the number of bytes produced before this byte): out[p] = out[p - dist]
//        byte by byte, so dist < copy_len repeats the last `dist` bytes (RLE);
//      - a static dictionary word, bit 31 set:
//          (1u << 31) | (transform_id << 24) | (word_len << 16) | word_idx
//        transform_id < 121 (bits 24..30), word_len 4..24 (bits 16..20; bits
//        21..23 zero), word_idx < 2^size_bits_by_length[word_len] (bits 0..15).
//        copy_len is the TRANSFORMED output length, so the scan over
//        lit_len + copy_len is exact for every kind of token.
// lit_len/copy_len are 16-bit: producers split longer runs/copies into several
// tokens (a long copy = several tokens with the same dist; equivalent). Tokens
// with lit_len = copy_len = 0 are allowed. out_offset is written by the
// materializer's scan (exclusive prefix sum of lit_len + copy_len).
struct BrotliToken {
  uint32_t out_offset;    // populated by parallel exclusive prefix sum
  uint32_t lit_offset;    // offset into flat LiteralBuf
  uint16_t lit_len;
  uint16_t copy_len;      // backward-copy length, or transformed dictionary-word length
  uint32_t dist_or_dict;  // backward dist (bit 31 clear), or dictionary word (see above)
};

// Two-level canonical Huffman entry (8-bit root = 256 entries, 1 KB per tree).
struct HuffEntry {
  uint32_t packed;  // bits 0..15: symbol or subtable_off, bits 16..19: bits, bit 20: is_subtable
};

// One RFC 7932 word transform. `op` is the brotli BrotliWordTransformType value:
// 0 identity, 1..9 omit last N, 10 uppercase first, 11 uppercase all,
// 12..20 omit first N-11. SHIFT types (21/22) are rejected at table build time.
// prefix/suffix offsets index into the concatenated `affixes` byte buffer
// (length-prefixed strings with the length bytes stripped; no separators).
// 8-bit offsets suffice for the RFC 7932 affix data (167 concatenated bytes);
// see rfc7932_tables.cpp, which validates this and throws if a future blob
// ever outgrows it.
struct TransformEntry {
  uint8_t prefix_off;
  uint8_t prefix_len;
  uint8_t op;
  uint8_t suffix_off;
  uint8_t suffix_len;
  uint8_t pad0;
  uint8_t pad1;
  uint8_t pad2;
};  // 8 bytes

// Word index LUT, bucketed by word length (RFC 7932 Appendix A). Word `i` of
// length `len` lives at offsets_by_length[len] + i * len; there are
// 1 << size_bits_by_length[len] such words (0 means the bucket is empty).
struct DictLUT {
  VBR_ARRAY(uint32_t, offsets_by_length, 32);
  VBR_ARRAY(uint32_t, size_bits_by_length, 32);
};  // 256 bytes

#ifdef __cplusplus
static_assert(sizeof(vbr::MatchCandidate) == 8, "MatchCandidate must be 8 bytes");
static_assert(alignof(vbr::MatchCandidate) == 4, "MatchCandidate alignment");
static_assert(sizeof(vbr::BrotliToken) == 16, "BrotliToken must be 16 bytes");
static_assert(alignof(vbr::BrotliToken) == 4, "BrotliToken alignment");
static_assert(sizeof(vbr::HuffEntry) == 4, "HuffEntry must be 4 bytes");
static_assert(alignof(vbr::HuffEntry) == 4, "HuffEntry alignment");
static_assert(sizeof(vbr::TransformEntry) == 8, "TransformEntry must be 8 bytes");
static_assert(alignof(vbr::TransformEntry) == 1, "TransformEntry alignment");
static_assert(sizeof(vbr::DictLUT) == 256, "DictLUT must be 256 bytes");
static_assert(alignof(vbr::DictLUT) == 4, "DictLUT alignment");

}  // namespace vbr
#endif  // __cplusplus

#endif  // VBR_SHARED_H
