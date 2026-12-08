// RFC 7932 constant tables for the GPU / reference decoder (Milestone 1).
//
// One plain struct (PrefixCodeLUT) holding every RFC 7932 constant table the
// decoder needs: insert/copy-length code bases + extra bits (RFC 7932 §5),
// the insert-and-copy command code LUT (§5), block-length prefix code ranges
// (§6), the code-length-code order (§3.5), the static prefix code for the
// code-length code lengths (§3.5), the four context-mode lookup tables (§7.1,
// libbrotli's 2048-byte _kBrotliContextLookupTable layout) and the 8-bit
// bit-reversal table used by the two-level Huffman table builders.
//
// C++ and GLSL compatible: only uint8_t/uint16_t/uint32_t members, explicit
// layout, no padding (pinned by static_asserts below). GLSL includers must
// enable GL_EXT_shader_explicit_arithmetic_types before including this file
// (same pattern as vbr_shared.h).
//
// Values are cross-checked against libbrotli's own tables in
// tests/refdec/test_prefix_lut.cpp (kCmdLut from c/dec/prefix.h + prefix_inc.h,
// _kBrotliPrefixCodeRanges from c/common/constants.c,
// _kBrotliContextLookupTable from c/common/context.c, kCodeLengthCodeOrder /
// kCodeLengthPrefixLength / kCodeLengthPrefixValue from c/dec/decode.c).

#ifndef VBR_RFC7932_CONSTS_H
#define VBR_RFC7932_CONSTS_H

#include "vbr_shared.h"

#ifdef __cplusplus
#include <cstdint>
namespace vbr {
#endif

// ---- sizes -------------------------------------------------------------------------------------
#define VBR_NUM_INS_COPY_CODES 24       // RFC 7932 §5 insert/copy length codes
#define VBR_NUM_COMMAND_SYMBOLS 704     // RFC 7932 §5 insert-and-copy alphabet
#define VBR_NUM_BLOCK_LEN_SYMBOLS 26    // RFC 7932 §6 block length alphabet
#define VBR_CODE_LENGTH_CODES 18        // RFC 7932 §3.5 code-length code lengths
#define VBR_CONTEXT_LUT_MODES 4         // RFC 7932 §7.1
#define VBR_CONTEXT_LUT_BYTES (VBR_CONTEXT_LUT_MODES * 512)  // 4 * (256 + 256)

// One insert-and-copy command LUT entry (libbrotli CmdLutElement, c/dec/prefix.h).
// 8 bytes, no padding:
//   insert_extra / copy_extra: extra bits following the command symbol (§5).
//   dist_code: 0 = distance is implicit (reuse the previous distance without
//     pushing it), 0xFF = an explicit distance code follows in the bitstream
//     (libbrotli stores int8 -1/0; we store 0xFF/0x00 so the struct holds
//     only uint types).
//   context: distance context id (0..3) selecting the distance tree.
//   insert_off / copy_off: base insert / copy length before extra bits.
struct CmdLutEntry {
  uint8_t insert_extra;
  uint8_t copy_extra;
  uint8_t dist_code;  // 0x00 implicit, 0xFF explicit (-1 in libbrotli)
  uint8_t context;
  uint16_t insert_off;
  uint16_t copy_off;
};  // 8 bytes

// Every RFC 7932 constant table the decoder needs. Built once by
// build_prefix_code_lut() and uploaded to the device as one buffer.
struct PrefixCodeLUT {
  // §5: insert length code i covers [insert_len_base[i], +2^insert_len_extra[i]).
  VBR_ARRAY(uint16_t, insert_len_base, VBR_NUM_INS_COPY_CODES);
  VBR_ARRAY(uint8_t, insert_len_extra, VBR_NUM_INS_COPY_CODES);
  // §5: copy length code i covers [copy_len_base[i], +2^copy_len_extra[i]).
  VBR_ARRAY(uint16_t, copy_len_base, VBR_NUM_INS_COPY_CODES);
  VBR_ARRAY(uint8_t, copy_len_extra, VBR_NUM_INS_COPY_CODES);
  // §5: insert-and-copy command symbol -> (insert code, copy code, implicit
  // distance 0) mapping. 704 entries.
  VBR_ARRAY(CmdLutEntry, cmd, VBR_NUM_COMMAND_SYMBOLS);
  // §6: block length code -> [offset, offset + 2^nbits).
  VBR_ARRAY(uint16_t, block_len_offset, VBR_NUM_BLOCK_LEN_SYMBOLS);
  VBR_ARRAY(uint8_t, block_len_nbits, VBR_NUM_BLOCK_LEN_SYMBOLS);
  // §3.5: code-length code order + static prefix code for the code-length
  // code lengths (libbrotli kCodeLengthCodeOrder / kCodeLengthPrefixLength /
  // kCodeLengthPrefixValue).
  VBR_ARRAY(uint8_t, code_length_code_order, VBR_CODE_LENGTH_CODES);
  VBR_ARRAY(uint8_t, code_length_prefix_len, 16);
  VBR_ARRAY(uint8_t, code_length_prefix_value, 16);
  // §7.1: context id lookup for the 4 literal context modes. Mode m occupies
  // bytes [m*512, (m+1)*512): context = lut[m*512 + p1] | lut[m*512 + 256 + p2]
  // (libbrotli _kBrotliContextLookupTable layout).
  VBR_ARRAY(uint8_t, context_lut, VBR_CONTEXT_LUT_BYTES);
  // Bit-reversal of the low 8 bits, used by the two-level Huffman table
  // builders (libbrotli kReverseBits).
  VBR_ARRAY(uint8_t, reverse_bits, 256);
};

#ifdef __cplusplus
static_assert(sizeof(CmdLutEntry) == 8, "CmdLutEntry must be 8 bytes");
static_assert(alignof(CmdLutEntry) == 2, "CmdLutEntry alignment");

// Builds the LUT. The context tables are copied from libbrotli's exported
// _kBrotliContextLookupTable; everything else is RFC 7932 data generated with
// the same algorithms as libbrotli (c/dec/prefix.c, c/dec/decode.c) and
// cross-checked in test_prefix_lut.
PrefixCodeLUT build_prefix_code_lut();

}  // namespace vbr
#endif  // __cplusplus

#endif  // VBR_RFC7932_CONSTS_H