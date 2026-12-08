// Cross-checks vbr::PrefixCodeLUT against libbrotli's own internal tables:
//   - kCmdLut (c/dec/prefix.h + prefix_inc.h, BROTLI_STATIC_INIT_NONE default
//     => statically initialized and linkable from libbrotlidec),
//   - _kBrotliPrefixCodeRanges (c/common/constants.c, BROTLI_COMMON_API),
//   - _kBrotliContextLookupTable (c/common/context.c, BROTLI_COMMON_API),
//   - kCodeLengthCodeOrder / kCodeLengthPrefixLength / kCodeLengthPrefixValue
//     (file-static in c/dec/decode.c — transcribed here verbatim from the
//     source and compared; the decoder itself consumes them, so any drift
//     also fails the differential refdec tests).
// Also checks the §5 insert/copy length base+extra tables for self-
// consistency and against the command LUT's offsets, and the bit-reversal
// table.

#include "rfc7932_consts.h"

#include "common/constants.h"
#include "common/context.h"
#include "dec/prefix.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int fail(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "test_prefix_lut FAILED: ");
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "\n");
  return 1;
}

}  // namespace

int main() {
  const vbr::PrefixCodeLUT lut = vbr::build_prefix_code_lut();

  // ---- §5 command LUT vs libbrotli kCmdLut -------------------------------------------------
  for (uint32_t sym = 0; sym < VBR_NUM_COMMAND_SYMBOLS; ++sym) {
    const CmdLutElement& ref = kCmdLut[sym];
    const vbr::CmdLutEntry& got = lut.cmd[sym];
    if (got.insert_extra != ref.insert_len_extra_bits) {
      return fail("cmd[%u] insert_extra %u != %u", sym, got.insert_extra,
                  ref.insert_len_extra_bits);
    }
    if (got.copy_extra != ref.copy_len_extra_bits) {
      return fail("cmd[%u] copy_extra %u != %u", sym, got.copy_extra,
                  ref.copy_len_extra_bits);
    }
    // libbrotli stores int8 -1/0; we store 0xFF/0x00.
    uint8_t expect_dist = ref.distance_code < 0 ? 0xFFu : 0x00u;
    if (got.dist_code != expect_dist) {
      return fail("cmd[%u] dist_code %u != %u", sym, got.dist_code,
                  expect_dist);
    }
    if (got.context != ref.context) {
      return fail("cmd[%u] context %u != %u", sym, got.context, ref.context);
    }
    if (got.insert_off != ref.insert_len_offset) {
      return fail("cmd[%u] insert_off %u != %u", sym, got.insert_off,
                  ref.insert_len_offset);
    }
    if (got.copy_off != ref.copy_len_offset) {
      return fail("cmd[%u] copy_off %u != %u", sym, got.copy_off,
                  ref.copy_len_offset);
    }
  }

  // ---- §5 insert/copy length base+extra tables ----------------------------------------------
  // Transcribed from libbrotli c/dec/prefix.c (BrotliDecoderInitCmdLut).
  static const uint8_t kInsertLengthExtraBits[24] = {
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x02, 0x02, 0x03, 0x03,
      0x04, 0x04, 0x05, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0C, 0x0E, 0x18};
  static const uint8_t kCopyLengthExtraBits[24] = {
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x02, 0x02,
      0x03, 0x03, 0x04, 0x04, 0x05, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x18};
  uint32_t ins_off[24], cop_off[24];
  ins_off[0] = 0;
  cop_off[0] = 2;
  for (uint32_t i = 0; i < 23; ++i) {
    ins_off[i + 1] = ins_off[i] + (1u << kInsertLengthExtraBits[i]);
    cop_off[i + 1] = cop_off[i] + (1u << kCopyLengthExtraBits[i]);
  }
  for (uint32_t i = 0; i < 24; ++i) {
    if (lut.insert_len_extra[i] != kInsertLengthExtraBits[i]) {
      return fail("insert_len_extra[%u] mismatch", i);
    }
    if (lut.copy_len_extra[i] != kCopyLengthExtraBits[i]) {
      return fail("copy_len_extra[%u] mismatch", i);
    }
    if (lut.insert_len_base[i] != ins_off[i]) {
      return fail("insert_len_base[%u] %u != %u", i, lut.insert_len_base[i],
                  ins_off[i]);
    }
    if (lut.copy_len_base[i] != cop_off[i]) {
      return fail("copy_len_base[%u] %u != %u", i, lut.copy_len_base[i],
                  cop_off[i]);
    }
  }

  // ---- §6 block length ranges vs _kBrotliPrefixCodeRanges ------------------------------------
  for (uint32_t i = 0; i < VBR_NUM_BLOCK_LEN_SYMBOLS; ++i) {
    if (lut.block_len_offset[i] != _kBrotliPrefixCodeRanges[i].offset) {
      return fail("block_len_offset[%u] %u != %u", i, lut.block_len_offset[i],
                  _kBrotliPrefixCodeRanges[i].offset);
    }
    if (lut.block_len_nbits[i] != _kBrotliPrefixCodeRanges[i].nbits) {
      return fail("block_len_nbits[%u] %u != %u", i, lut.block_len_nbits[i],
                  _kBrotliPrefixCodeRanges[i].nbits);
    }
  }

  // ---- §3.5 code-length code order + static prefix code --------------------------------------
  // Transcribed verbatim from c/dec/decode.c (file-static there).
  static const uint8_t kCodeLengthCodeOrder[18] = {
      1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  static const uint8_t kCodeLengthPrefixLength[16] = {
      2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4};
  static const uint8_t kCodeLengthPrefixValue[16] = {
      0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5};
  if (std::memcmp(lut.code_length_code_order, kCodeLengthCodeOrder, 18) != 0) {
    return fail("code_length_code_order mismatch");
  }
  if (std::memcmp(lut.code_length_prefix_len, kCodeLengthPrefixLength, 16) != 0) {
    return fail("code_length_prefix_len mismatch");
  }
  if (std::memcmp(lut.code_length_prefix_value, kCodeLengthPrefixValue, 16) != 0) {
    return fail("code_length_prefix_value mismatch");
  }

  // ---- §7.1 context lookup tables vs _kBrotliContextLookupTable --------------------------------
  if (std::memcmp(lut.context_lut, _kBrotliContextLookupTable,
                  sizeof(lut.context_lut)) != 0) {
    return fail("context_lut mismatch");
  }

  // ---- bit reversal table ---------------------------------------------------------------------
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t r = 0;
    for (uint32_t b = 0; b < 8; ++b) r = (r << 1) | ((i >> b) & 1u);
    if (lut.reverse_bits[i] != r) return fail("reverse_bits[%u] mismatch", i);
  }

  // ---- layout --------------------------------------------------------------------------------
  if (sizeof(vbr::CmdLutEntry) != 8) return fail("CmdLutEntry size");

  std::printf(
      "test_prefix_lut OK: %u command entries, %u block-length ranges, "
      "%u context-mode tables (%u bytes), code-length tables, reverse-bits "
      "all match libbrotli\n",
      VBR_NUM_COMMAND_SYMBOLS, VBR_NUM_BLOCK_LEN_SYMBOLS,
      VBR_CONTEXT_LUT_MODES, (unsigned)sizeof(lut.context_lut));
  return 0;
}