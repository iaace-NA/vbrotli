// Builds the RFC 7932 constant tables. See rfc7932_consts.h.
//
// The insert/copy length code tables and the command LUT are generated with
// the exact algorithms of libbrotli c/dec/prefix.c (BrotliDecoderInitCmdLut);
// the context tables are copied from libbrotli's exported
// _kBrotliContextLookupTable (c/common/context.c); block-length ranges match
// _kBrotliPrefixCodeRanges (c/common/constants.c). Everything is
// cross-checked in tests/refdec/test_prefix_lut.cpp.

#include "rfc7932_consts.h"

#include "common/context.h"

#include <cstring>

namespace vbr {

PrefixCodeLUT build_prefix_code_lut() {
  PrefixCodeLUT lut{};

  // ---- §5 insert / copy length codes (libbrotli c/dec/prefix.c) ------------------------------
  static const uint8_t kInsertLengthExtraBits[24] = {
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x02, 0x02, 0x03, 0x03,
      0x04, 0x04, 0x05, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0C, 0x0E, 0x18};
  static const uint8_t kCopyLengthExtraBits[24] = {
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x02, 0x02,
      0x03, 0x03, 0x04, 0x04, 0x05, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x18};
  static const uint8_t kCellPos[11] = {0, 1, 0, 1, 8, 9, 2, 16, 10, 17, 18};

  uint32_t insert_length_offsets[24];
  uint32_t copy_length_offsets[24];
  insert_length_offsets[0] = 0;
  copy_length_offsets[0] = 2;
  for (uint32_t i = 0; i < 23; ++i) {
    insert_length_offsets[i + 1] =
        insert_length_offsets[i] + (1u << kInsertLengthExtraBits[i]);
    copy_length_offsets[i + 1] =
        copy_length_offsets[i] + (1u << kCopyLengthExtraBits[i]);
  }
  for (uint32_t i = 0; i < 24; ++i) {
    lut.insert_len_base[i] = static_cast<uint16_t>(insert_length_offsets[i]);
    lut.insert_len_extra[i] = kInsertLengthExtraBits[i];
    lut.copy_len_base[i] = static_cast<uint16_t>(copy_length_offsets[i]);
    lut.copy_len_extra[i] = kCopyLengthExtraBits[i];
  }

  for (uint32_t symbol = 0; symbol < VBR_NUM_COMMAND_SYMBOLS; ++symbol) {
    CmdLutEntry& item = lut.cmd[symbol];
    const uint32_t cell_idx = symbol >> 6;
    const uint32_t cell_pos = kCellPos[cell_idx];
    const uint32_t copy_code = ((cell_pos << 3) & 0x18) + (symbol & 0x7);
    const uint32_t copy_len_offset = copy_length_offsets[copy_code];
    const uint32_t insert_code = (cell_pos & 0x18) + ((symbol >> 3) & 0x7);
    item.copy_extra = kCopyLengthExtraBits[copy_code];
    item.context = static_cast<uint8_t>(
        copy_len_offset > 4 ? 3 : copy_len_offset - 2);
    item.copy_off = static_cast<uint16_t>(copy_len_offset);
    // libbrotli: distance_code = (cell_idx >= 2) ? -1 : 0. -1 means "read an
    // explicit distance code"; we encode it as 0xFF.
    item.dist_code = cell_idx >= 2 ? 0xFF : 0x00;
    item.insert_extra = kInsertLengthExtraBits[insert_code];
    item.insert_off = static_cast<uint16_t>(insert_length_offsets[insert_code]);
  }

  // ---- §6 block length prefix code ranges (_kBrotliPrefixCodeRanges) --------------------------
  {
    static const uint16_t kOffsets[26] = {1,    5,    9,    13,   17,   25,
                                          33,   41,   49,   65,   81,   97,
                                          113,  145,  177,  209,  241,  305,
                                          369,  497,  753,  1265, 2289, 4337,
                                          8433, 16625};
    static const uint8_t kNbits[26] = {2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4,
                                       5, 5, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12,
                                       13, 24};
    for (uint32_t i = 0; i < 26; ++i) {
      lut.block_len_offset[i] = kOffsets[i];
      lut.block_len_nbits[i] = kNbits[i];
    }
  }

  // ---- §3.5 code-length code order + static prefix code (c/dec/decode.c) ----------------------
  {
    static const uint8_t kCodeLengthCodeOrder[18] = {
        1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static const uint8_t kCodeLengthPrefixLength[16] = {
        2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4};
    static const uint8_t kCodeLengthPrefixValue[16] = {
        0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5};
    std::memcpy(lut.code_length_code_order, kCodeLengthCodeOrder, 18);
    std::memcpy(lut.code_length_prefix_len, kCodeLengthPrefixLength, 16);
    std::memcpy(lut.code_length_prefix_value, kCodeLengthPrefixValue, 16);
  }

  // ---- §7.1 context lookup tables (libbrotli _kBrotliContextLookupTable) ----------------------
  std::memcpy(lut.context_lut, _kBrotliContextLookupTable,
              sizeof(lut.context_lut));

  // ---- 8-bit bit reversal (libbrotli kReverseBits) --------------------------------------------
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t r = 0;
    for (uint32_t b = 0; b < 8; ++b) {
      r = (r << 1) | ((i >> b) & 1u);
    }
    lut.reverse_bits[i] = static_cast<uint8_t>(r);
  }

  return lut;
}

}  // namespace vbr