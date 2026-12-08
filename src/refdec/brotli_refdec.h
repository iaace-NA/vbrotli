// CPU reference decoder for RFC 7932 Brotli (Milestone 1, phase A).
//
// "Shader-shaped": the decoder core (brotli_refdec.cpp) is written in the C-like subset that
// maps 1:1 to GLSL, so the GPU decoder (parse_subgroup.comp) is a line-by-line port:
//   - no pointers except the four top-level arrays (input words, output bytes, scratch words,
//     read-only tables); every table is an index into one of them;
//   - no recursion, heap, exceptions, STL, function pointers, goto or unions in the core;
//   - all scalar state in one plain struct (DecState, refdec_state.h), all tables in the scratch
//     arena (refdec_layout.h);
//   - every loop is bounded by the input / output sizes or by constants.
// It is a straight-line decoder over a fully available input; the output buffer IS the sliding
// window (distances beyond min(produced, window - 16) are static-dictionary references,
// RFC 7932 sections 4 and 8).
//
// Ported from Google's libbrotli c/dec/{decode.c,huffman.c,state.c,bit_reader.h} (MIT license,
// Copyright 2013 Google Inc.); acceptance and output match libbrotli 1.2 with large windows
// disabled.

#pragma once

#include "refdec_layout.h"
#include "refdec_state.h"
#include "rfc7932_consts.h"
#include "vbr_decode_abi.h"
#include "vbr_shared.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace vbr::refdec {

// CPU mirror of DecodeTables: plain arrays, same contents as the device buffers.
struct Tables {
  const uint8_t* dict;               // VBR_DICT_SIZE dictionary bytes
  const DictLUT* dict_lut;           // word offsets / size bits by length
  const TransformEntry* transforms;  // VBR_NUM_TRANSFORMS entries
  const uint8_t* affixes;            // concatenated prefix / suffix bytes
  const PrefixCodeLUT* prefix;       // build_prefix_code_lut()
};

// Optional coverage counters (tests print them); not part of the GPU contract.
struct DecStats {
  uint64_t metablocks = 0;           // meta-block headers decoded (incl. metadata / empty)
  uint64_t metadata_blocks = 0;
  uint64_t uncompressed_blocks = 0;
  uint64_t commands = 0;
  uint64_t dict_ref_commands = 0;    // static-dictionary reference commands
  uint64_t literal_block_switches = 0;
  uint64_t command_block_switches = 0;
  uint64_t distance_block_switches = 0;
  uint64_t context_maps_nontrivial = 0;  // context maps with > 1 tree
  uint64_t context_map_rle = 0;          // ... that use the zero-run (RLEMAX > 0) codes
  uint64_t context_map_imtf = 0;         // ... that apply the inverse move-to-front transform
  uint64_t complex_prefix_codes = 0;
  uint64_t simple_prefix_codes = 0;
  uint32_t max_num_block_types = 0;  // max NBLTYPES over all categories / meta-blocks
  uint32_t window_bits = 0;
  uint32_t max_npostfix = 0;
  uint32_t max_ndirect = 0;
};

// Decodes one .br stream.
//   in_words: the stream as little-endian uint32 words, readable (zero padded) up to
//     round_up(in_size, 4) + 8 bytes. Bytes at index >= in_size are NOT part of the stream:
//     needing them yields VBR_DEC_ERR_TRUNCATED.
//   out: never written at index >= out_capacity.
//   scratch: VBR_DEC_SCRATCH_BYTES / 4 words (layout: refdec_layout.h); no initialisation needed.
// Success: VBR_DEC_OK, out_size = decoded size, in_consumed = in_size. Bytes after the last
// meta-block: VBR_DEC_ERR_TRAILING_DATA (detail = number of trailing bytes). On error out_size
// is the number of bytes written (a prefix of the true output when the stream is valid) and
// in_consumed the byte position where decoding stopped.
DecodeResult decode(const uint32_t* in_words, uint32_t in_size, uint8_t* out,
                    uint32_t out_capacity, uint32_t* scratch, const Tables& t,
                    DecStats* stats = nullptr);

// Default tables (RFC 7932 dictionary, transforms, PrefixCodeLUT), built once.
const Tables& default_tables();

// Convenience wrapper (outside the shader-shaped core): pads the input into words, allocates
// scratch and an output buffer of `cap` bytes, calls decode(). nullopt on any error status
// (including a decoded size above `cap`).
std::optional<std::vector<uint8_t>> decode_bytes(std::span<const uint8_t> in,
                                                 size_t cap = size_t(1) << 26);

}  // namespace vbr::refdec
