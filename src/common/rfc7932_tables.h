#pragma once

#include "vbr_shared.h"

#include <cstdint>
#include <vector>

namespace vbr {

// All RFC 7932 static data needed by the GPU, in upload-ready form.
struct StaticTables {
  std::vector<uint8_t> dict;            // 122784 dictionary bytes
  DictLUT lut;                          // word offsets / counts bucketed by length
  std::vector<TransformEntry> transforms;  // VBR_NUM_TRANSFORMS entries
  std::vector<uint8_t> affixes;         // concatenated prefix/suffix strings (no length bytes)
};

// Builds the tables from BrotliGetDictionary() / BrotliGetTransforms().
// Throws std::runtime_error if the library data violates the RFC 7932
// contract (wrong dictionary size, wrong transform count, SHIFT transforms
// present, inconsistent offsets, or affix data that does not fit 8-bit offsets).
StaticTables build_static_tables();

}  // namespace vbr
