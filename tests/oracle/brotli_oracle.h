// Differential oracle around Google libbrotli (RFC 7932 reference codec).
//
// The oracle is the ground truth for every compression test in the project:
// whatever `compress()` emits must round-trip through `decompress()` and vice
// versa, and the GPU codec must agree with both directions.
#pragma once

#include <brotli/decode.h>
#include <brotli/encode.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace vbr::oracle {

struct EncodeParams {
  int quality = 11;
  int lgwin = 24;
  int mode = 0;  // BROTLI_MODE_GENERIC
  bool large_window = false;
};

// Streaming encoder (BrotliEncoderCreateInstance / SetParameter /
// CompressStream with BROTLI_OPERATION_FINISH). Works for any input size,
// including 0. Throws std::runtime_error on failure.
std::vector<uint8_t> compress(std::span<const uint8_t> in, const EncodeParams& p = {});

// Streaming decoder (BrotliDecoderDecompressStream) with growable output.
// Returns std::nullopt on corrupt input, truncated input (NEEDS_MORE_INPUT at
// end of data), trailing garbage after the stream end, or output exceeding
// max_output. Never crashes on arbitrary bytes.
std::optional<std::vector<uint8_t>> decompress(std::span<const uint8_t> in,
                                               size_t max_output = size_t(1) << 32);

// Convenience: read a whole file (throws on error).
std::vector<uint8_t> read_file(const std::string& path);

}  // namespace vbr::oracle
