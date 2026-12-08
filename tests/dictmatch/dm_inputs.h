// Deterministic test-input generators for the static-dictionary matcher test.
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace vbr_test {

using Bytes = std::vector<uint8_t>;

Bytes gen_english(size_t n, std::mt19937_64& rng);
Bytes gen_markup(size_t n, std::mt19937_64& rng);  // HTML / JS / CSS-like
Bytes gen_utf8(size_t n, std::mt19937_64& rng);    // multilingual UTF-8 text
Bytes gen_random(size_t n, std::mt19937_64& rng);
// Concatenated BrotliTransformDictionaryWord() outputs over uniformly random transforms
// (biased towards non-ASCII words for the uppercase transforms), random separators, and a
// few single-byte mutations (near misses).
Bytes gen_transformed(size_t n, std::mt19937_64& rng);

}  // namespace vbr_test
