// Differential decode corpus (Milestone 1, phase B).
//
// Two generators:
//   - random_cases():   deterministic, seed-driven inputs of varied kinds
//                       (random bytes, English-like text, UTF-8 text, short-period
//                       runs, far-apart repeated blocks, fixed-size records,
//                       all-zeros, single byte, empty, mixtures), compressed with
//                       libbrotli at random quality/lgwin/mode, ~25% through the
//                       streaming encoder with FLUSH / EMIT_METADATA injections.
//   - testdata_cases(): the official libbrotli test vectors (every
//                       X.compressed / X.compressed.NN in `dir`, original = file X).
//
// Every case is verified with vbr::oracle::decompress() at generation time; a
// case that libbrotli cannot round-trip throws std::runtime_error.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vbr::corpus {

struct Case {
  std::string name;
  std::vector<uint8_t> original;
  std::vector<uint8_t> compressed;
  int quality;   // brotli quality used (0..11); -1 for official test vectors (unknown)
  int lgwin;     // window log used (10..24); -1 for official test vectors (unknown)
  int mode;      // BROTLI_MODE_* used; -1 for official test vectors (unknown)
  bool streamed; // true: produced by the streaming encoder with injected ops
};

// Deterministic for a given seed: the same (seed, count, max_bytes) always
// yields byte-identical cases. Sizes: mostly 0..256 KiB, ~15% up to max_bytes.
// Throws std::runtime_error if any generated case fails the oracle round-trip.
std::vector<Case> random_cases(uint64_t seed, size_t count, size_t max_bytes = size_t(4) << 20);

// Official libbrotli vectors: every X.compressed / X.compressed.NN regular file
// in `dir`; original = file X (X.compressed.NN -> X). Sorted by name.
// Throws std::runtime_error on unreadable/missing files or round-trip failures.
std::vector<Case> testdata_cases(const std::string& dir);

}  // namespace vbr::corpus