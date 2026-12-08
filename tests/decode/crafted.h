// Hand-built adversarial Brotli streams (security audit, PLAN.md "Phase B security fixes" #1).
//
// libbrotli's encoder never emits these, so they are written bit by bit here (RFC 7932). Every
// stream is checked against the libbrotli oracle at generation time (it must decode, and its
// output becomes the expected output); a stream libbrotli rejects throws std::runtime_error.
//
// Families:
//   cmap/...   maximal literal (NBLTYPESL x 64 = 16,384 entries) and distance (NBLTYPESD x 4 =
//              1,024 entries) context maps, by default with IMTF and every MTF index = NTREES - 1
//              (255 for NTREES = 256: the worst case of the inverse move-to-front transform), at
//              several NTREES / RLEMAX / index patterns. The body switches the literal block type
//              before every literal and the distance block type before every explicit distance,
//              and every literal / distance tree is a one-symbol code whose symbol depends on the
//              tree index, so the output depends on most context-map entries.
//   hdr/...    the most expensive compressed meta-block header: 256 block types per category,
//              maximal IMTF context maps and 3 x 256 COMPLEX prefix codes with full tables
//              (literal 256 x 8 bits, insert&copy 704 symbols of 9 / 10 bits, distance 520
//              symbols of 9 / 10 bits with NPOSTFIX 3 / NDIRECT 120).
//   chase/...  a copy chain for the Tier-2 p1 / p2 chase: N copy-only commands (2 bytes,
//              distance 4, one bit each), then one literal with a non-trivial context map, whose
//              context byte is N / 2 chase steps away from the nearest literal.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vbr::crafted {

struct Stream {
  std::string name;
  std::vector<uint8_t> compressed;
  std::vector<uint8_t> expected;  // libbrotli's output (the stream is valid)
};

enum class Pattern {
  kMax,     // every context-map symbol = NTREES - 1 (with IMTF: MTF index NTREES - 1)
  kRuns,    // runs of zeros (RLE codes) between NTREES - 1 symbols
  kRandom,  // uniformly random symbols in [0, NTREES)
};

struct CmapParams {
  uint32_t lit_types = 256;   // NBLTYPESL (1..256): literal map size = 64 x this
  uint32_t lit_trees = 256;   // NTREESL (1..256)
  uint32_t dist_types = 256;  // NBLTYPESD (1..256): distance map size = 4 x this
  uint32_t dist_trees = 256;  // NTREESD (1..256)
  uint32_t rlemax = 0;        // RLEMAX of both maps (0..16)
  Pattern pattern = Pattern::kMax;
  bool imtf = true;
  bool complex_trees = false;  // full COMPLEX prefix codes instead of one-symbol codes (hdr/...)
  uint32_t cmd_types = 1;      // NBLTYPESI (1..256; insert&copy trees, all used for complex_trees)
  uint32_t commands = 2000;    // body commands per meta-block
  uint32_t metablocks = 1;
  uint64_t seed = 1;
};

// One stream with the given context maps.
Stream cmap_stream(const std::string& name, const CmapParams& p);

// Copy chain of `copies` copy-only commands (output 7 + 2 * copies bytes; copies <= 8,388,604).
Stream chase_stream(const std::string& name, uint32_t copies);

// The standard adversarial set: cmap/... at NTREES 256 / 128 / 2, RLEMAX 0 / 5 / 16, max / runs
// / random patterns, IMTF on and off, a multi-meta-block stream, hdr/max, plus (chase_copies != 0)
// chase/... with that many copies. max_types caps NBLTYPESL / NBLTYPESI / NBLTYPESD, and NTREES of
// hdr/max (256 = full size; smaller values give scaled-down versions for safe "before the fix"
// measurements on a real GPU).
std::vector<Stream> standard_set(uint32_t max_types = 256, uint32_t chase_copies = 0);

}  // namespace vbr::crafted
