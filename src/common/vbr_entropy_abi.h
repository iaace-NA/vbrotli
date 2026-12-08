// Entropy back-end ABI (PLAN.md §5 stage 5: huffman_build.comp, bitpack_*.comp), compiled by BOTH
// C++20 and GLSL 460.
//
// GLSL side: the includer must enable, before including this header,
//   GL_EXT_shader_explicit_arithmetic_types (uint32_t / uint64_t type names).
// All layouts are std430/scalar-compatible with explicit padding; sizes are pinned below.
//
// ---------------------------------------------------------------------------------------------
// huffman_build.comp — one workgroup per HuffmanJob.
//   counts[job.counts_offset + s], s < job.alphabet_size: symbol counts (uint32, any value).
//   Output (s < alphabet_size):
//     depths[job.out_offset + s] (uint8):  code length, 0 = unused. Lengths form an OPTIMAL
//       prefix code for the counts subject to length <= job.max_bits (package-merge), complete
//       (Kraft sum == 1) whenever >= 2 symbols are used.
//     codes[job.out_offset + s] (uint16):  RFC 7932 §3.2 canonical code, BIT-REVERSED (ready for
//       an LSB-first writer), identical to libbrotli BrotliConvertBitDepthsToSymbols(); 0 for
//       unused symbols.
//   Special cases: 0 used symbols -> all depths 0; exactly 1 used symbol -> its depth is 0 and
//   results[job].flags has VBR_HUFF_FLAG_SINGLE (RFC 7932 simple code, NSYM = 1, 0 bits/symbol).
//   results[job].cost = sum(count * depth) (exact uint64).
//   Invalid job (alphabet_size 0 or > VBR_HUFF_MAX_ALPHABET, max_bits not in 1..15, or more used
//   symbols than 2^max_bits): VBR_HUFF_FLAG_ERROR, nothing else is written.
//
// ---------------------------------------------------------------------------------------------
// bitpack — LSB-first bit stream writer (libbrotli BrotliWriteBits semantics): entry i's low
// min(nbits,32) bits are appended after all bits of entries < i, starting at bit
// initial_bit_offset of the output word array. Three kernels, one BitpackPush for all:
//   bitpack_reduce.comp : tile_sums[t]    = sum of nbits over tile t (VBR_BITPACK_TILE entries)
//   bitpack_scan.comp   : tile_offsets[t] = initial_bit_offset + exclusive scan (uint64);
//                         status = {total_bits, overflow}   (one workgroup)
//   bitpack.comp        : ORs every entry into the output words (each entry touches <= 2 words).
// The output must be zero-initialised except for bits below initial_bit_offset (which are kept).
// Writes at word index >= out_capacity_words are dropped and status.overflow is set.
// ---------------------------------------------------------------------------------------------

#ifndef VBR_ENTROPY_ABI_H
#define VBR_ENTROPY_ABI_H

#ifdef __cplusplus
#include <cstdint>
#endif

#define VBR_HUFF_MAX_ALPHABET 704
#define VBR_HUFF_MAX_BITS 15
#define VBR_HUFF_WG_SIZE 512  // measured best on RDNA4 (vs 64/128/256/1024)
#define VBR_HUFF_FLAG_SINGLE 1u
#define VBR_HUFF_FLAG_ERROR 2u

#define VBR_BITPACK_WG_SIZE 256
#define VBR_BITPACK_PER_THREAD 16
#define VBR_BITPACK_TILE 4096  // VBR_BITPACK_WG_SIZE * VBR_BITPACK_PER_THREAD
#define VBR_BITPACK_MAX_ENTRIES (1u << 28)

#ifdef __cplusplus
namespace vbr {
#endif

struct HuffmanJob {
  uint32_t counts_offset;  // element (uint32) index of this histogram in the counts array
  uint32_t alphabet_size;  // 1..VBR_HUFF_MAX_ALPHABET
  uint32_t max_bits;       // length limit, 1..15 (15 normally, 5 for the code-length code)
  uint32_t out_offset;     // element index into the depths (uint8) and codes (uint16) arrays
};

struct HuffmanResult {
  uint32_t num_used;       // symbols with count > 0
  uint32_t flags;          // VBR_HUFF_FLAG_*
  uint32_t single_symbol;  // the used symbol when VBR_HUFF_FLAG_SINGLE, else 0
  uint32_t max_depth;      // longest assigned code length
  uint64_t cost;           // sum(count * depth) in bits
};

struct HuffmanBuildPush {
  uint64_t counts_addr;   // uint32[]
  uint64_t jobs_addr;     // HuffmanJob[num_jobs]
  uint64_t depths_addr;   // uint8[]
  uint64_t codes_addr;    // uint16[]
  uint64_t results_addr;  // HuffmanResult[num_jobs]
  uint32_t num_jobs;
  uint32_t pad0;
};

struct BitpackEntry {
  uint32_t bits;
  uint32_t nbits;  // 0..32 (larger values are clamped to 32)
};

struct BitpackStatus {
  uint64_t total_bits;  // initial_bit_offset + sum(min(nbits, 32))
  uint32_t overflow;    // 1 if ceil(total_bits / 32) > out_capacity_words
  uint32_t pad0;
};

struct BitpackPush {
  uint64_t entries_addr;       // BitpackEntry[num_entries]
  uint64_t tile_sums_addr;     // uint32[num_tiles]
  uint64_t tile_offsets_addr;  // uint64[num_tiles]
  uint64_t out_addr;           // uint32[out_capacity_words]
  uint64_t status_addr;        // BitpackStatus
  uint64_t initial_bit_offset;
  uint64_t out_capacity_words;
  uint32_t num_entries;
  uint32_t num_tiles;  // ceil(num_entries / VBR_BITPACK_TILE)
};

#ifdef __cplusplus
static_assert(sizeof(HuffmanJob) == 16, "HuffmanJob must be 16 bytes");
static_assert(sizeof(HuffmanResult) == 24 && alignof(HuffmanResult) == 8, "HuffmanResult");
static_assert(sizeof(HuffmanBuildPush) == 48, "HuffmanBuildPush must be 48 bytes");
static_assert(sizeof(BitpackEntry) == 8, "BitpackEntry must be 8 bytes");
static_assert(sizeof(BitpackStatus) == 16, "BitpackStatus must be 16 bytes");
static_assert(sizeof(BitpackPush) == 64, "BitpackPush must be 64 bytes");
static_assert(VBR_BITPACK_TILE == VBR_BITPACK_WG_SIZE * VBR_BITPACK_PER_THREAD, "tile size");
}  // namespace vbr
#endif

#endif  // VBR_ENTROPY_ABI_H
