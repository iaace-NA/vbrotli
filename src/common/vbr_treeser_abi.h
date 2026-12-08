// Prefix-code serializer ABI (PLAN.md §5 stage 5, Milestone 3 component): RFC 7932 §3.4 / §3.5
// transmission of one prefix code, given as code lengths, as a list of bit-packer entries.
// Compiled by BOTH C++20 and GLSL 460.
//
// GLSL side: the includer must enable, before including this header,
//   GL_EXT_shader_explicit_arithmetic_types (uint32_t / uint64_t type names).
// All layouts are std430/scalar-compatible with explicit padding; sizes are pinned below.
//
// ---------------------------------------------------------------------------------------------
// tree_serialize.comp — one workgroup (VBR_TREESER_WG_SIZE invocations) per TreeSerJob.
//   Input: lengths[job.lengths_offset + s] (uint8, 0..15), s < job.alphabet_size: the code length
//   of symbol s (0 = unused).
//   Output: entries[job.out_offset + e], e < results[job].num_entries: BitpackEntry {bits, nbits}
//   (vbr_entropy_abi.h) — append the low nbits bits of `bits`, LSB-first (libbrotli
//   BrotliWriteBits order). nbits is 0..32; nbits == 0 entries can occur (code-length-code symbols
//   of a code-length code with a single used symbol, which libbrotli writes with 0 bits) and write
//   nothing. results[job] = {num_entries, num_bits = sum of nbits, flags}.
//
//   The bits are exactly what libbrotli writes for the same code lengths:
//     <= 1 used symbol  : BuildAndStoreHuffmanTree's "BrotliWriteBits(4, 1); symbol" (simple code,
//                         NSYM = 1). The symbol is the one with a non-zero length, or, when all
//                         lengths are 0, job.single_symbol.
//     2..4 used symbols : StoreSimpleHuffmanTree (simple code: HSKIP = 1, NSYM - 1, the symbols
//                         sorted by length with libbrotli's selection sort, tree-select bit for
//                         NSYM = 4). The lengths must have one of the RFC shapes {1,1}, {1,2,2},
//                         {2,2,2,2}, {1,2,3,3} (any complete code over 2..4 symbols is one of them).
//     >= 5 used symbols : BrotliStoreHuffmanTree(lengths, alphabet_size) (complex code: RLE with
//                         codes 16/17 as BrotliWriteHuffmanTree, code-length code built with
//                         BrotliCreateHuffmanTree(limit 5), HSKIP + code-length code lengths in
//                         kStorageOrder with the static code, then the RLE symbols + extra bits).
//
//   Feeding it from huffman_build.comp (HuffmanJob / HuffmanResult): use the depths buffer as
//   `lengths` unchanged and per code set
//     lengths_offset = HuffmanJob.out_offset, alphabet_size = HuffmanJob.alphabet_size,
//     single_symbol  = HuffmanResult.single_symbol   (huffman_build gives a single used symbol
//                      depth 0, so it is only known from the result; 0 when no symbol is used),
//     alphabet_bits  = ALPHABET_BITS of the RFC alphabet (vbr::treeser_alphabet_bits below).
//   The output entries go straight into BitPackerGpu (an entry array concatenated with the other
//   entries of the meta-block header); results[].num_bits gives each code's size for layout.
//
//   alphabet_size is libbrotli's histogram length (BrotliStoreHuffmanTree's `num`): it also
//   selects whether RLE is considered (> 50), so pass the same length libbrotli would.
//   alphabet_bits is libbrotli's max_bits = number of bits of (alphabet size - 1), where the
//   alphabet size is the RFC one (it differs from alphabet_size only for distance codes).
//
//   Capacity: a code never needs more than VBR_TREESER_MAX_ENTRIES(alphabet_size) entries. If
//   job.out_capacity is smaller than what the code needs, NOTHING is written to entries,
//   VBR_TREESER_FLAG_OVERFLOW is set and num_entries / num_bits still report the required size.
//   Invalid job (alphabet_size 0 or > VBR_TREESER_MAX_ALPHABET, alphabet_bits > 15, a length
//   > 15, or no used symbol and single_symbol >= alphabet_size): VBR_TREESER_FLAG_ERROR,
//   num_entries = num_bits = 0, no entries written.
//   Push constants: TreeSerPush (40 bytes). Dispatch: 2D grid, job = x + y * num_groups_x.
// ---------------------------------------------------------------------------------------------

#ifndef VBR_TREESER_ABI_H
#define VBR_TREESER_ABI_H

#include "vbr_entropy_abi.h"  // BitpackEntry

#define VBR_TREESER_MAX_ALPHABET 704  // BROTLI_NUM_COMMAND_SYMBOLS (largest alphabet)
#define VBR_TREESER_WG_SIZE 64
// Upper bound on entries for one code: HSKIP + <= 18 code-length code lengths + <= alphabet_size
// RLE symbols (each RLE symbol covers >= 1 length; code + extra bits share one entry).
// Simple codes need <= 7.
#define VBR_TREESER_MAX_ENTRIES(alphabet_size) (19u + (alphabet_size))
#define VBR_TREESER_FLAG_OVERFLOW 1u
#define VBR_TREESER_FLAG_ERROR 2u
#define VBR_TREESER_FLAG_COMPLEX 4u  // informational: complex (§3.5) code, else simple (§3.4)

#ifdef __cplusplus
namespace vbr {

// ALPHABET_BITS (libbrotli BuildAndStoreHuffmanTree max_bits) for an RFC alphabet of `a` symbols:
// the bit width of a - 1. Literals 256 -> 8, commands 704 -> 10, block counts 26 -> 5.
// (GLSL: uint(findMSB(a - 1u) + 1).)
constexpr uint32_t treeser_alphabet_bits(uint32_t a) {
  uint32_t bits = 0;
  for (uint32_t c = a - 1u; a != 0u && c != 0u; c >>= 1) ++bits;
  return bits;
}
#endif

struct TreeSerJob {
  uint32_t lengths_offset;  // byte index of length[0] in the uint8 lengths array
  uint32_t alphabet_size;   // number of code lengths, 1..VBR_TREESER_MAX_ALPHABET
  uint32_t alphabet_bits;   // ALPHABET_BITS for simple codes, 0..15
  uint32_t single_symbol;   // symbol sent when every length is 0 (HuffmanResult.single_symbol)
  uint32_t out_offset;      // element index of this code's first entry in the entries array
  uint32_t out_capacity;    // entries available at out_offset
};

struct TreeSerResult {
  uint32_t num_entries;  // entries written (required count on OVERFLOW)
  uint32_t num_bits;     // sum of nbits over those entries
  uint32_t flags;        // VBR_TREESER_FLAG_*
  uint32_t pad0;
};

struct TreeSerPush {
  uint64_t lengths_addr;  // uint8[]
  uint64_t jobs_addr;     // TreeSerJob[num_jobs]
  uint64_t entries_addr;  // BitpackEntry[]
  uint64_t results_addr;  // TreeSerResult[num_jobs]
  uint32_t num_jobs;
  uint32_t pad0;
};

#ifdef __cplusplus
static_assert(sizeof(TreeSerJob) == 24, "TreeSerJob must be 24 bytes");
static_assert(sizeof(TreeSerResult) == 16, "TreeSerResult must be 16 bytes");
static_assert(sizeof(TreeSerPush) == 40, "TreeSerPush must be 40 bytes");
static_assert(treeser_alphabet_bits(256) == 8 && treeser_alphabet_bits(704) == 10 &&
              treeser_alphabet_bits(26) == 5 && treeser_alphabet_bits(1) == 0, "ALPHABET_BITS");
}  // namespace vbr
#endif

#endif  // VBR_TREESER_ABI_H
