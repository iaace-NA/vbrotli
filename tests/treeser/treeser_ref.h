// CPU side of the prefix-code serializer test (tests/treeser).
//
//  - libbrotli_store_tree(): the oracle. Bits libbrotli writes for a prefix code given by its code
//    lengths: complex codes call libbrotli's own BrotliStoreHuffmanTree() (internal symbol, linked
//    from the static brotlienc); the <= 4-symbol decision and the simple codes are a verbatim port
//    of BuildAndStoreHuffmanTree / StoreSimpleHuffmanTree (file-static in brotli_bit_stream.c).
//  - pack_entries(): LSB-first bit writer for BitpackEntry lists (BrotliWriteBits semantics).
//  - read_prefix_code(): independent RFC 7932 §3.4/§3.5 reader (port of libbrotli's decoder
//    ReadHuffmanCode logic: ReadCodeLengthCodeLengths, ReadSymbolCodeLengths,
//    ProcessSingleCodeLength / ProcessRepeatedCodeLength, incl. the space / Kraft checks), used to
//    prove the serialized bits parse back to the same code lengths.
#pragma once

#include "vbr_treeser_abi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace treeser {

// Appends bits LSB-first (libbrotli BrotliWriteBits order) to a growing byte vector.
struct BitWriter {
  std::vector<uint8_t> bytes;
  uint64_t bit_pos = 0;
  void put(uint32_t nbits, uint64_t bits);
};

// Writes what libbrotli writes for `lengths` (BuildAndStoreHuffmanTree semantics on code lengths;
// `single_symbol` is used when every length is 0, `alphabet_bits` for simple codes).
void libbrotli_store_tree(const std::vector<uint8_t>& lengths, uint32_t alphabet_bits,
                          uint32_t single_symbol, BitWriter* w);

// Appends `count` entries (low min(nbits, 32) bits of each) to `w`.
void pack_entries(const vbr::BitpackEntry* entries, uint32_t count, BitWriter* w);

// Parsed prefix code.
struct ParsedCode {
  bool simple = false;
  uint32_t nsym = 0;                  // simple codes: NSYM
  std::vector<uint32_t> symbols;      // simple codes: symbols in stream order
  std::vector<uint8_t> lengths;       // code length per symbol (simple NSYM = 1: all 0)
  uint64_t bits_consumed = 0;
};

// Reads one prefix code starting at bit `bit_pos` of `bytes` (bits past the end read as 0, which is
// reported as an error if they are needed). alphabet_size bounds the symbols; alphabet_bits is the
// simple-code symbol width. Returns false with *err set on malformed input.
bool read_prefix_code(const std::vector<uint8_t>& bytes, uint64_t bit_pos, uint64_t bit_end,
                      uint32_t alphabet_size, uint32_t alphabet_bits, ParsedCode* out,
                      std::string* err);

// Code lengths a decoder must reproduce for an input `lengths` vector: identical for complex and
// 2..4-symbol simple codes; for <= 1 used symbol a decoder only learns the symbol (depth 0).
// Returns false if `parsed` does not match.
bool parsed_matches(const std::vector<uint8_t>& lengths, uint32_t single_symbol,
                    const ParsedCode& parsed, std::string* err);

// ---- test inputs ---------------------------------------------------------------------------------
struct TreeCase {
  std::vector<uint8_t> lengths;
  uint32_t alphabet_bits = 0;
  uint32_t single_symbol = 0;
  std::string kind;
};

// libbrotli BrotliCreateHuffmanTree(counts, A, 15) depths (used symbols only get depths).
std::vector<uint8_t> libbrotli_depths(const std::vector<uint32_t>& counts, int tree_limit = 15);

// Deterministic suite: random / skewed / sparse / RLE-optimised histograms through libbrotli's
// Huffman builder, 0..4-symbol codes (all simple shapes and orders), all-equal lengths, crafted
// run lengths (zero runs of 11, nonzero runs of 7/8, long runs), A = 1..704 boundaries.
std::vector<TreeCase> make_cases(uint32_t random_count, uint64_t seed);

}  // namespace treeser
