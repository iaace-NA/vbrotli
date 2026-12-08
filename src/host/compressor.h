// vbr::Compressor — GPU Brotli compressor (quality 9 parse + Milestone 5 entropy coding): input
// bytes -> complete RFC 7932 .br stream. Built as the static lib vbr_compress (tests/compress).
//
// Everything after the input upload runs on the GPU; the CPU orchestrates (a few submissions
// per meta-block, see below), sizes buffers and reads back small per-block summaries.
//
//   once   MatchFinder index over the whole input (radix-sorted 4-byte buckets)
//          [self-contained: per meta-block index instead, so no reference leaves the block]
//   per meta-block b (block start bs, length len <= block_size):
//   phase A (one submission)
//     MatchFinder candidates [bs, bs+len) (R = 16, K = 4)    DictMatcher on the block
//     m3_score        best reference per position (block frame; refs may reach before bs)
//     Q9Parser        lazy parse -> BrotliToken[] + LiteralBuf (block frame)
//     m3_tokfix       absolute out_offset + padding to the fixed token capacity
//     CmdEncoder      command / distance symbols (NPOSTFIX = NDIRECT = 0), ring_init chained
//                     across blocks on the GPU
//     m5_prep / m5_lit / GpuScan / m5_dparam / m5_achoose / m5_drewrite
//                     per-command and per-literal symbol streams, literal context bytes, the
//                     literal context mode (LSB6 / MSB6 / UTF8 / signed, cheapest estimate) and
//                     NPOSTFIX / NDIRECT (64 candidates, cheapest estimate; distances re-encoded)
//   block splitting (vbr::BlockSplitter, GPU, its own submissions): literals, insert-and-copy
//     commands and distances are split into block types independently
//   literal context modeling: m5_ctxhist histograms per (literal block type, context id),
//     clustered into <= 256 literal trees with BlockSplitter::cluster (same PopulationCost
//     greedy clustering) -> literal context map; distance context map trivial (tree = type)
//   phase C (one submission)
//     m5_hist + m5_cmap     histograms of every prefix code; context maps MTF + RLE coded
//     HuffmanBuilderGpu     all codes (trees, block-type / block-count codes, context-map codes)
//     m5_header             header fields (block-split headers, NPOSTFIX/NDIRECT, CMODEs,
//                           context maps) as BitpackEntry
//     TreeSerializerGpu     every prefix code as BitpackEntry
//     m5_emit / m5_emit_lit command, extra-bit, distance, literal and block-switch entries in
//                           RFC order (fixed layout, vbr_m5_abi.h)
//     BitPackerGpu          the block's bits into its own region
//     m3_blockfin           compressed vs. uncompressed decision, next block's distance ring
//   once   m3_layout (stream header, [index metadata block], per-block offsets, uncompressed
//          headers, alignment, final ISLAST) -> m3_concat (bit-shifted copy of every block)
// Self-contained blocks: the literals at block positions 0 and 1 (whose context bytes lie
// before the block) get a literal block type of their own that maps every context to tree 0.
#pragma once

#include "vbr_index_abi.h"
#include "vk_context.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vbr {

class Compressor {
 public:
  struct Options {
    int quality = 9;                 // only 9 for now (10/11: Milestone 4)
    uint32_t lgwin = 22;             // window bits, 10..24
    uint32_t block_size = 1u << 20;  // meta-block size, multiple of 4096, 4096..2^24
    bool self_contained = false;     // independent, byte-aligned, indexed meta-blocks
    bool dictionary = true;          // static-dictionary references
    bool profile = false;            // GPU timestamps per stage -> Stats::stage_ms
    // Milestone 5 entropy coding (each can be disabled for comparisons):
    bool block_split = true;         // block types for literals / commands / distances
    bool context_modeling = true;    // clustered literal context map (else 1 tree per type)
    bool distance_params = true;     // NPOSTFIX / NDIRECT selection (else 0 / 0)
  };

  // Stage ids of Stats::stage_ms (profile only).
  enum Stage : uint32_t {
    kStIndex, kStCands, kStDict, kStScore, kStParse, kStTokFix, kStCmdEnc, kStAnalysis,
    kStCtxHist, kStHist, kStHuffman, kStTrees, kStEmit, kStEmitLit, kStBitpack, kStBlockFin,
    kStLayout, kStConcat, kNumStages
  };
  static const char* stage_name(uint32_t s);

  struct Stats {
    double upload_ms = 0.0;
    double gpu_ms = 0.0;       // submissions (wall clock, incl. host recording)
    double download_ms = 0.0;
    double total_ms = 0.0;     // whole compress() call
    uint32_t blocks = 0;
    uint32_t uncompressed_blocks = 0;
    uint32_t submissions = 0;
    uint64_t tokens = 0;
    uint64_t literals = 0;
    uint64_t copies = 0;
    double stage_ms[kNumStages] = {};  // GPU time per stage (Options::profile)
    // Milestone 5 (sums over meta-blocks).
    double split_ms = 0.0;             // host wall time in BlockSplitter::run
    double cluster_ms = 0.0;           // ... context histograms + clustering
    uint32_t block_types[3] = {};      // NBLTYPES literal / command / distance
    uint32_t block_switches[3] = {};
    uint32_t lit_trees = 0;            // NTREESL
    uint32_t clustered_blocks = 0;
    uint32_t npostfix_blocks = 0;      // blocks with NPOSTFIX != 0
    uint32_t ndirect_blocks = 0;       // blocks with NDIRECT != 0
    uint32_t ctx_mode_blocks[4] = {};  // blocks per literal context mode
  };

  static constexpr uint32_t kMaxInput = (1u << 28) - (1u << 20);

  // Builds the static tables (dictionary hash ~0.5 s) and all pipelines. The Context must
  // outlive the compressor.
  explicit Compressor(Context& ctx);
  ~Compressor();
  Compressor(const Compressor&) = delete;
  Compressor& operator=(const Compressor&) = delete;

  // Throws std::invalid_argument on bad options / input > kMaxInput, std::runtime_error on an
  // internal GPU error report, VulkanError on Vulkan failures.
  std::vector<uint8_t> compress(std::span<const uint8_t> input, const Options& opts,
                                Stats* stats = nullptr);
  std::vector<uint8_t> compress(std::span<const uint8_t> input) {
    return compress(input, Options{});
  }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Reads the block index of a self-contained stream (vbr_index_abi.h): the metadata meta-block
// right after the stream header. nullopt if the stream does not start with a valid index.
struct BlockIndex {
  VbrIndexHeader header{};
  std::vector<VbrIndexEntry> entries;
  std::vector<uint32_t> prev;  // version 2: context bytes before each block (0 for version 1)
};
std::optional<BlockIndex> read_block_index(std::span<const uint8_t> br);

}  // namespace vbr
