// vbr::Compressor — GPU Brotli compressor (quality 9 lazy parse or quality 10 / 11 optimal parse,
// + Milestone 5 entropy coding): input bytes -> complete RFC 7932 .br stream. Built as the
// static lib vbr_compress (tests/compress).
//
// Everything after the input upload runs on the GPU; the CPU orchestrates (a few submissions
// per meta-block, see below), sizes buffers and reads back small per-block summaries.
//
//   once   MatchFinder index over the whole input (radix-sorted 4-byte buckets)
//          [self-contained: per meta-block index instead, so no reference leaves the block]
//   per meta-block b (block start bs, length len <= block_size):
//   phase A (one submission)
//     MatchFinder candidates [bs, bs+len) (R = 16, K = 4)    DictMatcher on the block
//     q9:  m3_score   best reference per position (block frame; refs may reach before bs)
//          Q9Parser   lazy parse -> BrotliToken[] + LiteralBuf (block frame)
//     q10 / q11 (instead, several submissions): ZopfliParser (tests/zopfli, design in
//          vbr_zopfli_abi.h) over the block frame: tiled shortest-path DP with the full
//          4-entry distance ring and all 16 short codes, references may reach before bs
//          (abs_base / back_base; not in self-contained mode); the DP runs in submissions of
//          kDpTilesPerSubmit 2 KiB tiles (VBR_ZP_TILE); q11 = calibrated pass, cost tables from its
//          histograms, second pass. One DP per meta-block (not one over the whole input):
//          bounded memory, the candidates are reused by both q11 passes, and the only loss is
//          one extra seam (an unrooted ring) per meta-block.
//          Candidates: MatchFinder (R = 512, q11: 2048) extended by a 12-byte-hash long-match
//          index over [bs - window, bs + len) (zp_lkeys / RadixSortGpu / zp_lmatch); copies
//          of 2-3 bytes (16 short codes + explicit distances 1..16) in the DP.
//          Cost calibration (Options::calibrate_costs): the q9 lazy parse of the block
//          (m3_score + Q9Parser), its region histograms (zp_tokhist) -> first-pass cost tables
//          (zp_calcosts: literal costs from the q9 literals, command / distance costs a mixture
//          of the q9 statistics and the static libbrotli model); q11 adds the second pass.
//          zp_merge joins back-to-back copies with the same distance (tile seams).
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
//     m5_rleopt             libbrotli BrotliOptimizeHistograms (RLE-friendly literal, command,
//                           distance counts before the Huffman build; Options::optimize_histograms)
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
#include <string>
#include <utility>
#include <vector>

namespace vbr {

class Compressor {
 public:
  struct Options {
    int quality = 9;                 // 9 (lazy parse), 10 / 11 (optimal parse, see below)
    uint32_t lgwin = 22;             // window bits, 10..24
    uint32_t block_size = 1u << 20;  // meta-block size, multiple of 4096, 4096..2^24
    bool self_contained = false;     // independent, byte-aligned, indexed meta-blocks
    bool dictionary = true;          // static-dictionary references
    bool profile = false;            // GPU timestamps per stage -> Stats::stage_ms
    // Milestone 5 entropy coding (each can be disabled for comparisons):
    bool block_split = true;         // block types for literals / commands / distances
    bool context_modeling = true;    // clustered literal context map (else 1 tree per type)
    bool distance_params = true;     // NPOSTFIX / NDIRECT selection (else 0 / 0)
    bool optimize_histograms = true; // libbrotli BrotliOptimizeHistograms (RLE-friendly counts)
    // q10 / q11: extend the match candidates with a 12-byte-hash long-match index.
    bool long_matches = true;
    // Tuning (0 = quality default): match-finder neighbours examined per position, and
    // same-hash occurrences examined by the long-match index.
    uint32_t match_r = 0;
    uint32_t long_match_r = 0;
    uint32_t zopfli_region_tiles = 0;  // cost-model region in VBR_ZP_TILE tiles (0 = 256 KiB)
    // q10 / q11 copies of 2-3 bytes: allowed candidates (bit i < 16: short distance code i,
    // bit 16 + k: explicit distance 1 + k); 0 = none.
    uint32_t short_mask = 0xFFFFFFFFu;
    // q10 / q11: first DP pass with cost tables from the q9 parse's statistics (else the static
    // libbrotli pass-1 estimates).
    bool calibrate_costs = true;
    float calibrate_mix = 0.5f;  // weight of the static model in the calibrated command /
                                 // distance costs
    float pass2_mix = 0.0f;      // q11 pass 2: same mixture (0 = libbrotli SetCost)
  };

  // Stage ids of Stats::stage_ms (profile only).
  enum Stage : uint32_t {
    kStIndex, kStCands, kStDict, kStScore, kStParse, kStTokFix, kStCmdEnc, kStAnalysis,
    kStCtxHist, kStHist, kStHuffman, kStTrees, kStEmit, kStEmitLit, kStBitpack, kStBlockFin,
    kStLayout, kStConcat, kStZopfliDp, kStZopfliFinish, kStZopfliCosts, kStLongMatch, kNumStages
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

  // Diagnostics only (never change what compress() produces):
  // (name, bytes) of every device buffer the compressor and its components hold right now
  // (buffers are grow-only: after compress() they are sized for the largest input so far).
  // The Context's staging ring is not included.
  std::vector<std::pair<std::string, uint64_t>> memory_report() const;
  // Parser output of the LAST meta-block of the last compress() call, as the command encoder
  // consumed it: BrotliToken[num_tokens] (16 bytes each; out_offset already shifted by the
  // block start, m3_tokfix) and the literal bytes. Synchronous downloads.
  void last_parse_output(std::vector<uint8_t>& tokens, std::vector<uint8_t>& lits) const;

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
