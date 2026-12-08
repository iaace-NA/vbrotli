// vbr::Compressor — Milestone 3 end-to-end GPU Brotli compressor (quality 9): input bytes ->
// complete RFC 7932 .br stream. Built as the static lib vbr_compress (tests/compress).
//
// Everything after the input upload runs on the GPU, in a few command buffers (one per group of
// meta-blocks, so no single submission runs long enough to trip the amdgpu job timeout):
//
//   once   MatchFinder index over the whole input (radix-sorted 4-byte buckets)
//          [self-contained: per meta-block index instead, so no reference leaves the block]
//   per meta-block b (block start bs, length len <= block_size):
//     MatchFinder candidates [bs, bs+len) (R = 16, K = 4)    DictMatcher on the block
//     m3_score        best reference per position (block frame; refs may reach before bs)
//     Q9Parser        lazy parse -> BrotliToken[] + LiteralBuf (block frame)
//     m3_tokfix       absolute out_offset + padding to the fixed token capacity
//     CmdEncoder      command / distance symbols, ring_init chained across blocks on the GPU
//     m3_hist         literal / command / distance histograms (one tree each)
//     HuffmanBuilderGpu   optimal length-limited codes (15 bits)
//     m3_header       fixed header fields as BitpackEntry; TreeSerJob.single_symbol
//     TreeSerializerGpu   the three prefix codes as BitpackEntry
//     m3_emit / m3_emit_lit   command, extra-bit, distance and literal entries in RFC order
//     BitPackerGpu    the block's bits into its own region
//     m3_blockfin     compressed vs. uncompressed decision, next block's distance ring
//   once   m3_layout (stream header, [index metadata block], per-block offsets, uncompressed
//          headers, alignment, final ISLAST) -> m3_concat (bit-shifted copy of every block)
// The CPU only orchestrates, sizes buffers and reads back the final byte count + bytes.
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
  };

  // Stage ids of Stats::stage_ms (profile only).
  enum Stage : uint32_t {
    kStIndex, kStCands, kStDict, kStScore, kStParse, kStTokFix, kStCmdEnc, kStHist, kStHuffman,
    kStTrees, kStEmit, kStEmitLit, kStBitpack, kStBlockFin, kStLayout, kStConcat, kNumStages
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
};
std::optional<BlockIndex> read_block_index(std::span<const uint8_t> br);

}  // namespace vbr
