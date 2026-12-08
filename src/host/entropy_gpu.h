// GPU entropy back end (PLAN.md §5 stage 5): length-limited canonical Huffman code builder and
// parallel LSB-first bit packer. Data contracts: src/common/vbr_entropy_abi.h.
//
// Both classes take raw device addresses so a compressor can chain them (and the stages before
// them) inside one command buffer: record() only records dispatches (+ the barriers between its
// own internal passes); the caller orders inputs before and outputs after with cmd_barrier().
// run() is a convenience wrapper: submit_and_wait(record + trailing barrier).
#pragma once

#include "vk_context.h"

#include <cstdint>

namespace vbr {

class HuffmanBuilderGpu {
 public:
  struct Args {
    VkDeviceAddress counts = 0;   // uint32[]
    VkDeviceAddress jobs = 0;     // HuffmanJob[num_jobs]
    VkDeviceAddress depths = 0;   // uint8[]   (indexed by job.out_offset + symbol)
    VkDeviceAddress codes = 0;    // uint16[]  (bit-reversed canonical codes)
    VkDeviceAddress results = 0;  // HuffmanResult[num_jobs]
    uint32_t num_jobs = 0;
  };

  // required_subgroup_size != 0 pins the subgroup size (testing / tuning); 0 = driver default.
  explicit HuffmanBuilderGpu(Context& ctx, uint32_t required_subgroup_size = 0);  // huffman_build.spv
  ~HuffmanBuilderGpu();
  HuffmanBuilderGpu(const HuffmanBuilderGpu&) = delete;
  HuffmanBuilderGpu& operator=(const HuffmanBuilderGpu&) = delete;

  void record(VkCommandBuffer cmd, const Args& args) const;  // one workgroup per job
  void run(const Args& args);

 private:
  Context& ctx_;
  Pipeline pipe_;
};

class BitPackerGpu {
 public:
  struct Args {
    VkDeviceAddress entries = 0;  // BitpackEntry[num_entries]
    uint32_t num_entries = 0;     // <= VBR_BITPACK_MAX_ENTRIES (2^28)
    VkDeviceAddress scratch = 0;  // >= scratch_bytes(num_entries), 8-byte aligned
    VkDeviceAddress out = 0;      // uint32 words; zeroed except bits below initial_bit_offset
    uint64_t out_capacity_words = 0;
    uint64_t initial_bit_offset = 0;
    VkDeviceAddress status = 0;   // BitpackStatus {total_bits, overflow}
  };

  // Loads bitpack_reduce/bitpack_scan/bitpack.spv. required_subgroup_size: as HuffmanBuilderGpu.
  explicit BitPackerGpu(Context& ctx, uint32_t required_subgroup_size = 0);
  ~BitPackerGpu();
  BitPackerGpu(const BitPackerGpu&) = delete;
  BitPackerGpu& operator=(const BitPackerGpu&) = delete;

  static uint32_t num_tiles(uint32_t num_entries);
  static VkDeviceSize scratch_bytes(uint32_t num_entries);  // tile offsets (u64) + tile sums (u32)
  // Words needed to hold initial_bit_offset + total_bits bits.
  static uint64_t words_for_bits(uint64_t bits) { return (bits + 31) / 32; }

  // Three dispatches (reduce -> scan -> scatter) with barriers between them. Throws
  // std::invalid_argument on num_entries > 2^28.
  void record(VkCommandBuffer cmd, const Args& args) const;
  void run(const Args& args);

 private:
  Context& ctx_;
  Pipeline reduce_;
  Pipeline scan_;
  Pipeline scatter_;
};

}  // namespace vbr
