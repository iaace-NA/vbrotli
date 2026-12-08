// Host driver for tree_serialize.comp (RFC 7932 prefix-code serializer; contract in
// src/common/vbr_treeser_abi.h). Same shape as HuffmanBuilderGpu (src/host/entropy_gpu.h) so it can
// move to src/host once the compressor (Milestone 3) needs it: record() only records the dispatch;
// the caller orders inputs before / outputs after with Context::cmd_barrier().
//
// Typical chain inside one command buffer:
//   HuffmanBuilderGpu (depths, results) -> barrier -> [fill TreeSerJob.single_symbol from
//   HuffmanResult.single_symbol] -> TreeSerializerGpu (lengths = the depths buffer) -> barrier ->
//   BitPackerGpu over the entries (unused entry slots zero-filled = {0, 0} write nothing).
#pragma once

#include "vk_context.h"

#include <cstdint>

namespace vbr {

class TreeSerializerGpu {
 public:
  struct Args {
    VkDeviceAddress lengths = 0;  // uint8[]  (e.g. huffman_build's depths buffer)
    VkDeviceAddress jobs = 0;     // TreeSerJob[num_jobs]
    VkDeviceAddress entries = 0;  // BitpackEntry[]
    VkDeviceAddress results = 0;  // TreeSerResult[num_jobs]
    uint32_t num_jobs = 0;
  };

  explicit TreeSerializerGpu(Context& ctx);  // tree_serialize.spv
  ~TreeSerializerGpu();
  TreeSerializerGpu(const TreeSerializerGpu&) = delete;
  TreeSerializerGpu& operator=(const TreeSerializerGpu&) = delete;

  void record(VkCommandBuffer cmd, const Args& args) const;  // one workgroup per job (2D grid)
  void run(const Args& args);

 private:
  Context& ctx_;
  Pipeline pipe_;
};

}  // namespace vbr
