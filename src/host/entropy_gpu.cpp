// GPU entropy back end host drivers (see entropy_gpu.h).
#include "entropy_gpu.h"

#include "vbr_entropy_abi.h"

#include <algorithm>
#include <stdexcept>

namespace vbr {
namespace {

constexpr uint32_t kMaxGroupsX = 65535;

// Dispatches `groups` workgroups as a 2D grid (x <= 65535); shaders linearise x + y * num_x.
void dispatch_linear(VkCommandBuffer cmd, const Pipeline& p, const void* pc, uint32_t groups) {
  if (groups == 0) return;
  const uint32_t gx = std::min(groups, kMaxGroupsX);
  const uint32_t gy = (groups + gx - 1) / gx;
  Context::cmd_dispatch(cmd, p, pc, gx, gy);
}

}  // namespace

// --- HuffmanBuilderGpu ------------------------------------------------------------------------

HuffmanBuilderGpu::HuffmanBuilderGpu(Context& ctx, uint32_t required_subgroup_size) : ctx_(ctx) {
  pipe_ = ctx_.create_compute_pipeline(shader_path("huffman_build.spv"), sizeof(HuffmanBuildPush),
                                       {}, required_subgroup_size);
}

HuffmanBuilderGpu::~HuffmanBuilderGpu() { ctx_.destroy_pipeline(pipe_); }

void HuffmanBuilderGpu::record(VkCommandBuffer cmd, const Args& a) const {
  HuffmanBuildPush pc{};
  pc.counts_addr = a.counts;
  pc.jobs_addr = a.jobs;
  pc.depths_addr = a.depths;
  pc.codes_addr = a.codes;
  pc.results_addr = a.results;
  pc.num_jobs = a.num_jobs;
  dispatch_linear(cmd, pipe_, &pc, a.num_jobs);
}

void HuffmanBuilderGpu::run(const Args& a) {
  ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
    record(cmd, a);
    Context::cmd_barrier(cmd);
  });
}

// --- BitPackerGpu -----------------------------------------------------------------------------

BitPackerGpu::BitPackerGpu(Context& ctx, uint32_t required_subgroup_size) : ctx_(ctx) {
  const uint32_t sg = required_subgroup_size;
  reduce_ = ctx_.create_compute_pipeline(shader_path("bitpack_reduce.spv"), sizeof(BitpackPush), {}, sg);
  scan_ = ctx_.create_compute_pipeline(shader_path("bitpack_scan.spv"), sizeof(BitpackPush), {}, sg);
  scatter_ = ctx_.create_compute_pipeline(shader_path("bitpack.spv"), sizeof(BitpackPush), {}, sg);
}

BitPackerGpu::~BitPackerGpu() {
  ctx_.destroy_pipeline(reduce_);
  ctx_.destroy_pipeline(scan_);
  ctx_.destroy_pipeline(scatter_);
}

uint32_t BitPackerGpu::num_tiles(uint32_t num_entries) {
  return (num_entries + VBR_BITPACK_TILE - 1) / VBR_BITPACK_TILE;
}

VkDeviceSize BitPackerGpu::scratch_bytes(uint32_t num_entries) {
  const VkDeviceSize tiles = std::max<uint32_t>(num_tiles(num_entries), 1);
  return tiles * sizeof(uint64_t) + tiles * sizeof(uint32_t);
}

void BitPackerGpu::record(VkCommandBuffer cmd, const Args& a) const {
  if (a.num_entries > VBR_BITPACK_MAX_ENTRIES)
    throw std::invalid_argument("BitPackerGpu: num_entries exceeds 2^28");
  BitpackPush pc{};
  pc.entries_addr = a.entries;
  pc.num_entries = a.num_entries;
  pc.num_tiles = num_tiles(a.num_entries);
  const VkDeviceSize tiles = std::max<uint32_t>(pc.num_tiles, 1);
  pc.tile_offsets_addr = a.scratch;
  pc.tile_sums_addr = a.scratch + tiles * sizeof(uint64_t);
  pc.out_addr = a.out;
  pc.status_addr = a.status;
  pc.initial_bit_offset = a.initial_bit_offset;
  pc.out_capacity_words = a.out_capacity_words;

  dispatch_linear(cmd, reduce_, &pc, pc.num_tiles);
  Context::cmd_barrier(cmd);
  Context::cmd_dispatch(cmd, scan_, &pc, 1);
  Context::cmd_barrier(cmd);
  dispatch_linear(cmd, scatter_, &pc, pc.num_tiles);
}

void BitPackerGpu::run(const Args& a) {
  ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
    record(cmd, a);
    Context::cmd_barrier(cmd);
  });
}

}  // namespace vbr
