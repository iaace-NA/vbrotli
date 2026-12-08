// Implementation of vbr::GpuScan. See gpu_scan.h.
#include "gpu_scan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vbr {
namespace {

// Mirrors the push_constant block of scan_lookback.comp (std430, 32 bytes).
struct ScanPush {
  uint64_t in_addr;
  uint64_t out_addr;
  uint64_t status_addr;
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(ScanPush) == 32, "ScanPush must be 32 bytes");

uint64_t tiles_for(uint64_t n) { return (n + GpuScan::kTileSize - 1) / GpuScan::kTileSize; }

// Status words: ticket counter, error flag, 2 per tile (prefix_sum.glsl).
VkDeviceSize status_bytes_for(uint64_t n) { return VkDeviceSize(2 + 2 * tiles_for(n)) * 4; }

}  // namespace

void GpuScan::grid_for(uint64_t tiles, uint32_t& gx, uint32_t& gy) {
  constexpr uint64_t kMaxDim = 65535;
  const uint64_t y = (tiles + kMaxDim - 1) / kMaxDim;
  gy = uint32_t(y == 0 ? 1 : y);
  gx = uint32_t((tiles + gy - 1) / gy);
}

GpuScan::GpuScan(Context& ctx, uint64_t max_n) : ctx_(&ctx), max_n_(max_n) {
  if (max_n == 0 || max_n > kMaxN) {
    throw std::invalid_argument("GpuScan: max_n out of range (1..2^28): " + std::to_string(max_n));
  }
  pipeline_ = ctx_->create_compute_pipeline(shader_path("scan_lookback.spv"), sizeof(ScanPush));
  status_ = ctx_->create_device_buffer(status_bytes_for(max_n));
}

GpuScan::~GpuScan() {
  ctx_->destroy_pipeline(pipeline_);
  ctx_->destroy_buffer(status_);
}

VkDeviceSize GpuScan::status_bytes(uint64_t n) { return status_bytes_for(std::max<uint64_t>(n, 1)); }

void GpuScan::record(VkCommandBuffer cmd, VkDeviceAddress in_addr, VkDeviceAddress out_addr,
                     uint64_t n) const {
  if (n > max_n_) {
    throw std::invalid_argument("GpuScan::record: n > max_n (" + std::to_string(n) + " > " +
                                std::to_string(max_n_) + ")");
  }
  record(cmd, in_addr, out_addr, n, status_);
}

void GpuScan::record(VkCommandBuffer cmd, VkDeviceAddress in_addr, VkDeviceAddress out_addr,
                     uint64_t n, const Buffer& status) const {
  if (n == 0) return;
  if (n > kMaxN || status.size < status_bytes_for(n)) {
    throw std::invalid_argument("GpuScan::record: n too large for the status buffer (" +
                                std::to_string(n) + ")");
  }
  if ((in_addr | out_addr) & 3u) throw std::invalid_argument("GpuScan::record: unaligned address");
  Context::cmd_fill(cmd, status.buffer, status.offset, status_bytes_for(n), 0);
  Context::cmd_barrier(cmd);

  ScanPush pc{};
  pc.in_addr = in_addr;
  pc.out_addr = out_addr;
  pc.status_addr = status.address;
  pc.n = uint32_t(n);
  uint32_t gx = 0, gy = 0;
  grid_for(tiles_for(n), gx, gy);
  Context::cmd_dispatch(cmd, pipeline_, &pc, gx, gy);
}

void GpuScan::run(VkDeviceAddress in_addr, VkDeviceAddress out_addr, uint64_t n) {
  if (n == 0) return;
  ctx_->submit_and_wait([&](VkCommandBuffer cmd) { record(cmd, in_addr, out_addr, n); });
}

uint32_t GpuScan::last_error() {
  uint32_t err = 0;
  ctx_->download(status_, &err, sizeof(err), 4);
  return err;
}

}  // namespace vbr
