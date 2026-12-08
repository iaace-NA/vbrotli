// vbr::GpuScan — generic GPU exclusive prefix sum of uint32 (wrapping), n up to
// 2^28, as ONE dispatch: single-pass decoupled look-back scan (Merrill &
// Garland 2016) with subgroup arithmetic inside 4096-element tiles. Shader:
// src/shaders/decompress/scan_lookback.comp (+ src/shaders/common/prefix_sum.glsl).
//
// The look-back status buffer is reset with vkCmdFillBuffer in the SAME command
// buffer, immediately before the dispatch (with a barrier in between), on every
// record(). One GpuScan owns one status buffer, so two scans recorded into the
// same command buffer must be separated by a barrier (Context::cmd_barrier).
#pragma once

#include "vk_context.h"

#include <cstdint>

namespace vbr {

class GpuScan {
 public:
  static constexpr uint32_t kTileSize = 4096;     // must match VBR_SCAN_TILE
  static constexpr uint64_t kMaxN = 1ull << 28;

  // Creates the pipeline and a status buffer sized for up to max_n elements.
  // Throws std::invalid_argument if max_n is 0 or > kMaxN.
  explicit GpuScan(Context& ctx, uint64_t max_n = kMaxN);
  ~GpuScan();
  GpuScan(const GpuScan&) = delete;
  GpuScan& operator=(const GpuScan&) = delete;

  uint64_t max_n() const { return max_n_; }
  // Diagnostics: bytes of the look-back status buffer (2 + 2 * tiles(max_n) uint32).
  uint64_t device_bytes() const { return status_.size; }

  // Records: fill(status, 0); barrier; scan dispatch. in_addr/out_addr are
  // device addresses of uint32[n] (4-byte aligned; may be equal for in-place).
  // The caller is responsible for barriers that order the producer of `in`
  // before this and the consumers of `out` after it. n == 0 records nothing.
  void record(VkCommandBuffer cmd, VkDeviceAddress in_addr, VkDeviceAddress out_addr,
              uint64_t n) const;
  // Same with a caller-owned look-back status range (>= status_bytes(n) bytes, 4-byte aligned;
  // e.g. one per stream of a multi-stream wave so their scans need no barrier between them).
  // The error flag of the last scan through it is the uint32 at byte offset 4.
  void record(VkCommandBuffer cmd, VkDeviceAddress in_addr, VkDeviceAddress out_addr,
              uint64_t n, const Buffer& status) const;
  static VkDeviceSize status_bytes(uint64_t n);
  const Buffer& status_buffer() const { return status_; }

  // Convenience: submit_and_wait(record(...)).
  void run(VkDeviceAddress in_addr, VkDeviceAddress out_addr, uint64_t n);

  // Error flag of the most recently executed scan (non-zero: the look-back
  // spin limit was hit and the result is invalid). Synchronous download.
  uint32_t last_error();

  // Workgroup grid for `tiles` tiles (2D when tiles > 65535; total == tiles
  // whenever possible, extra workgroups exit immediately).
  static void grid_for(uint64_t tiles, uint32_t& gx, uint32_t& gy);

 private:
  Context* ctx_ = nullptr;
  Pipeline pipeline_;
  Buffer status_;
  uint64_t max_n_ = 0;
};

}  // namespace vbr
