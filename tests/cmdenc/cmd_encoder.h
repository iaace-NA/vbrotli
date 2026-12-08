// vbr::CmdEncoder — host side of cmd_encode.comp (Milestone 3 command encoder, built ahead of
// its milestone as the static lib vbr_cmdenc in tests/cmdenc). Records the 5-pass pipeline
// with 3 in-place vbr::GpuScan scans (see src/common/vbr_cmdenc_abi.h for the design).
#pragma once

#include "gpu_scan.h"
#include "vbr_cmdenc_abi.h"
#include "vk_context.h"

#include <cstdint>

namespace vbr {

struct CmdEncBuffers {
  VkDeviceAddress tokens = 0;   // BrotliToken[n], out_offset filled, 16-byte aligned
  VkDeviceAddress out = 0;      // CmdEncResult[n]
  VkDeviceAddress meta = 0;     // CmdEncMeta
  VkDeviceAddress scratch = 0;  // scratch_bytes(n)
  VkDeviceAddress state = 0;    // CmdEncState
  uint32_t n = 0;
};

class CmdEncoder {
 public:
  // max_n: largest token count that will be encoded (scan status buffer sizing).
  explicit CmdEncoder(Context& ctx, uint32_t max_n);
  ~CmdEncoder();
  CmdEncoder(const CmdEncoder&) = delete;
  CmdEncoder& operator=(const CmdEncoder&) = delete;

  static VkDeviceSize scratch_bytes(uint32_t n) {
    return VkDeviceSize(VBR_CE_SCR_ARRAYS) * (VkDeviceSize(n) + 1u) * 4u;
  }

  // Records the whole pipeline. The caller orders the token/meta producers before and the
  // consumers of out/state after (Context::cmd_barrier). Works for n == 0 (writes state).
  void record(VkCommandBuffer cmd, const CmdEncBuffers& b) const;
  // Same with a caller-owned scan status range (>= GpuScan::status_bytes(n + 1) bytes), e.g. one
  // per stream of a multi-stream wave; max_n is not checked against the own status buffer.
  void record(VkCommandBuffer cmd, const CmdEncBuffers& b, const Buffer& scan_status) const;

  // Convenience: submit_and_wait(record(...)).
  void run(const CmdEncBuffers& b);

  // Non-zero if any of the scans hit its look-back spin limit (results invalid).
  uint32_t scan_error() { return scan_.last_error(); }
  // Diagnostics: bytes of the scan status buffer (the only device buffer the encoder owns).
  uint64_t device_bytes() const { return scan_.device_bytes(); }

 private:
  void dispatch(VkCommandBuffer cmd, uint32_t pass, const CmdEncPush& pc, uint64_t threads) const;

  Context* ctx_;
  GpuScan scan_;
  Pipeline pipes_[VBR_CE_NUM_PASSES];
  uint32_t max_n_;
};

}  // namespace vbr
