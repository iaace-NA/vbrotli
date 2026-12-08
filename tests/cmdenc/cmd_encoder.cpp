// vbr::CmdEncoder implementation (see cmd_encoder.h).

#include "cmd_encoder.h"

#include <algorithm>
#include <stdexcept>

namespace vbr {

CmdEncoder::CmdEncoder(Context& ctx, uint32_t max_n)
    : ctx_(&ctx), scan_(ctx, uint64_t(max_n) + 1u), max_n_(max_n) {
  for (uint32_t p = 0; p < VBR_CE_NUM_PASSES; ++p) {
    const uint32_t spec[1] = {p};
    pipes_[p] = ctx.create_compute_pipeline(shader_path("cmd_encode.spv"),
                                            uint32_t(sizeof(CmdEncPush)), spec);
  }
}

CmdEncoder::~CmdEncoder() {
  for (Pipeline& p : pipes_) ctx_->destroy_pipeline(p);
}

void CmdEncoder::dispatch(VkCommandBuffer cmd, uint32_t pass, const CmdEncPush& pc,
                          uint64_t threads) const {
  const uint64_t groups = (threads + VBR_CE_WG - 1u) / VBR_CE_WG;
  if (groups == 0u) return;
  const uint32_t gx = uint32_t(std::min<uint64_t>(groups, 65535u));
  const uint32_t gy = uint32_t((groups + gx - 1u) / gx);
  Context::cmd_dispatch(cmd, pipes_[pass], &pc, gx, gy);
}

void CmdEncoder::record(VkCommandBuffer cmd, const CmdEncBuffers& b) const {
  if (b.n > max_n_) throw std::invalid_argument("CmdEncoder: n exceeds max_n");
  record(cmd, b, scan_.status_buffer());
}

void CmdEncoder::record(VkCommandBuffer cmd, const CmdEncBuffers& b, const Buffer& st) const {
  CmdEncPush pc{};
  pc.tokens_addr = b.tokens;
  pc.out_addr = b.out;
  pc.meta_addr = b.meta;
  pc.scratch_addr = b.scratch;
  pc.state_addr = b.state;
  pc.n = b.n;
  const uint64_t n1 = uint64_t(b.n) + 1u;
  auto arr = [&](uint32_t k) { return b.scratch + VkDeviceAddress(k) * n1 * 4u; };

  dispatch(cmd, VBR_CE_PASS_FLAGS, pc, n1);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, arr(VBR_CE_SCR_CR), arr(VBR_CE_SCR_CR), n1, st);
  Context::cmd_barrier(cmd);  // one GpuScan status buffer: scans must be serialized
  scan_.record(cmd, arr(VBR_CE_SCR_BR), arr(VBR_CE_SCR_BR), n1, st);
  Context::cmd_barrier(cmd);
  dispatch(cmd, VBR_CE_PASS_SCATTER, pc, b.n);
  Context::cmd_barrier(cmd);
  dispatch(cmd, VBR_CE_PASS_PUSHFLAGS, pc, n1);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, arr(VBR_CE_SCR_PR), arr(VBR_CE_SCR_PR), n1, st);
  Context::cmd_barrier(cmd);
  dispatch(cmd, VBR_CE_PASS_PUSHSCATTER, pc, b.n);
  Context::cmd_barrier(cmd);
  dispatch(cmd, VBR_CE_PASS_ENCODE, pc, n1);
}

void CmdEncoder::run(const CmdEncBuffers& b) {
  ctx_->submit_and_wait([&](VkCommandBuffer cmd) { record(cmd, b); });
}

}  // namespace vbr
