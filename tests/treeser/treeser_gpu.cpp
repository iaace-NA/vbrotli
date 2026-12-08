// Host driver for tree_serialize.comp (see treeser_gpu.h).
#include "treeser_gpu.h"

#include "vbr_treeser_abi.h"

#include <algorithm>

namespace vbr {

TreeSerializerGpu::TreeSerializerGpu(Context& ctx) : ctx_(ctx) {
  pipe_ = ctx_.create_compute_pipeline(shader_path("tree_serialize.spv"), sizeof(TreeSerPush));
}

TreeSerializerGpu::~TreeSerializerGpu() { ctx_.destroy_pipeline(pipe_); }

void TreeSerializerGpu::record(VkCommandBuffer cmd, const Args& a) const {
  if (a.num_jobs == 0) return;
  TreeSerPush pc{};
  pc.lengths_addr = a.lengths;
  pc.jobs_addr = a.jobs;
  pc.entries_addr = a.entries;
  pc.results_addr = a.results;
  pc.num_jobs = a.num_jobs;
  constexpr uint32_t kMaxGroupsX = 65535;  // 2D grid; the shader linearises x + y * num_x
  const uint32_t gx = std::min(a.num_jobs, kMaxGroupsX);
  const uint32_t gy = (a.num_jobs + gx - 1) / gx;
  Context::cmd_dispatch(cmd, pipe_, &pc, gx, gy);
}

void TreeSerializerGpu::run(const Args& a) {
  ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
    record(cmd, a);
    Context::cmd_barrier(cmd);
  });
}

}  // namespace vbr
