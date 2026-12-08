// GPU timestamp helper for the tests in tests/materialize (header-only).
#pragma once

#include "vk_context.h"

#include <cstdint>

namespace vbr::test {

class GpuTimer {
 public:
  explicit GpuTimer(Context& ctx, uint32_t count = 2) : dev_(ctx.device()), count_(count) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
    period_ns_ = props.limits.timestampPeriod;
    VkQueryPoolCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = count;
    if (vkCreateQueryPool(dev_, &ci, nullptr, &pool_) != VK_SUCCESS) {
      throw VulkanError(VK_ERROR_INITIALIZATION_FAILED, "vkCreateQueryPool");
    }
  }
  ~GpuTimer() { vkDestroyQueryPool(dev_, pool_, nullptr); }
  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  VkQueryPool pool() const { return pool_; }
  void reset(VkCommandBuffer cmd) const { vkCmdResetQueryPool(cmd, pool_, 0, count_); }
  void stamp(VkCommandBuffer cmd, uint32_t i) const {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool_, i);
  }
  // Two-stamp convenience: begin() resets the pool and writes stamp 0.
  void begin(VkCommandBuffer cmd) const {
    reset(cmd);
    stamp(cmd, 0);
  }
  void end(VkCommandBuffer cmd) const { stamp(cmd, 1); }
  // Milliseconds between stamps a and b of the last executed submission.
  double ms(uint32_t a = 0, uint32_t b = 1) const {
    uint64_t ta = 0, tb = 0;
    vkGetQueryPoolResults(dev_, pool_, a, 1, sizeof(ta), &ta, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    vkGetQueryPoolResults(dev_, pool_, b, 1, sizeof(tb), &tb, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    return double(tb - ta) * double(period_ns_) * 1e-6;
  }

 private:
  VkDevice dev_ = VK_NULL_HANDLE;
  uint32_t count_ = 2;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  float period_ns_ = 1.0f;
};

}  // namespace vbr::test
