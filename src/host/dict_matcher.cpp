#include "dict_matcher.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace vbr {

DictMatcher::DictMatcher(Context& ctx, const StaticTables& tables)
    : ctx_(ctx), ht_(build_dict_hash(tables)) {
  auto put = [&ctx](Buffer& b, const void* src, VkDeviceSize bytes) {
    b = ctx.create_device_buffer(bytes);
    ctx.upload(b, src, bytes);
  };
  put(dict_, tables.dict.data(), tables.dict.size());
  put(meta_, &ht_.meta, sizeof(ht_.meta));
  put(slots_, ht_.slots.data(), ht_.slots.size() * sizeof(DictHashSlot));
  put(terms_, ht_.terms.data(), ht_.terms.size() * sizeof(uint32_t));
  // The walk is divergent (per-position trie depth / terminal counts): prefer the narrowest
  // supported subgroup >= 32 (wave32 on AMD RDNA). The kernel is subgroup-size agnostic.
  const DeviceInfo& di = ctx.info();
  uint32_t sg = 0;
  if (di.min_subgroup_size != 0 && di.min_subgroup_size < di.max_subgroup_size) {
    sg = std::max<uint32_t>(di.min_subgroup_size, 32u);
    if (sg > di.max_subgroup_size) sg = 0;
  }
  pipe_ = ctx.create_compute_pipeline(shader_path("dict_match.spv"), sizeof(DictMatchPush), {},
                                      sg);
  subgroup_size_ = sg != 0 ? sg : di.subgroup_size;
}

DictMatcher::~DictMatcher() {
  ctx_.destroy_pipeline(pipe_);
  ctx_.destroy_buffer(dict_);
  ctx_.destroy_buffer(meta_);
  ctx_.destroy_buffer(slots_);
  ctx_.destroy_buffer(terms_);
}

VkDeviceSize DictMatcher::device_bytes() const {
  return dict_.size + meta_.size + slots_.size + terms_.size;
}

void DictMatcher::memory_report(std::vector<std::pair<std::string, uint64_t>>& out,
                                const std::string& prefix) const {
  out.emplace_back(prefix + "dict", dict_.size);
  out.emplace_back(prefix + "meta", meta_.size);
  out.emplace_back(prefix + "slots", slots_.size);
  out.emplace_back(prefix + "terms", terms_.size);
}

void DictMatcher::record(VkCommandBuffer cmd, VkDeviceAddress data_addr, uint32_t n,
                         VkDeviceAddress out_addr) const {
  DictMatchPush pc{};
  pc.data_addr = data_addr;
  pc.out_addr = out_addr;
  pc.dict_addr = dict_.address;
  pc.meta_addr = meta_.address;
  pc.slots_addr = slots_.address;
  pc.terms_addr = terms_.address;
  pc.n = n;
  constexpr uint64_t kChunk = uint64_t(VBR_DM_MAX_DISPATCH_GROUPS) * VBR_DM_WG;
  for (uint64_t base = 0; base < n; base += kChunk) {
    const uint64_t cnt = std::min<uint64_t>(kChunk, n - base);
    pc.base = uint32_t(base);
    Context::cmd_dispatch(cmd, pipe_, &pc, uint32_t((cnt + VBR_DM_WG - 1) / VBR_DM_WG));
  }
}

std::vector<MatchCandidate> DictMatcher::run(std::span<const uint8_t> data) {
  if (data.size() > UINT32_MAX) throw std::runtime_error("DictMatcher::run: input > 4 GiB");
  std::vector<MatchCandidate> out(data.size());
  if (data.empty()) return out;
  Buffer in = ctx_.create_device_buffer(data.size());
  Buffer ob = ctx_.create_device_buffer(data.size() * sizeof(MatchCandidate));
  ctx_.upload(in, data.data(), data.size());
  ctx_.submit_and_wait([&](VkCommandBuffer cmd) {
    record(cmd, in.address, uint32_t(data.size()), ob.address);
    Context::cmd_barrier(cmd);
  });
  ctx_.download(ob, out.data(), out.size() * sizeof(MatchCandidate));
  ctx_.destroy_buffer(in);
  ctx_.destroy_buffer(ob);
  return out;
}

}  // namespace vbr
