// GPU static-dictionary matcher (PLAN.md §5 stage 2): owns the device-side tables and the
// dict_match.comp pipeline. Output encoding: see vbr_dictmatch_abi.h.
#pragma once

#include "dict_hash.h"
#include "rfc7932_tables.h"
#include "vk_context.h"

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vbr {

class DictMatcher {
 public:
  // Builds the hash tables on the CPU (~0.5 s), uploads them plus the raw dictionary into
  // DEVICE_LOCAL buffers, and creates the pipeline from dict_match.spv.
  DictMatcher(Context& ctx, const StaticTables& tables);
  ~DictMatcher();
  DictMatcher(const DictMatcher&) = delete;
  DictMatcher& operator=(const DictMatcher&) = delete;

  // Records the dispatches computing out[i] (MatchCandidate) for every i in [0, n) of the n
  // input bytes at data_addr. Writes exactly n candidates; reads exactly n input bytes.
  // Followed by nothing: the caller records its own barrier before consuming `out`.
  void record(VkCommandBuffer cmd, VkDeviceAddress data_addr, uint32_t n,
              VkDeviceAddress out_addr) const;

  // Convenience: uploads `data`, runs, waits, downloads. Allocates temporary buffers.
  std::vector<MatchCandidate> run(std::span<const uint8_t> data);

  const DictHashTables& tables() const { return ht_; }
  // Subgroup size the pipeline runs with.
  uint32_t subgroup_size() const { return subgroup_size_; }
  // Bytes of device memory held by the matcher's tables.
  VkDeviceSize device_bytes() const;
  // Diagnostics: (name, bytes) per table buffer.
  void memory_report(std::vector<std::pair<std::string, uint64_t>>& out, const std::string& prefix) const;

 private:
  Context& ctx_;
  DictHashTables ht_;
  Buffer dict_, meta_, slots_, terms_;
  Pipeline pipe_;
  uint32_t subgroup_size_ = 0;
};

}  // namespace vbr
