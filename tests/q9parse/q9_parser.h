// vbr::Q9Parser — host side of the q9 parallel lazy parser (q9_*.comp, design and buffer
// layouts in src/common/vbr_parse_abi.h). Built ahead of its milestone as the static lib
// vbr_q9parse in tests/q9parse.
//
// Usage per input of n bytes (n <= max_n), all inside one or more command buffers:
//   record_score(...)  once per candidate range [begin, end) until [0, n) is covered
//                      (lets the caller reuse one candidate buffer for several ranges);
//   record_parse(...)  lazy rule, pointer-doubling walk, scans, token + literal emission.
// The caller orders the candidate producers before record_score (Context::cmd_barrier);
// record_score / record_parse end with a barrier, so their outputs are ready afterwards.
#pragma once

#include "gpu_scan.h"
#include "vbr_shared.h"
#include "vbr_parse_abi.h"
#include "vk_context.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vbr {

struct Q9ScoreArgs {
  uint32_t n = 0;             // input length
  uint32_t begin = 0, end = 0;  // positions scored by this call
  uint32_t K = 4;             // candidates per position in `cands`
  uint32_t window = (1u << 22) - 16;  // max backward distance (MatchFindParams::window)
  VkDeviceAddress cands = 0;   // MatchCandidate[(end - begin) * K]
  VkDeviceAddress counts = 0;  // uint8[end - begin]
  VkDeviceAddress dcands = 0;  // MatchCandidate[n] (dictionary), 0 = no dictionary
};

struct Q9ParseArgs {
  uint32_t n = 0;
  uint32_t delta = VBR_Q9_LAZY_DELTA;
  VkDeviceAddress data = 0;    // n input bytes
  VkDeviceAddress tokens = 0;  // BrotliToken[q9_token_cap(n)], 16-byte aligned
  VkDeviceAddress lits = 0;    // uint8[max(n, 1)] LiteralBuf
  VkDeviceAddress counts = 0;  // Q9Counts (16-byte aligned)
};

class Q9Parser {
 public:
  Q9Parser(Context& ctx, uint32_t max_n);  // the Context must outlive the parser
  ~Q9Parser();
  Q9Parser(const Q9Parser&) = delete;
  Q9Parser& operator=(const Q9Parser&) = delete;

  uint32_t max_n() const { return max_n_; }
  // Node-doubling rounds of the walk: ceil(log2(tiles + 1)), tiles = ceil(n / VBR_Q9_TILE).
  static uint32_t walk_rounds(uint32_t n);

  void record_score(VkCommandBuffer cmd, const Q9ScoreArgs& a) const;
  void record_parse(VkCommandBuffer cmd, const Q9ParseArgs& a) const;

  // Non-zero if a scan of the last executed parse hit its look-back spin limit.
  uint32_t scan_error() { return scan_.last_error(); }
  // Look-back status of the parser's scans (error flag: uint32 at byte offset 4).
  const Buffer& scan_status() const { return scan_.status_buffer(); }

  // Diagnostics: (name, bytes) of every device buffer (sized by max_n).
  void memory_report(std::vector<std::pair<std::string, uint64_t>>& out, const std::string& prefix) const;

  // Per-position state after record_score / record_parse (diagnostics; device buffers).
  const Buffer& best_score() const { return best_score_; }
  const Buffer& best_len() const { return best_len_; }
  const Buffer& best_key() const { return best_key_; }
  const Buffer& take() const { return take_; }
  const Buffer& reached() const { return reached_; }

 private:
  void dispatch(VkCommandBuffer cmd, const Pipeline& p, const void* pc, uint64_t threads,
                uint32_t max_groups = 65535) const;

  Context* ctx_;
  uint32_t max_n_;
  GpuScan scan_;
  Pipeline score_, take_p_, tile0_, tile1_, link_, walk_, flags_, tokpos_, slot_, emit_, litcopy_;
  Buffer best_score_, best_len_, best_key_, take_, reached_, jump_a_, jump_b_, exit_, nodes_, rn_,
      slot_pos_, slot_len_, slot_key_, slot_li_, cnt_;
};

}  // namespace vbr
