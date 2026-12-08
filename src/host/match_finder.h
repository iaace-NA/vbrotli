// GPU match finder, PLAN.md §5 stage 1 (radix-sorted 4-byte bucket index), and the reusable
// GPU LSD radix sort it is built on.
//
// Pipeline for n input bytes (all buffers passed as device addresses, no descriptor sets):
//   match_keys.comp     keys[i] = LE32(data + i), vals[i] = i
//   RadixSortGpu        4 stable 8-bit LSD passes (radix_hist / radix_scan / radix_scatter);
//                       within one key positions stay increasing
//   match_find_gather.comp  ext[s] = bytes vals[s] + 4 .. + 11 into the free ping-pong buffers
//   match_find.comp     one thread per sorted entry: the up to R preceding same-key entries are
//                       the R most recent earlier occurrences; keeps up to K Pareto-optimal
//                       (len, dist) candidates per position
//   match_find_count.comp  per-position count bytes from the candidate array (position order)
//
// Push-constant mirrors below must match the shaders' push blocks byte for byte.
#pragma once

#include "vk_context.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace vbr {

// --- push-constant mirrors -----------------------------------------------------------------

struct RadixHistPush {  // radix_hist.comp
  uint64_t keys;
  uint64_t hist;
  uint32_t n;
  uint32_t shift;
  uint32_t tiles;
  uint32_t pad;
};
static_assert(sizeof(RadixHistPush) == 32);

struct RadixScanPush {  // radix_scan.comp
  uint64_t hist;
  uint64_t totals;
  uint32_t tiles;
  uint32_t pad;
};
static_assert(sizeof(RadixScanPush) == 24);

struct RadixScatterPush {  // radix_scatter.comp
  uint64_t keys_in;
  uint64_t vals_in;
  uint64_t keys_out;
  uint64_t vals_out;
  uint64_t hist;
  uint64_t totals;
  uint32_t n;
  uint32_t shift;
  uint32_t tiles;
  uint32_t pad;
};
static_assert(sizeof(RadixScatterPush) == 64);

struct MatchKeysPush {  // match_keys.comp
  uint64_t data;
  uint64_t keys;
  uint64_t vals;
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(MatchKeysPush) == 32);

struct MatchFindPush {  // match_find.comp
  uint64_t keys;
  uint64_t vals;
  uint64_t data;
  uint64_t out_cands;
  uint64_t ext;      // uvec2[n]: bytes i+4..i+11 per sorted entry (match_find_gather.comp)
  uint64_t cover;    // uint32[end - begin] coverage distances (match_find.comp) or 0
  uint32_t n;
  uint32_t window;
  uint32_t max_len;
  uint32_t R;
  uint32_t K;
  uint32_t min_len;
  uint32_t begin;  // positions [begin, end) produce output
  uint32_t end;
  uint32_t s_begin;  // sorted index entries [s_begin, s_end) are visited
  uint32_t s_end;
};
static_assert(sizeof(MatchFindPush) == 88);

struct MatchCountPush {  // match_find_count.comp
  uint64_t cands;
  uint64_t counts;
  uint32_t m;
  uint32_t K;
};
static_assert(sizeof(MatchCountPush) == 24);

struct MatchGatherPush {  // match_find_gather.comp
  uint64_t vals;
  uint64_t data;
  uint64_t ext;
  uint64_t keys;
  uint64_t heavy;
  uint32_t n;
  uint32_t pad;
};
static_assert(sizeof(MatchGatherPush) == 48);

// --- reusable GPU LSD radix sort -------------------------------------------------------------

// Stable LSD radix sort of (uint32 key, uint32 value) pairs held in SoA device buffers,
// 8 bits per pass, n up to 2^28. Deterministic: equal keys keep their input order.
struct RadixSortArgs {
  uint64_t keys_a = 0;   // in: keys; out: sorted keys when record() returns true
  uint64_t vals_a = 0;
  uint64_t keys_b = 0;   // ping-pong buffers (n uint32 each)
  uint64_t vals_b = 0;
  uint64_t scratch = 0;  // RadixSortGpu::scratch_bytes(n) bytes
  uint32_t n = 0;
  uint32_t key_bits = 32;  // sort by key bits [0, key_bits); rounded up to a multiple of 8
};

class RadixSortGpu {
 public:
  static constexpr uint32_t kTile = 4096;      // radix_common.glsl VBR_RADIX_TILE
  static constexpr uint32_t kGridX = 32768;    // radix_common.glsl VBR_RADIX_GRID_X
  static constexpr uint32_t kMaxN = 1u << 28;

  static uint32_t tiles(uint32_t n) { return (n + kTile - 1) / kTile; }
  // hist[256 * tiles] + totals[256] (uint32).
  static VkDeviceSize scratch_bytes(uint32_t n) {
    return (VkDeviceSize(256) * tiles(n) + 256) * sizeof(uint32_t);
  }
  static uint32_t passes(uint32_t key_bits) { return (key_bits + 7) / 8; }

  // Creates the three pipelines. The Context must outlive the sorter. required_subgroup_size != 0
  // pins the subgroup size (must be a power of two in [min, max] subgroup size; for tests).
  explicit RadixSortGpu(Context& ctx, uint32_t required_subgroup_size = 0);
  ~RadixSortGpu();
  RadixSortGpu(const RadixSortGpu&) = delete;
  RadixSortGpu& operator=(const RadixSortGpu&) = delete;

  // Records all passes (with barriers between and after them) into cmd. Returns true if the
  // sorted pairs end in the A buffers (even number of passes), false if in B. n <= 1 or
  // key_bits == 0 records nothing and returns true. Throws std::invalid_argument if n > kMaxN.
  bool record(VkCommandBuffer cmd, const RadixSortArgs& args) const;

  // Convenience: submit_and_wait(record(...)).
  bool sort(const RadixSortArgs& args);

 private:
  Context* ctx_;
  Pipeline hist_;
  Pipeline scan_;
  Pipeline scatter_;
};

// --- match finder ----------------------------------------------------------------------------

struct MatchFindParams {
  uint32_t window = (1u << 22) - 16;  // max backward distance: (1 << lgwin) - 16
  uint32_t max_len = 65535;           // length cap, <= 65535 (16-bit length field)
  uint32_t R = 16;                    // neighbors examined per position
  uint32_t K = 4;                     // candidates kept per position, 1..8
  uint32_t min_len = 4;               // shortest candidate kept, >= 1
};

// Stage-1 match finder. Owns the sort scratch (keys/vals ping-pong + histogram), grown on demand.
//
// The index (keys + sort) always covers all n positions; candidates can be produced for the whole
// input at once or for position ranges [begin, end) into separate output buffers (needed when
// n * K * 8 bytes exceeds the device's maxBufferSize, e.g. 64 MiB with K = 8, and for meta-block
// windows).
// Caller-owned index workspace (MatchFinder::workspace_at): 4 uint32 arrays of capacity
// entries (the radix-sort ping-pong pairs, then the sorted index + its 8-byte extension, a
// uvec2 array spanning the free pair, which therefore must be contiguous as workspace_at lays it
// out) and the sort scratch. One per independent stream, so several indexes can be built / queried in the same
// command buffer with no barrier between them. Dead after the last record_candidates of an index
// (callers may reuse the memory for something else until the next record_index).
struct MatchFinderWorkspace {
  uint64_t keys_a = 0, vals_a = 0, keys_b = 0, vals_b = 0, scratch = 0;
  uint32_t capacity = 0;
  bool sorted_in_a = true;  // set by record_index
  uint64_t sorted_keys() const { return sorted_in_a ? keys_a : keys_b; }
  uint64_t sorted_vals() const { return sorted_in_a ? vals_a : vals_b; }
  uint64_t ext() const { return sorted_in_a ? keys_b : keys_a; }  // uvec2[capacity]
  // After record_index (until the next one; the sort scratch is dead then): uint32
  // heavy[heavy_tiles(n)], per 256 sorted entries the number that probably repeat >= 256 bytes
  // of their nearest older occurrence (match_find_gather.comp; a scheduling hint for the
  // candidate pass, whose cost such entries dominate).
  uint64_t heavy() const { return scratch; }
  static constexpr uint32_t kHeavyTile = 256;
  static uint32_t heavy_tiles(uint32_t n) { return (n + kHeavyTile - 1) / kHeavyTile; }
};

class MatchFinder {
 public:
  // Bytes of a workspace for inputs of up to n bytes (each part 256-byte aligned).
  static VkDeviceSize workspace_bytes(uint32_t n);
  // The workspace laid out at device address base (>= workspace_bytes(n) bytes, 256-aligned).
  static MatchFinderWorkspace workspace_at(uint64_t base, uint32_t n);
  // record_index / record_candidates on a caller-owned workspace (the finder's own buffers are
  // not touched; reserve() is not needed).
  void record_index(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                    MatchFinderWorkspace& ws) const;
  void record_candidates(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                         const MatchFindParams& params, uint32_t begin, uint32_t end,
                         uint64_t out_addr, uint64_t counts_addr,
                         const MatchFinderWorkspace& ws, uint64_t cover_addr = 0) const;
  // Candidates of the SORTED index entries [s_begin, s_end) (one thread each, no idle threads;
  // ranges of the sorted index are as independent as position ranges): every entry whose
  // position i is in [begin, end) writes its K slots at out_addr + (i - begin) * K. Splitting
  // [0, n) into sorted ranges therefore fills the candidates of [begin, end) exactly once,
  // identical to record_candidates(begin, end). Records no counts (record_counts after the
  // last range). cover_addr != 0 (4-byte aligned): also writes uint32 cover[i - begin], the
  // distance up to which every earlier occurrence of the position's 4-byte key was examined
  // (0xFFFFFFFF = all inside the window; see match_find.comp), for the long-match pass. Ends with
  // a barrier.
  void record_candidates_sorted(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                                const MatchFindParams& params, uint32_t begin, uint32_t end,
                                uint32_t s_begin, uint32_t s_end, uint64_t out_addr,
                                const MatchFinderWorkspace& ws, uint64_t cover_addr = 0) const;
  // Per-position count bytes of m positions' candidates (K per position) at cands_addr. Ends
  // with a barrier.
  void record_counts(VkCommandBuffer cmd, uint64_t cands_addr, uint64_t counts_addr, uint32_t m,
                     uint32_t K) const;

  static constexpr uint32_t kGridX = 32768;  // workgroups per dispatch row (2-D grids)

  explicit MatchFinder(Context& ctx);  // the Context must outlive the finder
  ~MatchFinder();
  MatchFinder(const MatchFinder&) = delete;
  MatchFinder& operator=(const MatchFinder&) = delete;

  // Allocates scratch for inputs of up to n bytes (find() calls it as needed; call it ahead of
  // time to keep allocation out of a timed region).
  void reserve(uint32_t n);

  // Records the index of the n bytes at data_addr into cmd: keys, radix sort, ext gather (ends
  // with a barrier). Replaces any earlier index (the scratch buffers are reused).
  //   data_addr: 8-byte aligned, n bytes followed by >= 8 zero bytes
  // reserve(n) must have been called. Throws std::invalid_argument on n > 2^28 / misalignment.
  void record_index(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n);

  // Records candidate collection for positions [begin, end) (ends with a barrier); needs the
  // index of the same data_addr / n recorded earlier (in this or an earlier submission).
  //   out_addr:    MatchCandidate[(end - begin) * K], 8-byte aligned, every slot written
  //                (16-byte alignment + even K enables 16-byte stores)
  //   counts_addr: uint8_t[end - begin], every entry written
  void record_candidates(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n,
                         const MatchFindParams& params, uint32_t begin, uint32_t end,
                         uint64_t out_addr, uint64_t counts_addr);

  // record_index + record_candidates for all n positions.
  void record(VkCommandBuffer cmd, uint64_t data_addr, uint32_t n, const MatchFindParams& params,
              uint64_t out_addr, uint64_t counts_addr);

  // Convenience: reserve(n) + submit_and_wait(record(...)).
  void find(uint64_t data_addr, uint32_t n, const MatchFindParams& params, uint64_t out_addr,
            uint64_t counts_addr);

  const RadixSortGpu& sorter() const { return sorter_; }
  // The finder's own workspace (valid after reserve(); reflects the last record_index), for the
  // workspace overloads above.
  MatchFinderWorkspace own_workspace() const { return own_ws(); }

  // Diagnostics: (name, bytes) of every device buffer the finder holds (reserve(n) sizing).
  void memory_report(std::vector<std::pair<std::string, uint64_t>>& out, const std::string& prefix) const;

 private:
  void release();

  Context* ctx_;
  RadixSortGpu sorter_;
  Pipeline keys_;
  Pipeline gather_;
  Pipeline find_;
  Pipeline count_;
  MatchFinderWorkspace own_ws() const;

  uint32_t capacity_ = 0;
  bool sorted_in_a_ = true;
  Buffer arena_;  // workspace_at(arena_.address, capacity_)
};

}  // namespace vbr
