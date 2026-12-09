// GPU block splitting + histogram clustering (PLAN.md §5 stage 4, Milestone 5).
//
// Input: one symbol stream (uint16, values < alphabet) — literals (A = 256), insert-and-copy
// codes (A = 704) or distance codes (A <= 520). Output: a tiling of [0, n) into blocks, a block
// type per block (<= 256 types, ids consecutive by first appearance), one histogram per type
// and the estimated total cost in bits.
//
// Algorithm (all on the GPU; kernels in src/shaders/compress/block_split_*.comp):
//  1. Micro-blocks of 512 symbols; per-micro-block histogram in shared memory + its cost H.
//  2. Adjacent merging, in rounds. Each round computes for every adjacent pair (p, p+1)
//       delta_p = H(B_p u B_p+1) - H(B_p) - H(B_p+1) - C_switch
//     (only pairs touching a block that changed in the previous round are recomputed) and
//     merges every pair with delta_p < 0 that is a strict local minimum of the key
//     (delta_p, p & 1, p) among its neighbours (p-1, p+1). Selected pairs never share a block;
//     the global best pair is always selected; the parity term lets runs of equal deltas
//     (identical micro-blocks) merge all even pairs at once. Rounds repeat until no pair is
//     selected.
//  3. Clustering of the resulting blocks' histograms into <= 256 types, greedy: repeatedly
//     merge the pair (i < j) with the smallest key (H(i u j) - H(i) - H(j), i, j).
//       - While more than 1024 clusters remain: hierarchical levels. Groups of 64 consecutive
//         clusters are clustered independently (one workgroup each) merging only negative
//         deltas; if a level shrinks the count by less than 25 %, the next level instead
//         forces every group down to <= 32 clusters.
//       - Final stage: one group with all (<= 1024) clusters; merges negative deltas, then
//         keeps merging the least-bad pair until <= 256 clusters remain.
//     Pair deltas are evaluated in parallel (one subgroup per pair); the selection loop runs
//     on one workgroup per group with incrementally maintained per-row best partners (one
//     dispatch pair "row update + select" per greedy step).
//     Host steps (Tier 2 round-trip reduction): a level records its whole bound of greedy
//     steps (S per group; a group is done within S, later ones are GPU-side no-ops) followed
//     by its compaction and, after the final level, stage 4, in one submission; the host reads
//     the group states and uses the compaction / stage-4 results only if every group is done
//     (otherwise the next step records more greedy steps, single-group levels of more than
//     512 clusters only). Histogram clustering (cluster()) records its start in the same
//     step, so <= 1024 histograms take ONE host round trip.
//  4. Adjacent blocks of the same cluster are coalesced into one block; type ids are assigned
//     in order of first appearance. If the resulting estimate exceeds the single-block
//     estimate H(whole stream), a single block of type 0 is emitted instead.
//
// Cost model (integer fixed point, 16 fractional bits, identical on GPU and CPU reference):
//  - log2: L(x) = round(log2(x) * 2^16) from a 4096-entry table for x < 4096, otherwise
//    table[x >> e] + e * 2^16 with e = msb(x) - 11 (12-bit truncated mantissa).
//  - H(hist) = libbrotli's BrotliPopulationCost: <= 4 used symbols use the exact simple-code
//    costs (12 / 20 + total / 28 + 2*sum - max / 37 + 3*h23 + 2*(h0+h1) - max(h23, h0) bits);
//    otherwise the Shannon data cost sum c * (L(total) - L(c)) plus a tree-header estimate:
//    code-length symbols (depth = round(-log2 p) clamped to 15), zero runs coded with
//    repeat code 17 (3 extra bits each, trailing zeros free), 18 + 2 * max_depth bits, and
//    the entropy of the code-length-code histogram (at least 1 bit per code length).
//  - C_switch (estimated bits of one block-switch command) = libbrotli's tuned constants:
//    28.1 bits for literals (A <= 256), 13.5 for insert-and-copy (A >= 704), 14.6 for distances.
//  - Total estimate = sum over types H(type histogram) + (blocks - 1) * C_switch. The block
//    type/count prefix-code headers and context maps are not included.
//
// Kernels (all workgroups of 256, buffers by device address through one BsDesc, see
// src/common/vbr_blocksplit_abi.h):
//   block_split_hist      micro-block histograms + costs, initial block list
//   block_split_pairs     adjacent pair deltas (indirect dispatch)     } one round; rounds are
//   block_split_select    local-minimum selection + list compaction   } recorded in batches and
//   block_split_merge     hist[left] += hist[right] (indirect)        } become no-ops once converged
//   block_split_labels    cluster init / root resolution per block
//   block_split_cpairs    all pair deltas of a cluster group, or the refreshed row of a merge
//   block_split_cselect   greedy step per cluster group (row bests, argmin, merge)
//   block_split_ccompact  compaction of surviving clusters between levels
//   block_split_final     runs (coalesced blocks), type ranks + histograms + estimate, emission
//
// DP splitter (BlockSplitOptions::dp_passes_pre > 0; M7 Phase B, closes most of the gap to
// libbrotli's q10 / q11 splitter, whose blocks are not aligned to 512-symbol micro-blocks):
//  1. nh = min(n / P + 1, dp_max_codes) entropy codes (P = 544 literals / 530 commands / 544
//     distances) from libbrotli's InitialEntropyCodes + RefineEntropyCodes samples (stride 70 /
//     40 / 40, same pseudo-random positions).
//  2. DP passes: per-symbol bit costs of the codes (L(total) - L(count), L(total) + 2 bits for an
//     unused symbol) and libbrotli's FindBlocks DP (switch cost C_switch, cheaper in the first
//     2000 symbols) with its approximate traceback, in independent chunks of 1024 symbols with
//     512 symbols of warm-up on both sides; the labels rebuild the codes.
//  3. After dp_passes_pre passes the codes are merged greedily (negative PopulationCost deltas),
//     then dp_passes_post more passes.
//  4. Runs of equal labels -> blocks, types by first appearance, the same estimate and
//     single-block fallback as stage 4.
// Kernels block_split_dpinit (sampling, cost tables), block_split_dp (one pass, one workgroup
// per chunk; wave32 where available), block_split_dpclust, block_split_dpfinal (tiled: run
// counts, scan, run starts, types + estimate, lengths); all recorded in one submission, so a
// job finishes in one lock-step step (two if its block list outgrows the first readback).
//
// PopulationCost is evaluated by one subgroup with only subgroup arithmetic/ballot operations
// (src/shaders/common/blocksplit_cost.glsl): any subgroup size up to 128 gives identical
// results (tested: 8 on llvmpipe, 32 and 64 on RDNA4).
#pragma once

#include "vk_context.h"

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vbr {

struct BlockSplitOptions {
  uint32_t alphabet_size = 256;  // 1..768
  int64_t switch_cost_q16 = -1;  // < 0: default_switch_cost_q16(alphabet_size)
  // DP splitter (libbrotli's SplitByteVector recipe, see "DP splitter" below) instead of the
  // micro-block splitter: dp_passes_pre > 0 DP passes from up to dp_max_codes (2..32) sampled
  // entropy codes, a greedy merge of the codes, then dp_passes_post (>= 1) more passes. Streams
  // too short for two codes (n < 2 * symbols-per-code) use the micro-block splitter.
  uint32_t dp_passes_pre = 0;
  uint32_t dp_passes_post = 1;
  uint32_t dp_max_codes = 32;
};

struct BlockSplitStats {
  uint32_t micro_blocks = 0;
  uint32_t merge_rounds = 0;          // adjacent-merge rounds that merged something
  uint32_t blocks_after_merge = 0;    // blocks entering clustering
  uint32_t cluster_levels = 0;        // hierarchical levels (excluding the final stage)
  uint32_t clusters_before_final = 0;
  uint32_t submits = 0;
  double gpu_ms = 0.0;                // wall time of all submits + state readbacks
  double merge_ms = 0.0;              // stages 1-2 (histograms + adjacent merge rounds)
  double cluster_ms = 0.0;            // stage 3
  double final_ms = 0.0;              // stage 4 + result download
};

struct BlockSplitResult {
  uint32_t alphabet_size = 0;
  std::vector<uint32_t> block_start;  // tiles [0, n), increasing
  std::vector<uint32_t> block_len;
  std::vector<uint32_t> block_type;   // < num_types, first appearances in increasing order
  uint32_t num_types = 0;
  std::vector<uint32_t> type_hist;    // num_types * alphabet_size
  int64_t total_bits_q16 = 0;         // estimate of the emitted split
  int64_t single_block_bits_q16 = 0;  // H(whole stream)
  int64_t types_bits_q16 = 0;         // sum of H(type) before the single-block fallback
  bool fell_back_to_single = false;
  BlockSplitStats stats;
};

constexpr uint32_t kBlockSplitMaxSymbols = 1u << 28;

// Result of BlockSplitter::cluster (stage 3 + 4 only, on given histograms).
struct HistClusterResult {
  uint32_t num_clusters = 0;           // <= 256, ids by first appearance in input order
  std::vector<uint32_t> cluster_of;    // per input histogram
  std::vector<uint32_t> cluster_hist;  // num_clusters * alphabet_size
  int64_t bits_q16 = 0;                // sum of the clusters' PopulationCost
  BlockSplitStats stats;
};

// libbrotli's block switch cost constants in Q16 (see header comment).
int64_t default_switch_cost_q16(uint32_t alphabet_size);
// The Q16 log2 table both the GPU and the CPU references use (VBR_BS_LOG_TABLE_SIZE entries).
const std::vector<uint32_t>& block_split_log2_table();

class BlockSplitter;

// One block-split or histogram-clustering run as a resumable state machine (the batched driver
// behind BlockSplitter::run / cluster). Several jobs (e.g. literals / commands / distances of W
// streams) advance in lock step: per step, every unfinished job records its next commands
// (record_step, capturable with Context::begin_capture so independent jobs need no barriers
// between them) into ONE submission, the caller records Context::cmd_host_read_barrier, submits
// and waits, then calls finish_step() on each of them (reads the job's mapped readback buffer;
// no further transfers). The command sequence of a job is identical to the single-job run, so
// results are identical. Each job owns its scratch (grow-only) and host buffers.
class BlockSplitJob {
 public:
  explicit BlockSplitJob(BlockSplitter& splitter);
  ~BlockSplitJob();
  BlockSplitJob(const BlockSplitJob&) = delete;
  BlockSplitJob& operator=(const BlockSplitJob&) = delete;

  // Starts a split of n uint16 symbols at device address `symbols` (n == 0: done at once).
  // want_type_hist = false skips the per-type histograms (BlockSplitResult::type_hist empty).
  void start_split(VkDeviceAddress symbols, uint32_t n, const BlockSplitOptions& opts,
                   bool want_type_hist = true);
  // Starts BlockSplitter::cluster on hists[index[i] * alphabet_size ...] (hists must stay
  // valid until done()).
  void start_cluster(const Buffer& hists, std::span<const uint32_t> index, uint32_t alphabet_size,
                     bool want_type_hist = true);
  bool done() const;
  // Records the next step (requires !done()); ends with copies into the job's host readback.
  void record_step(VkCommandBuffer cmd);
  // Consumes the readback of the executed step; throws std::runtime_error on non-convergence.
  void finish_step();
  const BlockSplitResult& result() const;     // split result (valid once done())
  HistClusterResult cluster_result() const;   // cluster result (start_cluster, once done())
  void memory_report(std::vector<std::pair<std::string, uint64_t>>& out, const std::string& prefix) const;

 private:
  friend class BlockSplitter;
  struct Impl;
  Impl* impl_;
};

class BlockSplitter {
 public:
  // required_subgroup_size != 0 pins the subgroup size of every kernel (must lie within the
  // device's [min_subgroup_size, max_subgroup_size]); results are identical for any size.
  explicit BlockSplitter(Context& ctx, uint32_t required_subgroup_size = 0);
  ~BlockSplitter();
  BlockSplitter(const BlockSplitter&) = delete;
  BlockSplitter& operator=(const BlockSplitter&) = delete;

  // `symbols` holds n uint16 symbols on the device (device address used directly).
  BlockSplitResult run(const Buffer& symbols, uint32_t n, const BlockSplitOptions& opts);
  // Convenience: uploads the symbols first (upload time excluded from stats.gpu_ms).
  BlockSplitResult run(std::span<const uint16_t> symbols, const BlockSplitOptions& opts);

  // Histogram clustering only (stages 3 + 4 with C_switch = 0): clusters the histograms
  // hists[index[i] * alphabet_size ...] (uint32 counts, device buffer) into <= 256 clusters
  // exactly as stage 3 clusters blocks (greedy PopulationCost merging, forced down to 256),
  // falling back to one cluster when that is cheaper than the clustering. Used for literal
  // context-map clustering (vbr::Compressor).
  HistClusterResult cluster(const Buffer& hists, std::span<const uint32_t> index,
                            uint32_t alphabet_size);

  // Diagnostics: (name, bytes) of every device buffer (grow-only scratch: largest run so far).
  void memory_report(std::vector<std::pair<std::string, uint64_t>>& out, const std::string& prefix) const;

 private:
  friend class BlockSplitJob;
  struct Impl;
  Impl* impl_;
};

}  // namespace vbr
