// vbr::Tier2Decoder — Milestone 2 "Tier 2" decoupled GPU decoder (PLAN.md §4):
//   Pass 1  parse_tokens.comp: one subgroup per stream parses the bitstream into BrotliToken[] +
//           LiteralBuf (no back-reference bytes are written; literal context bytes after copies
//           are resolved by chasing the token chain, see the shader header);
//   Pass 2  vbr::Materializer: parallel scan + literal / dictionary / LZ77 expansion over all
//           GPU compute units.
//
// A decode() call splits its inputs into batches of at most Options::batch_out_bytes of output
// regions (a stream larger than that forms its own batch). Per batch:
//   - every stream gets a token region (out_capacity + region / 65535 + 2 tokens, zeroed), a
//     LiteralBuf region (out_capacity bytes), a 32-byte block index + chase memo
//     (out_capacity / 32 + 1 uvec2, zeroed) and an output region of
//     region = round_up(out_capacity, 4096) bytes (the materializer tile);
//   - Pass 1 runs as persistent workers with the resumable-dispatch protocol of
//     vbr_decode_abi.h (each dispatch is its own submission with a bounded work budget, so a
//     long stream never trips the amdgpu compute-ring timeout); each stream ends with filler
//     literal-only tokens up to its region size;
//   - Pass 2 materializes the whole batch as ONE concatenated token stream (tokens carry global
//     LiteralBuf offsets; the materializer's scan computes global out_offsets; tile-aligned
//     regions keep the zero-length padding tokens of a stream out of every other tile).
//   If the batch is predicted to finish Pass 1 within one dispatch, Pass 1 and Pass 2 are recorded
//   in ONE command buffer (one submission); otherwise Pass 1 runs dispatch by dispatch and Pass 2
//   follows in its own submission once every stream is finished.
// Results: the same DecodeResult as the M1 BatchDecoder / CPU refdec for every stream, and its
// out_size bytes. Throws std::runtime_error / VulkanError on failures and if the materializer
// reports an error for a batch (that would be a bug: the token streams are valid by construction).
#pragma once

#include "batch_decoder.h"  // BatchInput
#include "materializer.h"
#include "vbr_decode_abi.h"
#include "vbr_shared.h"
#include "vk_context.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace vbr {

struct Tier2Output {
  DecodeResult result;
  std::vector<uint8_t> bytes;  // bytes.size() == result.out_size
  uint32_t tokens = 0;         // real tokens emitted by Pass 1 (without filler)
  uint32_t literals = 0;
  uint32_t chases = 0;         // p1/p2 chases
  uint32_t chase_steps = 0;
  uint32_t max_chase_steps = 0;
};

struct Tier2Stats {
  double upload_ms = 0.0;
  double wall_ms = 0.0;       // all submissions (host clock)
  double download_ms = 0.0;
  double pass1_ms = 0.0;      // GPU timestamps: sum over the Pass 1 dispatches
  double pass2_ms = 0.0;      // GPU timestamps: the materializer runs that produced the output
  double max_dispatch_ms = 0.0;  // longest single submission (host clock)
  uint32_t worker_count = 0;  // of the last batch
  uint32_t batches = 0;
  uint32_t dispatches = 0;    // Pass 1 dispatches (all batches)
  uint32_t submissions = 0;
  uint64_t in_bytes = 0;
  uint64_t out_bytes = 0;     // sum of result.out_size
  uint64_t tokens = 0;        // real tokens
  uint64_t token_slots = 0;   // tokens scanned by Pass 2 (incl. filler / zero padding)
  uint64_t region_bytes = 0;  // bytes materialized by Pass 2 (incl. filler)
};

class Tier2Decoder {
 public:
  struct Options {
    std::string spirv;              // default shader_path("parse_tokens.spv")
    uint32_t subgroup_size = 0;     // 0 = device default (see BatchDecoder)
    uint32_t max_workers = 0;       // 0 = auto
    uint32_t budget = 0;            // Pass 1 work units per worker per dispatch (0 = default)
    // Output-region bytes per batch. Device memory per batch ~ 21 bytes per region byte (tokens
    // 16, LiteralBuf 1, out 1, block index 0.25, materializer scratch ~4) + worker scratch.
    // 0 = auto: 128 MiB without a memory cap, otherwise clamp(round_down_pow2(cap / 64), 16 MiB,
    // 128 MiB) from Context::memory_budget_bytes().
    uint64_t batch_out_bytes = 0;
  };
  static constexpr uint32_t kDefaultBudget = BatchDecoder::kDefaultBudget;

  Tier2Decoder(Context& ctx, const DecodeTables& tables, const Options& opts);
  Tier2Decoder(Context& ctx, const DecodeTables& tables) : Tier2Decoder(ctx, tables, Options{}) {}
  ~Tier2Decoder();
  Tier2Decoder(const Tier2Decoder&) = delete;
  Tier2Decoder& operator=(const Tier2Decoder&) = delete;

  std::vector<Tier2Output> decode(std::span<const BatchInput> inputs, Tier2Stats* stats = nullptr);

  // Benchmark helper: re-runs Pass 2 alone on the token stream of the most recent batch, sized
  // exactly to the tokens Pass 1 emitted (only valid if that batch held exactly ONE stream; the
  // padding tokens are then excluded). Returns the median GPU ms of `iters` runs and the bytes
  // materialized (the stream's output region) in *bytes; throws if the last batch had != 1 stream.
  double bench_pass2(uint32_t iters, uint64_t* bytes);

  // Diagnostics: the first `count` tokens of the most recent batch's token buffer (for a
  // one-stream batch: that stream's tokens, out_offset as computed by Pass 2).
  std::vector<BrotliToken> last_tokens(uint64_t count);

 private:
  struct Batch;
  void run_batch(std::span<const BatchInput> inputs, size_t begin, size_t end,
                 std::vector<Tier2Output>& out, Tier2Stats& st);
  void ensure_materializer(uint64_t tokens, uint64_t out_size);
  uint32_t auto_worker_count() const;

  Context* ctx_;
  DecodeTables tables_;
  Options opts_;
  uint32_t budget_;
  uint32_t scratch_worker_cap_ = 1;
  Pipeline pipeline_{};
  std::unique_ptr<Materializer> mat_;
  uint64_t mat_tokens_ = 0, mat_out_ = 0;
  VkQueryPool ts_pool_ = VK_NULL_HANDLE;  // 4 stamps: Pass 1 begin / end, Pass 2 begin / end
  float ts_period_ns_ = 1.0f;

  Buffer tables_buf_, input_buf_, out_buf_, tok_buf_, blk_buf_, lit_buf_, results_buf_,
      scratch_buf_;
  Buffer jobs_buf_, order_buf_, control_buf_;  // host-visible

  // Last batch (bench_pass2).
  uint32_t last_streams_ = 0;
  uint64_t last_tokens_ = 0, last_region_ = 0, last_lit_size_ = 0;
};

}  // namespace vbr
