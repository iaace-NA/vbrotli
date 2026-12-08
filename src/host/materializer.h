// vbr::Materializer — Milestone-2 "Pass 2" parallel LZ77 + static-dictionary
// materializer (PLAN.md §4 Pass 2), built ahead of the M2 parser.
//
// Input (device buffers): BrotliToken[n] (16-byte aligned; out_offset is
// written here), LiteralBuf, the RFC 7932 static tables, and an output buffer
// of out_size bytes (4-byte aligned). Token semantics: see BrotliToken in
// src/common/vbr_shared.h. Output is byte-identical to a sequential
// materializer for every valid stream.
//
// Dispatches (one command buffer, a barrier between each):
//   1. token_scan.comp            out_offset = decoupled look-back exclusive scan of
//                                 lit_len + copy_len (ONE dispatch), total size,
//                                 tile_first[] index, list of dictionary tokens,
//                                 run epoch.
//   1b. lz77_materialize_dict.comp dictionary words expanded (vbr_transform_word)
//                                 straight into out, one invocation per token.
//   2. lz77_materialize_tile.comp persistent workgroups, 4 KiB output tiles
//                                 claimed in order: literal bytes, RLE
//                                 normalization, tile-local pointer jumping in
//                                 shared memory; bytes whose chain leaves the
//                                 tile poll a per-byte uint32 map of earlier
//                                 tiles (pointer jumping while waiting) until
//                                 their source byte is final: fine-grained
//                                 cross-workgroup data flow, no global passes.
//                                 See the shader header for the progress
//                                 argument.
//
// Limits: out_size <= 2^30, n <= 2^28. Scratch is allocated once in the
// constructor for (max_tokens, max_out_size): 4 bytes per output byte (map)
// + 4 bytes per min(max_tokens, max_out_size) (dictionary list) + small
// per-tile arrays.
#pragma once

#include "vk_context.h"

#include <cstdint>
#include <vector>

namespace vbr {

class Materializer {
 public:
  static constexpr uint64_t kMaxOutSize = 1ull << 30;
  static constexpr uint64_t kMaxTokens = 1ull << 28;
  static constexpr uint32_t kTileBytes = 4096;  // VBR_MAT_TILE

  // Error bits (Result::errors); mirror VBR_MAT_ERR_* in lz77_materialize_common.glsl.
  static constexpr uint32_t kErrSize = 1;      // sum of lengths != out_size
  static constexpr uint32_t kErrDict = 2;      // invalid dictionary token
  static constexpr uint32_t kErrDist = 4;      // distance 0 / before output start
  static constexpr uint32_t kErrLiterals = 8;  // literal run outside LiteralBuf
  static constexpr uint32_t kErrLocal = 16;    // internal: local jumping did not converge

  // Device addresses of the static tables (tests/gpu/gpu_tables.h uploads them).
  struct Tables {
    VkDeviceAddress dict = 0;
    VkDeviceAddress lut = 0;
    VkDeviceAddress transforms = 0;
    VkDeviceAddress affixes = 0;
  };

  struct Job {
    VkDeviceAddress tokens = 0;  // BrotliToken[n], 16-byte aligned
    uint64_t n = 0;
    VkDeviceAddress literals = 0;
    uint64_t literals_size = 0;
    VkDeviceAddress out = 0;  // out_size bytes, 4-byte aligned
    uint64_t out_size = 0;
  };

  struct Result {
    uint32_t total = 0;       // sum of lit_len + copy_len computed on the GPU
    uint32_t errors = 0;      // kErr* bits
    uint32_t unresolved = 0;  // bytes left unresolved (must be 0)
    uint32_t primaries = 0;   // bytes that waited for a byte of an earlier tile
    bool ok(uint64_t out_size) const {
      return errors == 0 && unresolved == 0 && total == out_size;
    }
  };

  Materializer(Context& ctx, const Tables& tables, uint64_t max_tokens, uint64_t max_out_size);
  ~Materializer();
  Materializer(const Materializer&) = delete;
  Materializer& operator=(const Materializer&) = delete;

  // Records the whole materialization (including the status reset). The caller
  // orders the producers of the inputs before and the consumers of `out` after
  // it with barriers. Throws std::invalid_argument on limits/alignment.
  // Optional profiling: if `timestamps` is a timestamp query pool (reset by the
  // caller, >= 3 queries), stamps 0..2 are written after the status reset,
  // token_scan + dict and the tile kernel.
  void record(VkCommandBuffer cmd, const Job& job, VkQueryPool timestamps = VK_NULL_HANDLE) const;
  // Reads the status of the most recently executed record() (synchronous).
  Result read_result(const Job& job);
  // submit_and_wait(record) + read_result.
  Result run(const Job& job);

  VkDeviceSize scratch_bytes() const;

 private:
  Context* ctx_;
  Tables tables_;
  uint64_t max_tokens_;
  uint64_t max_out_;
  Pipeline token_scan_, dict_, tile_;
  Buffer map_, dict_list_, tile_first_, tile_state_, status_, scan_status_, epoch_;
};

}  // namespace vbr
