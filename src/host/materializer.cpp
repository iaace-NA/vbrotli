// Implementation of vbr::Materializer. See materializer.h and the shader
// headers in src/shaders/decompress/ for the algorithm.
#include "materializer.h"

#include "gpu_scan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace vbr {
namespace {

// Mirrors of lz77_materialize_common.glsl.
constexpr uint32_t kStatusWords = 8;
constexpr uint32_t kStTotal = 0, kStError = 1, kStPrimaries = 3, kStUnresolved = 5;
constexpr uint32_t kScanTile = 4096;  // VBR_SCAN_TILE
constexpr uint32_t kTileGroups = 1024;  // tile kernel grid (persistent workgroups)

struct TokenScanPush {  // token_scan.comp
  uint64_t tokens, tile_first, status, scan_status, dict_list, epoch;
  uint32_t n, out_size, num_tiles, pad;
};
static_assert(sizeof(TokenScanPush) == 64);

struct DictPush {  // lz77_materialize_dict.comp
  uint64_t tokens, dict_list, status, out, dict, lut, transforms, affixes;
  uint32_t out_size, pad;
};
static_assert(sizeof(DictPush) == 72);

struct TilePush {  // lz77_materialize_tile.comp
  uint64_t tokens, literals, out, map, tile_first, tile_state, status, epoch;
  uint32_t n, out_size, literals_size, num_tiles;
};
static_assert(sizeof(TilePush) == 80);

uint64_t div_up(uint64_t a, uint64_t b) { return (a + b - 1) / b; }
uint64_t num_tiles(uint64_t out_size) { return div_up(out_size, Materializer::kTileBytes); }

}  // namespace

Materializer::Materializer(Context& ctx, const Tables& tables, uint64_t max_tokens,
                           uint64_t max_out_size)
    : ctx_(&ctx), tables_(tables), max_tokens_(max_tokens), max_out_(max_out_size) {
  if (max_tokens == 0 || max_tokens > kMaxTokens || max_out_size == 0 ||
      max_out_size > kMaxOutSize) {
    throw std::invalid_argument("Materializer: max_tokens / max_out_size out of range");
  }
  token_scan_ = ctx.create_compute_pipeline(shader_path("token_scan.spv"), sizeof(TokenScanPush));
  dict_ = ctx.create_compute_pipeline(shader_path("lz77_materialize_dict.spv"), sizeof(DictPush));
  {
    // Wave32 where available: the tile kernel's occupancy is register-bound.
    const uint32_t sg = (ctx.info().min_subgroup_size <= 32 && ctx.info().max_subgroup_size >= 32) ? 32 : 0;
    tile_ = ctx.create_compute_pipeline(shader_path("lz77_materialize_tile.spv"), sizeof(TilePush), {}, sg);
  }

  const uint64_t tiles = num_tiles(max_out_size);
  map_ = ctx.create_device_buffer(tiles * kTileBytes * 4);  // uint32 per byte, whole tiles
  // Dictionary tokens with copy_len > 0: at most min(n, out_size) of them.
  dict_list_ = ctx.create_device_buffer(std::min(max_tokens, max_out_size) * 4);
  tile_first_ = ctx.create_device_buffer(tiles * 4);
  tile_state_ = ctx.create_device_buffer(tiles * 4);
  status_ = ctx.create_device_buffer(kStatusWords * 4);
  scan_status_ = ctx.create_device_buffer((2 + 2 * div_up(max_tokens, kScanTile)) * 4);
  epoch_ = ctx.create_device_buffer(16);  // any initial value works
}

Materializer::~Materializer() {
  for (Pipeline* p : {&token_scan_, &dict_, &tile_}) ctx_->destroy_pipeline(*p);
  for (Buffer* b : {&map_, &dict_list_, &tile_first_, &tile_state_, &status_, &scan_status_, &epoch_}) {
    ctx_->destroy_buffer(*b);
  }
}

VkDeviceSize Materializer::scratch_bytes() const {
  VkDeviceSize s = 0;
  for (const Buffer* b : {&map_, &dict_list_, &tile_first_, &tile_state_, &status_, &scan_status_, &epoch_}) {
    s += b->size;
  }
  return s;
}

void Materializer::record(VkCommandBuffer cmd, const Job& job, VkQueryPool timestamps) const {
  auto stamp = [&](uint32_t i) {
    if (timestamps != VK_NULL_HANDLE) {
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps, i);
    }
  };
  if (job.n > max_tokens_ || job.out_size > max_out_) {
    throw std::invalid_argument("Materializer::record: n=" + std::to_string(job.n) +
                                " out_size=" + std::to_string(job.out_size) +
                                " exceed the capacity of this Materializer");
  }
  if ((job.tokens & 15u) != 0 || (job.out & 3u) != 0) {
    throw std::invalid_argument("Materializer::record: tokens must be 16-byte and out 4-byte aligned");
  }
  const uint64_t scan_tiles = div_up(job.n, kScanTile);
  vkCmdFillBuffer(cmd, status_.buffer, 0, kStatusWords * 4, 0);
  const uint32_t tiles = uint32_t(std::max<uint64_t>(1, num_tiles(job.out_size)));
  if (job.n > 0) vkCmdFillBuffer(cmd, scan_status_.buffer, 0, (2 + 2 * scan_tiles) * 4, 0);
  if (job.n > 0) vkCmdFillBuffer(cmd, tile_state_.buffer, 0, uint64_t(tiles) * 4, 0);
  Context::cmd_barrier(cmd);
  stamp(0);
  if (job.n == 0) {  // total stays 0
    for (uint32_t i = 1; i < 3; ++i) stamp(i);
    return;
  }

  uint32_t gx = 0, gy = 0;

  TokenScanPush ts{};
  ts.tokens = job.tokens;
  ts.tile_first = tile_first_.address;
  ts.status = status_.address;
  ts.scan_status = scan_status_.address;
  ts.dict_list = dict_list_.address;
  ts.epoch = epoch_.address;
  ts.n = uint32_t(job.n);
  ts.out_size = uint32_t(job.out_size);
  ts.num_tiles = tiles;
  GpuScan::grid_for(scan_tiles, gx, gy);
  Context::cmd_dispatch(cmd, token_scan_, &ts, gx, gy);
  Context::cmd_barrier(cmd);
  if (job.out_size == 0) {
    for (uint32_t i = 1; i < 3; ++i) stamp(i);
    return;
  }

  DictPush dp{};
  dp.tokens = job.tokens;
  dp.dict_list = dict_list_.address;
  dp.status = status_.address;
  dp.out = job.out;
  dp.dict = tables_.dict;
  dp.lut = tables_.lut;
  dp.transforms = tables_.transforms;
  dp.affixes = tables_.affixes;
  dp.out_size = uint32_t(job.out_size);
  Context::cmd_dispatch(cmd, dict_, &dp, uint32_t(std::clamp<uint64_t>(div_up(job.n, 64), 1, 1024)));
  Context::cmd_barrier(cmd);
  stamp(1);

  TilePush tp{};
  tp.tokens = job.tokens;
  tp.literals = job.literals;
  tp.out = job.out;
  tp.map = map_.address;
  tp.tile_first = tile_first_.address;
  tp.tile_state = tile_state_.address;
  tp.status = status_.address;
  tp.epoch = epoch_.address;
  tp.n = uint32_t(job.n);
  tp.out_size = uint32_t(job.out_size);
  tp.literals_size = uint32_t(std::min<uint64_t>(job.literals_size, 0xFFFFFFFFu));
  tp.num_tiles = tiles;
  // Persistent workgroups: tiles are claimed with a ticket, so the grid only
  // has to cover the resident capacity (extra workgroups find no tile).
  Context::cmd_dispatch(cmd, tile_, &tp, std::min<uint32_t>(tiles, kTileGroups));
  stamp(2);
}

Materializer::Result Materializer::read_result(const Job&) {
  uint32_t st[kStatusWords] = {};
  ctx_->download(status_, st, sizeof(st));
  Result r;
  r.total = st[kStTotal];
  r.errors = st[kStError];
  r.unresolved = st[kStUnresolved];
  r.primaries = st[kStPrimaries];
  return r;
}

Materializer::Result Materializer::run(const Job& job) {
  ctx_->submit_and_wait([&](VkCommandBuffer cmd) { record(cmd, job); });
  return read_result(job);
}

}  // namespace vbr
