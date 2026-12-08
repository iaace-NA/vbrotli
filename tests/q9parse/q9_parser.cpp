// vbr::Q9Parser — see q9_parser.h and src/common/vbr_parse_abi.h.
#include "q9_parser.h"

#include <algorithm>
#include <stdexcept>

namespace vbr {

namespace {
constexpr uint32_t kMaxGroups = 65535;  // shaders are grid-stride loops
}

Q9Parser::Q9Parser(Context& ctx, uint32_t max_n)
    : ctx_(&ctx), max_n_(max_n), scan_(ctx, uint64_t(std::max(max_n, 4u)) + 1u) {
  if (max_n >= (1u << 28)) throw std::invalid_argument("Q9Parser: max_n must be < 2^28");
  score_ = ctx.create_compute_pipeline(shader_path("q9_score.spv"), sizeof(Q9ScorePush));
  take_p_ = ctx.create_compute_pipeline(shader_path("q9_take.spv"), sizeof(Q9TakePush));
  const uint32_t mode0[1] = {0}, mode1[1] = {1};
  tile0_ = ctx.create_compute_pipeline(shader_path("q9_tile.spv"), sizeof(Q9TilePush), mode0);
  tile1_ = ctx.create_compute_pipeline(shader_path("q9_tile.spv"), sizeof(Q9TilePush), mode1);
  link_ = ctx.create_compute_pipeline(shader_path("q9_link.spv"), sizeof(Q9LinkPush));
  walk_ = ctx.create_compute_pipeline(shader_path("q9_walk.spv"), sizeof(Q9WalkPush));
  flags_ = ctx.create_compute_pipeline(shader_path("q9_flags.spv"), sizeof(Q9FlagsPush));
  tokpos_ = ctx.create_compute_pipeline(shader_path("q9_tokpos.spv"), sizeof(Q9TokPosPush));
  slot_ = ctx.create_compute_pipeline(shader_path("q9_slotinfo.spv"), sizeof(Q9SlotPush));
  emit_ = ctx.create_compute_pipeline(shader_path("q9_emit.spv"), sizeof(Q9EmitPush));
  litcopy_ = ctx.create_compute_pipeline(shader_path("q9_litcopy.spv"), sizeof(Q9LitCopyPush));

  const VkDeviceSize n1 = VkDeviceSize(max_n) + 1;
  const VkDeviceSize slots = q9_slots(max_n);
  auto mk = [&](VkDeviceSize bytes) { return ctx.create_device_buffer(std::max<VkDeviceSize>(bytes, 16)); };
  best_score_ = mk(4 * VkDeviceSize(max_n));
  best_len_ = mk(4 * VkDeviceSize(max_n));
  best_key_ = mk(4 * VkDeviceSize(max_n));
  take_ = mk(n1);
  reached_ = mk(n1);
  jump_a_ = mk(4 * n1);
  jump_b_ = mk(4 * n1);
  exit_ = mk(4 * n1);
  nodes_ = mk(4 * n1);
  rn_ = mk(n1);
  slot_pos_ = mk(4 * slots);
  slot_len_ = mk(4 * slots);
  slot_key_ = mk(4 * slots);
  slot_li_ = mk(4 * slots);
  cnt_ = mk(4 * (slots + 1));
}

Q9Parser::~Q9Parser() {
  for (Buffer* b : {&best_score_, &best_len_, &best_key_, &take_, &reached_, &jump_a_, &jump_b_,
                    &exit_, &nodes_, &rn_, &slot_pos_, &slot_len_, &slot_key_, &slot_li_, &cnt_}) {
    ctx_->destroy_buffer(*b);
  }
  for (Pipeline* p : {&score_, &take_p_, &tile0_, &tile1_, &link_, &walk_, &flags_, &tokpos_, &slot_, &emit_, &litcopy_}) {
    ctx_->destroy_pipeline(*p);
  }
}

void Q9Parser::memory_report(std::vector<std::pair<std::string, uint64_t>>& out,
                             const std::string& prefix) const {
  const char* names[] = {"best_score", "best_len", "best_key", "take", "reached", "jump_a",
                         "jump_b", "exit", "nodes", "rn", "slot_pos", "slot_len", "slot_key",
                         "slot_li", "cnt"};
  const Buffer* bufs[] = {&best_score_, &best_len_, &best_key_, &take_, &reached_, &jump_a_,
                          &jump_b_, &exit_, &nodes_, &rn_, &slot_pos_, &slot_len_, &slot_key_,
                          &slot_li_, &cnt_};
  for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); ++i) {
    out.emplace_back(prefix + names[i], bufs[i]->size);
  }
  out.emplace_back(prefix + "scan_status", scan_.device_bytes());
}

uint32_t Q9Parser::walk_rounds(uint32_t n) {
  const uint64_t tiles = (uint64_t(n) + VBR_Q9_TILE - 1) / VBR_Q9_TILE;
  uint32_t r = 0;
  while ((uint64_t(1) << r) < tiles + 1) ++r;
  return r;
}

void Q9Parser::dispatch(VkCommandBuffer cmd, const Pipeline& p, const void* pc,
                        uint64_t threads, uint32_t max_groups) const {
  const uint64_t groups = (threads + VBR_Q9_WG - 1) / VBR_Q9_WG;
  Context::cmd_dispatch(cmd, p, pc,
                        uint32_t(std::clamp<uint64_t>(groups, 1, std::min(max_groups, kMaxGroups))));
}

void Q9Parser::record_score(VkCommandBuffer cmd, const Q9ScoreArgs& a) const {
  if (a.n > max_n_ || a.begin > a.end || a.end > a.n || a.K == 0 || a.K > 8) {
    throw std::invalid_argument("Q9Parser::record_score: bad arguments");
  }
  if (a.begin == a.end) return;
  Q9ScorePush pc{};
  pc.cands = a.cands;
  pc.counts = a.counts;
  pc.dcands = a.dcands;
  pc.best_score = best_score_.address;
  pc.best_len = best_len_.address;
  pc.best_key = best_key_.address;
  pc.n = a.n;
  pc.K = a.K;
  pc.begin = a.begin;
  pc.end = a.end;
  pc.window = a.window;
  pc.flags = a.dcands ? VBR_Q9_F_DICT : 0u;
  dispatch(cmd, score_, &pc, a.end - a.begin);
  Context::cmd_barrier(cmd);
}

void Q9Parser::record_parse(VkCommandBuffer cmd, const Q9ParseArgs& a) const {
  if (a.n > max_n_) throw std::invalid_argument("Q9Parser::record_parse: n > max_n");
  const uint32_t n = a.n;
  const uint32_t slots = q9_slots(n);

  Q9TakePush tp{best_score_.address, best_len_.address, take_.address, jump_a_.address,
                reached_.address, nodes_.address, exit_.address, n, a.delta};
  dispatch(cmd, take_p_, &tp, uint64_t(n) + 1);
  Context::cmd_barrier(cmd);

  // Walk: tile exits (LDS doubling) -> node graph over {0, n, exit targets} -> node doubling
  // -> tile marks (LDS doubling from each visited tile's entry). See vbr_parse_abi.h.
  const uint64_t tile_threads = (uint64_t(n) + VBR_Q9_TILE - 1) / VBR_Q9_TILE * VBR_Q9_WG;
  Q9TilePush t0{jump_a_.address, exit_.address, nodes_.address, rn_.address, reached_.address,
                n, 0};
  dispatch(cmd, tile0_, &t0, tile_threads);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, nodes_.address, nodes_.address, uint64_t(n) + 1);
  Context::cmd_barrier(cmd);
  Q9LinkPush lk{exit_.address, nodes_.address, jump_b_.address, rn_.address, n, 0};
  dispatch(cmd, link_, &lk, uint64_t(n) + 1);
  Context::cmd_barrier(cmd);
  const uint32_t rounds = walk_rounds(n);
  for (uint32_t r = 0; r < rounds; ++r) {
    const bool even = (r & 1u) == 0;
    Q9WalkPush wp{rn_.address, even ? jump_b_.address : exit_.address,
                  even ? exit_.address : jump_b_.address, nodes_.address, n, 0};
    dispatch(cmd, walk_, &wp, uint64_t(n) + 1, 256);  // node count M is GPU-side; grid-stride
    Context::cmd_barrier(cmd);
  }
  dispatch(cmd, tile1_, &t0, tile_threads);
  Context::cmd_barrier(cmd);

  // The walk buffers are free now: B = copy flags -> toff, exit = literal flags -> litidx.
  const VkDeviceAddress toff = jump_b_.address, litidx = exit_.address;
  Q9FlagsPush fp{reached_.address, take_.address, toff, litidx, n, 0};
  dispatch(cmd, flags_, &fp, uint64_t(n) + 1);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, toff, toff, uint64_t(n) + 1);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, litidx, litidx, uint64_t(n) + 1);
  Context::cmd_barrier(cmd);

  Q9TokPosPush pp{toff, litidx, best_len_.address, best_key_.address, slot_pos_.address,
                  slot_len_.address, slot_key_.address, slot_li_.address, n, 0};
  dispatch(cmd, tokpos_, &pp, n);
  Context::cmd_barrier(cmd);

  Q9SlotPush sp{toff, slot_pos_.address, slot_len_.address, cnt_.address, n, slots};
  dispatch(cmd, slot_, &sp, uint64_t(slots) + 1);
  Context::cmd_barrier(cmd);
  scan_.record(cmd, cnt_.address, cnt_.address, uint64_t(slots) + 1);
  Context::cmd_barrier(cmd);

  Q9EmitPush ep{toff, slot_pos_.address, slot_len_.address, slot_key_.address, slot_li_.address,
                litidx, cnt_.address, a.tokens, a.counts, nodes_.address, n, slots};
  dispatch(cmd, emit_, &ep, slots);
  Q9LitCopyPush lp{a.data, a.lits, litidx, n, 0};
  dispatch(cmd, litcopy_, &lp, n);
  Context::cmd_barrier(cmd);
}

}  // namespace vbr
