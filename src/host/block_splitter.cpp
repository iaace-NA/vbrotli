// GPU block splitting + histogram clustering driver. See block_splitter.h.
#include "block_splitter.h"

#include "vbr_blocksplit_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

namespace vbr {

int64_t default_switch_cost_q16(uint32_t alphabet_size) {
  double bits = 14.6;                       // distance codes
  if (alphabet_size <= 256) bits = 28.1;    // literals
  if (alphabet_size >= 704) bits = 13.5;    // insert-and-copy codes
  return static_cast<int64_t>(std::llround(bits * double(1u << VBR_BS_FRAC_BITS)));
}

const std::vector<uint32_t>& block_split_log2_table() {
  static const std::vector<uint32_t> table = [] {
    std::vector<uint32_t> t(VBR_BS_LOG_TABLE_SIZE, 0);
    for (uint32_t i = 1; i < VBR_BS_LOG_TABLE_SIZE; ++i) {
      t[i] = static_cast<uint32_t>(std::llround(std::log2(double(i)) * double(1u << VBR_BS_FRAC_BITS)));
    }
    return t;
  }();
  return table;
}

namespace {

constexpr uint32_t kRoundsFirstSubmit = 8;
constexpr uint32_t kRoundsPerSubmit = 32;
constexpr uint32_t kClusterItersFirstSubmit = 32;
constexpr uint32_t kClusterItersMaxSubmit = 512;

// Compute -> compute (+ indirect-argument read) dependency; narrower than Context::cmd_barrier.
void cs_barrier(VkCommandBuffer cmd) {
  VkMemoryBarrier2 b{};
  b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  b.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
  VkDependencyInfo dep{};
  dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dep.memoryBarrierCount = 1;
  dep.pMemoryBarriers = &b;
  vkCmdPipelineBarrier2(cmd, &dep);
}

uint32_t groups_for(uint64_t items) {
  return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(items, 1), VBR_BS_MAX_GROUPS_X));
}

}  // namespace

struct BlockSplitter::Impl {
  Context& ctx;
  Pipeline hist, pairs, select, merge, labels, cpairs, cselect, ccompact, final;
  Buffer log2_table;
  Buffer desc_buf, state_buf;

  // Grow-only scratch buffers.
  struct Scratch {
    Buffer buf;
    VkDeviceSize cap = 0;
  };
  Scratch hist_b, cost_b, dirty_b, pdelta_b, pcombo_b, blist0_b, blist1_b, merges_b, parent_b,
      label_b, clist0_b, clist1_b, cmat_b, alive_b, rbest_b, rbestd_b, gstate_b, firstkey_b,
      typeof_b, runlabel_b, outblocks_b, outtypes_b, outhist_b, upload_b;

  Impl(Context& c, uint32_t sg) : ctx(c) {
    // blocksplit_cost.glsl uses uvec4 ballots: subgroups of at most 128 lanes.
    if (ctx.info().max_subgroup_size > 128) {
      throw std::runtime_error("block split: subgroup sizes above 128 are not supported");
    }
    if (sg != 0 && (sg < ctx.info().min_subgroup_size || sg > ctx.info().max_subgroup_size)) {
      throw std::invalid_argument("block split: unsupported required subgroup size " + std::to_string(sg));
    }
    auto make = [&](const char* spv) {
      return ctx.create_compute_pipeline(shader_path(spv), sizeof(BsPush), {}, sg);
    };
    hist = make("block_split_hist.spv");
    pairs = make("block_split_pairs.spv");
    select = make("block_split_select.spv");
    merge = make("block_split_merge.spv");
    labels = make("block_split_labels.spv");
    cpairs = make("block_split_cpairs.spv");
    cselect = make("block_split_cselect.spv");
    ccompact = make("block_split_ccompact.spv");
    final = make("block_split_final.spv");
    const auto& tab = block_split_log2_table();
    log2_table = ctx.create_device_buffer(tab.size() * sizeof(uint32_t));
    ctx.upload(log2_table, tab.data(), tab.size() * sizeof(uint32_t));
    desc_buf = ctx.create_device_buffer(sizeof(BsDesc));
    state_buf = ctx.create_device_buffer(sizeof(BsState), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
  }

  ~Impl() {
    for (Pipeline* p : {&hist, &pairs, &select, &merge, &labels, &cpairs, &cselect, &ccompact, &final}) {
      ctx.destroy_pipeline(*p);
    }
    for (Scratch* s : all_scratch()) ctx.destroy_buffer(s->buf);
    ctx.destroy_buffer(log2_table);
    ctx.destroy_buffer(desc_buf);
    ctx.destroy_buffer(state_buf);
  }

  std::vector<Scratch*> all_scratch() {
    return {&hist_b,   &cost_b,   &dirty_b,   &pdelta_b,  &pcombo_b,    &blist0_b,
            &blist1_b, &merges_b, &parent_b,  &label_b,   &clist0_b,    &clist1_b,
            &cmat_b,   &alive_b,  &rbest_b,   &rbestd_b,  &gstate_b,    &firstkey_b,
            &typeof_b, &runlabel_b, &outblocks_b, &outtypes_b, &outhist_b, &upload_b};
  }

  const Buffer& ensure(Scratch& s, VkDeviceSize bytes) {
    bytes = std::max<VkDeviceSize>(bytes, 16);
    if (s.cap < bytes) {
      ctx.destroy_buffer(s.buf);
      s.buf = ctx.create_device_buffer(bytes);
      s.cap = bytes;
    }
    return s.buf;
  }

  void bind_push(VkCommandBuffer cmd, const Pipeline& p, const BsPush& push) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BsPush), &push);
  }

  BsPush push(uint32_t mode = 0, uint32_t p0 = 0, uint32_t p1 = 0, uint32_t p2 = 0) const {
    BsPush p{};
    p.desc = desc_buf.address;
    p.mode = mode;
    p.p0 = p0;
    p.p1 = p1;
    p.p2 = p2;
    return p;
  }

  BsState read_state() {
    BsState s{};
    ctx.download(state_buf, &s, sizeof(s));
    return s;
  }

  BlockSplitResult run(VkDeviceAddress sym_addr, uint32_t n, const BlockSplitOptions& opts) {
    return run_common(sym_addr, n, opts, nullptr, {});
  }
  // hists != nullptr: cluster-only mode (BlockSplitter::cluster). Slot i's histogram is copied
  // from hists at histogram index index[i]; stages 1-2 are skipped (every histogram is one
  // "block" of VBR_BS_MICRO nominal symbols).
  BlockSplitResult run_common(VkDeviceAddress sym_addr, uint32_t n, const BlockSplitOptions& opts,
                              const Buffer* hists, std::span<const uint32_t> index);
};

BlockSplitResult BlockSplitter::Impl::run_common(VkDeviceAddress sym_addr, uint32_t n,
                                                 const BlockSplitOptions& opts, const Buffer* hists,
                                                 std::span<const uint32_t> index) {
  const uint32_t A = opts.alphabet_size;
  if (A == 0 || A > VBR_BS_MAX_ALPHABET) {
    throw std::invalid_argument("block split: alphabet size must be 1.." +
                                std::to_string(VBR_BS_MAX_ALPHABET));
  }
  if (n > kBlockSplitMaxSymbols) throw std::invalid_argument("block split: too many symbols");
  const int64_t cswitch = opts.switch_cost_q16 >= 0 ? opts.switch_cost_q16 : default_switch_cost_q16(A);

  BlockSplitResult res;
  res.alphabet_size = A;
  if (n == 0) return res;

  const uint32_t m = (n + VBR_BS_MICRO - 1) / VBR_BS_MICRO;
  const VkDeviceSize m64 = m + VBR_BS_GROUP;
  res.stats.micro_blocks = m;

  BsDesc d{};
  d.symbols = sym_addr;
  d.log2_table = log2_table.address;
  d.hist = ensure(hist_b, VkDeviceSize(m) * A * 4).address;
  d.cost = ensure(cost_b, VkDeviceSize(m) * 8).address;
  d.dirty = ensure(dirty_b, VkDeviceSize(m) * 4).address;
  d.pdelta = ensure(pdelta_b, VkDeviceSize(m) * 8).address;
  d.pcombo = ensure(pcombo_b, VkDeviceSize(m) * 8).address;
  d.blist0 = ensure(blist0_b, VkDeviceSize(m) * 4).address;
  d.blist1 = ensure(blist1_b, VkDeviceSize(m) * 4).address;
  d.merges = ensure(merges_b, VkDeviceSize(m) * 4 + 8).address;
  d.parent = ensure(parent_b, VkDeviceSize(m) * 4).address;
  d.label = ensure(label_b, VkDeviceSize(m) * 4).address;
  d.clist0 = ensure(clist0_b, m64 * 4).address;
  d.clist1 = ensure(clist1_b, m64 * 4).address;
  d.alive = ensure(alive_b, m64 * 4).address;
  d.rbest = ensure(rbest_b, m64 * 4).address;
  d.rbestd = ensure(rbestd_b, m64 * 8).address;
  d.firstkey = ensure(firstkey_b, VkDeviceSize(m) * 4).address;
  d.type_of = ensure(typeof_b, VkDeviceSize(m) * 4).address;
  d.run_label = ensure(runlabel_b, VkDeviceSize(m) * 4).address;
  d.out_blocks = ensure(outblocks_b, VkDeviceSize(m) * 8).address;
  d.out_types = ensure(outtypes_b, VkDeviceSize(m) * 4).address;
  d.out_hist = ensure(outhist_b, VkDeviceSize(VBR_BS_MAX_TYPES) * A * 4).address;
  d.state = state_buf.address;
  d.n = n;
  d.alphabet = A;
  d.num_micro = m;
  d.switch_cost = cswitch;
  // cmat / gstate depend on the clustering shape; sized below once k is known.
  d.cmat = 0;
  d.gstate = 0;

  BsState st0{};
  st0.pair_args[0] = m >= 2 ? groups_for(m - 1) : 0;
  st0.pair_args[1] = st0.pair_args[2] = 1;
  st0.merge_args[0] = 0;
  st0.merge_args[1] = st0.merge_args[2] = 1;
  st0.num_blocks = m;
  st0.converged = m >= 2 ? 0 : 1;
  if (hists != nullptr) {  // cluster-only: no adjacent merging
    st0.pair_args[0] = 0;
    st0.converged = 1;
  }

  // Size clustering buffers for the worst case of this m up front (so desc is uploaded once).
  {
    const uint64_t g_max = (uint64_t(m) + VBR_BS_GROUP - 1) / VBR_BS_GROUP;
    const uint64_t final_c = std::min<uint64_t>(m, VBR_BS_FINAL_MAX);
    const uint64_t cmat_entries =
        std::max<uint64_t>(g_max * VBR_BS_GROUP * VBR_BS_GROUP, final_c * final_c);
    d.cmat = ensure(cmat_b, cmat_entries * 8).address;
    d.gstate = ensure(gstate_b, std::max<uint64_t>(g_max, 1) * sizeof(BsGroupState)).address;
  }

  ctx.upload(desc_buf, &d, sizeof(d));
  ctx.upload(state_buf, &st0, sizeof(st0));

  const auto t0 = std::chrono::steady_clock::now();
  auto submit = [&](const std::function<void(VkCommandBuffer)>& rec) {
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      rec(cmd);
      Context::cmd_barrier(cmd);  // make results visible to later submits / transfers
    });
    ++res.stats.submits;
  };

  // ---- stages 1 + 2: micro-block histograms, adjacent merge rounds ------------------------
  auto record_rounds = [&](VkCommandBuffer cmd, uint32_t rounds) {
    for (uint32_t r = 0; r < rounds; ++r) {
      const BsPush p = push();
      bind_push(cmd, pairs, p);
      vkCmdDispatchIndirect(cmd, state_buf.buffer, offsetof(BsState, pair_args));
      cs_barrier(cmd);
      Context::cmd_dispatch(cmd, select, &p, 1);
      cs_barrier(cmd);
      bind_push(cmd, merge, p);
      vkCmdDispatchIndirect(cmd, state_buf.buffer, offsetof(BsState, merge_args));
      cs_barrier(cmd);
    }
  };
  submit([&](VkCommandBuffer cmd) {
    if (hists != nullptr) {
      std::vector<VkBufferCopy> regions(m);
      for (uint32_t i = 0; i < m; ++i) {
        regions[i].srcOffset = VkDeviceSize(index[i]) * A * 4;
        regions[i].dstOffset = VkDeviceSize(i) * A * 4;
        regions[i].size = VkDeviceSize(A) * 4;
      }
      vkCmdCopyBuffer(cmd, hists->buffer, hist_b.buf.buffer, m, regions.data());
      Context::cmd_barrier(cmd);
      const BsPush p = push(1);
      Context::cmd_dispatch(cmd, hist, &p, groups_for(m));
      cs_barrier(cmd);
      return;
    }
    const BsPush p = push();
    Context::cmd_dispatch(cmd, hist, &p, groups_for(m));
    cs_barrier(cmd);
    if (m >= 2) record_rounds(cmd, kRoundsFirstSubmit);
  });
  BsState st = read_state();
  uint32_t recorded = kRoundsFirstSubmit;
  while (!st.converged) {
    if (recorded > m + kRoundsPerSubmit) throw std::runtime_error("block split: merge rounds did not converge");
    submit([&](VkCommandBuffer cmd) { record_rounds(cmd, kRoundsPerSubmit); });
    recorded += kRoundsPerSubmit;
    st = read_state();
  }
  const uint32_t k = st.num_blocks;
  const uint32_t bsel = st.list_sel;
  const auto t1 = std::chrono::steady_clock::now();
  res.stats.merge_rounds = st.rounds;
  res.stats.blocks_after_merge = k;

  // ---- stage 3: clustering ------------------------------------------------------------------
  submit([&](VkCommandBuffer cmd) {
    const BsPush p = push(VBR_BS_LABELS_INIT, bsel, k);
    Context::cmd_dispatch(cmd, labels, &p, groups_for((uint64_t(k) + VBR_BS_WG - 1) / VBR_BS_WG));
    Context::cmd_barrier(cmd);
  });
  uint32_t c = k;
  uint32_t csel = 0;
  bool forced = false;
  std::vector<BsGroupState> gs;

  auto run_level = [&](uint32_t S, uint32_t target) {
    const uint32_t G = (c + S - 1) / S;
    const uint32_t p2 = S | (target << 16);
    // A single group drives its ROW dispatch indirectly (0 groups once done), so trailing
    // recorded iterations are nearly free and chunks can grow; multi-group levels need at
    // most S selects, recorded in one chunk.
    const bool single = G == 1;
    uint32_t selects = 0;
    uint32_t chunk = single ? kClusterItersFirstSubmit : S;
    bool first = true;
    for (;;) {
      submit([&](VkCommandBuffer cmd) {
        uint32_t iters = chunk;
        if (first) {
          const BsPush pa = push(VBR_BS_CPAIRS_ALL, csel, c, S);
          Context::cmd_dispatch(cmd, cpairs, &pa, groups_for(uint64_t(G) * S * S));
          cs_barrier(cmd);
          const BsPush ps = push(VBR_BS_CSELECT_FIRST, csel, c, p2);
          Context::cmd_dispatch(cmd, cselect, &ps, groups_for(G));
          cs_barrier(cmd);
          --iters;
        }
        for (uint32_t it = 0; it < iters; ++it) {
          const BsPush pr = push(VBR_BS_CPAIRS_ROW, csel, c, S);
          if (single) {
            bind_push(cmd, cpairs, pr);
            vkCmdDispatchIndirect(cmd, state_buf.buffer, offsetof(BsState, cpairs_args));
          } else {
            Context::cmd_dispatch(cmd, cpairs, &pr, groups_for(uint64_t(G) * S));
          }
          cs_barrier(cmd);
          const BsPush ps = push(VBR_BS_CSELECT_NEXT, csel, c, p2);
          Context::cmd_dispatch(cmd, cselect, &ps, groups_for(G));
          cs_barrier(cmd);
        }
      });
      first = false;
      selects += chunk;
      gs.resize(G);
      ctx.download(gstate_b.buf, gs.data(), G * sizeof(BsGroupState));
      bool all_done = true;
      for (const BsGroupState& g : gs) all_done = all_done && g.done != 0;
      if (all_done) break;
      if (selects > S + 1) throw std::runtime_error("block split: clustering did not converge");
      chunk = std::min(chunk * 2, kClusterItersMaxSubmit);
    }
    submit([&](VkCommandBuffer cmd) {
      const BsPush pl = push(VBR_BS_LABELS_RESOLVE, 0, k, S + 1);
      Context::cmd_dispatch(cmd, labels, &pl, groups_for((uint64_t(k) + VBR_BS_WG - 1) / VBR_BS_WG));
      Context::cmd_barrier(cmd);
      const BsPush pc = push(0, csel, c);
      Context::cmd_dispatch(cmd, ccompact, &pc, 1);
      Context::cmd_barrier(cmd);
    });
    csel ^= 1u;
    c = read_state().num_clusters;
  };

  while (c > VBR_BS_FINAL_MAX) {
    const uint32_t before = c;
    run_level(VBR_BS_GROUP, forced ? VBR_BS_GROUP_FORCED_TARGET : VBR_BS_GROUP);
    ++res.stats.cluster_levels;
    forced = uint64_t(c) * 4 > uint64_t(before) * 3;
  }
  res.stats.clusters_before_final = c;
  if (c >= 2) run_level(c, VBR_BS_MAX_TYPES);

  const auto t2 = std::chrono::steady_clock::now();
  // ---- stage 4: runs, types, output ---------------------------------------------------------
  submit([&](VkCommandBuffer cmd) {
    vkCmdFillBuffer(cmd, firstkey_b.buf.buffer, 0, VkDeviceSize(m) * 4, 0);
    Context::cmd_barrier(cmd);
    const BsPush pr = push(VBR_BS_FINAL_RUNS, bsel, k);
    Context::cmd_dispatch(cmd, final, &pr, 1);
    Context::cmd_barrier(cmd);
    const BsPush pt = push(VBR_BS_FINAL_TYPES, csel, c);
    Context::cmd_dispatch(cmd, final, &pt, 1);
    Context::cmd_barrier(cmd);
    const BsPush pe = push(VBR_BS_FINAL_EMIT);
    Context::cmd_dispatch(cmd, final, &pe, groups_for((uint64_t(k) + VBR_BS_WG - 1) / VBR_BS_WG));
    Context::cmd_barrier(cmd);
  });
  st = read_state();
  const uint32_t runs = st.num_runs;
  std::vector<uint32_t> blocks(size_t(runs) * 2);
  res.block_type.resize(runs);
  res.type_hist.resize(size_t(st.num_types) * A);
  ctx.download(outblocks_b.buf, blocks.data(), blocks.size() * 4);
  ctx.download(outtypes_b.buf, res.block_type.data(), res.block_type.size() * 4);
  ctx.download(outhist_b.buf, res.type_hist.data(), res.type_hist.size() * 4);
  const auto t3 = std::chrono::steady_clock::now();
  using ms = std::chrono::duration<double, std::milli>;
  res.stats.gpu_ms = ms(t3 - t0).count();
  res.stats.merge_ms = ms(t1 - t0).count();
  res.stats.cluster_ms = ms(t2 - t1).count();
  res.stats.final_ms = ms(t3 - t2).count();

  res.block_start.resize(runs);
  res.block_len.resize(runs);
  for (uint32_t r = 0; r < runs; ++r) {
    res.block_start[r] = blocks[2 * r];
    res.block_len[r] = blocks[2 * r + 1];
  }
  res.num_types = st.num_types;
  res.total_bits_q16 = st.total_bits;
  res.single_block_bits_q16 = st.single_bits;
  res.types_bits_q16 = st.types_bits;
  res.fell_back_to_single = st.fallback != 0;
  return res;
}

BlockSplitter::BlockSplitter(Context& ctx, uint32_t required_subgroup_size)
    : impl_(new Impl(ctx, required_subgroup_size)) {}
BlockSplitter::~BlockSplitter() { delete impl_; }

void BlockSplitter::memory_report(std::vector<std::pair<std::string, uint64_t>>& out,
                                  const std::string& prefix) const {
  out.emplace_back(prefix + "log2_table", impl_->log2_table.size);
  out.emplace_back(prefix + "desc", impl_->desc_buf.size);
  out.emplace_back(prefix + "state", impl_->state_buf.size);
  static const char* names[] = {"hist", "cost", "dirty", "pdelta", "pcombo", "blist0", "blist1",
                                "merges", "parent", "label", "clist0", "clist1", "cmat", "alive",
                                "rbest", "rbestd", "gstate", "firstkey", "typeof", "runlabel",
                                "outblocks", "outtypes", "outhist", "upload"};
  const std::vector<Impl::Scratch*> sc = impl_->all_scratch();
  for (size_t i = 0; i < sc.size(); ++i) out.emplace_back(prefix + names[i], sc[i]->buf.size);
}

BlockSplitResult BlockSplitter::run(const Buffer& symbols, uint32_t n, const BlockSplitOptions& opts) {
  if (n != 0 && symbols.size < VkDeviceSize(n) * 2) throw std::invalid_argument("block split: symbol buffer too small");
  return impl_->run(symbols.address, n, opts);
}

HistClusterResult BlockSplitter::cluster(const Buffer& hists, std::span<const uint32_t> index,
                                         uint32_t alphabet_size) {
  HistClusterResult out;
  const uint64_t k = index.size();
  if (k == 0) return out;
  if (k > kBlockSplitMaxSymbols / VBR_BS_MICRO) throw std::invalid_argument("block split: too many histograms");
  for (uint32_t i : index) {
    if ((VkDeviceSize(i) + 1) * alphabet_size * 4 > hists.size) {
      throw std::invalid_argument("block split: histogram index out of range");
    }
  }
  BlockSplitOptions o;
  o.alphabet_size = alphabet_size;
  o.switch_cost_q16 = 0;
  const BlockSplitResult r = impl_->run_common(0, uint32_t(k) * VBR_BS_MICRO, o, &hists, index);
  out.num_clusters = r.num_types;
  out.cluster_of.assign(k, 0);
  for (size_t b = 0; b < r.block_start.size(); ++b) {
    const uint32_t i0 = r.block_start[b] / VBR_BS_MICRO;
    const uint32_t i1 = (r.block_start[b] + r.block_len[b]) / VBR_BS_MICRO;
    for (uint32_t i = i0; i < i1 && i < k; ++i) out.cluster_of[i] = r.block_type[b];
  }
  out.cluster_hist = r.type_hist;
  out.bits_q16 = r.total_bits_q16;
  out.stats = r.stats;
  return out;
}

BlockSplitResult BlockSplitter::run(std::span<const uint16_t> symbols, const BlockSplitOptions& opts) {
  if (symbols.size() > kBlockSplitMaxSymbols) throw std::invalid_argument("block split: too many symbols");
  const uint32_t n = static_cast<uint32_t>(symbols.size());
  if (n == 0) return impl_->run(0, 0, opts);
  const Buffer& b = impl_->ensure(impl_->upload_b, VkDeviceSize(n) * 2);
  impl_->ctx.upload(b, symbols.data(), VkDeviceSize(n) * 2);
  return impl_->run(b.address, n, opts);
}

}  // namespace vbr
