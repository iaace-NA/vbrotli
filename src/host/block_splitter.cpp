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
// Greedy steps ("selects") recorded per submission of a single-group clustering level. A group
// of c clusters finishes within c selects (each one merges or ends the group), so a level of
// c <= kClusterItersMaxSubmit clusters always converges in its first submission; selects after
// convergence are GPU-side no-ops (cselect exits on gstate.done, the indirect cpairs ROW
// dispatch has 0 groups).
constexpr uint32_t kClusterItersMaxSubmit = 512;

// Compute -> compute (+ indirect-argument read) dependency; narrower than Context::cmd_barrier.
void cs_barrier(VkCommandBuffer cmd) { Context::cmd_compute_barrier(cmd); }

uint32_t groups_for(uint64_t items) {
  return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(items, 1), VBR_BS_MAX_GROUPS_X));
}

VkDeviceSize align16(VkDeviceSize x) { return (x + 15) & ~VkDeviceSize(15); }

}  // namespace

// Shared part: pipelines + the log2 table; one default job for run() / cluster().
struct BlockSplitter::Impl {
  Context& ctx;
  Pipeline hist, pairs, select, merge, labels, cpairs, cselect, ccompact, final;
  Pipeline dpinit, dppass, dpclust, dpfinal;  // DP splitter
  Buffer log2_table;
  Buffer upload_b;  // run(span): uploaded symbols (grow-only)
  BlockSplitJob* job = nullptr;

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
    dpinit = make("block_split_dpinit.spv");
    // The DP pass is one long serial loop per subgroup: wave32 reductions are cheaper where
    // available (any subgroup size gives the same labels).
    const uint32_t dp_sg = sg != 0 ? sg
                           : (ctx.info().min_subgroup_size <= 32 && ctx.info().max_subgroup_size >= 32 ? 32u : 0u);
    dppass = ctx.create_compute_pipeline(shader_path("block_split_dp.spv"), sizeof(BsPush), {}, dp_sg);
    dpclust = make("block_split_dpclust.spv");
    dpfinal = make("block_split_dpfinal.spv");
    const auto& tab = block_split_log2_table();
    log2_table = ctx.create_device_buffer(tab.size() * sizeof(uint32_t));
    ctx.upload(log2_table, tab.data(), tab.size() * sizeof(uint32_t));
  }

  ~Impl() {
    for (Pipeline* p : {&hist, &pairs, &select, &merge, &labels, &cpairs, &cselect, &ccompact, &final, &dpinit,
                         &dppass, &dpclust, &dpfinal}) {
      ctx.destroy_pipeline(*p);
    }
    ctx.destroy_buffer(log2_table);
    ctx.destroy_buffer(upload_b);
  }

  // Runs one job to completion with its own submissions (the single-job path).
  void drive(BlockSplitJob& j) {
    while (!j.done()) {
      ctx.submit_and_wait([&](VkCommandBuffer cmd) {
        j.record_step(cmd);
        Context::cmd_host_read_barrier(cmd);
      });
      j.finish_step();
    }
  }
};

struct BlockSplitJob::Impl {
  BlockSplitter::Impl& sp;
  Context& ctx;
  Buffer desc_buf, state_buf;

  // Grow-only scratch buffers.
  struct Scratch {
    Buffer buf;
    VkDeviceSize cap = 0;
  };
  Scratch hist_b, cost_b, dirty_b, pdelta_b, pcombo_b, blist0_b, blist1_b, merges_b, parent_b,
      label_b, clist0_b, clist1_b, cmat_b, alive_b, rbest_b, rbestd_b, gstate_b, firstkey_b,
      typeof_b, runlabel_b, outblocks_b, outtypes_b, outhist_b, dphist_b, dpins_b, dplabel_b, dpaux_b;
  Buffer up_h, rb_h;  // host: desc + initial state upload / readback

  // Run parameters.
  bool cluster_mode = false;
  Buffer hists{};
  std::vector<uint32_t> index;
  uint32_t A = 0, n = 0, m = 0;
  bool want_hist = true;
  uint64_t g_max = 1;
  // Readback layout.
  VkDeviceSize rb_gstate = 0, rb_blocks = 0, rb_types = 0, rb_hist = 0, rb_bytes = 0;

  // State machine.
  // kLevel steps end with the level's compaction (and, for the final single-group level, the
  // final stage), recorded speculatively: the host only uses their results once the readback
  // shows that every group of the level is done.
  enum Phase { kIdle, kStart, kRounds, kLevel, kFinal, kDp, kDpMore, kDone } phase = kIdle;
  // DP splitter run (phase kDp: everything in one step; kDpMore: re-read an overflowing block list).
  bool dp = false;
  uint32_t dp_pre = 0, dp_post = 0, rb_cap = 0;
  VkDeviceSize dp_hist_bytes = 0;
  uint32_t dp_samples = 0, dp_stride = 0, dp_nchunks = 0, dp_ntiles = 0;
  bool labels_init_pending = false;
  bool start_pending = false;  // cluster mode: the kStart commands open the first stage-3 step
  uint32_t recorded = 0;
  uint32_t k = 0, bsel = 0, c = 0, csel = 0;
  bool forced = false;
  bool level_final = false;  // the current level is the final (single-group) stage
  uint32_t level_before = 0;
  uint32_t S = 0, G = 0, p2 = 0, selects = 0, chunk = 0;
  bool single = false, first = false;
  BlockSplitResult res;
  std::chrono::steady_clock::time_point t0, t1, t2;

  Impl(BlockSplitter::Impl& s) : sp(s), ctx(s.ctx) {
    desc_buf = ctx.create_device_buffer(sizeof(BsDesc));
    state_buf = ctx.create_device_buffer(sizeof(BsState), VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    up_h = ctx.create_host_buffer(align16(sizeof(BsDesc)) + sizeof(BsState));
  }

  ~Impl() {
    for (Scratch* s : all_scratch()) ctx.destroy_buffer(s->buf);
    ctx.destroy_buffer(desc_buf);
    ctx.destroy_buffer(state_buf);
    ctx.destroy_buffer(up_h);
    ctx.destroy_buffer(rb_h);
  }

  std::vector<Scratch*> all_scratch() {
    return {&hist_b,   &cost_b,   &dirty_b,   &pdelta_b,  &pcombo_b,    &blist0_b,
            &blist1_b, &merges_b, &parent_b,  &label_b,   &clist0_b,    &clist1_b,
            &cmat_b,   &alive_b,  &rbest_b,   &rbestd_b,  &gstate_b,    &firstkey_b,
            &typeof_b, &runlabel_b, &outblocks_b, &outtypes_b, &outhist_b, &dphist_b, &dpins_b, &dplabel_b, &dpaux_b};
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

  BsPush push(uint32_t mode = 0, uint32_t p0 = 0, uint32_t p1 = 0, uint32_t p2v = 0) const {
    BsPush p{};
    p.desc = desc_buf.address;
    p.mode = mode;
    p.p0 = p0;
    p.p1 = p1;
    p.p2 = p2v;
    return p;
  }

  const BsState& rb_state() const { return *static_cast<const BsState*>(rb_h.mapped); }

  void start(VkDeviceAddress sym_addr, uint32_t nsym, const BlockSplitOptions& opts,
             const Buffer* h, std::span<const uint32_t> idx, bool with_hist);
  void record_step(VkCommandBuffer cmd);
  void finish_step();
  bool start_dp(VkDeviceAddress sym_addr, const BlockSplitOptions& opts, int64_t cswitch);
  void record_dp(VkCommandBuffer cmd);
  void record_dp_readback(VkCommandBuffer cmd, uint32_t blocks);
  void finish_dp();
  void record_rounds(VkCommandBuffer cmd, uint32_t rounds) const {
    for (uint32_t r = 0; r < rounds; ++r) {
      const BsPush p = push();
      Context::cmd_dispatch_indirect(cmd, sp.pairs, &p, state_buf.buffer, offsetof(BsState, pair_args));
      cs_barrier(cmd);
      Context::cmd_dispatch(cmd, sp.select, &p, 1);
      cs_barrier(cmd);
      Context::cmd_dispatch_indirect(cmd, sp.merge, &p, state_buf.buffer, offsetof(BsState, merge_args));
      cs_barrier(cmd);
    }
  }
  void copy_state(VkCommandBuffer cmd) const {
    const VkBufferCopy r{state_buf.offset, rb_h.offset, sizeof(BsState)};
    Context::cmd_copy(cmd, state_buf.buffer, rb_h.buffer, {&r, 1});
  }
  void begin_level(uint32_t s_, uint32_t target, bool fin) {
    S = s_;
    G = (c + S - 1) / S;
    p2 = S | (target << 16);
    // Every group finishes within S selects, all recorded at once (one step): multi-group
    // levels always; a single group (its ROW dispatch indirect, 0 groups once done, so trailing
    // selects are nearly free) up to kClusterItersMaxSubmit per step.
    single = G == 1;
    selects = 0;
    chunk = single ? std::min(S, kClusterItersMaxSubmit) : S;
    first = true;
    level_final = fin;
    level_before = c;
    phase = kLevel;
  }
  // After the adjacent stage or a finished multi-group level: the next level, or the final
  // stage (as its own step only when fewer than 2 clusters skip the final level).
  void next_after_clusters() {
    if (c > VBR_BS_FINAL_MAX) {
      begin_level(VBR_BS_GROUP, forced ? VBR_BS_GROUP_FORCED_TARGET : VBR_BS_GROUP, false);
      return;
    }
    res.stats.clusters_before_final = c;
    if (c >= 2) {
      begin_level(c, VBR_BS_MAX_TYPES, true);
      return;
    }
    t2 = std::chrono::steady_clock::now();
    phase = kFinal;
  }
  // Stage-3 entry once the block list is known (k blocks in blist[bsel]).
  void begin_clustering(uint32_t rounds) {
    t1 = std::chrono::steady_clock::now();
    res.stats.merge_rounds = rounds;
    res.stats.blocks_after_merge = k;
    c = k;
    csel = 0;
    forced = false;
    labels_init_pending = true;
    next_after_clusters();
  }
  void record_start(VkCommandBuffer cmd);
  // Stage 4 on clist[cl_sel] with c_push clusters (VBR_BS_NONE: BsState::num_clusters).
  void record_final(VkCommandBuffer cmd, uint32_t cl_sel, uint32_t c_push);
  void finish_final();
};

void BlockSplitJob::Impl::start(VkDeviceAddress sym_addr, uint32_t nsym,
                                const BlockSplitOptions& opts, const Buffer* h,
                                std::span<const uint32_t> idx, bool with_hist) {
  const uint32_t Av = opts.alphabet_size;
  if (Av == 0 || Av > VBR_BS_MAX_ALPHABET) {
    throw std::invalid_argument("block split: alphabet size must be 1.." +
                                std::to_string(VBR_BS_MAX_ALPHABET));
  }
  if (nsym > kBlockSplitMaxSymbols) throw std::invalid_argument("block split: too many symbols");
  const int64_t cswitch = opts.switch_cost_q16 >= 0 ? opts.switch_cost_q16 : default_switch_cost_q16(Av);

  res = BlockSplitResult{};
  res.alphabet_size = Av;
  A = Av;
  n = nsym;
  want_hist = with_hist;
  cluster_mode = h != nullptr;
  hists = h != nullptr ? *h : Buffer{};
  index.assign(idx.begin(), idx.end());
  labels_init_pending = false;
  start_pending = false;
  recorded = 0;
  dp = false;
  if (n == 0) {
    phase = kDone;
    return;
  }
  if (!cluster_mode && opts.dp_passes_pre > 0 && start_dp(sym_addr, opts, cswitch)) return;

  m = (n + VBR_BS_MICRO - 1) / VBR_BS_MICRO;
  const VkDeviceSize m64 = m + VBR_BS_GROUP;
  res.stats.micro_blocks = m;

  BsDesc d{};
  d.symbols = sym_addr;
  d.log2_table = sp.log2_table.address;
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
  // Size clustering buffers for the worst case of this m up front (so desc is uploaded once).
  {
    g_max = (uint64_t(m) + VBR_BS_GROUP - 1) / VBR_BS_GROUP;
    const uint64_t final_c = std::min<uint64_t>(m, VBR_BS_FINAL_MAX);
    const uint64_t cmat_entries =
        std::max<uint64_t>(g_max * VBR_BS_GROUP * VBR_BS_GROUP, final_c * final_c);
    d.cmat = ensure(cmat_b, cmat_entries * 8).address;
    d.gstate = ensure(gstate_b, std::max<uint64_t>(g_max, 1) * sizeof(BsGroupState)).address;
  }

  BsState st0{};
  st0.pair_args[0] = m >= 2 ? groups_for(m - 1) : 0;
  st0.pair_args[1] = st0.pair_args[2] = 1;
  st0.merge_args[0] = 0;
  st0.merge_args[1] = st0.merge_args[2] = 1;
  st0.num_blocks = m;
  st0.converged = m >= 2 ? 0 : 1;
  if (cluster_mode) {  // cluster-only: no adjacent merging
    st0.pair_args[0] = 0;
    st0.converged = 1;
  }
  std::memcpy(up_h.mapped, &d, sizeof(d));
  std::memcpy(static_cast<uint8_t*>(up_h.mapped) + align16(sizeof(BsDesc)), &st0, sizeof(st0));
  vmaFlushAllocation(ctx.allocator(), up_h.allocation, 0, VK_WHOLE_SIZE);

  // Readback layout: state | gstate[g_max] | out_blocks[2m] | out_types[m] | out_hist.
  rb_gstate = align16(sizeof(BsState));
  rb_blocks = rb_gstate + align16(std::max<uint64_t>(g_max, 1) * sizeof(BsGroupState));
  rb_types = rb_blocks + align16(VkDeviceSize(m) * 8);
  rb_hist = rb_types + align16(VkDeviceSize(m) * 4);
  rb_bytes = rb_hist + (want_hist ? VkDeviceSize(VBR_BS_MAX_TYPES) * A * 4 : 0);
  if (rb_h.size < rb_bytes) {
    ctx.destroy_buffer(rb_h);
    rb_h = ctx.create_host_buffer(rb_bytes, true);
  }
  t0 = std::chrono::steady_clock::now();
  if (cluster_mode) {
    // Nothing to read back after the start (no adjacent merging: k = m blocks in blist0).
    start_pending = true;
    k = m;
    bsel = 0;
    begin_clustering(0);
    return;
  }
  phase = kStart;
}

void BlockSplitJob::Impl::record_start(VkCommandBuffer cmd) {
  const VkBufferCopy rd{up_h.offset, desc_buf.offset, sizeof(BsDesc)};
  Context::cmd_copy(cmd, up_h.buffer, desc_buf.buffer, {&rd, 1});
  const VkBufferCopy rs{up_h.offset + align16(sizeof(BsDesc)), state_buf.offset, sizeof(BsState)};
  Context::cmd_copy(cmd, up_h.buffer, state_buf.buffer, {&rs, 1});
  Context::cmd_barrier(cmd);
  if (cluster_mode) {
    std::vector<VkBufferCopy> regions(m);
    for (uint32_t i = 0; i < m; ++i) {
      regions[i].srcOffset = hists.offset + VkDeviceSize(index[i]) * A * 4;
      regions[i].dstOffset = hist_b.buf.offset + VkDeviceSize(i) * A * 4;
      regions[i].size = VkDeviceSize(A) * 4;
    }
    Context::cmd_copy(cmd, hists.buffer, hist_b.buf.buffer, regions);
    Context::cmd_barrier(cmd);
    const BsPush p = push(1);
    Context::cmd_dispatch(cmd, sp.hist, &p, groups_for(m));
    cs_barrier(cmd);
  } else {
    const BsPush p = push();
    Context::cmd_dispatch(cmd, sp.hist, &p, groups_for(m));
    cs_barrier(cmd);
    if (m >= 2) record_rounds(cmd, kRoundsFirstSubmit);
  }
  Context::cmd_barrier(cmd);
}

void BlockSplitJob::Impl::record_final(VkCommandBuffer cmd, uint32_t cl_sel, uint32_t c_push) {
  Context::cmd_fill(cmd, firstkey_b.buf.buffer, firstkey_b.buf.offset, VkDeviceSize(m) * 4, 0);
  Context::cmd_barrier(cmd);
  const BsPush pr = push(VBR_BS_FINAL_RUNS, bsel, k);
  Context::cmd_dispatch(cmd, sp.final, &pr, 1);
  Context::cmd_barrier(cmd);
  const BsPush pt = push(VBR_BS_FINAL_TYPES, cl_sel, c_push);
  Context::cmd_dispatch(cmd, sp.final, &pt, 1);
  Context::cmd_barrier(cmd);
  const BsPush pe = push(VBR_BS_FINAL_EMIT);
  Context::cmd_dispatch(cmd, sp.final, &pe, groups_for((uint64_t(k) + VBR_BS_WG - 1) / VBR_BS_WG));
  Context::cmd_barrier(cmd);
  Context::cmd_barrier(cmd);
  copy_state(cmd);
  VkBufferCopy r{outblocks_b.buf.offset, rb_h.offset + rb_blocks, VkDeviceSize(m) * 8};
  Context::cmd_copy(cmd, outblocks_b.buf.buffer, rb_h.buffer, {&r, 1});
  r = VkBufferCopy{outtypes_b.buf.offset, rb_h.offset + rb_types, VkDeviceSize(m) * 4};
  Context::cmd_copy(cmd, outtypes_b.buf.buffer, rb_h.buffer, {&r, 1});
  if (want_hist) {
    r = VkBufferCopy{outhist_b.buf.offset, rb_h.offset + rb_hist, VkDeviceSize(VBR_BS_MAX_TYPES) * A * 4};
    Context::cmd_copy(cmd, outhist_b.buf.buffer, rb_h.buffer, {&r, 1});
  }
}

void BlockSplitJob::Impl::record_step(VkCommandBuffer cmd) {
  ++res.stats.submits;
  if (start_pending) {
    // Cluster mode: the start has nothing to report (no adjacent merging), so it opens the
    // first stage-3 step instead of taking a host round trip of its own.
    record_start(cmd);
    start_pending = false;
  }
  if (labels_init_pending && (phase == kLevel || phase == kFinal)) {
    // Stage 3 start (the single-job run used its own submission for it).
    const BsPush p = push(VBR_BS_LABELS_INIT, bsel, k);
    Context::cmd_dispatch(cmd, sp.labels, &p, groups_for((uint64_t(k) + VBR_BS_WG - 1) / VBR_BS_WG));
    Context::cmd_barrier(cmd);
    labels_init_pending = false;
  }
  switch (phase) {
    case kStart:  // (split mode)
      record_start(cmd);
      copy_state(cmd);
      break;
    case kRounds:
      if (recorded > m + kRoundsPerSubmit) throw std::runtime_error("block split: merge rounds did not converge");
      record_rounds(cmd, kRoundsPerSubmit);
      recorded += kRoundsPerSubmit;
      Context::cmd_barrier(cmd);
      copy_state(cmd);
      break;
    case kLevel: {
      uint32_t iters = chunk;
      if (first) {
        const BsPush pa = push(VBR_BS_CPAIRS_ALL, csel, c, S);
        Context::cmd_dispatch(cmd, sp.cpairs, &pa, groups_for(uint64_t(G) * S * S));
        cs_barrier(cmd);
        const BsPush ps = push(VBR_BS_CSELECT_FIRST, csel, c, p2);
        Context::cmd_dispatch(cmd, sp.cselect, &ps, groups_for(G));
        cs_barrier(cmd);
        --iters;
      }
      for (uint32_t it = 0; it < iters; ++it) {
        const BsPush pr = push(VBR_BS_CPAIRS_ROW, csel, c, S);
        if (single) {
          Context::cmd_dispatch_indirect(cmd, sp.cpairs, &pr, state_buf.buffer, offsetof(BsState, cpairs_args));
        } else {
          Context::cmd_dispatch(cmd, sp.cpairs, &pr, groups_for(uint64_t(G) * S));
        }
        cs_barrier(cmd);
        const BsPush ps = push(VBR_BS_CSELECT_NEXT, csel, c, p2);
        Context::cmd_dispatch(cmd, sp.cselect, &ps, groups_for(G));
        cs_barrier(cmd);
      }
      Context::cmd_barrier(cmd);
      // The level's compaction (labels -> roots, alive clusters -> clist[csel ^ 1], their count
      // -> BsState::num_clusters), recorded whether or not the level converges in this step:
      // until it has, the host ignores it and the next step re-runs it; it writes nothing the
      // level reads (clist[csel], alive, cmat, row bests, hist, cost, parent, gstate).
      const BsPush pl = push(VBR_BS_LABELS_RESOLVE, 0, k, S + 1);
      Context::cmd_dispatch(cmd, sp.labels, &pl, groups_for((uint64_t(k) + VBR_BS_WG - 1) / VBR_BS_WG));
      Context::cmd_barrier(cmd);
      const BsPush pc = push(0, csel, c);
      Context::cmd_dispatch(cmd, sp.ccompact, &pc, 1);
      Context::cmd_barrier(cmd);
      Context::cmd_barrier(cmd);
      // The final level is followed by stage 4 (cluster count from the state, same caveat); a
      // multi-group level's successor depends on the compacted count, read back here.
      if (level_final) {
        record_final(cmd, csel ^ 1u, VBR_BS_NONE);
      } else {
        copy_state(cmd);
      }
      const VkBufferCopy r{gstate_b.buf.offset, rb_h.offset + rb_gstate, VkDeviceSize(G) * sizeof(BsGroupState)};
      Context::cmd_copy(cmd, gstate_b.buf.buffer, rb_h.buffer, {&r, 1});
      break;
    }
    case kDp:
      record_dp(cmd);
      break;
    case kDpMore:
      record_dp_readback(cmd, rb_cap);  // rb_cap = num_runs
      break;
    case kFinal:  // (fewer than 2 clusters: no final level)
      record_final(cmd, csel, c);
      break;
    default:
      throw std::logic_error("BlockSplitJob::record_step: job is not running");
  }
}

void BlockSplitJob::Impl::finish_step() {
  vmaInvalidateAllocation(ctx.allocator(), rb_h.allocation, 0, VK_WHOLE_SIZE);
  switch (phase) {
    case kDp:
    case kDpMore:
      finish_dp();
      return;
    case kStart:
    case kRounds: {
      const BsState& st = rb_state();
      if (phase == kStart) recorded = kRoundsFirstSubmit;
      if (!st.converged) {
        phase = kRounds;
        return;
      }
      k = st.num_blocks;
      bsel = st.list_sel;
      begin_clustering(st.rounds);
      return;
    }
    case kLevel: {
      first = false;
      selects += chunk;
      const auto* gs = reinterpret_cast<const BsGroupState*>(static_cast<const uint8_t*>(rb_h.mapped) + rb_gstate);
      bool all_done = true;
      for (uint32_t g = 0; g < G; ++g) all_done = all_done && gs[g].done != 0;
      if (!all_done) {
        // Only a single-group level can get here (a multi-group level records its bound S at
        // once); the next step records up to the rest of the bound.
        if (!single || selects >= S) throw std::runtime_error("block split: clustering did not converge");
        chunk = std::min(S - selects, kClusterItersMaxSubmit);
        return;
      }
      // Converged in this step: its compaction (and final stage) results are valid.
      uint64_t alive = 0;
      for (uint32_t g = 0; g < G; ++g) alive += gs[g].alive_count;
      csel ^= 1u;
      c = rb_state().num_clusters;
      if (c != alive) throw std::runtime_error("block split: inconsistent cluster count");
      if (!level_final) {
        ++res.stats.cluster_levels;
        forced = uint64_t(c) * 4 > uint64_t(level_before) * 3;
        next_after_clusters();
        return;
      }
      t2 = std::chrono::steady_clock::now();
      finish_final();
      return;
    }
    case kFinal:
      finish_final();
      return;
    default:
      throw std::logic_error("BlockSplitJob::finish_step: job is not running");
  }
}

void BlockSplitJob::Impl::finish_final() {
  const BsState& st = rb_state();
  const uint32_t runs = st.num_runs;
  if (runs > m || st.num_types > VBR_BS_MAX_TYPES) throw std::runtime_error("block split: bad final state");
  const uint8_t* base = static_cast<const uint8_t*>(rb_h.mapped);
  const uint32_t* blocks = reinterpret_cast<const uint32_t*>(base + rb_blocks);
  const uint32_t* types = reinterpret_cast<const uint32_t*>(base + rb_types);
  res.block_type.assign(types, types + runs);
  if (want_hist) {
    const uint32_t* hh = reinterpret_cast<const uint32_t*>(base + rb_hist);
    res.type_hist.assign(hh, hh + size_t(st.num_types) * A);
  }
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
  phase = kDone;
}

// ---- DP splitter ---------------------------------------------------------------------------
bool BlockSplitJob::Impl::start_dp(VkDeviceAddress sym_addr, const BlockSplitOptions& opts, int64_t cswitch) {
  // libbrotli's per-category constants (block_splitter.c).
  const bool lit = A <= 256, cmd = A >= 704;
  const uint32_t per_code = lit ? 544u : cmd ? 530u : 544u;
  const uint32_t stride = lit ? 70u : 40u;
  const uint32_t max_codes = std::clamp<uint32_t>(opts.dp_max_codes, 2u, VBR_BS_DP_TMAX);
  if (cswitch >= (int64_t(1) << 24)) throw std::invalid_argument("block split: DP switch cost must be < 2^24 (Q16)");
  const uint32_t nh = std::min(n / per_code + 1u, max_codes);
  if (nh < 2 || n <= stride + 1) return false;
  dp = true;
  dp_pre = opts.dp_passes_pre;
  dp_post = std::max<uint32_t>(opts.dp_passes_post, 1u);
  uint64_t refine = 2ull * n / stride + 100;
  refine = ((refine + nh - 1) / nh) * nh;
  const uint64_t samples = nh + refine;
  if (samples * stride > 0xFFFFFFFFull) throw std::invalid_argument("block split: too many symbols for the DP splitter");

  m = (n + VBR_BS_MICRO - 1) / VBR_BS_MICRO;
  res.stats.micro_blocks = 0;
  dp_hist_bytes = VkDeviceSize(VBR_BS_DP_TMAX) * A * 4;
  BsDpDesc d{};
  d.symbols = sym_addr;
  d.log2_table = sp.log2_table.address;
  d.hist0 = ensure(dphist_b, 2 * dp_hist_bytes).address;
  d.hist1 = d.hist0 + dp_hist_bytes;
  d.ins = ensure(dpins_b, VkDeviceSize(A) * VBR_BS_DP_TMAX * 4).address;
  d.labels = ensure(dplabel_b, VkDeviceSize(n)).address;
  d.out_blocks = ensure(outblocks_b, VkDeviceSize(n) * 8).address;
  d.out_types = ensure(outtypes_b, VkDeviceSize(n) * 4).address;
  d.out_hist = ensure(outhist_b, std::max<VkDeviceSize>(VkDeviceSize(VBR_BS_MAX_TYPES) * A * 4, dp_hist_bytes)).address;
  d.state = state_buf.address;
  d.n = n;
  d.alphabet = A;
  d.nh = nh;
  d.stride = stride;
  d.samples = uint32_t(samples);
  d.nchunks = (n + VBR_BS_DP_CHUNK - 1) / VBR_BS_DP_CHUNK;
  d.ntiles = (n + VBR_BS_DP_FTILE - 1) / VBR_BS_DP_FTILE;
  d.aux = ensure(dpaux_b, (VkDeviceSize(d.ntiles) + 2 * VBR_BS_DP_TMAX) * 4).address;
  dp_ntiles = d.ntiles;
  d.switch_cost = cswitch;
  static_assert(sizeof(BsDpDesc) <= sizeof(BsDesc), "desc buffer holds either descriptor");
  BsState st0{};
  std::memcpy(up_h.mapped, &d, sizeof(d));
  std::memcpy(static_cast<uint8_t*>(up_h.mapped) + align16(sizeof(BsDesc)), &st0, sizeof(st0));
  vmaFlushAllocation(ctx.allocator(), up_h.allocation, 0, VK_WHOLE_SIZE);
  dp_samples = uint32_t(samples);
  dp_stride = stride;
  dp_nchunks = d.nchunks;

  // Readback: state | out_blocks[2 * cap] | out_types[cap] | out_hist; a longer block list is
  // re-read in a second step (kDpMore).
  rb_cap = std::min<uint32_t>(n, std::max<uint32_t>(1024u, n / 64u));
  rb_gstate = align16(sizeof(BsState));
  rb_blocks = rb_gstate;
  rb_types = rb_blocks + align16(VkDeviceSize(rb_cap) * 8);
  rb_hist = rb_types + align16(VkDeviceSize(rb_cap) * 4);
  rb_bytes = rb_hist + (want_hist ? dp_hist_bytes : 0);
  if (rb_h.size < rb_bytes) {
    ctx.destroy_buffer(rb_h);
    rb_h = ctx.create_host_buffer(rb_bytes, true);
  }
  phase = kDp;
  t0 = std::chrono::steady_clock::now();
  return true;
}

void BlockSplitJob::Impl::record_dp_readback(VkCommandBuffer cmd, uint32_t blocks) {
  copy_state(cmd);
  VkBufferCopy r{outblocks_b.buf.offset, rb_h.offset + rb_blocks, VkDeviceSize(blocks) * 8};
  Context::cmd_copy(cmd, outblocks_b.buf.buffer, rb_h.buffer, {&r, 1});
  r = VkBufferCopy{outtypes_b.buf.offset, rb_h.offset + rb_types, VkDeviceSize(blocks) * 4};
  Context::cmd_copy(cmd, outtypes_b.buf.buffer, rb_h.buffer, {&r, 1});
  if (want_hist) {
    r = VkBufferCopy{outhist_b.buf.offset, rb_h.offset + rb_hist, dp_hist_bytes};
    Context::cmd_copy(cmd, outhist_b.buf.buffer, rb_h.buffer, {&r, 1});
  }
}

void BlockSplitJob::Impl::record_dp(VkCommandBuffer cmd) {
  const VkBufferCopy rd{up_h.offset, desc_buf.offset, sizeof(BsDpDesc)};
  Context::cmd_copy(cmd, up_h.buffer, desc_buf.buffer, {&rd, 1});
  const VkBufferCopy rs{up_h.offset + align16(sizeof(BsDesc)), state_buf.offset, sizeof(BsState)};
  Context::cmd_copy(cmd, up_h.buffer, state_buf.buffer, {&rs, 1});
  Context::cmd_fill(cmd, dphist_b.buf.buffer, dphist_b.buf.offset, 2 * dp_hist_bytes, 0);
  Context::cmd_barrier(cmd);
  {
    const BsPush p = push(VBR_BS_DPI_INIT);
    Context::cmd_dispatch(cmd, sp.dpinit, &p, groups_for((uint64_t(dp_samples) * dp_stride + VBR_BS_WG - 1) / VBR_BS_WG));
    cs_barrier(cmd);
  }
  uint32_t cur = 0;  // histogram set holding the current codes
  const uint32_t passes = dp_pre + dp_post;
  for (uint32_t pass = 0; pass < passes; ++pass) {
    if (pass == dp_pre) {
      const BsPush pc = push(0, cur);
      Context::cmd_dispatch(cmd, sp.dpclust, &pc, 1);
      cs_barrier(cmd);
    }
    const BsPush pcst = push(VBR_BS_DPI_COST, cur);
    Context::cmd_dispatch(cmd, sp.dpinit, &pcst, VBR_BS_DP_TMAX);
    cs_barrier(cmd);
    const BsPush pp = push(0, cur);
    Context::cmd_dispatch(cmd, sp.dppass, &pp, groups_for(dp_nchunks));
    cs_barrier(cmd);
    cur ^= 1u;
  }
  const uint32_t final_modes[5] = {VBR_BS_DPF_COUNT, VBR_BS_DPF_SCAN, VBR_BS_DPF_EMIT, VBR_BS_DPF_TYPES, VBR_BS_DPF_LEN};
  for (uint32_t fm : final_modes) {
    const BsPush pf = push(fm, cur);
    const uint32_t groups = fm == VBR_BS_DPF_SCAN || fm == VBR_BS_DPF_TYPES ? 1u
                            : fm == VBR_BS_DPF_LEN ? groups_for((uint64_t(n) + VBR_BS_WG - 1) / VBR_BS_WG)
                                                   : groups_for(dp_ntiles);
    Context::cmd_dispatch(cmd, sp.dpfinal, &pf, groups);
    cs_barrier(cmd);
  }
  Context::cmd_barrier(cmd);
  record_dp_readback(cmd, rb_cap);
}

void BlockSplitJob::Impl::finish_dp() {
  const BsState& st = rb_state();
  const uint32_t runs = st.num_runs;
  if (runs == 0 || runs > n || st.num_types == 0 || st.num_types > VBR_BS_DP_TMAX) {
    throw std::runtime_error("block split: bad DP splitter state");
  }
  if (runs > rb_cap) {
    if (phase == kDpMore) throw std::runtime_error("block split: DP block list readback");
    rb_cap = runs;
    rb_types = rb_blocks + align16(VkDeviceSize(rb_cap) * 8);
    rb_hist = rb_types + align16(VkDeviceSize(rb_cap) * 4);
    rb_bytes = rb_hist + (want_hist ? dp_hist_bytes : 0);
    if (rb_h.size < rb_bytes) {
      ctx.destroy_buffer(rb_h);  // kDpMore re-reads the state too
      rb_h = ctx.create_host_buffer(rb_bytes, true);
    }
    phase = kDpMore;
    return;
  }
  const uint8_t* base = static_cast<const uint8_t*>(rb_h.mapped);
  const uint32_t* blocks = reinterpret_cast<const uint32_t*>(base + rb_blocks);
  const uint32_t* types = reinterpret_cast<const uint32_t*>(base + rb_types);
  res.block_type.assign(types, types + runs);
  res.block_start.resize(runs);
  res.block_len.resize(runs);
  uint64_t covered = 0;
  for (uint32_t r = 0; r < runs; ++r) {
    res.block_start[r] = blocks[2 * r];
    res.block_len[r] = blocks[2 * r + 1];
    if (res.block_start[r] != covered || res.block_len[r] == 0 || res.block_type[r] >= st.num_types) {
      throw std::runtime_error("block split: DP splitter produced an invalid block list");
    }
    covered += res.block_len[r];
  }
  if (covered != n) throw std::runtime_error("block split: DP splitter blocks do not cover the stream");
  if (want_hist) {
    const uint32_t* hh = reinterpret_cast<const uint32_t*>(base + rb_hist);
    res.type_hist.assign(hh, hh + size_t(st.num_types) * A);
  }
  const auto t3 = std::chrono::steady_clock::now();
  using ms = std::chrono::duration<double, std::milli>;
  res.stats.gpu_ms = ms(t3 - t0).count();
  res.stats.final_ms = res.stats.gpu_ms;
  res.num_types = st.num_types;
  res.total_bits_q16 = st.total_bits;
  res.single_block_bits_q16 = st.single_bits;
  res.types_bits_q16 = st.types_bits;
  res.fell_back_to_single = st.fallback != 0;
  phase = kDone;
}

BlockSplitJob::BlockSplitJob(BlockSplitter& splitter) : impl_(new Impl(*splitter.impl_)) {}
BlockSplitJob::~BlockSplitJob() { delete impl_; }

void BlockSplitJob::start_split(VkDeviceAddress symbols, uint32_t n, const BlockSplitOptions& opts,
                                bool want_type_hist) {
  impl_->start(symbols, n, opts, nullptr, {}, want_type_hist);
}

void BlockSplitJob::start_cluster(const Buffer& hists, std::span<const uint32_t> index,
                                  uint32_t alphabet_size, bool want_type_hist) {
  const uint64_t k = index.size();
  if (k > kBlockSplitMaxSymbols / VBR_BS_MICRO) throw std::invalid_argument("block split: too many histograms");
  for (uint32_t i : index) {
    if ((VkDeviceSize(i) + 1) * alphabet_size * 4 > hists.size) {
      throw std::invalid_argument("block split: histogram index out of range");
    }
  }
  BlockSplitOptions o;
  o.alphabet_size = alphabet_size;
  o.switch_cost_q16 = 0;
  impl_->start(0, uint32_t(k) * VBR_BS_MICRO, o, &hists, index, want_type_hist);
}

bool BlockSplitJob::done() const { return impl_->phase == Impl::kDone || impl_->phase == Impl::kIdle; }
void BlockSplitJob::record_step(VkCommandBuffer cmd) { impl_->record_step(cmd); }
void BlockSplitJob::finish_step() { impl_->finish_step(); }
const BlockSplitResult& BlockSplitJob::result() const { return impl_->res; }

HistClusterResult BlockSplitJob::cluster_result() const {
  const BlockSplitResult& r = impl_->res;
  HistClusterResult out;
  const uint64_t k = impl_->index.size();
  if (k == 0) return out;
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

void BlockSplitJob::memory_report(std::vector<std::pair<std::string, uint64_t>>& out,
                                  const std::string& prefix) const {
  out.emplace_back(prefix + "desc", impl_->desc_buf.size);
  out.emplace_back(prefix + "state", impl_->state_buf.size);
  static const char* names[] = {"hist", "cost", "dirty", "pdelta", "pcombo", "blist0", "blist1",
                                "merges", "parent", "label", "clist0", "clist1", "cmat", "alive",
                                "rbest", "rbestd", "gstate", "firstkey", "typeof", "runlabel",
                                "outblocks", "outtypes", "outhist", "dphist", "dpins", "dplabel", "dpaux"};
  const std::vector<Impl::Scratch*> sc = impl_->all_scratch();
  for (size_t i = 0; i < sc.size(); ++i) out.emplace_back(prefix + names[i], sc[i]->buf.size);
  out.emplace_back(prefix + "host_up", impl_->up_h.size);
  out.emplace_back(prefix + "host_readback", impl_->rb_h.size);
}

BlockSplitter::BlockSplitter(Context& ctx, uint32_t required_subgroup_size)
    : impl_(new Impl(ctx, required_subgroup_size)) {
  impl_->job = new BlockSplitJob(*this);
}
BlockSplitter::~BlockSplitter() {
  delete impl_->job;
  delete impl_;
}

void BlockSplitter::memory_report(std::vector<std::pair<std::string, uint64_t>>& out,
                                  const std::string& prefix) const {
  out.emplace_back(prefix + "log2_table", impl_->log2_table.size);
  out.emplace_back(prefix + "upload", impl_->upload_b.size);
  impl_->job->memory_report(out, prefix);
}

BlockSplitResult BlockSplitter::run(const Buffer& symbols, uint32_t n, const BlockSplitOptions& opts) {
  if (n != 0 && symbols.size < VkDeviceSize(n) * 2) throw std::invalid_argument("block split: symbol buffer too small");
  impl_->job->start_split(symbols.address, n, opts, true);
  impl_->drive(*impl_->job);
  return impl_->job->result();
}

HistClusterResult BlockSplitter::cluster(const Buffer& hists, std::span<const uint32_t> index,
                                         uint32_t alphabet_size) {
  if (index.empty()) return HistClusterResult{};
  impl_->job->start_cluster(hists, index, alphabet_size, true);
  impl_->drive(*impl_->job);
  return impl_->job->cluster_result();
}

BlockSplitResult BlockSplitter::run(std::span<const uint16_t> symbols, const BlockSplitOptions& opts) {
  if (symbols.size() > kBlockSplitMaxSymbols) throw std::invalid_argument("block split: too many symbols");
  const uint32_t n = static_cast<uint32_t>(symbols.size());
  if (n == 0) return run(Buffer{}, 0, opts);
  if (impl_->upload_b.size < VkDeviceSize(n) * 2) {
    impl_->ctx.destroy_buffer(impl_->upload_b);
    impl_->upload_b = impl_->ctx.create_device_buffer(std::max<VkDeviceSize>(VkDeviceSize(n) * 2, 16));
  }
  impl_->ctx.upload(impl_->upload_b, symbols.data(), VkDeviceSize(n) * 2);
  return run(impl_->upload_b, n, opts);
}

}  // namespace vbr
