// test_zopfli: q10/q11 tiled optimal parse (zopfli_*.comp) on the GPU vs the CPU reference.
// Per input: GPU match candidates (K = 8 Pareto, produced per segment) + dictionary candidates
// feed BOTH the GPU parser and the CPU reference (zopfli_ref.cpp); checks per pass that the
// GPU tile paths / histograms / cost tables / tokens / literals equal the CPU ones exactly, that
// the tokens expand to the input, and that vbr::CmdEncoder accepts them (no error bits). Reports
// estimated bits (order-0 entropy of the encoded symbols per 256 KiB + extra bits) for q10
// (1 pass), q11 (2 passes) and a q9-like greedy+lazy baseline, per Silesia file, and GPU
// throughput on 16-64 MiB (bench, no CPU work).
#include "cmd_encoder.h"
#include "cmdenc_ref.h"
#include "dict_matcher.h"
#include "gpu_timer.h"
#include "match_finder.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "zopfli_parser.h"
#include "zopfli_ref.h"

#include <brotli/encode.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace vbr;
using zref::U2;
using zref::U4;

namespace {

struct Options {
  uint32_t seg_kib = 2048;  // candidate / DP segment per submission (GPU job timeout)
  uint32_t R = 64;
  uint64_t silesia_cap = 0;  // 0 = whole files
  std::string dir = VBR_SILESIA_DIR;  // input files (--dir: any directory, e.g. JSON streams)
  bool silesia = true;
  std::string only;          // run only this Silesia file
  bool verbose = false;
  bool brotli = false;       // also report real libbrotli q9/q10/q11 sizes (slow)
  std::vector<uint32_t> bench_mib = {16, 64};
  int iters = 3;
  bool check = true;         // --no-check: benchmark only (no synthetic / per-file checks)
  uint32_t tt = 0;           // --tt L: the tile-per-subgroup DP prototype (zopfli_dp_tt_l<L>)
  uint32_t prof = 0;         // DP phase clocks (ZopfliVariant::prof: 1 realtime, 2 cycles)
  // DP configuration (defaults: the original test setup; production q10 = --K 4 --maxz10 64
  // --smask10 0, q11 = --R 512 --maxz11 150 --smask11 0xFFFFFFFF)
  uint32_t K = 8;
  uint32_t maxz[2] = {VBR_ZP_MAXZ_Q10, VBR_ZP_MAXZ_Q11};
  uint32_t smask[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
  uint32_t fast = 0;         // ZopfliVariant::fast (M7 Phase D Track 1 kernels)
};
uint32_t g_tt = 0;
uint32_t g_tt_skip = 0;  // --tt-skip L: zopfli_dp_tt_l8_sk (stage C, not bit-exact: use with --no-check)

struct Result {
  std::vector<BrotliToken> tokens;
  std::vector<uint8_t> lits;
  uint32_t fallback_seams = 0;
  bool ok = true;
};

struct Times {
  double index = 0, cands = 0, dp = 0, finish = 0, costs = 0;
};

class Runner {
 public:
  Runner(Context& c, uint32_t max_n, uint32_t seg, const Options& o)
      : ctx(c), mf(c), dm(c, tables()), zp(c, max_n), ce(c, ZopfliParser::token_cap(max_n)),
        max_n(max_n), seg(seg) {
    mp.K = o.K;
    mp.R = o.R;
    maxz[0] = o.maxz[0];
    maxz[1] = o.maxz[1];
    smask[0] = o.smask[0];
    smask[1] = o.smask[1];
    var.fast = o.fast;
    var.prof = o.prof;
    if (g_tt != 0) {  // the tile-per-subgroup DP replaces zopfli_dp (fast / prof do not apply)
      var = ZopfliVariant{};
      var.tt = g_tt;
      var.skip = g_tt == 8 ? g_tt_skip : 0;
      var.nokey = g_tt == 8 && getenv("TT_NOKEY") != nullptr;  // shader-stats probe only
    }
    zp.prepare_variant(var);
    data = c.create_device_buffer(VkDeviceSize(max_n) + 16);
    c.fill_zero(data);
    const uint32_t seg_pos = std::min(max_n, seg + VBR_ZP_WARM);
    cands = c.create_device_buffer(VkDeviceSize(seg_pos) * mp.K * 8);
    mcounts = c.create_device_buffer(seg_pos + 16);
    dcands = c.create_device_buffer(VkDeviceSize(max_n) * 8 + 8);
    const uint32_t cap = ZopfliParser::token_cap(max_n);
    tokens = c.create_device_buffer(VkDeviceSize(cap) * 16);
    lits = c.create_device_buffer(max_n + 16);
    counts = c.create_device_buffer(16);
    ce_out = c.create_device_buffer(VkDeviceSize(cap) * sizeof(CmdEncResult));
    ce_meta = c.create_device_buffer(sizeof(CmdEncMeta));
    ce_scratch = c.create_device_buffer(CmdEncoder::scratch_bytes(cap));
    ce_state = c.create_device_buffer(sizeof(CmdEncState));
    const PrefixCodeLUT lut = build_prefix_code_lut();
    const CmdEncMeta meta = cmdenc::make_meta(lut, tables().lut, 22, 0, 0, cmdenc::kRingStart);
    c.upload(ce_meta, &meta, sizeof(meta));
    mf.reserve(max_n);
  }
  ~Runner() {
    for (Buffer* b : {&data, &cands, &mcounts, &dcands, &tokens, &lits, &counts, &ce_out,
                      &ce_meta, &ce_scratch, &ce_state}) {
      ctx.destroy_buffer(*b);
    }
  }
  static const StaticTables& tables() {
    static const StaticTables st = build_static_tables();
    return st;
  }

  // Parses `in` with `passes` passes (1 = q10, 2 = q11). cpu: also run the CPU reference and
  // compare every stage; picks (optional): greedy baseline picks for [0, n).
  Result parse(const std::vector<uint8_t>& in, int passes, bool cpu, std::vector<zref::Pick>* picks,
               uint32_t region_tiles = VBR_ZP_DEFAULT_REGION_TILES) {
    Result res;
    const uint32_t n = uint32_t(in.size());
    const uint32_t nt = ZopfliParser::tiles(n);
    const uint8_t zeros[16] = {};
    if (n) ctx.upload(data, in.data(), n);
    ctx.upload(data, zeros, 16, n);
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      if (n) {
        mf.record_index(cmd, data.address, n);
        dm.record(cmd, data.address, n, dcands.address);
      }
      Context::cmd_barrier(cmd);
    });
    zref::Params p;
    p.K = mp.K;
    p.window = mp.window;
    p.max_zopfli_len = maxz[passes - 1];
    p.short_mask = smask[passes - 1];
    p.region_tiles = region_tiles;
    std::vector<MatchCandidate> dc, hc;
    std::vector<U2> cmain, cwarm;
    std::vector<uint32_t> ccosts;
    zref::Parse cp;
    if (cpu) {
      dc.resize(n);
      if (n) ctx.download(dcands, dc.data(), VkDeviceSize(n) * 8);
      cmain.assign(n, U2{});
      cwarm.assign(size_t(nt) * VBR_ZP_WARM, U2{});
    }
    const uint32_t seg_tiles = seg / VBR_ZP_TILE;
    for (int pass = 1; pass <= passes; ++pass) {
      for (uint32_t t0 = 0; t0 < nt; t0 += seg_tiles) {
        const uint32_t t1 = std::min(nt, t0 + seg_tiles);
        const uint32_t cb = ZopfliParser::domain_begin(t0), cend = std::min(n, t1 * VBR_ZP_TILE);
        ctx.submit_and_wait([&](VkCommandBuffer cmd) {
          mf.record_candidates(cmd, data.address, n, mp, cb, cend, cands.address, mcounts.address);
          zp.record_dp(cmd, dp_args(n, p, cb, cend, t0, t1, pass == 2));
        });
        if (!cpu) continue;
        hc.resize(size_t(cend - cb) * mp.K);
        ctx.download(cands, hc.data(), hc.size() * 8);
        const zref::CandView cv{hc.data(), cb, cend, dc.data()};
        zref::dp_tiles(in.data(), n, cv, p, pass == 2 ? ccosts.data() : nullptr, t0, t1, cmain,
                       cwarm);
        if (picks && pass == 1) {
          zref::greedy_picks(cv, mp.K, mp.window, n, t0 * VBR_ZP_TILE, cend, *picks);
        }
      }
      const bool hist = pass == 1 && passes == 2;
      ctx.submit_and_wait([&](VkCommandBuffer cmd) {
        zp.record_finish(cmd, finish_args(n, region_tiles, hist));
        if (hist) zp.record_costs(cmd, n, region_tiles);
      });
      if (zp.scan_error()) {
        std::printf("    FAIL: scan spin limit\n");
        res.ok = false;
      }
      if (cpu) {
        res.ok &= compare_dp(n, nt, cmain, cwarm, pass);
        zref::finish(in.data(), n, p, cmain, cwarm, hist, cp);
        std::vector<U4> gjoin(nt);
        if (nt) ctx.download(zp.join_buf(), gjoin.data(), VkDeviceSize(nt) * 16);
        res.ok &= check_eq("join", pass, gjoin, cp.join);
        if (hist) {
          ccosts = zref::costs_from_hist(cp.hist);
          std::vector<uint32_t> gh(cp.hist.size()), gc(cp.hist.size());
          if (!gh.empty()) {
            ctx.download(zp.hist_buf(), gh.data(), gh.size() * 4);
            ctx.download(zp.cost_buf(), gc.data(), gc.size() * 4);
          }
          res.ok &= check_eq("histograms", pass, gh, cp.hist);
          res.ok &= check_eq("cost tables", pass, gc, ccosts);
        }
      }
    }
    download_tokens(n, res);
    {
      std::vector<U4> gjoin(nt);
      if (nt) ctx.download(zp.join_buf(), gjoin.data(), VkDeviceSize(nt) * 16);
      for (uint32_t t = 1; t < nt; ++t) res.fallback_seams += gjoin[t].y != gjoin[t].x;
    }
    if (cpu) {
      res.ok &= check_tokens(res, cp);
    }
    return res;
  }

  // Encodes the tokens currently in `tokens` (from the last parse, or uploaded) with CmdEncoder.
  bool encode(const std::vector<BrotliToken>& tk, bool upload, std::vector<CmdEncResult>& r) {
    const uint32_t m = uint32_t(tk.size());
    if (upload && m) ctx.upload(tokens, tk.data(), VkDeviceSize(m) * 16);
    ce.run(CmdEncBuffers{tokens.address, ce_out.address, ce_meta.address, ce_scratch.address,
                         ce_state.address, m});
    CmdEncState st{};
    ctx.download(ce_state, &st, sizeof(st));
    r.resize(m);
    if (m) ctx.download(ce_out, r.data(), VkDeviceSize(m) * sizeof(CmdEncResult));
    if (st.error_bits != 0 || ce.scan_error() != 0) {
      std::printf("    FAIL: CmdEncoder error bits %08x\n", st.error_bits);
      return false;
    }
    return true;
  }

  // GPU-only timed run (candidates recomputed per segment and pass, as in parse()); one
  // submission per stage / segment (keeps every submission well under the GPU job timeout).
  Times bench(uint32_t n, int passes, uint64_t* prof = nullptr) {
    const uint32_t nt = ZopfliParser::tiles(n), seg_tiles = seg / VBR_ZP_TILE;
    test::GpuTimer tm(ctx, 3);
    auto timed = [&](const std::function<void(VkCommandBuffer)>& f0,
                     const std::function<void(VkCommandBuffer)>& f1, double& t0, double& t1) {
      ctx.submit_and_wait([&](VkCommandBuffer cmd) {
        tm.reset(cmd);
        tm.stamp(cmd, 0);
        f0(cmd);
        tm.stamp(cmd, 1);
        f1(cmd);
        tm.stamp(cmd, 2);
      });
      t0 += tm.ms(0, 1);
      t1 += tm.ms(1, 2);
    };
    zref::Params p;
    p.max_zopfli_len = maxz[passes - 1];
    p.short_mask = smask[passes - 1];
    if (prof) zp.reset_prof();
    Times t;
    double dummy = 0;
    timed(
        [&](VkCommandBuffer cmd) {
          mf.record_index(cmd, data.address, n);
          dm.record(cmd, data.address, n, dcands.address);
          Context::cmd_barrier(cmd);
        },
        [](VkCommandBuffer) {}, t.index, dummy);
    for (int pass = 1; pass <= passes; ++pass) {
      for (uint32_t t0 = 0; t0 < nt; t0 += seg_tiles) {
        const uint32_t t1 = std::min(nt, t0 + seg_tiles);
        const uint32_t cb = ZopfliParser::domain_begin(t0);
        const uint32_t cend = std::min(n, t1 * VBR_ZP_TILE);
        timed(
            [&](VkCommandBuffer cmd) {
              mf.record_candidates(cmd, data.address, n, mp, cb, cend, cands.address,
                                   mcounts.address);
            },
            [&](VkCommandBuffer cmd) {
              zp.record_dp(cmd, dp_args(n, p, cb, cend, t0, t1, pass == 2));
            },
            t.cands, t.dp);
      }
      const bool hist = pass == 1 && passes == 2;
      timed([&](VkCommandBuffer cmd) { zp.record_finish(cmd, finish_args(n, p.region_tiles, hist)); },
            [&](VkCommandBuffer cmd) {
              if (hist) zp.record_costs(cmd, n, p.region_tiles);
            },
            t.finish, t.costs);
    }
    if (prof) zp.read_prof(prof);
    return t;
  }

  void upload_input(const std::vector<uint8_t>& in) {
    const uint8_t zeros[16] = {};
    ctx.upload(data, in.data(), in.size());
    ctx.upload(data, zeros, 16, in.size());
  }

 private:
  ZopfliDpArgs dp_args(uint32_t n, const zref::Params& p, uint32_t cb, uint32_t cend, uint32_t t0,
                       uint32_t t1, bool use_costs) const {
    ZopfliDpArgs a;
    a.n = n;
    a.K = mp.K;
    a.cand_base = cb;
    a.cand_end = cend;
    a.tile_begin = t0;
    a.tile_end = t1;
    a.window = mp.window;
    a.max_zopfli_len = p.max_zopfli_len;
    a.short_mask = p.short_mask;
    a.variant = var;
    a.region_tiles = p.region_tiles;
    a.use_costs = use_costs;
    a.data = data.address;
    a.cands = cands.address;
    a.dcands = dcands.address;
    return a;
  }
  ZopfliFinishArgs finish_args(uint32_t n, uint32_t region_tiles, bool hist) const {
    ZopfliFinishArgs f;
    f.n = n;
    f.region_tiles = region_tiles;
    f.window = mp.window;
    f.collect_hist = hist;
    f.data = data.address;
    f.tokens = tokens.address;
    f.lits = lits.address;
    f.counts = counts.address;
    return f;
  }

  template <class V>
  static bool check_eq(const char* what, int pass, const V& g, const V& c) {
    if (g.size() == c.size() && std::equal(g.begin(), g.end(), c.begin())) return true;
    size_t i = 0;
    while (i < std::min(g.size(), c.size()) && g[i] == c[i]) ++i;
    std::printf("    FAIL pass %d: GPU %s != CPU (sizes %zu/%zu, first diff at %zu)\n", pass, what,
                g.size(), c.size(), i);
    return false;
  }

  bool compare_dp(uint32_t n, uint32_t nt, const std::vector<U2>& cm, const std::vector<U2>& cw,
                  int pass) {
    std::vector<U2> gm(n), gw(size_t(nt) * VBR_ZP_WARM);
    if (n) ctx.download(zp.main_buf(), gm.data(), VkDeviceSize(n) * 8);
    if (!gw.empty()) ctx.download(zp.warm_buf(), gw.data(), gw.size() * 8);
    bool ok = check_eq("tile paths (main)", pass, gm, cm);
    // warm entries of tile 0 are never written by either side
    for (uint32_t i = 0; i < VBR_ZP_WARM && i < gw.size(); ++i) gw[i] = cw[i];
    ok &= check_eq("tile paths (warm)", pass, gw, cw);
    if (!ok) {
      for (size_t i = 0; i < gm.size(); ++i) {
        if (!(gm[i] == cm[i])) {
          std::printf("      main[%zu]: gpu (%08x,%08x) cpu (%08x,%08x)\n", i, gm[i].x, gm[i].y,
                      cm[i].x, cm[i].y);
          break;
        }
      }
    }
    return ok;
  }

  void download_tokens(uint32_t n, Result& res) {
    ZopfliCounts c{};
    ctx.download(counts, &c, sizeof(c));
    res.tokens.resize(c.num_tokens);
    res.lits.resize(c.num_literals);
    if (c.num_tokens) ctx.download(tokens, res.tokens.data(), VkDeviceSize(c.num_tokens) * 16);
    if (c.num_literals) ctx.download(lits, res.lits.data(), c.num_literals);
    (void)n;
  }

  static bool check_tokens(const Result& r, const zref::Parse& cp) {
    auto same = [](const BrotliToken& a, const BrotliToken& b) {
      return std::memcmp(&a, &b, sizeof(a)) == 0;
    };
    bool ok = r.tokens.size() == cp.tokens.size() &&
              std::equal(r.tokens.begin(), r.tokens.end(), cp.tokens.begin(), same);
    if (!ok) {
      size_t i = 0;
      while (i < std::min(r.tokens.size(), cp.tokens.size()) && same(r.tokens[i], cp.tokens[i])) ++i;
      std::printf("    FAIL: GPU tokens != CPU (%zu vs %zu, first diff %zu)\n", r.tokens.size(),
                  cp.tokens.size(), i);
    }
    if (r.lits != cp.lits) {
      std::printf("    FAIL: GPU literals != CPU (%zu vs %zu)\n", r.lits.size(), cp.lits.size());
      ok = false;
    }
    return ok;
  }

  Context& ctx;
  MatchFinder mf;
  DictMatcher dm;
  ZopfliParser zp;
  CmdEncoder ce;
  MatchFindParams mp;
  uint32_t maxz[2] = {}, smask[2] = {};
  ZopfliVariant var;
  uint32_t max_n, seg;
  Buffer data, cands, mcounts, dcands, tokens, lits, counts, ce_out, ce_meta, ce_scratch, ce_state;
};

}  // namespace

namespace {

// ZopfliParser::read_prof sums (all iterations): realtime ticks per 4-node chunk per chunk node
// (mean over the node's subgroups) and the slot's share of the subgroup DP time.
void print_prof(int q, const uint64_t* b) {
  const uint64_t S = b[0];
  if (S == 0 || S > 512) return;
  const uint32_t waves = uint32_t(512 / S);
  const double chunks = double(b[1 + 15]);
  if (chunks <= 0) return;
  static const char* nm[15] = {"setup", "X1", "B1wait", "X2ring", "probes", "short23", "B2wait",
                               "scan", "A", "B3wait", "B", "BBwait", "C", "B4wait", "out"};
  double tot = 0;
  for (uint32_t w = 0; w < waves && w < 64; ++w) {
    for (int k = 0; k < 15; ++k) tot += double(b[1 + 16 * w + k]);
  }
  std::printf("  prof q%d: subgroup %llu, %.0f chunks, %.1f ticks/chunk | ticks/chunk node0/1/2/3 (share):",
              q, (unsigned long long)S, chunks, tot / waves / chunks);
  for (int k = 0; k < 15; ++k) {
    double nodev[4] = {}, all = 0;
    uint32_t cnt[4] = {};
    for (uint32_t w = 0; w < waves && w < 64; ++w) {
      const uint32_t qq = uint32_t(w * S / 128);
      const double v = double(b[1 + 16 * w + k]);
      if (qq < 4) {
        nodev[qq] += v;
        ++cnt[qq];
      }
      all += v;
    }
    if (all == 0) continue;
    std::printf(" %s=", nm[k]);
    for (int qq = 0; qq < 4; ++qq) std::printf("%s%.1f", qq ? "/" : "", cnt[qq] ? nodev[qq] / cnt[qq] / chunks : 0.0);
    std::printf("(%.1f%%)", 100.0 * all / tot);
  }
  std::printf("\n");
}

std::vector<uint8_t> read_file(const std::filesystem::path& f, uint64_t cap) {
  std::ifstream is(f, std::ios::binary);
  std::vector<uint8_t> v((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
  if (cap && v.size() > cap) v.resize(cap);
  return v;
}

std::vector<uint8_t> gen(const std::string& kind, size_t n, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<uint8_t> v(n);
  if (kind == "random") {
    for (auto& b : v) b = uint8_t(rng());
  } else if (kind == "zeros") {
    std::fill(v.begin(), v.end(), 0);
  } else if (kind == "text") {
    static const char* words[] = {"the ", "of ", "and ", "brotli ", "compression ", "Vulkan ",
                                  "shortest ", "path, ", "GPU. ", "dictionary ", "tile ",
                                  "seam\n", "time ", "people ", "world ", "information "};
    size_t i = 0;
    while (i < n) {
      const char* w = words[rng() % 16];
      for (size_t k = 0; w[k] && i < n; ++k) v[i++] = uint8_t(w[k]);
    }
  } else {  // mixed: random blocks, repeats at many distances, short-period runs
    size_t i = 0;
    while (i < n) {
      const uint32_t mode = uint32_t(rng() % 4), len = uint32_t(1 + rng() % 3000);
      for (uint32_t k = 0; k < len && i < n; ++k, ++i) {
        if (mode == 0 || i < 64) v[i] = uint8_t(rng());
        else if (mode == 1) v[i] = v[i - 1 - (rng() % 4 == 0 ? 0 : 0) - (i % 7 == 0 ? 2 : 0)];
        else if (mode == 2) v[i] = v[i - std::min<size_t>(i, 1 + (seed % 50000))];
        else v[i] = uint8_t("abcabcabd"[k % 9]);
      }
    }
  }
  return v;
}

bool g_verbose = false;

struct Eval {
  double bits = 0;  // order-0 estimate
  double ctx = 0;   // context-modelled literal estimate
  bool ok = true;
};

Eval evaluate(Runner& r, const std::vector<uint8_t>& in, const std::vector<BrotliToken>& tk,
              const std::vector<uint8_t>& lits, const char* tag) {
  Eval e;
  std::vector<uint8_t> out;
  size_t bad = 0;
  if (!zref::expand(tk, lits, out, &bad) || out != in) {
    std::printf("    FAIL %s: tokens do not expand to the input (token %zu, out %zu / %zu)\n", tag,
                bad, out.size(), in.size());
    e.ok = false;
  }
  for (const BrotliToken& t : tk) {
    if (t.copy_len != 0 && !(t.dist_or_dict & 0x80000000u) && t.copy_len < 2) e.ok = false;
  }
  std::vector<CmdEncResult> enc;
  e.ok &= r.encode(tk, true, enc);
  if (g_verbose && e.ok) {
    uint64_t sc[17] = {}, implicit = 0, cmds = 0, explicit_extra = 0;
    for (const CmdEncResult& x : enc) {
      if (x.cmd & VBR_CE_F_SKIP) continue;
      ++cmds;
      if (!(x.cmd & VBR_CE_F_INSERT_ONLY) && (x.cmd & VBR_CE_CMD_MASK) < 128) ++implicit;
      if (x.cmd & VBR_CE_F_HAS_DIST) {
        ++sc[std::min<uint32_t>(x.dist_sym, 16)];
        if (x.dist_sym >= 16) explicit_extra += (x.nbits >> 16) & 0xFF;
      }
    }
    std::printf("    %-6s cmds %llu implicit %llu explicit %llu (avg extra %.1f) short:", tag,
                (unsigned long long)cmds, (unsigned long long)implicit,
                (unsigned long long)sc[16], sc[16] ? double(explicit_extra) / sc[16] : 0.0);
    for (int i = 0; i < 16; ++i) std::printf(" %llu", (unsigned long long)sc[i]);
    std::printf("\n");
  }
  if (e.ok) {
    static const PrefixCodeLUT lut = build_prefix_code_lut();
    const zref::Estimate est =
        zref::estimate_bits(in.data(), tk, lits, enc, 256 * 1024, lut.context_lut);
    e.bits = est.order0;
    e.ctx = est.ctx;
  }
  return e;
}

bool unit_checks() {
  bool ok = true;
  for (uint64_t x = 1; x < (1ull << 32); x = x * 3 / 2 + 1) {
    const long double ex = std::log2((long double)x) * 65536.0L;
    const long double got = vbr_zp_log2_q16(uint32_t(x));
    if (std::fabs((double)(ex - got)) > 1.01) {
      std::printf("FAIL log2_q16(%llu) = %u, expected %.2Lf\n", (unsigned long long)x,
                  vbr_zp_log2_q16(uint32_t(x)), ex);
      ok = false;
    }
  }
  const DictLUT& lut = Runner::tables().lut;
  for (uint32_t wl = 4; wl <= 24; ++wl) ok &= vbr_zp_ndbits(wl) == lut.size_bits_by_length[wl];
  const PrefixCodeLUT pl = build_prefix_code_lut();
  for (uint32_t c = 0; c < 24; ++c) {
    ok &= vbr_zp_ins_extra(c) == pl.insert_len_extra[c];
    ok &= vbr_zp_copy_extra(c) == pl.copy_len_extra[c];
  }
  std::printf("unit checks (log2_q16, NDBITS, extra bits): %s\n", ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--seg-kib") o.seg_kib = std::max(4u, uint32_t(std::atoi(next())));
    else if (a == "--R") o.R = uint32_t(std::atoi(next()));
    else if (a == "--silesia-cap") o.silesia_cap = std::strtoull(next(), nullptr, 0);
    else if (a == "--no-silesia") o.silesia = false;
    else if (a == "--dir") o.dir = next();
    else if (a == "--tt") o.tt = g_tt = uint32_t(std::atoi(next()));
    else if (a == "--tt-skip") g_tt_skip = uint32_t(std::atoi(next()));
    else if (a == "--prof" || a == "--profc") {
      o.prof = a == "--prof" ? 1 : 2;
      setenv("VBR_SHADER_CLOCK", "1", 1);  // shaderDeviceClock for the DP clocks
    }
    else if (a == "--K") o.K = uint32_t(std::atoi(next()));
    else if (a == "--maxz10") o.maxz[0] = uint32_t(std::atoi(next()));
    else if (a == "--maxz11") o.maxz[1] = uint32_t(std::atoi(next()));
    else if (a == "--smask10") o.smask[0] = uint32_t(std::strtoul(next(), nullptr, 0));
    else if (a == "--smask11") o.smask[1] = uint32_t(std::strtoul(next(), nullptr, 0));
    else if (a == "--fast") o.fast = uint32_t(std::strtoul(next(), nullptr, 0));
    else if (a == "--no-int64") setenv("VBR_ZP_NO_INT64", "1", 1);  // portable zopfli_dp
    else if (a == "--no-check") o.check = false;
    else if (a == "--only") o.only = next();
    else if (a == "-v") o.verbose = g_verbose = true;
    else if (a == "--brotli") o.brotli = true;
    else if (a == "--iters") o.iters = std::max(1, std::atoi(next()));
    else if (a == "--bench") {
      o.bench_mib.clear();
      std::string s = next();
      for (size_t p = 0; p < s.size();) {
        const size_t q = s.find(',', p);
        const uint32_t v = uint32_t(std::atoi(s.substr(p, q - p).c_str()));
        if (v) o.bench_mib.push_back(v);
        p = q == std::string::npos ? s.size() : q + 1;
      }
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 1;
    }
  }
  std::unique_ptr<Context> ctx;
  try {
    ctx = Context::create();
  } catch (const std::exception& e) {
    std::printf("zopfli SKIPPED: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  std::printf("device: %s (subgroup %u, validation %s)\n", ctx->info().name.c_str(),
              ctx->info().subgroup_size, ctx->validation_enabled() ? "on" : "off");
  bool ok = unit_checks();
  {
    const ZopfliParser probe(*ctx);
    std::printf("zopfli_dp variant: %s\n", g_tt != 0 ? "tile-per-subgroup prototype (zopfli_dp_tt)"
                                         : probe.dp_int64() ? "int64 shared atomics (zopfli_dp_i64)"
                                                            : "portable 32-bit (zopfli_dp)");
    if (g_tt != 0) std::printf("zopfli_dp_tt lanes per tile: %u\n", g_tt);
  }
  try {
    std::vector<std::filesystem::path> files;
    // --dir: a directory or a comma-separated list of directories / files
    for (size_t p0 = 0; o.silesia && p0 < o.dir.size();) {
      const size_t p1 = std::min(o.dir.find(',', p0), o.dir.size());
      const std::filesystem::path sdir(o.dir.substr(p0, p1 - p0));
      p0 = p1 + 1;
      if (std::filesystem::is_regular_file(sdir)) {
        files.push_back(sdir);
      } else if (std::filesystem::is_directory(sdir)) {
        for (auto& e : std::filesystem::directory_iterator(sdir)) {
          if (e.is_regular_file() && (o.only.empty() || e.path().filename() == o.only)) {
            files.push_back(e.path());
          }
        }
      }
    }
    std::sort(files.begin(), files.end());
    uint64_t max_n = 2u << 20;
    for (auto& f : files) {
      uint64_t s = std::filesystem::file_size(f);
      if (o.silesia_cap) s = std::min(s, o.silesia_cap);
      max_n = std::max(max_n, s);
    }
    for (uint32_t m : o.bench_mib) max_n = std::max<uint64_t>(max_n, uint64_t(m) << 20);
    Runner r(*ctx, uint32_t(max_n), (o.seg_kib / 4) * 4096, o);
    std::printf("DP config: K %u R %u maxz q10/q11 %u/%u short_mask q10/q11 %08x/%08x fast %u prof %d\n",
                o.K, o.R, o.maxz[0], o.maxz[1], o.smask[0], o.smask[1], o.fast, int(o.prof));

    std::printf("synthetic inputs (GPU vs CPU every stage, expansion, CmdEncoder):\n");
    const size_t sizes[] = {0, 1, 5, 4095, 4096, 4097, 4352, 8205, 70001, 300000, 1u << 20};
    const char* kinds[] = {"random", "zeros", "text", "mixed"};
    uint64_t seed = 1;
    for (const char* kind : kinds) {
      if (!o.check) break;
      for (size_t n : sizes) {
        const std::vector<uint8_t> in = gen(kind, n, ++seed);
        for (int passes = 1; passes <= 2; ++passes) {
          const uint32_t rt = (n == 300000) ? 1 : VBR_ZP_DEFAULT_REGION_TILES;
          Result res = r.parse(in, passes, true, nullptr, rt);
          const Eval ev = evaluate(r, in, res.tokens, res.lits, kind);
          const bool pass_ok = res.ok && ev.ok;
          ok &= pass_ok;
          if (!pass_ok || n == (1u << 20)) {
            std::printf("  %-6s n=%-8zu q%d tokens=%-7zu lits=%-8zu seams-fallback=%u bits=%.0f %s\n",
                        kind, n, passes == 1 ? 10 : 11, res.tokens.size(), res.lits.size(),
                        res.fallback_seams, ev.bits, pass_ok ? "ok" : "FAIL");
          }
        }
      }
    }
    std::printf("  %s\n", ok ? "all synthetic cases ok" : "SOME SYNTHETIC CASES FAILED");

    if (!files.empty() && o.check) {
      std::printf("Silesia: estimated compressed BYTES per file (CPU reference checked).\n"
                  "  o0  = order-0 literal entropy per 256 KiB; ctx = literal entropy with RFC 7932\n"
                  "  context modeling (best of 4 modes per 256 KiB); both + command / distance\n"
                  "  symbol entropy + extra bits (CmdEncoder symbols). fb = q11 fallback seams.%s\n",
                  o.brotli ? "\n  libbrotli = real BrotliEncoderCompress sizes (lgwin 22)" : "");
      std::printf("  %-8s %9s | %9s %9s %9s %7s %7s | %9s %9s %9s %7s %7s | %5s",
                  "file", "bytes", "o0 greedy", "o0 q10", "o0 q11", "q10/gr", "q11/gr",
                  "ctx gr", "ctx q10", "ctx q11", "q10/gr", "q11/gr", "fb");
      if (o.brotli) std::printf(" | %9s %9s %9s", "brotli q9", "q10", "q11");
      std::printf("\n");
      double tot[6] = {}, btot[3] = {};
      uint64_t tn = 0;
      for (auto& f : files) {
        const std::vector<uint8_t> in = read_file(f, o.silesia_cap);
        std::vector<zref::Pick> picks(in.size());
        Result q10 = r.parse(in, 1, true, &picks);
        Result q11 = r.parse(in, 2, true, nullptr);
        std::vector<BrotliToken> gt;
        std::vector<uint8_t> gl;
        zref::greedy_parse(in.data(), uint32_t(in.size()), picks, gt, gl);
        const Eval eg = evaluate(r, in, gt, gl, "greedy");
        const Eval e10 = evaluate(r, in, q10.tokens, q10.lits, "q10");
        const Eval e11 = evaluate(r, in, q11.tokens, q11.lits, "q11");
        // Gate: q11 <= greedy per file and q10 <= greedy on the corpus total (context-modelled
        // estimate); a file where q10 > greedy is flagged but not failed (static pass-1 costs).
        const bool fok = q10.ok && q11.ok && eg.ok && e10.ok && e11.ok && e11.ctx <= eg.ctx;
        ok &= fok;
        std::printf("  %-8s %9zu | %9.0f %9.0f %9.0f %6.2f%% %6.2f%% | %9.0f %9.0f %9.0f %6.2f%% "
                    "%6.2f%% | %5u",
                    f.filename().c_str(), in.size(), eg.bits / 8, e10.bits / 8, e11.bits / 8,
                    100.0 * e10.bits / eg.bits, 100.0 * e11.bits / eg.bits, eg.ctx / 8,
                    e10.ctx / 8, e11.ctx / 8, 100.0 * e10.ctx / eg.ctx, 100.0 * e11.ctx / eg.ctx,
                    q11.fallback_seams);
        if (o.brotli) {
          for (int q = 9; q <= 11; ++q) {
            size_t osz = BrotliEncoderMaxCompressedSize(in.size());
            std::vector<uint8_t> ob(osz);
            BrotliEncoderCompress(q, 22, BROTLI_MODE_GENERIC, in.size(), in.data(), &osz, ob.data());
            std::printf(" %s%9zu", q == 9 ? "| " : "", osz);
            btot[q - 9] += double(osz);
          }
        }
        std::printf(" %s%s\n", fok ? "ok" : "FAIL", e10.ctx > eg.ctx ? " (q10>gr)" : "");
        if (o.verbose) {
          auto st = [](const char* nm, const std::vector<BrotliToken>& tk, size_t nl) {
            size_t copies = 0, dict = 0, clen = 0;
            for (const BrotliToken& t : tk) {
              if (!t.copy_len) continue;
              ++copies;
              clen += t.copy_len;
              dict += (t.dist_or_dict >> 31) != 0;
            }
            std::printf("    %-6s tokens %zu copies %zu (dict %zu) avg copy %.2f literals %zu\n", nm,
                        tk.size(), copies, dict, copies ? double(clen) / copies : 0.0, nl);
          };
          st("greedy", gt, gl.size());
          st("q10", q10.tokens, q10.lits.size());
          st("q11", q11.tokens, q11.lits.size());
        }
        const double v[6] = {eg.bits, e10.bits, e11.bits, eg.ctx, e10.ctx, e11.ctx};
        for (int i = 0; i < 6; ++i) tot[i] += v[i];
        tn += in.size();
      }
      std::printf("  %-8s %9llu | %9.0f %9.0f %9.0f %6.2f%% %6.2f%% | %9.0f %9.0f %9.0f %6.2f%% "
                  "%6.2f%% |      ",
                  "total", (unsigned long long)tn, tot[0] / 8, tot[1] / 8, tot[2] / 8,
                  100.0 * tot[1] / tot[0], 100.0 * tot[2] / tot[0], tot[3] / 8, tot[4] / 8,
                  tot[5] / 8, 100.0 * tot[4] / tot[3], 100.0 * tot[5] / tot[3]);
      if (o.brotli) std::printf(" | %9.0f %9.0f %9.0f", btot[0], btot[1], btot[2]);
      const bool tok = tot[4] <= tot[3] && tot[5] <= tot[3];
      std::printf(" %s\n", tok ? "ok" : "FAIL (corpus total q10/q11 > greedy)");
      ok &= tok;
    }

    for (uint32_t mib : o.bench_mib) {
      const uint32_t n = mib << 20;
      std::vector<uint8_t> in;
      for (auto& f : files) {
        if (in.size() >= n) break;
        const std::vector<uint8_t> v = read_file(f, n - in.size());
        in.insert(in.end(), v.begin(), v.end());
      }
      if (in.size() < n) {
        const std::vector<uint8_t> v = gen("mixed", n - in.size(), 99);
        in.insert(in.end(), v.begin(), v.end());
      }
      r.upload_input(in);
      for (int passes = 1; passes <= 2; ++passes) {
        Times best;
        double best_total = 1e30;
        std::vector<uint64_t> prof(ZopfliParser::kZpProfWords, 0);
        for (int it = 0; it < o.iters; ++it) {
          const Times t = r.bench(n, passes, o.prof ? prof.data() : nullptr);
          const double tot = t.index + t.cands + t.dp + t.finish + t.costs;
          if (tot < best_total) {
            best_total = tot;
            best = t;
          }
        }
        const double parse_ms = best.dp + best.finish + best.costs;
        std::printf("bench %u MiB q%d: index+dict %.1f ms, candidates %.1f ms, DP %.1f ms, "
                    "finish %.1f ms, costs %.2f ms | parse %.1f MB/s, end-to-end %.1f MB/s\n",
                    mib, passes == 1 ? 10 : 11, best.index, best.cands, best.dp, best.finish,
                    best.costs, n / 1e3 / parse_ms, n / 1e3 / best_total);
        if (o.prof) print_prof(passes == 1 ? 10 : 11, prof.data());
      }
    }
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    ok = false;
  }
  const uint32_t verr = ctx->validation_error_count();
  std::printf("validation errors: %u\n", verr);
  if (verr) ok = false;
  std::printf("%s\n", ok ? "zopfli: PASS" : "zopfli: FAIL");
  return ok ? 0 : 1;
}
