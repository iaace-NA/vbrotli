// test_cmdenc — Milestone 3 command encoder (cmd_encode.comp via vbr::CmdEncoder).
//
// For random and adversarial token streams (profiles x NPOSTFIX/NDIRECT x lgwin, edge sizes,
// two chained meta-blocks) checks:
//   1. sequential CPU reference == libbrotli's own encoder functions (oracle);
//   2. GPU results + state == CPU reference, bit for bit;
//   3. RFC 7932 decoder-side semantic round trip of the GPU symbols == tokens;
// plus the closed-form length codes vs. the PrefixCodeLUT tables, a malformed-token stream
// (GPU == CPU error flags), and a timed benchmark (tokens/s).
// Exit: 0 pass, 1 fail, 77 no Vulkan device.
//
// Usage: test_cmdenc [--count N] [--bench N] [--iters K] [--seed S]

#include "cmd_encoder.h"
#include "cmdenc_ref.h"
#include "rfc7932_tables.h"

#include "common/transform.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

using namespace vbr;
using namespace vbr::cmdenc;

namespace {

struct GpuRunner {
  Context& ctx;
  CmdEncoder enc;
  Buffer tokens, out, meta, scratch, state;
  uint32_t cap = 0;

  GpuRunner(Context& c, uint32_t max_n) : ctx(c), enc(c, max_n) {
    meta = ctx.create_device_buffer(sizeof(CmdEncMeta));
    state = ctx.create_device_buffer(sizeof(CmdEncState));
  }
  ~GpuRunner() {
    for (Buffer* b : {&tokens, &out, &meta, &scratch, &state}) ctx.destroy_buffer(*b);
  }
  void ensure(uint32_t n) {
    if (n <= cap && tokens.buffer) return;
    for (Buffer* b : {&tokens, &out, &scratch}) ctx.destroy_buffer(*b);
    cap = std::max(n, 1u);
    tokens = ctx.create_device_buffer(VkDeviceSize(cap) * sizeof(BrotliToken));
    out = ctx.create_device_buffer(VkDeviceSize(cap) * sizeof(CmdEncResult));
    scratch = ctx.create_device_buffer(CmdEncoder::scratch_bytes(cap));
  }
  CmdEncBuffers bufs(uint32_t n) const {
    return CmdEncBuffers{tokens.address, out.address, meta.address, scratch.address,
                         state.address, n};
  }
  void upload(const std::vector<BrotliToken>& t, const CmdEncMeta& m) {
    ensure(uint32_t(t.size()));
    if (!t.empty()) ctx.upload(tokens, t.data(), t.size() * sizeof(BrotliToken));
    ctx.upload(meta, &m, sizeof(m));
  }
  void download(size_t n, std::vector<CmdEncResult>& r, CmdEncState& s) {
    r.assign(n, CmdEncResult{});
    if (n) ctx.download(out, r.data(), n * sizeof(CmdEncResult));
    ctx.download(state, &s, sizeof(s));
  }
  void run(const std::vector<BrotliToken>& t, const CmdEncMeta& m, std::vector<CmdEncResult>& r,
           CmdEncState& s) {
    upload(t, m);
    enc.run(bufs(uint32_t(t.size())));
    download(t.size(), r, s);
  }
};

bool same(const CmdEncResult& a, const CmdEncResult& b) {
  return std::memcmp(&a, &b, sizeof(a)) == 0;
}

// Meaningful CmdEncState fields only: pad0 is padding and may hold stale bytes when the GPU
// has not written the whole struct (e.g. n == 0), so it must not take part in the comparison.
bool same_state(const CmdEncState& a, const CmdEncState& b) {
  return std::memcmp(a.ring_out, b.ring_out, sizeof(a.ring_out)) == 0 &&
         a.error_bits == b.error_bits && a.num_commands == b.num_commands &&
         a.num_pushes == b.num_pushes;
}

void print_res(const char* tag, const CmdEncResult& r) {
  std::printf("      %s cmd=%08x ins=%u copy=%u nbits=%06x dsym=%u dextra=%u\n", tag, r.cmd,
              r.ins_extra, r.copy_extra, r.nbits, r.dist_sym, r.dist_extra);
}

// Index of the first differing result (or -1), with a diagnostic print.
long first_diff(const std::vector<BrotliToken>& tok, const std::vector<CmdEncResult>& a,
                const std::vector<CmdEncResult>& b, const char* na, const char* nb) {
  for (size_t i = 0; i < a.size(); ++i) {
    if (!same(a[i], b[i])) {
      const BrotliToken& t = tok[i];
      std::printf("    mismatch at token %zu (off=%u lit=%u copy=%u dist=%08x)\n", i,
                  t.out_offset, t.lit_len, t.copy_len, t.dist_or_dict);
      print_res(na, a[i]);
      print_res(nb, b[i]);
      return long(i);
    }
  }
  return -1;
}

struct Stats {
  uint64_t cmds = 0, implicit = 0, dict = 0, direct = 0, insert_only = 0, skip = 0;
  uint64_t short_hist[16] = {};
  void add(const std::vector<CmdEncResult>& r, uint32_t ndirect) {
    for (const CmdEncResult& x : r) {
      if (x.cmd & VBR_CE_F_SKIP) { ++skip; continue; }
      ++cmds;
      if (x.cmd & VBR_CE_F_DICT) ++dict;
      if (x.cmd & VBR_CE_F_INSERT_ONLY) ++insert_only;
      if (!(x.cmd & VBR_CE_F_INSERT_ONLY) && (x.cmd & VBR_CE_CMD_MASK) < 128u) ++implicit;
      if (x.cmd & VBR_CE_F_HAS_DIST) {
        if (x.dist_sym < 16u) ++short_hist[x.dist_sym];
        else if (x.dist_sym < 16u + ndirect) ++direct;
      }
    }
  }
};

struct Env {
  const PrefixCodeLUT* lut;
  const StaticTables* tables;
  const BrotliTransforms* transforms;
  GpuRunner* gpu;
  Stats total;
};

// Full check of one stream. Returns false on any failure.
bool check_stream(Env& env, const char* name, const std::vector<BrotliToken>& tokens,
                  const CmdEncMeta& meta, CmdEncState* state_out = nullptr) {
  std::vector<CmdEncResult> ref, lb, gpu;
  CmdEncState sref{}, sgpu{};
  encode_reference(tokens, meta, ref, sref);
  encode_libbrotli(tokens, meta, lb);
  env.gpu->run(tokens, meta, gpu, sgpu);
  bool ok = true;
  std::string err;
  if (sref.error_bits != 0u) {
    std::printf("    reference flagged errors %x on a valid stream\n", sref.error_bits);
    ok = false;
  }
  if (ok && first_diff(tokens, ref, lb, "ref ", "brotli") >= 0) ok = false;
  if (ok && first_diff(tokens, ref, gpu, "ref ", "gpu ") >= 0) ok = false;
  if (ok && !same_state(sref, sgpu)) {
    std::printf("    state mismatch: ring ref %u %u %u %u gpu %u %u %u %u, cmds %u/%u, "
                "pushes %u/%u, err %x/%x\n", sref.ring_out[0], sref.ring_out[1],
                sref.ring_out[2], sref.ring_out[3], sgpu.ring_out[0], sgpu.ring_out[1],
                sgpu.ring_out[2], sgpu.ring_out[3], sref.num_commands, sgpu.num_commands,
                sref.num_pushes, sgpu.num_pushes, sref.error_bits, sgpu.error_bits);
    ok = false;
  }
  if (ok && !decode_check(tokens, *env.lut, meta, gpu, sgpu, err)) {
    std::printf("    semantic round trip: %s\n", err.c_str());
    ok = false;
  }
  if (ok && env.gpu->enc.scan_error() != 0u) {
    std::printf("    GPU scan look-back error\n");
    ok = false;
  }
  Stats s;
  s.add(gpu, meta.ndirect);
  env.total.cmds += s.cmds;
  env.total.implicit += s.implicit;
  env.total.dict += s.dict;
  env.total.direct += s.direct;
  env.total.insert_only += s.insert_only;
  env.total.skip += s.skip;
  uint64_t nshort = 0;
  for (int k = 0; k < 16; ++k) {
    env.total.short_hist[k] += s.short_hist[k];
    nshort += s.short_hist[k];
  }
  std::printf("  %-11s n=%-7zu lgwin=%-2u np=%u nd=%-3u cmds=%-7llu pushes=%-7u implicit=%-6llu "
              "short=%-6llu direct=%-5llu dict=%-6llu skip=%-5llu %s\n",
              name, tokens.size(), meta.lgwin, meta.npostfix, meta.ndirect,
              (unsigned long long)s.cmds, sgpu.num_pushes, (unsigned long long)s.implicit,
              (unsigned long long)nshort, (unsigned long long)s.direct,
              (unsigned long long)s.dict, (unsigned long long)s.skip, ok ? "ok" : "FAIL");
  if (state_out) *state_out = sgpu;
  return ok;
}

std::vector<BrotliToken> gen(Env& env, Profile p, size_t n, uint32_t lgwin, uint64_t seed,
                             uint32_t start_pos = 0) {
  GenOptions o;
  o.seed = seed;
  o.num_tokens = n;
  o.lgwin = lgwin;
  o.start_pos = start_pos;
  o.profile = p;
  return generate_tokens(o, env.tables->lut, env.tables->dict.data(), env.transforms);
}

CmdEncMeta meta_for(Env& env, uint32_t lgwin, uint32_t np, uint32_t nd,
                    const uint32_t* ring = kRingStart) {
  return make_meta(*env.lut, env.tables->lut, lgwin, np, nd, ring);
}

// Malformed tokens: every corrupted token must come back as VBR_CE_F_ERROR with the expected
// detail bit, identically on GPU and CPU.
bool run_error_case(Env& env, uint64_t seed) {
  std::printf("malformed tokens:\n");
  const uint32_t lgwin = 16;
  auto tok = gen(env, Profile::kMixed, 5000, lgwin, seed * 31 + 5);
  const uint32_t max_back = (1u << lgwin) - 16u;
  struct Want { size_t i; uint32_t bit; };
  std::vector<Want> want;
  auto find = [&](size_t from, bool dict) {
    for (size_t i = from; i < tok.size(); ++i) {
      const bool d = (tok[i].dist_or_dict >> 31) != 0u;
      if (d == dict && (dict || tok[i].copy_len >= 2u) && tok[i].out_offset > 70000u) return i;
    }
    return tok.size();
  };
  size_t i;
  if ((i = find(500, false)) < tok.size()) { tok[i].copy_len = 1; want.push_back({i, VBR_CE_ERR_COPY_LEN}); }
  if ((i = find(1000, false)) < tok.size()) { tok[i].dist_or_dict = 0; want.push_back({i, VBR_CE_ERR_DISTANCE}); }
  if ((i = find(1500, false)) < tok.size()) {
    tok[i].dist_or_dict = std::min(tok[i].out_offset + tok[i].lit_len, max_back) + 1u;
    want.push_back({i, VBR_CE_ERR_DISTANCE});
  }
  if ((i = find(2000, true)) < tok.size()) {
    tok[i].dist_or_dict = (tok[i].dist_or_dict & ~(0xFFu << 16)) | (3u << 16);
    want.push_back({i, VBR_CE_ERR_DICT});
  }
  if ((i = find(2500, true)) < tok.size()) {
    tok[i].dist_or_dict = (tok[i].dist_or_dict & ~(0x7Fu << 24)) | (121u << 24);
    want.push_back({i, VBR_CE_ERR_DICT});
  }
  if ((i = find(3000, false)) < tok.size()) { tok[i].out_offset = 0; want.push_back({i, VBR_CE_ERR_INSERT}); }
  const CmdEncMeta meta = meta_for(env, lgwin, 1, 4);
  std::vector<CmdEncResult> ref, gpu;
  CmdEncState sref{}, sgpu{};
  encode_reference(tok, meta, ref, sref);
  env.gpu->run(tok, meta, gpu, sgpu);
  bool ok = want.size() == 6;
  if (first_diff(tok, ref, gpu, "ref ", "gpu ") >= 0) ok = false;
  if (!same_state(sref, sgpu)) ok = false;
  uint32_t all = 0;
  size_t nerr = 0;
  for (const Want& w : want) {
    all |= w.bit;
    if (!(gpu[w.i].cmd & VBR_CE_F_ERROR) || !(gpu[w.i].cmd & w.bit)) {
      std::printf("    token %zu: expected error bit %x, got cmd %08x\n", w.i, w.bit, gpu[w.i].cmd);
      ok = false;
    }
  }
  for (const CmdEncResult& r : gpu) nerr += (r.cmd & VBR_CE_F_ERROR) ? 1u : 0u;
  if ((sgpu.error_bits & all) != all) ok = false;
  std::printf("  corrupted=%zu flagged=%zu error_bits=%x (gpu == cpu) %s\n", want.size(), nerr,
              sgpu.error_bits, ok ? "ok" : "FAIL");
  return ok;
}

// GPU timestamps around the full pipeline; reports tokens/s.
bool run_bench(Env& env, uint32_t n, int iters, uint64_t seed) {
  std::printf("benchmark (%u tokens, %d iterations):\n", n, iters);
  const auto tok = gen(env, Profile::kBench, n, 22, seed * 7 + 3);
  const CmdEncMeta meta = meta_for(env, 22, 0, 0);
  std::vector<CmdEncResult> ref, gpu;
  CmdEncState sref{}, sgpu{};
  const auto c0 = std::chrono::steady_clock::now();
  encode_reference(tok, meta, ref, sref);
  const double cpu_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
  GpuRunner& g = *env.gpu;
  g.upload(tok, meta);

  Context& ctx = g.ctx;
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
  VkQueryPoolCreateInfo qi{};
  qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = 2;
  VkQueryPool pool = VK_NULL_HANDLE;
  if (vkCreateQueryPool(ctx.device(), &qi, nullptr, &pool) != VK_SUCCESS) {
    throw std::runtime_error("vkCreateQueryPool");
  }
  std::vector<double> ms;
  for (int it = 0; it < std::max(iters, 1) + 1; ++it) {  // first run = warm-up
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      vkCmdResetQueryPool(cmd, pool, 0, 2);
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, 0);
      g.enc.record(cmd, g.bufs(n));
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, 1);
    });
    uint64_t ts[2] = {};
    vkGetQueryPoolResults(ctx.device(), pool, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (it > 0) ms.push_back(double(ts[1] - ts[0]) * double(props.limits.timestampPeriod) * 1e-6);
  }
  vkDestroyQueryPool(ctx.device(), pool, nullptr);
  g.download(n, gpu, sgpu);
  bool ok = first_diff(tok, ref, gpu, "ref ", "gpu ") < 0 && same_state(sref, sgpu) &&
            g.enc.scan_error() == 0u;
  std::string err;
  if (ok && !decode_check(tok, *env.lut, meta, gpu, sgpu, err)) {
    std::printf("    semantic round trip: %s\n", err.c_str());
    ok = false;
  }
  std::sort(ms.begin(), ms.end());
  const double best = ms.front(), med = ms[ms.size() / 2];
  std::printf("  GPU pipeline: best %.3f ms (%.1f Mtokens/s), median %.3f ms (%.1f Mtokens/s); "
              "CPU reference %.1f ms (%.1f Mtokens/s); results %s\n",
              best, n / best * 1e-3, med, n / med * 1e-3, cpu_ms, n / cpu_ms * 1e-3,
              ok ? "identical" : "DIFFER");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  size_t count = 100000;
  uint32_t bench = 1u << 22;
  int iters = 10;
  uint64_t seed = 1;
  for (int a = 1; a + 1 < argc; a += 2) {
    if (!std::strcmp(argv[a], "--count")) count = std::strtoull(argv[a + 1], nullptr, 0);
    else if (!std::strcmp(argv[a], "--bench")) bench = uint32_t(std::strtoul(argv[a + 1], nullptr, 0));
    else if (!std::strcmp(argv[a], "--iters")) iters = std::atoi(argv[a + 1]);
    else if (!std::strcmp(argv[a], "--seed")) seed = std::strtoull(argv[a + 1], nullptr, 0);
  }

  const PrefixCodeLUT lut = build_prefix_code_lut();
  bool ok = true;
  {
    std::string err;
    const bool t = check_length_tables(lut, err);
    std::printf("length codes / CombineLengthCodes vs PrefixCodeLUT: %s %s\n", t ? "ok" : "FAIL",
                err.c_str());
    ok &= t;
  }

  std::unique_ptr<Context> ctx;
  try {
    ctx = Context::create();
  } catch (const std::exception& e) {
    std::printf("SKIP: no Vulkan device (%s)\n", e.what());
    return 77;
  }
  std::printf("device: %s (subgroup %u), validation layer %s\n", ctx->info().name.c_str(),
              ctx->info().subgroup_size, ctx->validation_enabled() ? "on" : "OFF");

  try {
    const StaticTables tables = build_static_tables();
    const uint32_t max_n = uint32_t(std::max<size_t>({count, size_t(bench), 4096}));
    GpuRunner gpu(*ctx, max_n);
    Env env{&lut, &tables, BrotliGetTransforms(), &gpu, {}};

    std::printf("edge sizes:\n");
    for (size_t n : {0, 1, 2, 3, 31, 255, 256, 257, 1000}) {
      for (uint64_t s = 0; s < 3; ++s) {
        ok &= check_stream(env, "mixed", gen(env, Profile::kMixed, n, 22, seed * 977 + n * 7 + s),
                           meta_for(env, 22, uint32_t(s % 3), uint32_t(s % 3) * 4u));
      }
    }

    struct Params { uint32_t np, nd; };
    const Params params[] = {{0, 0}, {1, 2}, {2, 12}, {3, 120}, {0, 15}, {3, 8}};
    const Profile profiles[] = {Profile::kMixed,    Profile::kRle,       Profile::kAlternate,
                                Profile::kRingInit, Profile::kLiterals,  Profile::kDictHeavy,
                                Profile::kWindowEdge};
    std::printf("random / adversarial streams (count %zu):\n", count);
    uint64_t cs = seed * 1000003u;
    for (Profile p : profiles) {
      for (size_t k = 0; k < std::size(params); ++k) {
        uint32_t lgwin = 18u + uint32_t(k % 7u);
        if (p == Profile::kWindowEdge) lgwin = 10u + 3u * uint32_t(k % 3u);
        if (p == Profile::kMixed && k == 0) lgwin = 24u;
        size_t n = count;
        if (p == Profile::kLiterals) n = std::min<size_t>(n, 20000);  // keep positions < 2^32
        ok &= check_stream(env, profile_name(p), gen(env, p, n, lgwin, ++cs),
                           meta_for(env, lgwin, params[k].np, params[k].nd));
      }
    }

    std::printf("chained meta-blocks (ring_out -> ring_init, absolute positions):\n");
    {
      CmdEncState sa{};
      const auto a = gen(env, Profile::kAlternate, count / 2, 18, ++cs);
      ok &= check_stream(env, "block-A", a, meta_for(env, 18, 0, 0), &sa);
      uint32_t end = a.empty() ? 0u : a.back().out_offset + a.back().lit_len + a.back().copy_len;
      const auto b = gen(env, Profile::kMixed, count / 2, 18, ++cs, end);
      ok &= check_stream(env, "block-B", b, meta_for(env, 18, 2, 4, sa.ring_out));
    }

    std::printf("coverage: cmds=%llu implicit=%llu dict=%llu direct=%llu insert-only=%llu "
                "skipped=%llu\n  short codes 0..15:",
                (unsigned long long)env.total.cmds, (unsigned long long)env.total.implicit,
                (unsigned long long)env.total.dict, (unsigned long long)env.total.direct,
                (unsigned long long)env.total.insert_only, (unsigned long long)env.total.skip);
    for (int k = 0; k < 16; ++k) {
      std::printf(" %llu", (unsigned long long)env.total.short_hist[k]);
      if (env.total.short_hist[k] == 0) {
        std::printf("(!)");
        ok = false;
      }
    }
    std::printf("\n");
    if (env.total.insert_only == 0 || env.total.dict == 0 || env.total.direct == 0) ok = false;

    ok &= run_error_case(env, seed);
    if (bench > 0) ok &= run_bench(env, bench, iters, seed);
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    ok = false;
  }

  const uint32_t verr = ctx->validation_error_count();
  std::printf("validation errors: %u\n", verr);
  if (verr != 0) ok = false;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
