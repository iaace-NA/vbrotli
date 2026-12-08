// test_q9parse — q9 parallel lazy parser (vbr::Q9Parser, q9_*.comp).
//
// For every input: GPU match finder + GPU dictionary matcher -> Q9Parser on the GPU; the same
// candidates (downloaded) -> sequential CPU reference. Checks:
//   1. GPU tokens + LiteralBuf == CPU reference, byte for byte;
//   2. contract: absolute contiguous out_offsets, literals contiguous in stream order,
//      copy_len >= 2, distances inside min(pos, window);
//   3. expanding the tokens (libbrotli BrotliTransformDictionaryWord for dictionary words)
//      reproduces the input exactly;
//   4. vbr::CmdEncoder accepts the GPU tokens straight from the GPU buffer: no error bits;
// plus statistics (tokens/byte, rough bit model vs all-literal, an entropy estimate of the
// encoded command stream vs libbrotli quality 9) and a throughput benchmark.
// Exit: 0 pass, 1 fail, 77 no Vulkan device.
//
// Usage: test_q9parse [--size N] [--iters K] [--silesia-cap N] [--no-silesia] [--no-bench]
//                     [--no-brotli] [--R R] [--K K] [--seed S]

#include "cmd_encoder.h"
#include "cmdenc_ref.h"
#include "dict_matcher.h"
#include "match_finder.h"
#include "match_inputs.h"
#include "q9_parser.h"
#include "q9parse_ref.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"

#include "common/context.h"
#include "common/transform.h"
#include <brotli/encode.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <queue>
#include <string>
#include <vector>

using namespace vbr;

namespace {

constexpr uint32_t kLgwin = 24;
constexpr uint32_t kWindow = (1u << kLgwin) - 16;

struct Opts {
  uint32_t R = 32, K = 4;
  uint32_t range = 8u << 20;  // positions per candidate range
  bool dict = true;
  uint32_t delta = VBR_Q9_LAZY_DELTA;
  bool brotli = false;  // compare with libbrotli q9
  bool quiet = false;
};

double now_ms() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Env {
  Context& ctx;
  const StaticTables& tables;
  const PrefixCodeLUT& lut;
  uint32_t max_n;
  MatchFinder mf;
  DictMatcher dm;
  Q9Parser parser;
  CmdEncoder enc;
  Buffer data, cands, ccounts, dcands, tokens, lits, qcounts;
  Buffer ce_out, ce_meta, ce_scratch, ce_state;

  Env(Context& c, const StaticTables& t, const PrefixCodeLUT& l, uint32_t n, uint32_t range,
      uint32_t K)
      : ctx(c), tables(t), lut(l), max_n(n), mf(c), dm(c, t), parser(c, n),
        enc(c, q9_token_cap(n)) {
    const uint32_t cap = q9_token_cap(n);
    data = ctx.create_device_buffer(VkDeviceSize(n) + 64);
    cands = ctx.create_device_buffer(VkDeviceSize(std::min(n, range) + 1) * K * 8);
    ccounts = ctx.create_device_buffer(VkDeviceSize(std::min(n, range)) + 16);
    dcands = ctx.create_device_buffer(VkDeviceSize(n) * 8 + 16);
    tokens = ctx.create_device_buffer(VkDeviceSize(cap) * sizeof(BrotliToken));
    lits = ctx.create_device_buffer(VkDeviceSize(n) + 16);
    qcounts = ctx.create_device_buffer(sizeof(Q9Counts));
    ce_out = ctx.create_device_buffer(VkDeviceSize(cap) * sizeof(CmdEncResult));
    ce_meta = ctx.create_device_buffer(sizeof(CmdEncMeta));
    ce_scratch = ctx.create_device_buffer(CmdEncoder::scratch_bytes(cap));
    ce_state = ctx.create_device_buffer(sizeof(CmdEncState));
    mf.reserve(std::max(n, 16u));
    const CmdEncMeta meta =
        cmdenc::make_meta(lut, tables.lut, kLgwin, 0, 0, cmdenc::kRingStart);
    ctx.upload(ce_meta, &meta, sizeof(meta));
  }
  ~Env() {
    for (Buffer* b : {&data, &cands, &ccounts, &dcands, &tokens, &lits, &qcounts, &ce_out,
                      &ce_meta, &ce_scratch, &ce_state}) {
      ctx.destroy_buffer(*b);
    }
  }
};

MatchFindParams match_params(const Opts& o) {
  MatchFindParams p;
  p.window = kWindow;
  p.max_len = 65535;
  p.R = o.R;
  p.K = o.K;
  p.min_len = 4;
  return p;
}

struct Ranges {
  std::vector<std::pair<uint32_t, uint32_t>> r;
};

Ranges make_ranges(uint32_t n, uint32_t range) {
  Ranges rs;
  for (uint32_t b = 0; b < n; b += std::min(range, n - b)) {
    rs.r.push_back({b, b + std::min(range, n - b)});
  }
  return rs;
}

// Records the whole GPU pipeline: index, dictionary, per range candidates + scoring, parse.
void record_pipeline(Env& e, VkCommandBuffer cmd, uint32_t n, const Opts& o, bool find = true) {
  const MatchFindParams mp = match_params(o);
  if (n > 0 && find) {
    e.mf.record_index(cmd, e.data.address, n);
    if (o.dict) e.dm.record(cmd, e.data.address, n, e.dcands.address);
    Context::cmd_barrier(cmd);
  }
  for (const auto& [b, en] : make_ranges(n, o.range).r) {
    if (find) {
      e.mf.record_candidates(cmd, e.data.address, n, mp, b, en, e.cands.address,
                             e.ccounts.address);
    }
    Q9ScoreArgs sa;
    sa.n = n;
    sa.begin = b;
    sa.end = en;
    sa.K = o.K;
    sa.window = kWindow;
    sa.cands = e.cands.address;
    sa.counts = e.ccounts.address;
    sa.dcands = o.dict ? e.dcands.address : 0;
    e.parser.record_score(cmd, sa);
  }
  Q9ParseArgs pa;
  pa.n = n;
  pa.delta = o.delta;
  pa.data = e.data.address;
  pa.tokens = e.tokens.address;
  pa.lits = e.lits.address;
  pa.counts = e.qcounts.address;
  e.parser.record_parse(cmd, pa);
}

void upload_input(Env& e, const std::vector<uint8_t>& in) {
  std::vector<uint8_t> padded(in.size() + 64, 0);
  std::memcpy(padded.data(), in.data(), in.size());
  e.ctx.upload(e.data, padded.data(), padded.size());
}

// Candidates for the CPU reference: range by range, downloaded (the match finder and the
// dictionary matcher are deterministic, so the pipeline run sees the same candidates).
void collect_candidates(Env& e, uint32_t n, const Opts& o, std::vector<MatchCandidate>& cands,
                        std::vector<uint8_t>& counts, std::vector<MatchCandidate>& dc) {
  cands.assign(size_t(n) * o.K, MatchCandidate{});
  counts.assign(n, 0);
  dc.assign(n, MatchCandidate{});
  if (n == 0) return;
  const MatchFindParams mp = match_params(o);
  e.ctx.submit_and_wait([&](VkCommandBuffer cmd) {
    e.mf.record_index(cmd, e.data.address, n);
    if (o.dict) e.dm.record(cmd, e.data.address, n, e.dcands.address);
    Context::cmd_barrier(cmd);
  });
  if (o.dict) e.ctx.download(e.dcands, dc.data(), size_t(n) * 8);
  for (const auto& [b, en] : make_ranges(n, o.range).r) {
    e.ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      e.mf.record_candidates(cmd, e.data.address, n, mp, b, en, e.cands.address,
                             e.ccounts.address);
    });
    e.ctx.download(e.cands, cands.data() + size_t(b) * o.K, size_t(en - b) * o.K * 8);
    e.ctx.download(e.ccounts, counts.data() + b, en - b);
  }
}

}  // namespace

namespace {

// Cost in bits of coding the histogram with an (unlimited-length) Huffman code, plus a rough
// allowance for transmitting the code: 40 bits + 4 bits per used symbol.
double huffman_bits(const uint64_t* h, size_t k) {
  std::vector<uint64_t> w;
  for (size_t i = 0; i < k; ++i) {
    if (h[i]) w.push_back(h[i]);
  }
  if (w.empty()) return 0;
  if (w.size() == 1) return 40.0;  // a 1-symbol code costs 0 bits per symbol
  // Sum of the internal node weights == sum of count * code length.
  std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<uint64_t>> pq(w.begin(),
                                                                                  w.end());
  double bits = 0;
  while (pq.size() > 1) {
    const uint64_t a = pq.top();
    pq.pop();
    const uint64_t b = pq.top();
    pq.pop();
    bits += double(a + b);
    pq.push(a + b);
  }
  return bits + 40.0 + 4.0 * double(w.size());
}

// Size estimate of the RFC 7932 stream these tokens encode to, from the CmdEncoder output:
// Huffman cost (+ a rough code-transmission allowance) of the command symbols, distance symbols
// and literals (one order-0 literal code, or libbrotli's 64 UTF8 literal contexts without
// clustering, whichever is smaller) plus every extra bit. One histogram per category: no block
// splitting, no context clustering, no length limit — an estimate, not a real encoder.
struct Estimate {
  double lit0 = 0, litctx = 0, cmd = 0, dist = 0, extra = 0;
  uint64_t commands = 0;
  double bytes() const { return (std::min(lit0, litctx) + cmd + dist + extra) / 8.0; }
};

Estimate estimate(const std::vector<CmdEncResult>& r, const std::vector<BrotliToken>& toks,
                  const uint8_t* data) {
  Estimate e;
  std::vector<uint64_t> hc(704, 0), hd(1024, 0), h0(256, 0), hx(64 * 256, 0);
  for (const CmdEncResult& x : r) {
    if (x.cmd & VBR_CE_F_SKIP) continue;
    ++e.commands;
    ++hc[x.cmd & VBR_CE_CMD_MASK];
    e.extra += double((x.nbits & 0xFF) + ((x.nbits >> 8) & 0xFF) + ((x.nbits >> 16) & 0xFF));
    if (x.cmd & VBR_CE_F_HAS_DIST) ++hd[std::min<uint32_t>(x.dist_sym, 1023)];
  }
  const uint8_t* lut = BROTLI_CONTEXT_LUT(CONTEXT_UTF8);
  for (const BrotliToken& t : toks) {
    for (uint32_t k = 0; k < t.lit_len; ++k) {
      const size_t q = size_t(t.out_offset) + k;
      const uint8_t p1 = q > 0 ? data[q - 1] : 0, p2 = q > 1 ? data[q - 2] : 0;
      ++h0[data[q]];
      ++hx[size_t(BROTLI_CONTEXT(p1, p2, lut)) * 256 + data[q]];
    }
  }
  e.cmd = huffman_bits(hc.data(), hc.size());
  e.dist = huffman_bits(hd.data(), hd.size());
  e.lit0 = huffman_bits(h0.data(), h0.size());
  for (int c = 0; c < 64; ++c) e.litctx += huffman_bits(hx.data() + c * 256, 256);
  return e;
}

size_t brotli_q9_size(const std::vector<uint8_t>& in) {
  size_t out_size = BrotliEncoderMaxCompressedSize(in.size());
  std::vector<uint8_t> out(std::max<size_t>(out_size, 64));
  out_size = out.size();
  if (!BrotliEncoderCompress(9, int(kLgwin), BROTLI_MODE_GENERIC, in.size(), in.data(), &out_size,
                             out.data())) {
    return 0;
  }
  return out_size;
}

struct Totals {
  uint64_t bytes = 0, tokens = 0, copies = 0, dict = 0, lits = 0;
  double rough = 0, est = 0;
  uint64_t brotli = 0, brotli_in = 0;
};

template <typename T>
std::vector<T> dl(Env& e, const Buffer& b, size_t count) {
  std::vector<T> v(count);
  if (count) e.ctx.download(b, v.data(), count * sizeof(T));
  return v;
}

// Diagnostics: first position whose GPU per-position state differs from the reference.
void diagnose(Env& e, uint32_t n, const Q9ParseResult& ref) {
  const auto bs = dl<int32_t>(e, e.parser.best_score(), n);
  const auto bl = dl<uint32_t>(e, e.parser.best_len(), n);
  const auto bk = dl<uint32_t>(e, e.parser.best_key(), n);
  const auto tk = dl<uint8_t>(e, e.parser.take(), size_t(n) + 1);
  const auto rc = dl<uint8_t>(e, e.parser.reached(), size_t(n) + 1);
  for (uint32_t i = 0; i < n; ++i) {
    if (bs[i] != ref.best_score[i] || bl[i] != ref.best_len[i] || bk[i] != ref.best_key[i] ||
        tk[i] != ref.take[i] || rc[i] != ref.reached[i]) {
      std::printf("    first state diff at %u: gpu (%d,%u,%08x,take %u,reached %u) "
                  "ref (%d,%u,%08x,take %u,reached %u)\n",
                  i, bs[i], bl[i], bk[i], tk[i], rc[i], ref.best_score[i], ref.best_len[i],
                  ref.best_key[i], ref.take[i], ref.reached[i]);
      return;
    }
  }
  std::printf("    per-position state identical; difference is in emission\n");
}

bool run_case(Env& e, const std::string& name, const std::vector<uint8_t>& in, const Opts& o,
              Totals* tot) {
  const uint32_t n = uint32_t(in.size());
  upload_input(e, in);
  std::vector<MatchCandidate> cands, dcands;
  std::vector<uint8_t> counts;
  collect_candidates(e, n, o, cands, counts, dcands);

  const double t0 = now_ms();
  e.ctx.submit_and_wait([&](VkCommandBuffer cmd) { record_pipeline(e, cmd, n, o); });
  const double gpu_ms = now_ms() - t0;
  bool ok = true;
  std::string why;
  if (e.parser.scan_error()) {
    ok = false;
    why = "scan look-back error";
  }
  Q9Counts qc{};
  e.ctx.download(e.qcounts, &qc, sizeof(qc));
  const uint32_t cap = q9_token_cap(n);
  if (qc.num_tokens > cap || qc.num_literals > n) {
    std::printf("FAIL %-24s n=%u bad counts tokens=%u literals=%u\n", name.c_str(), n,
                qc.num_tokens, qc.num_literals);
    return false;
  }
  const auto gtok = dl<BrotliToken>(e, e.tokens, qc.num_tokens);
  const auto glit = dl<uint8_t>(e, e.lits, qc.num_literals);

  Q9CandInputs ci;
  ci.data = in.data();
  ci.n = n;
  ci.cands = cands.data();
  ci.K = o.K;
  ci.counts = counts.data();
  ci.dcands = o.dict ? dcands.data() : nullptr;
  ci.window = kWindow;
  Q9ParseResult ref;
  q9_parse_ref(ci, o.delta, ref);

  if (ok && (gtok.size() != ref.tokens.size() || qc.num_copies != ref.num_copies ||
             (n && std::memcmp(gtok.data(), ref.tokens.data(),
                               gtok.size() * sizeof(BrotliToken)) != 0))) {
    ok = false;
    why = "GPU tokens != CPU reference (gpu " + std::to_string(gtok.size()) + ", ref " +
          std::to_string(ref.tokens.size()) + ")";
    diagnose(e, n, ref);
  }
  if (ok && glit != ref.literals) {
    ok = false;
    why = "GPU LiteralBuf != CPU reference";
  }
  if (ok && !q9_check_contract(gtok, glit.size(), n, kWindow, &why)) ok = false;
  std::vector<uint8_t> out;
  if (ok && !q9_expand(gtok, glit, e.tables.dict.data(), e.tables.lut, BrotliGetTransforms(), out,
                       &why)) {
    ok = false;
  }
  if (ok && out != in) {
    ok = false;
    why = "expanded tokens != input";
  }

  // Command encoder straight from the GPU token buffer.
  CmdEncState st{};
  std::vector<CmdEncResult> res;
  if (ok) {
    const CmdEncBuffers cb{e.tokens.address, e.ce_out.address, e.ce_meta.address,
                           e.ce_scratch.address, e.ce_state.address, qc.num_tokens};
    e.enc.run(cb);
    e.ctx.download(e.ce_state, &st, sizeof(st));
    res = dl<CmdEncResult>(e, e.ce_out, qc.num_tokens);
    uint32_t flagged = 0;
    for (const CmdEncResult& r : res) flagged += (r.cmd & VBR_CE_F_ERROR) ? 1 : 0;
    if (st.error_bits != 0 || flagged != 0 || e.enc.scan_error() != 0) {
      ok = false;
      why = "CmdEncoder error_bits " + std::to_string(st.error_bits) + ", " +
            std::to_string(flagged) + " error tokens";
    }
  }

  uint64_t ndict = 0;
  for (const BrotliToken& t : gtok) ndict += (t.dist_or_dict >> 31) ? 1 : 0;
  const double rough = q9_rough_bits(gtok, kWindow);
  Estimate est;
  if (ok) est = estimate(res, gtok, in.data());
  size_t bro = 0;
  if (ok && o.brotli && n > 0) bro = brotli_q9_size(in);

  if (!ok || !o.quiet) {
    std::printf("%s %-24s n=%-9u tok=%-8zu (%.4f/B) copies=%-8u dict=%-6llu lits=%-9u "
                "rough=%5.1f%%",
                ok ? "ok  " : "FAIL", name.c_str(), n, gtok.size(),
                n ? double(gtok.size()) / n : 0.0, qc.num_copies, (unsigned long long)ndict,
                qc.num_literals, n ? 100.0 * rough / (8.0 * n) : 0.0);
    if (ok) std::printf(" est=%.0fB cmds=%u nodes=%u", est.bytes(), st.num_commands, qc.walk_nodes);
    if (bro) std::printf(" brotli9=%zuB (est/q9 %.3f)", bro, est.bytes() / double(bro));
    std::printf(" gpu %.1f ms\n", gpu_ms);
    if (!ok) std::printf("    %s\n", why.c_str());
  }
  if (tot) {
    tot->bytes += n;
    tot->tokens += gtok.size();
    tot->copies += qc.num_copies;
    tot->dict += ndict;
    tot->lits += qc.num_literals;
    tot->rough += rough;
    tot->est += est.bytes();
    if (bro) {
      tot->brotli += bro;
      tot->brotli_in += n;
    }
  }
  return ok;
}

void print_totals(const char* what, const Totals& t) {
  std::printf("  %s: %llu bytes, %.4f tokens/byte, %llu copies (%llu dictionary), %.1f%% "
              "literal bytes; rough model %.2f%% of all-literal; entropy estimate %.0f bytes "
              "(%.3f bits/byte)",
              what, (unsigned long long)t.bytes, t.bytes ? double(t.tokens) / t.bytes : 0.0,
              (unsigned long long)t.copies, (unsigned long long)t.dict,
              t.bytes ? 100.0 * t.lits / t.bytes : 0.0,
              t.bytes ? 100.0 * t.rough / (8.0 * t.bytes) : 0.0, t.est,
              t.bytes ? 8.0 * t.est / t.bytes : 0.0);
  if (t.brotli) {
    std::printf("; libbrotli q9 %llu bytes (%.3f bits/byte)", (unsigned long long)t.brotli,
                8.0 * t.brotli / t.brotli_in);
  }
  std::printf("\n");
}

}  // namespace

namespace {

double median_ms(Env& e, int iters, const std::function<void(VkCommandBuffer)>& rec) {
  std::vector<double> ms;
  for (int k = 0; k < std::max(iters, 1); ++k) {
    const double t0 = now_ms();
    e.ctx.submit_and_wait(rec);
    ms.push_back(now_ms() - t0);
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

bool run_bench(Env& e, const std::vector<uint8_t>& in, const char* src, const Opts& o,
               int iters) {
  const uint32_t n = uint32_t(in.size());
  std::printf("benchmark: %u bytes (%s), R=%u K=%u, %zu candidate range(s), %u node-doubling rounds\n", n,
              src, o.R, o.K, make_ranges(n, o.range).r.size(), Q9Parser::walk_rounds(n));
  Totals t;
  Opts vo = o;
  vo.quiet = false;
  const bool ok = run_case(e, "bench (verified)", in, vo, &t);
  print_totals("bench", t);
  // Timings (inputs already uploaded by run_case; results are discarded).
  const MatchFindParams mp = match_params(o);
  const double empty = median_ms(e, iters, [](VkCommandBuffer) {});
  const double full = median_ms(e, iters, [&](VkCommandBuffer c) { record_pipeline(e, c, n, o); });
  const double find = median_ms(e, iters, [&](VkCommandBuffer c) {
    e.mf.record_index(c, e.data.address, n);
    for (const auto& [b, en] : make_ranges(n, o.range).r) {
      e.mf.record_candidates(c, e.data.address, n, mp, b, en, e.cands.address,
                             e.ccounts.address);
    }
  });
  const double dict = median_ms(e, iters, [&](VkCommandBuffer c) {
    e.dm.record(c, e.data.address, n, e.dcands.address);
  });
  const double parse = median_ms(e, iters, [&](VkCommandBuffer c) {
    record_pipeline(e, c, n, o, /*find=*/false);
  });
  const double mb = n / 1048576.0;
  std::printf("  empty submit %.2f ms\n", empty);
  std::printf("  match finder (index + candidates): %.1f ms; dictionary matcher: %.1f ms\n", find,
              dict);
  std::printf("  parser only (score + lazy + walk + scans + emit): %.1f ms (%.0f MiB/s)\n", parse,
              mb / (parse * 1e-3));
  std::printf("  full pipeline (match + dict + parse, one submit): %.1f ms (%.0f MiB/s)\n", full,
              mb / (full * 1e-3));
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  size_t bench_size = size_t(64) << 20;
  size_t silesia_cap = size_t(8) << 20;
  int iters = 5;
  uint64_t seed = 1;
  bool silesia = true, bench = true, brotli = true;
  Opts base;
  for (int i = 1; i < argc; ++i) {
    auto arg = [&](const char* s) { return !std::strcmp(argv[i], s) && i + 1 < argc; };
    if (arg("--size")) bench_size = std::strtoull(argv[++i], nullptr, 0);
    else if (arg("--iters")) iters = std::atoi(argv[++i]);
    else if (arg("--silesia-cap")) silesia_cap = std::strtoull(argv[++i], nullptr, 0);
    else if (arg("--seed")) seed = std::strtoull(argv[++i], nullptr, 0);
    else if (arg("--R")) base.R = uint32_t(std::strtoul(argv[++i], nullptr, 0));
    else if (arg("--K")) base.K = uint32_t(std::strtoul(argv[++i], nullptr, 0));
    else if (!std::strcmp(argv[i], "--no-silesia")) silesia = false;
    else if (!std::strcmp(argv[i], "--no-bench")) bench = false;
    else if (!std::strcmp(argv[i], "--no-brotli")) brotli = false;
    else {
      std::printf("unknown argument %s\n", argv[i]);
      return 1;
    }
  }
  if (bench_size >= (size_t(1) << 28)) bench_size = (size_t(1) << 28) - 1;

  bool ok = true;
  const StaticTables tables = build_static_tables();
  const PrefixCodeLUT lut = build_prefix_code_lut();
  for (uint32_t l = VBR_DICT_MIN_LEN; l <= VBR_DICT_MAX_LEN; ++l) {
    if (vbr_q9_ndbits(l) != tables.lut.size_bits_by_length[l]) {
      std::printf("FAIL: vbr_q9_ndbits(%u) = %u, DictLUT says %u\n", l, vbr_q9_ndbits(l),
                  tables.lut.size_bits_by_length[l]);
      ok = false;
    }
  }
  std::printf("vbr_q9_ndbits vs DictLUT: %s\n", ok ? "ok" : "FAIL");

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
    // Inputs: Silesia files (capped) and the benchmark input (Silesia concatenated, else text).
    std::vector<std::pair<std::string, std::vector<uint8_t>>> sil;
    if (silesia) {
      for (const char* f : {"dickens", "mozilla", "mr", "nci", "ooffice", "osdb", "reymont",
                            "samba", "sao", "webster", "x-ray", "xml"}) {
        std::vector<uint8_t> v;
        if (vbr_test::read_file(std::string(VBR_SILESIA_DIR) + "/" + f, v, silesia_cap)) {
          sil.emplace_back(f, std::move(v));
        }
      }
      if (sil.empty()) std::printf("note: no Silesia files in %s\n", VBR_SILESIA_DIR);
    }
    std::vector<uint8_t> bin;
    const char* bsrc = "Silesia concatenated";
    if (bench && bench_size > 0) {
      for (const char* f : {"dickens", "mozilla", "mr", "nci", "ooffice", "osdb", "reymont",
                            "samba", "sao", "webster", "x-ray", "xml"}) {
        std::vector<uint8_t> part;
        if (bin.size() >= bench_size) break;
        if (vbr_test::read_file(std::string(VBR_SILESIA_DIR) + "/" + f, part,
                                bench_size - bin.size())) {
          bin.insert(bin.end(), part.begin(), part.end());
        }
      }
      if (bin.size() < bench_size) {
        bsrc = bin.empty() ? "synthetic text" : "Silesia + synthetic text";
        auto txt = vbr_test::make_input(vbr_test::InputKind::kText, bench_size - bin.size(), seed);
        bin.insert(bin.end(), txt.begin(), txt.end());
      }
    }
    size_t max_n = size_t(1) << 22;
    for (auto& s : sil) max_n = std::max(max_n, s.second.size());
    max_n = std::max(max_n, bin.size());
    Env env(*ctx, tables, lut, uint32_t(max_n), base.range, 8);

    std::printf("edge sizes / synthetic inputs (R=%u K=%u lgwin=%u):\n", base.R, base.K, kLgwin);
    Opts q = base;
    q.quiet = true;
    Totals syn;
    const size_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 100, 257, 1000, 4097, 65539, 200000};
    int cases = 0, failed = 0;
    for (int k = 0; k < int(vbr_test::InputKind::kCount); ++k) {
      const auto kind = vbr_test::InputKind(k);
      for (size_t n : sizes) {
        auto in = vbr_test::make_input(kind, n, seed + n);
        const bool r = run_case(env, std::string(vbr_test::input_name(kind)) + "/" +
                                         std::to_string(n), in, q, &syn);
        ++cases;
        failed += r ? 0 : 1;
        ok &= r;
      }
    }
    std::printf("  %d cases, %d failed\n", cases, failed);
    print_totals("synthetic", syn);

    std::printf("variants:\n");
    {
      auto text = vbr_test::make_input(vbr_test::InputKind::kText, 1u << 20, seed + 7);
      if (!sil.empty()) text.assign(sil[0].second.begin(), sil[0].second.begin() +
                                        std::min<size_t>(sil[0].second.size(), 1u << 20));
      Opts v = base;
      ok &= run_case(env, "text 1M", text, v, nullptr);
      v.range = 100003;  // several candidate ranges
      ok &= run_case(env, "text 1M, 11 ranges", text, v, nullptr);
      v = base;
      v.dict = false;
      ok &= run_case(env, "text 1M, no dictionary", text, v, nullptr);
      v = base;
      v.delta = 0;
      ok &= run_case(env, "text 1M, delta 0", text, v, nullptr);
      v.delta = 1u << 30;  // effectively greedy
      ok &= run_case(env, "text 1M, delta 2^30", text, v, nullptr);
      v = base;
      v.K = 8;
      v.R = 64;
      ok &= run_case(env, "text 1M, R64 K8", text, v, nullptr);
      auto rnd = vbr_test::make_input(vbr_test::InputKind::kRandom, 3u << 20, seed + 9);
      ok &= run_case(env, "random 3M (long runs)", rnd, base, nullptr);
      auto zeros = vbr_test::make_input(vbr_test::InputKind::kZeros, 3u << 20, seed);
      ok &= run_case(env, "zeros 3M (long copies)", zeros, base, nullptr);
    }

    if (!sil.empty()) {
      std::printf("Silesia (cap %zu bytes per file):\n", silesia_cap);
      Totals st;
      Opts v = base;
      v.brotli = brotli;
      for (auto& [name, data] : sil) ok &= run_case(env, name, data, v, &st);
      print_totals("Silesia", st);
    }

    if (bench && !bin.empty()) ok &= run_bench(env, bin, bsrc, base, iters);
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
