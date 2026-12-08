// Milestone 3 gate, Tier 1: block-parallel GPU decode of indexed self-contained streams
// (vbr::IndexedDecoder over the M1 decoder's "indexed block jobs").
//
//   1. compress: the official libbrotli test vectors + Silesia files (--silesia-mib caps each file,
//      0 = whole files) with vbr::Compressor --self-contained (lgwin 22, --block-kib, default
//      1024); every stream must round-trip through libbrotli and carry a usable index.
//   2. valid batch: ALL streams in ONE IndexedDecoder batch (one subgroup job per block, largest
//      first) -> byte-identical to the original and to libbrotli; the same streams as whole-stream
//      M1 jobs (use_index = false) for the batch speedup. Repeated for subgroup sizes 32 / 64
//      when supported (Tier 1 only).
//   3. single big files: every Silesia stream decoded on its own, Tier 1 vs whole-stream M1
//      (GPU time = the dispatch loop's wall clock), speedup per file.
//   4. direct block jobs (BatchDecoder::decode_raw): a block alone, two blocks merged into one
//      job, bad WBITS / out_start, truncated block bytes, too small / too large out_capacity, a
//      libbrotli FLUSH tail whose literals need the previous bytes as context (p1 / p2 from the
//      job; wrong context bytes must derail it) and one whose back-references reach before the
//      block (must fail).
//   5. corruption (--corrupt N, default 300): index fields / block bytes / tail / truncation /
//      trailing garbage of multi-block streams, in one batch. With retry (default) every result
//      must equal the whole-stream M1 decode of the same bytes (status, detail, out_size,
//      in_consumed, output); without retry an OK result must carry the right bytes (no silent
//      corruption) and nothing may hang or overflow.
// Passing also requires 0 validation errors. Exit 77 = no usable Vulkan device.

#include "batch_decoder.h"
#include "brotli_oracle.h"
#include "compressor.h"
#include "gpu_tables.h"
#include "indexed_decoder.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "vk_context.h"

#include <brotli/encode.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;
double secs_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Rng {  // splitmix64
  uint64_t state;
  uint64_t next() {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint64_t below(uint64_t n) { return n == 0 ? 0 : next() % n; }
};

const char* status_name(uint32_t s) {
  switch (s) {
    case VBR_DEC_OK: return "OK";
    case VBR_DEC_ERR_FORMAT: return "FORMAT";
    case VBR_DEC_ERR_TRUNCATED: return "TRUNCATED";
    case VBR_DEC_ERR_OUTPUT_OVERFLOW: return "OUTPUT_OVERFLOW";
    case VBR_DEC_ERR_SCRATCH: return "SCRATCH";
    case VBR_DEC_ERR_TRAILING_DATA: return "TRAILING_DATA";
    case VBR_DEC_IN_PROGRESS: return "IN_PROGRESS";
    case VBR_DEC_ERR_NOT_RUN: return "NOT_RUN";
    default: return "?";
  }
}

struct Options {
  size_t silesia_mib = 0;  // 0 = whole files
  bool silesia = true;
  uint32_t block_kib = 1024;
  size_t corrupt = 300;
  uint64_t seed = 1;
  bool each = true;  // per-file single-stream speedups
  uint32_t workers = 256;      // decoder workers (scratch = workers * 3 MiB)
  uint32_t budget = 1u << 17;  // work units per worker per dispatch (short GPU submissions)
  std::string only;
};

struct Stream {
  std::string name;
  std::vector<uint8_t> original;
  std::vector<uint8_t> br;
  uint32_t blocks = 0;
};

std::vector<std::pair<std::string, std::vector<uint8_t>>> dir_files(const std::string& dir,
                                                                    const std::string& prefix,
                                                                    size_t cap) {
  std::vector<std::pair<std::string, std::vector<uint8_t>>> out;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return out;
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file()) files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  for (const auto& f : files) {
    std::vector<uint8_t> d = vbr::oracle::read_file(f.string());
    if (cap != 0 && d.size() > cap) d.resize(cap);
    out.emplace_back(prefix + f.filename().string(), std::move(d));
  }
  return out;
}

// libbrotli streaming encode of a then (FLUSH) b then FINISH; returns the stream and the byte
// offset where the bytes after the flush start (a byte-aligned meta-block start at output
// position a.size()).
std::vector<uint8_t> flush_stream(std::span<const uint8_t> a, std::span<const uint8_t> b,
                                  int quality, int lgwin, size_t* split) {
  BrotliEncoderState* st = BrotliEncoderCreateInstance(nullptr, nullptr, nullptr);
  BrotliEncoderSetParameter(st, BROTLI_PARAM_QUALITY, uint32_t(quality));
  BrotliEncoderSetParameter(st, BROTLI_PARAM_LGWIN, uint32_t(lgwin));
  BrotliEncoderSetParameter(st, BROTLI_PARAM_MODE, BROTLI_MODE_TEXT);
  std::vector<uint8_t> out;
  auto run = [&](std::span<const uint8_t> in, BrotliEncoderOperation op) {
    size_t avail_in = in.size();
    const uint8_t* next_in = in.data();
    for (;;) {
      uint8_t buf[1 << 16];
      size_t avail_out = sizeof(buf);
      uint8_t* next_out = buf;
      if (!BrotliEncoderCompressStream(st, op, &avail_in, &next_in, &avail_out, &next_out,
                                       nullptr)) {
        throw std::runtime_error("BrotliEncoderCompressStream failed");
      }
      out.insert(out.end(), buf, next_out);
      if (avail_in == 0 && !BrotliEncoderHasMoreOutput(st)) {
        if (op != BROTLI_OPERATION_FINISH || BrotliEncoderIsFinished(st)) break;
      }
    }
  };
  run(a, BROTLI_OPERATION_FLUSH);
  *split = out.size();
  run(b, BROTLI_OPERATION_FINISH);
  BrotliEncoderDestroyInstance(st);
  return out;
}

std::vector<uint8_t> gen_text(size_t n, uint64_t seed) {
  static const char* words[] = {"the ", "of ", "and ", "brotli ", "decoder ", "parallel ",
                                "subgroup ", "meta-block ", "index ", "window ", "context ",
                                "literal ", "GPU ", "Vulkan ", "prefix ", "code ", "\n",
                                "Zebra ", "quartz ", "jumps ", "over ", "lazy ", "dogs, "};
  Rng r{seed};
  std::vector<uint8_t> out;
  while (out.size() < n) {
    const char* w = words[r.below(sizeof(words) / sizeof(words[0]))];
    out.insert(out.end(), w, w + std::strlen(w));
  }
  out.resize(n);
  return out;
}

struct Ctx {
  vbr::Context* ctx;
  vbr::DecodeTables tables;
  int errors = 0;
};

#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      std::printf("FAIL: " __VA_ARGS__);         \
      std::printf("\n");                         \
      ++T.errors;                                \
    }                                            \
  } while (0)

// ---- 2. valid batch ---------------------------------------------------------------------------
void valid_batch(Ctx& T, vbr::IndexedDecoder& dec, const std::vector<Stream>& streams,
                 const std::vector<std::vector<uint8_t>>& oracle, const char* label, bool m1) {
  std::vector<vbr::IndexedInput> in;
  uint64_t bytes = 0;
  for (const Stream& s : streams) {
    in.push_back({s.br, uint32_t(s.original.size())});
    bytes += s.original.size();
  }
  vbr::IndexedStats st;
  const auto out = dec.decode(in, &st);
  int bad = 0;
  for (size_t i = 0; i < streams.size(); ++i) {
    const auto& o = out[i];
    const bool ok = o.result.status == VBR_DEC_OK && o.indexed && !o.retried &&
                    o.bytes == streams[i].original && o.bytes == oracle[i];
    if (!ok && ++bad <= 10) {
      std::printf("FAIL %s [%s]: status %s detail 0x%x out %u/%zu indexed %d retried %d (%s)\n",
                  label, streams[i].name.c_str(), status_name(o.result.status), o.result.detail,
                  o.result.out_size, streams[i].original.size(), int(o.indexed), int(o.retried),
                  o.no_index_reason.c_str());
    }
  }
  T.errors += bad;
  std::printf("  %-14s tier1: %zu streams -> %u block jobs, %d failures; workers %u, %u dispatches "
              "(max %.1f ms); gpu %.1f ms -> %.3f GB/s; total %.1f ms (index %.1f)\n",
              label, streams.size(), st.jobs, bad, st.batch.worker_count, st.batch.dispatches,
              st.batch.max_dispatch_ms, st.batch.gpu_ms, bytes / (st.batch.gpu_ms * 1e6),
              st.total_ms, st.index_ms);
  if (!m1) return;
  vbr::IndexedDecoder::Options wo;
  wo.use_index = false;
  vbr::IndexedStats sw;
  const auto ow = dec.decode(in, wo, &sw);
  int badw = 0;
  for (size_t i = 0; i < streams.size(); ++i) {
    if (ow[i].result.status != VBR_DEC_OK || ow[i].bytes != streams[i].original) ++badw;
  }
  T.errors += badw;
  std::printf("  %-14s M1   : %zu whole-stream jobs, %d failures; workers %u, %u dispatches "
              "(max %.1f ms); gpu %.1f ms -> %.3f GB/s  => Tier-1 batch speedup %.2fx\n",
              label, streams.size(), badw, sw.batch.worker_count, sw.batch.dispatches,
              sw.batch.max_dispatch_ms, sw.batch.gpu_ms, bytes / (sw.batch.gpu_ms * 1e6),
              sw.batch.gpu_ms / st.batch.gpu_ms);
}

// ---- 3. single big files ----------------------------------------------------------------------
void single_files(Ctx& T, vbr::IndexedDecoder& dec, const std::vector<Stream>& streams) {
  std::printf("\n%-22s %10s %7s %10s %9s %10s %9s %8s %8s\n", "file (alone)", "size", "blocks",
              "tier1 ms", "MB/s", "M1 ms", "MB/s", "speedup", "max disp");
  double t1 = 0, tm = 0;
  uint64_t tot = 0;
  for (const Stream& s : streams) {
    if (s.name.rfind("silesia/", 0) != 0) continue;
    const vbr::IndexedInput in{s.br, uint32_t(s.original.size())};
    vbr::IndexedStats a, b;
    const auto oa = dec.decode(std::span(&in, 1), &a);
    vbr::IndexedDecoder::Options wo;
    wo.use_index = false;
    const auto ob = dec.decode(std::span(&in, 1), wo, &b);
    CHECK(oa[0].result.status == VBR_DEC_OK && oa[0].indexed && oa[0].bytes == s.original,
          "%s alone (tier1): %s", s.name.c_str(), status_name(oa[0].result.status));
    CHECK(ob[0].result.status == VBR_DEC_OK && ob[0].bytes == s.original, "%s alone (M1): %s",
          s.name.c_str(), status_name(ob[0].result.status));
    const double mb = s.original.size() / 1e6;
    std::printf("%-22s %10zu %7u %10.1f %9.1f %10.1f %9.1f %7.2fx %6.1f/%.1f\n", s.name.c_str(),
                s.original.size(), s.blocks, a.batch.gpu_ms, mb / (a.batch.gpu_ms / 1e3),
                b.batch.gpu_ms, mb / (b.batch.gpu_ms / 1e3), b.batch.gpu_ms / a.batch.gpu_ms,
                a.batch.max_dispatch_ms, b.batch.max_dispatch_ms);
    t1 += a.batch.gpu_ms;
    tm += b.batch.gpu_ms;
    tot += s.original.size();
  }
  if (tot != 0) {
    std::printf("%-22s %10llu %7s %10.1f %9.1f %10.1f %9.1f %7.2fx\n", "sum (one at a time)",
                (unsigned long long)tot, "", t1, tot / 1e3 / t1, tm, tot / 1e3 / tm, tm / t1);
  }
}

// ---- 4. direct block jobs -----------------------------------------------------------------------
struct Direct {
  std::string name;
  std::span<const uint8_t> bytes;  // job input
  vbr::RawJob job;                 // in_off / out_off filled by run_direct
  // expectation
  int expect = 0;  // 0: OK with `want` bytes at out_start; 1: any error; 2: no check;
                   // 3: must not be OK with exactly `want`
  uint32_t expect_status = 0xFFFFFFFFu, expect_detail = 0xFFFFFFFFu;
  std::span<const uint8_t> want;
};

void run_direct(Ctx& T, vbr::BatchDecoder& bd, std::vector<Direct>& cases) {
  std::vector<uint8_t> packed;
  std::vector<vbr::RawJob> jobs;
  uint64_t arena = 0;
  for (Direct& c : cases) {
    vbr::RawJob j = c.job;
    j.in_off = packed.size();
    j.in_size = uint32_t(c.bytes.size());
    packed.insert(packed.end(), c.bytes.begin(), c.bytes.end());
    packed.resize((packed.size() + 3) / 4 * 4 + 8, 0);
    j.out_off = arena;
    arena += (uint64_t(j.out_capacity) + 3) / 4 * 4;
    jobs.push_back(j);
  }
  std::vector<uint8_t> out;
  vbr::BatchStats st;
  const auto res = bd.decode_raw(packed, jobs, arena, out, &st);
  for (size_t i = 0; i < cases.size(); ++i) {
    const Direct& c = cases[i];
    const vbr::DecodeResult& r = res[i];
    bool ok = r.status != VBR_DEC_IN_PROGRESS && r.status != VBR_DEC_ERR_NOT_RUN;
    if (c.expect == 0) {
      ok = ok && r.status == VBR_DEC_OK && r.out_size == c.want.size() &&
           std::memcmp(out.data() + jobs[i].out_off + jobs[i].out_start, c.want.data(),
                       c.want.size()) == 0;
    } else if (c.expect == 1) {
      ok = ok && r.status != VBR_DEC_OK;
    }
    std::string info;
    if ((c.expect == 2 || c.expect == 3) && !c.want.empty()) {
      const bool same = r.status == VBR_DEC_OK && r.out_size == c.want.size() &&
                        std::memcmp(out.data() + jobs[i].out_off + jobs[i].out_start,
                                    c.want.data(), c.want.size()) == 0;
      info = same ? " (output identical)" : " (output differs)";
      if (c.expect == 3) ok = ok && !same;
    }
    if (c.expect_status != 0xFFFFFFFFu) ok = ok && r.status == c.expect_status;
    if (c.expect_detail != 0xFFFFFFFFu) ok = ok && r.detail == c.expect_detail;
    std::printf("  %-44s -> %-15s detail 0x%-5x out %8u in %8u  %s%s\n", c.name.c_str(),
                status_name(r.status), r.detail, r.out_size, r.in_consumed, ok ? "ok" : "FAIL",
                info.c_str());
    if (!ok) ++T.errors;
  }
  std::printf("  (%zu direct jobs, %u dispatches, max %.1f ms)\n", cases.size(), st.dispatches,
              st.max_dispatch_ms);
}

void direct_jobs(Ctx& T, vbr::BatchDecoder& bd, const Stream& s) {
  std::printf("\n[4] direct block jobs on %s (%u blocks)\n", s.name.c_str(), s.blocks);
  const auto idx = vbr::parse_index(s.br);
  if (!idx || idx->entries.size() < 3) {
    std::printf("FAIL: direct jobs need a stream with >= 3 blocks\n");
    ++T.errors;
    return;
  }
  const auto& E = idx->entries;
  const uint32_t wb = idx->header.lgwin;
  auto blk = [&](size_t k) { return std::span<const uint8_t>(s.br).subspan(E[k].comp_offset, E[k].comp_size); };
  auto orig = [&](size_t k, size_t nblk = 1) {
    uint64_t len = 0;
    for (size_t j = k; j < k + nblk; ++j) len += E[j].uncomp_len;
    return std::span<const uint8_t>(s.original).subspan(E[k].uncomp_offset, len);
  };
  auto job = [&](size_t k, uint32_t wbits) {
    vbr::RawJob j;
    j.out_start = E[k].uncomp_offset;
    j.out_capacity = E[k].uncomp_offset + E[k].uncomp_len;
    j.flags = VBR_DEC_JOB_BLOCK | wbits | (idx->prev[k] << VBR_DEC_JOB_PREV_SHIFT);
    return j;
  };
  const size_t k = 1;
  std::vector<Direct> c;
  {
    Direct d{"block 1 alone", blk(k), job(k, wb)};
    d.want = orig(k);
    c.push_back(d);
  }
  {
    Direct d{"block 0 alone", blk(0), job(0, wb)};
    d.want = orig(0);
    c.push_back(d);
  }
  {
    Direct d{"blocks 1+2 merged into one job",
             std::span<const uint8_t>(s.br).subspan(E[1].comp_offset, E[1].comp_size + E[2].comp_size),
             job(1, wb)};
    d.job.out_capacity = E[2].uncomp_offset + E[2].uncomp_len;
    d.want = orig(1, 2);
    c.push_back(d);
  }
  {
    Direct d{"blocks 1+2 bytes, block-1 capacity",
             std::span<const uint8_t>(s.br).subspan(E[1].comp_offset, E[1].comp_size + E[2].comp_size),
             job(1, wb)};
    d.expect = 1;
    d.expect_status = VBR_DEC_ERR_OUTPUT_OVERFLOW;
    c.push_back(d);
  }
  for (uint32_t w : {0u, 9u, 25u, 31u}) {
    Direct d{"WBITS " + std::to_string(w), blk(k), job(k, w)};
    d.expect = 1;
    d.expect_status = VBR_DEC_ERR_FORMAT;
    d.expect_detail = VBR_DEC_DETAIL_BLOCK_JOB;
    c.push_back(d);
  }
  {
    Direct d{"out_start > out_capacity", blk(k), job(k, wb)};
    d.job.out_capacity = d.job.out_start - 1;
    d.expect = 1;
    d.expect_detail = VBR_DEC_DETAIL_BLOCK_JOB;
    c.push_back(d);
  }
  for (uint32_t cut : {0u, 1u, 7u, E[k].comp_size / 2, E[k].comp_size - 1}) {
    Direct d{"block truncated to " + std::to_string(cut) + " B", blk(k).first(cut), job(k, wb)};
    d.expect = 1;
    c.push_back(d);
  }
  {
    Direct d{"capacity uncomp_len - 1", blk(k), job(k, wb)};
    d.job.out_capacity -= 1;
    d.expect = 1;
    d.expect_status = VBR_DEC_ERR_OUTPUT_OVERFLOW;
    c.push_back(d);
  }
  {
    Direct d{"capacity uncomp_len + 1", blk(k), job(k, wb)};
    d.job.out_capacity += 1;
    d.expect = 1;
    d.expect_status = VBR_DEC_ERR_FORMAT;
    d.expect_detail = VBR_DEC_DETAIL_BLOCK_SIZE;
    c.push_back(d);
  }
  {
    Direct d{"whole stream bytes as a block job", s.br, job(0, wb)};
    d.expect = 2;  // anything but a hang
    c.push_back(d);
  }

  // libbrotli FLUSH tails: a = 2 KiB random bytes, b = text after a byte-aligned flush.
  static std::vector<uint8_t> a, b, br_ctx, br_ref, ab;
  static size_t split_ctx = 0, split_ref = 0;
  {
    Rng r{77};
    a.resize(2048);
    for (auto& x : a) x = uint8_t(r.next());
    // Context-relevant last bytes that occur nowhere in b (no back-reference can start in a).
    a[2046] = '.';
    a[2047] = ';';
    // Real English text (libbrotli q11 uses literal context modeling on it).
    b = vbr::oracle::read_file(std::string(VBR_BROTLI_TESTDATA_DIR) + "/alice29.txt");
    br_ctx = flush_stream(a, b, 11, 22, &split_ctx);
    // Second stream: b repeats a's tail, so b's back-references reach into a.
    ab.assign(a.end() - 1024, a.end());
    ab.insert(ab.end(), b.begin(), b.begin() + 4096);
    br_ref = flush_stream(a, ab, 9, 22, &split_ref);
  }
  CHECK(vbr::oracle::decompress(br_ctx).has_value(), "flush stream does not round-trip");
  auto tail_job = [&](size_t split, const std::vector<uint8_t>& br, uint32_t len, uint32_t prev) {
    vbr::RawJob j;
    j.out_start = uint32_t(a.size());
    j.out_capacity = uint32_t(a.size()) + len;
    j.flags = VBR_DEC_JOB_BLOCK | 22u | (prev << VBR_DEC_JOB_PREV_SHIFT);
    (void)split;
    (void)br;
    return j;
  };
  const uint32_t prev_ok = uint32_t(a[a.size() - 1]) | uint32_t(a[a.size() - 2]) << 8;
  {
    Direct d{"libbrotli q11 tail, p1/p2 from the job",
             std::span<const uint8_t>(br_ctx).subspan(split_ctx), tail_job(split_ctx, br_ctx, uint32_t(b.size()), prev_ok)};
    d.want = b;
    c.push_back(d);
  }
  // The same tail with wrong context bytes must NOT decode to b: proves the job's p1 / p2 reach
  // the literal context (libbrotli q11 uses a literal context map on alice29.txt).
  for (uint32_t wrong : {0x2020u, 0x6161u, 0x3030u, 0xA9C3u, 0x0000u}) {
    char nm[64];
    std::snprintf(nm, sizeof(nm), "libbrotli q11 tail, wrong p1/p2 0x%04x", wrong);
    Direct d{nm, std::span<const uint8_t>(br_ctx).subspan(split_ctx),
             tail_job(split_ctx, br_ctx, uint32_t(b.size()), wrong)};
    d.expect = 3;  // must not reproduce b
    d.want = b;
    c.push_back(d);
  }
  {
    Direct d{"libbrotli tail referencing before start",
             std::span<const uint8_t>(br_ref).subspan(split_ref), tail_job(split_ref, br_ref, uint32_t(ab.size()), prev_ok)};
    d.expect = 1;
    d.expect_status = VBR_DEC_ERR_FORMAT;
    d.expect_detail = VBR_DEC_DETAIL_BLOCK_REF;
    c.push_back(d);
  }
  run_direct(T, bd, c);
}

// ---- 5. corruption ------------------------------------------------------------------------------
void corruption(Ctx& T, vbr::IndexedDecoder& dec, const std::vector<Stream>& sources,
                size_t count, uint64_t seed) {
  std::printf("\n[5] corruption: %zu streams from %zu multi-block sources\n", count, sources.size());
  Rng r{seed};
  struct Item {
    std::string kind;
    std::vector<uint8_t> br;
    uint32_t cap;
    size_t src;
  };
  std::vector<Item> items;
  for (size_t t = 0; t < count; ++t) {
    const size_t si = r.below(sources.size());
    const Stream& s = sources[si];
    const auto idx = vbr::parse_index(s.br);
    Item it{"", s.br, uint32_t(s.original.size()), si};
    std::vector<uint8_t>& br = it.br;
    const uint32_t n = idx->header.count;
    const uint32_t base = idx->data_offset - (16u + 20u * n);  // index start
    const uint32_t kind = uint32_t(r.below(9));
    auto put32 = [&](uint32_t off, uint32_t v) { std::memcpy(br.data() + off, &v, 4); };
    auto get32 = [&](uint32_t off) { uint32_t v; std::memcpy(&v, br.data() + off, 4); return v; };
    switch (kind) {
      case 0: {  // one entry field: random value
        const uint32_t k = uint32_t(r.below(n)), f = uint32_t(r.below(4));
        put32(base + 16 + 16 * k + 4 * f, uint32_t(r.next()));
        it.kind = "entry field random";
        break;
      }
      case 1: {  // one entry field: small delta
        const uint32_t k = uint32_t(r.below(n)), f = uint32_t(r.below(4));
        const int32_t d = int32_t(r.below(17)) - 8;
        put32(base + 16 + 16 * k + 4 * f, get32(base + 16 + 16 * k + 4 * f) + uint32_t(d ? d : 1));
        it.kind = "entry field +-delta";
        break;
      }
      case 2: {  // consistent lie: move a block boundary (comp or uncomp) between k and k+1
        const uint32_t k = uint32_t(r.below(n - 1));
        const int32_t d = int32_t(r.below(65)) - 32;
        const uint32_t dd = uint32_t(d ? d : 1);
        if (r.below(2)) {
          put32(base + 16 + 16 * k + 4, get32(base + 16 + 16 * k + 4) + dd);          // comp_size k
          put32(base + 16 + 16 * (k + 1), get32(base + 16 + 16 * (k + 1)) + dd);      // comp_off k+1
          put32(base + 16 + 16 * (k + 1) + 4, get32(base + 16 + 16 * (k + 1) + 4) - dd);
          it.kind = "comp boundary moved";
        } else {
          put32(base + 16 + 16 * k + 12, get32(base + 16 + 16 * k + 12) + dd);        // uncomp_len k
          put32(base + 16 + 16 * (k + 1) + 8, get32(base + 16 + 16 * (k + 1) + 8) + dd);
          put32(base + 16 + 16 * (k + 1) + 12, get32(base + 16 + 16 * (k + 1) + 12) - dd);
          it.kind = "uncomp boundary moved";
        }
        break;
      }
      case 3: {  // header / prev words
        const uint32_t w = uint32_t(r.below(4 + n));
        const uint32_t off = w < 4 ? base + 4 * w : base + 16 + 16 * n + 4 * (w - 4);
        br[off + r.below(4)] ^= uint8_t(1u << r.below(8));
        it.kind = w < 4 ? "header bit flip" : "prev bit flip";
        break;
      }
      case 4: {  // bit flip(s) inside block data
        const int flips = 1 + int(r.below(3));
        for (int f = 0; f < flips; ++f) {
          const size_t p = idx->data_offset + r.below(br.size() - 1 - idx->data_offset);
          br[p] ^= uint8_t(1u << r.below(8));
        }
        it.kind = "block data bit flips";
        break;
      }
      case 5: {  // truncation
        br.resize(r.below(br.size()));
        it.kind = "truncated";
        break;
      }
      case 6: {  // trailing garbage / tail changes
        if (r.below(2)) {
          const size_t extra = 1 + r.below(16);
          for (size_t e = 0; e < extra; ++e) br.push_back(uint8_t(r.next()));
          it.kind = "trailing garbage";
        } else {
          br.back() ^= uint8_t(1u << r.below(8));
          it.kind = "tail bit flip";
        }
        break;
      }
      case 7: {  // too small out_capacity
        it.cap = uint32_t(r.below(it.cap));
        it.kind = "small out_capacity";
        break;
      }
      default: {  // swap two entries' uncomp_len (sizes stay contiguous only if equal)
        const uint32_t k = uint32_t(r.below(n - 1));
        const uint32_t la = get32(base + 16 + 16 * k + 12), lb = get32(base + 16 + 16 * (k + 1) + 12);
        put32(base + 16 + 16 * k + 12, lb);
        put32(base + 16 + 16 * (k + 1) + 12, la);
        put32(base + 16 + 16 * (k + 1) + 8, get32(base + 16 + 16 * k + 8) + lb);
        it.kind = "uncomp_len swapped";
        break;
      }
    }
    items.push_back(std::move(it));
  }

  std::vector<vbr::IndexedInput> in;
  std::vector<vbr::BatchInput> bin;
  for (const Item& it : items) {
    in.push_back({it.br, it.cap});
    bin.push_back({it.br, it.cap});
  }
  vbr::IndexedStats s1, s2;
  vbr::BatchStats s3;
  const auto o_retry = dec.decode(in, &s1);
  vbr::IndexedDecoder::Options nr;
  nr.retry_failed = false;
  const auto o_noretry = dec.decode(in, nr, &s2);
  const auto o_m1 = dec.batch().decode(bin, &s3);

  int bad = 0;
  uint32_t hist[8] = {};
  uint32_t n_indexed = 0, n_retried = 0, n_block_fail = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    const auto& a = o_retry[i];
    const auto& b = o_noretry[i];
    const auto& m = o_m1[i];
    hist[std::min<uint32_t>(a.result.status, 7u)]++;
    n_indexed += a.indexed;
    n_retried += a.retried;
    n_block_fail += b.indexed && b.result.status != VBR_DEC_OK;
    std::string why;
    if (a.result.status != m.result.status || a.result.detail != m.result.detail ||
        a.result.out_size != m.result.out_size ||
        (a.result.status != VBR_DEC_OK && a.result.in_consumed != m.result.in_consumed) ||
        a.bytes != m.bytes) {
      why = "retry result != whole-stream M1 result";
    }
    if (b.result.status == VBR_DEC_OK && (m.result.status != VBR_DEC_OK || b.bytes != m.bytes)) {
      why = "no-retry OK with wrong bytes (silent corruption)";
    }
    if (b.result.status == VBR_DEC_IN_PROGRESS || b.result.status == VBR_DEC_ERR_NOT_RUN ||
        b.bytes.size() != b.result.out_size) {
      why = "no-retry result not final";
    }
    if (m.result.status == VBR_DEC_OK) {
      // A valid stream (the index is only metadata) must decode to the source bytes.
      const auto& src = sources[items[i].src].original;
      const auto o = vbr::oracle::decompress(items[i].br);
      if (o.has_value() != true || *o != m.bytes) why = "M1 OK but libbrotli disagrees";
      (void)src;
    }
    if (!why.empty() && ++bad <= 15) {
      std::printf("FAIL corrupt #%zu (%s): %s | retry %s/0x%x out %u in %u idx %d | noretry %s/0x%x "
                  "out %u | M1 %s/0x%x out %u in %u\n",
                  i, items[i].kind.c_str(), why.c_str(), status_name(a.result.status),
                  a.result.detail, a.result.out_size, a.result.in_consumed, int(a.indexed),
                  status_name(b.result.status), b.result.detail, b.result.out_size,
                  status_name(m.result.status), m.result.detail, m.result.out_size,
                  m.result.in_consumed);
    }
  }
  T.errors += bad;
  std::printf("  statuses: OK=%u FORMAT=%u TRUNCATED=%u OUTPUT_OVERFLOW=%u TRAILING_DATA=%u other=%u\n",
              hist[0], hist[1], hist[2], hist[3], hist[5], hist[4] + hist[6] + hist[7]);
  std::printf("  index still usable: %u, block failure -> whole-stream retry: %u (no-retry block "
              "failures %u); mismatches %d\n",
              n_indexed, n_retried, n_block_fail, bad);
  std::printf("  batch: tier1 %u jobs, %u dispatches (max %.1f ms) + retry %u dispatches; "
              "M1 %u dispatches (max %.1f ms)\n",
              s1.jobs, s1.batch.dispatches, s1.batch.max_dispatch_ms, s1.retry.dispatches,
              s3.dispatches, s3.max_dispatch_ms);
}

int run(vbr::Context& ctx, const Options& o) {
  std::printf("device: %s (subgroup %u, min %u, max %u), validation %s\n", ctx.info().name.c_str(),
              ctx.info().subgroup_size, ctx.info().min_subgroup_size, ctx.info().max_subgroup_size,
              ctx.validation_enabled() ? "enabled" : "disabled");
  Ctx T{&ctx, {}};
  const vbr::StaticTables stt = vbr::build_static_tables();
  vbr::GpuStaticTables gst = vbr::upload_static_tables(ctx, stt);
  const vbr::PrefixCodeLUT lut = vbr::build_prefix_code_lut();
  vbr::Buffer lut_buf = ctx.create_device_buffer(sizeof(lut));
  ctx.upload(lut_buf, &lut, sizeof(lut));
  T.tables.dict_addr = gst.dict.address;
  T.tables.dict_lut_addr = gst.lut.address;
  T.tables.transforms_addr = gst.transforms.address;
  T.tables.affixes_addr = gst.affixes.address;
  T.tables.prefix_lut_addr = lut_buf.address;

  // ---- 1. compress ------------------------------------------------------------------------------
  auto files = dir_files(VBR_BROTLI_TESTDATA_DIR, "testdata/", 0);
  if (o.silesia) {
    for (auto& f : dir_files(VBR_SILESIA_DIR, "silesia/", o.silesia_mib << 20)) files.push_back(std::move(f));
  }
  if (!o.only.empty()) {
    std::erase_if(files, [&](const auto& f) { return f.first.find(o.only) == std::string::npos; });
  }
  std::vector<Stream> streams;
  std::vector<std::vector<uint8_t>> oracle;
  {
    vbr::Compressor comp(ctx);
    vbr::Compressor::Options co;
    co.lgwin = 22;
    co.block_size = o.block_kib * 1024;
    co.self_contained = true;
    const auto t0 = Clock::now();
    uint64_t tin = 0, tout = 0, tblocks = 0;
    for (auto& [name, data] : files) {
      Stream s;
      s.name = name;
      s.br = comp.compress(data, co);
      s.original = std::move(data);
      std::string why;
      const auto idx = vbr::parse_index(s.br, &why);
      CHECK(idx.has_value(), "%s: compressor output has no usable index (%s)", name.c_str(), why.c_str());
      s.blocks = idx ? idx->header.count : 0;
      auto dec = vbr::oracle::decompress(s.br);
      CHECK(dec && *dec == s.original, "%s: libbrotli round trip failed", name.c_str());
      oracle.push_back(dec ? std::move(*dec) : std::vector<uint8_t>{});
      tin += s.original.size();
      tout += s.br.size();
      tblocks += s.blocks;
      streams.push_back(std::move(s));
    }
    std::printf("[1] compressed %zu files (%.1f MiB -> %.1f MiB, %llu blocks of <= %u KiB, "
                "--self-contained, lgwin 22) in %.1f s; libbrotli round trip + index checked\n",
                streams.size(), tin / 1048576.0, tout / 1048576.0, (unsigned long long)tblocks,
                o.block_kib, secs_since(t0));
  }

  // ---- 2. valid batch ---------------------------------------------------------------------------
  std::printf("\n[2] all streams in one batch\n");
  {
    vbr::IndexedDecoder dec(ctx, T.tables, {}, 0, o.workers, o.budget);
    (void)dec.decode(std::span<const vbr::IndexedInput>{});  // no-op
    valid_batch(T, dec, streams, oracle, "default sg", true);
  }
  for (uint32_t sg : {32u, 64u}) {
    if (sg < ctx.info().min_subgroup_size || sg > ctx.info().max_subgroup_size ||
        sg == ctx.info().subgroup_size) {
      continue;
    }
    vbr::IndexedDecoder dec(ctx, T.tables, {}, sg, o.workers, o.budget);
    valid_batch(T, dec, streams, oracle, sg == 32 ? "subgroup 32" : "subgroup 64", false);
  }

  vbr::IndexedDecoder dec(ctx, T.tables, {}, 0, o.workers, o.budget);
  // ---- 3. single big files ----------------------------------------------------------------------
  if (o.each) single_files(T, dec, streams);

  // ---- 4. direct block jobs ---------------------------------------------------------------------
  // Multi-block sources (small blocks) for the direct and corruption suites.
  std::vector<Stream> sources;
  {
    vbr::Compressor comp(ctx);
    vbr::Compressor::Options co;
    co.lgwin = 22;
    co.block_size = 64 * 1024;
    co.self_contained = true;
    std::vector<std::pair<std::string, std::vector<uint8_t>>> src;
    src.emplace_back("text 1 MiB", gen_text(1 << 20, 11));
    for (const Stream& s : streams) {
      if (s.name == "silesia/samba" || s.name == "silesia/x-ray" || s.name == "silesia/dickens") {
        src.emplace_back(s.name + " 1 MiB",
                         std::vector<uint8_t>(s.original.begin(),
                                              s.original.begin() + std::min<size_t>(s.original.size(), 1 << 20)));
      }
    }
    for (auto& [name, data] : src) {
      Stream s;
      s.name = name;
      s.br = comp.compress(data, co);
      s.original = std::move(data);
      const auto idx = vbr::parse_index(s.br);
      s.blocks = idx ? idx->header.count : 0;
      CHECK(idx && s.blocks >= 3, "%s: expected >= 3 blocks", name.c_str());
      if (idx && s.blocks >= 3) sources.push_back(std::move(s));
    }
  }
  if (!sources.empty()) {
    direct_jobs(T, dec.batch(), sources[0]);
    // ---- 5. corruption --------------------------------------------------------------------------
    if (o.corrupt != 0) corruption(T, dec, sources, o.corrupt, o.seed);
  }

  std::printf("\ndevice memory in use at the end: %.0f MiB\n", ctx.memory_in_use_bytes() / 1048576.0);
  ctx.destroy_buffer(lut_buf);
  vbr::destroy(ctx, gst);
  std::printf("verification errors: %d\n", T.errors);
  return T.errors == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--silesia-mib" && i + 1 < argc) o.silesia_mib = std::stoull(argv[++i]);
    else if (a == "--no-silesia") o.silesia = false;
    else if (a == "--block-kib" && i + 1 < argc) o.block_kib = uint32_t(std::stoul(argv[++i]));
    else if (a == "--corrupt" && i + 1 < argc) o.corrupt = std::stoull(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) o.seed = std::stoull(argv[++i]);
    else if (a == "--no-each") o.each = false;
    else if (a == "--workers" && i + 1 < argc) o.workers = uint32_t(std::stoul(argv[++i]));
    else if (a == "--budget" && i + 1 < argc) o.budget = uint32_t(std::stoul(argv[++i]));
    else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("tier1 SKIPPED: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  int status = 0;
  try {
    status = run(*ctx, o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
    status = 1;
  }
  const uint32_t verr = ctx->validation_error_count();
  std::printf("validation errors: %u\n", verr);
  if (verr != 0) {
    std::fprintf(stderr, "FAIL: %u validation error(s) reported\n", verr);
    status = 1;
  }
  if (status == 0) std::printf("tier1: PASS\n");
  return status;
}
