// test_materialize — vbr::Materializer (Pass 2: token scan, literal/dictionary
// writes, parallel LZ77 resolution) against the sequential CPU reference.
//
// Cases: greedy-LZ77 token streams over generated text/binary and the Silesia
// files (VBR_SILESIA_DIR, if present) with random dictionary tokens spliced
// in; adversarial streams (RLE dist 1..15, chains of depth > 1000 inside and
// across tiles, cross-token copies, all-dictionary, empty tokens, max-length
// runs, random mixes); two malformed streams (error bits, no hang); and big
// streams of --size bytes (default 64 MiB) that are also benchmarked with GPU
// timestamps. Every output byte and every out_offset is compared.
// Exit: 0 pass, 1 fail, 77 no Vulkan device.
//
// Usage: test_materialize [--size N] [--iters K] [--silesia-cap N] [--no-silesia]
//                         [--bench-only]   (only the big benchmarked streams)

#include "gpu_tables.h"
#include "gpu_timer.h"
#include "materializer.h"
#include "token_gen.h"
#include "vk_context.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#ifndef VBR_SILESIA_DIR
#define VBR_SILESIA_DIR ""
#endif

namespace {

using vbr::Materializer;
using vbr::matgen::Generated;

struct Env {
  vbr::Context* ctx;
  Materializer* mat;
  vbr::test::GpuTimer* timer;
  int iters;
};

std::vector<uint8_t> read_file(const std::string& path, size_t cap) {
  std::ifstream f(path, std::ios::binary);
  std::vector<uint8_t> v((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (v.size() > cap) v.resize(cap);
  return v;
}

// Destroys the listed buffers on scope exit (also on exceptions).
struct BufferGuard {
  vbr::Context& ctx;
  std::vector<vbr::Buffer*> bufs;
  ~BufferGuard() {
    for (vbr::Buffer* b : bufs) ctx.destroy_buffer(*b);
  }
};

VkDeviceSize round4(uint64_t x) { return std::max<VkDeviceSize>(16, (x + 15) & ~uint64_t(15)); }

// Runs one stream; out_size_override != 0 runs it with a wrong out_size.
// expect_errors: the run must report exactly these error bits (and not hang).
bool run_case(Env& env, const Generated& g, bool bench, uint64_t out_size_override = 0,
              uint32_t expect_errors = 0) {
  vbr::Context& ctx = *env.ctx;
  const uint64_t n = g.tokens.size();
  const uint64_t out_size = out_size_override ? out_size_override : g.expected.size();
  vbr::Buffer tokens = ctx.create_device_buffer(round4(n * sizeof(vbr::BrotliToken)));
  vbr::Buffer lits = ctx.create_device_buffer(round4(g.literals.size()));
  vbr::Buffer out = ctx.create_device_buffer(round4(out_size));
  BufferGuard guard{ctx, {&tokens, &lits, &out}};
  if (n > 0) ctx.upload(tokens, g.tokens.data(), n * sizeof(vbr::BrotliToken));
  if (!g.literals.empty()) ctx.upload(lits, g.literals.data(), g.literals.size());

  Materializer::Job job;
  job.tokens = tokens.address;
  job.n = n;
  job.literals = lits.address;
  job.literals_size = g.literals.size();
  job.out = out.address;
  job.out_size = out_size;

  ctx.submit_and_wait([&](VkCommandBuffer cmd) {
    vkCmdFillBuffer(cmd, out.buffer, 0, VK_WHOLE_SIZE, 0xCDCDCDCDu);  // poison
    vbr::Context::cmd_barrier(cmd);
    env.timer->reset(cmd);
    env.mat->record(cmd, job, env.timer->pool());
  });
  const Materializer::Result r = env.mat->read_result(job);
  const double first_ms = env.timer->ms(0, 2);

  bool ok = true;
  std::string why;
  if (expect_errors != 0) {
    ok = (r.errors & expect_errors) == expect_errors;
    if (!ok) why = "expected error bits not reported";
  } else {
    std::vector<uint8_t> got(out_size);
    if (out_size > 0) ctx.download(out, got.data(), out_size);
    std::vector<vbr::BrotliToken> toks(n);
    if (n > 0) ctx.download(tokens, toks.data(), n * sizeof(vbr::BrotliToken));
    uint32_t o = 0;
    for (uint64_t i = 0; i < n && ok; ++i) {
      if (toks[i].out_offset != o) {
        ok = false;
        why = "out_offset[" + std::to_string(i) + "] = " + std::to_string(toks[i].out_offset) +
              ", want " + std::to_string(o);
      }
      o += uint32_t(g.tokens[i].lit_len) + g.tokens[i].copy_len;
    }
    if (!r.ok(out_size)) {
      ok = false;
      why = "status: total=" + std::to_string(r.total) + " errors=" + std::to_string(r.errors) +
            " unresolved=" + std::to_string(r.unresolved);
    }
    for (uint64_t i = 0; i < out_size && ok; ++i) {
      if (got[i] != g.expected[i]) {
        uint64_t bad = 0;
        for (uint64_t j = i; j < out_size; ++j) bad += got[j] != g.expected[j];
        ok = false;
        why = "first mismatch at byte " + std::to_string(i) + " (got " + std::to_string(got[i]) +
              ", want " + std::to_string(g.expected[i]) + "), " + std::to_string(bad) + " bad bytes";
      }
    }
  }
  std::printf("  %-34s %9llu tok %10llu B  prim %9u %8.3f ms  %s\n", g.name.c_str(),
              (unsigned long long)n, (unsigned long long)out_size, r.primaries, first_ms,
              ok ? "ok" : "FAIL");
  if (!ok) std::printf("    %s\n", why.c_str());

  if (bench && (ok || std::getenv("VBR_MAT_BENCH_ALWAYS") != nullptr)) {  // env: profiling experiments
    std::vector<double> tot, st[2];
    for (int it = 0; it < env.iters; ++it) {
      ctx.submit_and_wait([&](VkCommandBuffer cmd) {
        env.timer->reset(cmd);
        env.mat->record(cmd, job, env.timer->pool());
      });
      tot.push_back(env.timer->ms(0, 2));
      for (uint32_t s = 0; s < 2; ++s) st[s].push_back(env.timer->ms(s, s + 1));
    }
    auto med = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    const double m = med(tot);
    std::printf("    bench: median %.3f ms (min %.3f) over %d runs -> %.1f GB/s output "
                "(scan+dict %.3f, tile %.3f ms)\n",
                m, *std::min_element(tot.begin(), tot.end()), env.iters,
                double(out_size) / (m * 1e-3) / 1e9, med(st[0]), med(st[1]));
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t big = 64ull << 20;
  uint64_t silesia_cap = 64ull << 20;
  bool silesia = true;
  bool bench_only = false;
  int iters = 10;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--size") && i + 1 < argc) big = std::strtoull(argv[++i], nullptr, 0);
    else if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--silesia-cap") && i + 1 < argc) silesia_cap = std::strtoull(argv[++i], nullptr, 0);
    else if (!std::strcmp(argv[i], "--no-silesia")) silesia = false;
    else if (!std::strcmp(argv[i], "--bench-only")) bench_only = true;
  }
  big = std::min<uint64_t>(big, Materializer::kMaxOutSize - (1u << 20));

  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("SKIP: no usable Vulkan device: %s\n", e.what());
    return 77;
  }

  bool ok = true;
  try {
    std::printf("device: %s (subgroup %u), validation %s\n", ctx->info().name.c_str(),
                ctx->info().subgroup_size, ctx->validation_enabled() ? "on" : "off");
    const vbr::StaticTables tables = vbr::build_static_tables();
    vbr::GpuStaticTables gt = vbr::upload_static_tables(*ctx, tables);
    BufferGuard gt_guard{*ctx, {&gt.dict, &gt.lut, &gt.transforms, &gt.affixes}};
    Materializer::Tables mt;
    mt.dict = gt.dict.address;
    mt.lut = gt.lut.address;
    mt.transforms = gt.transforms.address;
    mt.affixes = gt.affixes.address;
    // The fixed adversarial cases need up to ~64 MiB.
    const uint64_t max_out = std::max<uint64_t>({big, silesia_cap, 64ull << 20}) + (1u << 20);
    {
      Materializer mat(*ctx, mt, Materializer::kMaxTokens, max_out);
      vbr::test::GpuTimer timer(*ctx, 3);
      Env env{ctx.get(), &mat, &timer, iters};
      std::printf("materializer scratch: %.1f MiB\n", double(mat.scratch_bytes()) / (1 << 20));
      namespace mg = vbr::matgen;

      if (!bench_only) {
      std::printf("adversarial / synthetic streams:\n");
      for (uint32_t d = 1; d <= 15; ++d) ok = run_case(env, mg::gen_rle(d, (1u << 20) + d * 777, d, tables), false) && ok;
      ok = run_case(env, mg::gen_rle_mix(8u << 20, 3, tables), false) && ok;
      ok = run_case(env, mg::gen_chain(2000, tables), false) && ok;
      ok = run_case(env, mg::gen_chain(100000, tables), false) && ok;
      ok = run_case(env, mg::gen_long_chain(1500, 11, tables), false) && ok;
      ok = run_case(env, mg::gen_long_chain(20000, 12, tables), false) && ok;
      ok = run_case(env, mg::gen_cross_boundary(tables), false) && ok;
      ok = run_case(env, mg::gen_all_dict(1, 5, tables), false) && ok;
      ok = run_case(env, mg::gen_all_dict(50000, 6, tables), false) && ok;
      ok = run_case(env, mg::gen_degenerate(tables), false) && ok;
      ok = run_case(env, mg::gen_max_lengths(9, tables), false) && ok;
      for (uint64_t s = 0; s < 4; ++s) ok = run_case(env, mg::gen_random(3000 + s * 2000, 100 + s, tables), false) && ok;
      ok = run_case(env, mg::greedy_lz77("lz77 synth text 4 MiB", mg::synth_text(4u << 20, 1), tables, 21, 1000), false) && ok;
      ok = run_case(env, mg::greedy_lz77("lz77 synth binary 4 MiB", mg::synth_binary(4u << 20, 2), tables, 22, 5000), false) && ok;
      {
        Generated empty;
        empty.name = "no tokens";
        ok = run_case(env, empty, false) && ok;
        Generated bad = mg::gen_cross_boundary(tables);
        bad.name = "malformed: dist > position";
        bad.tokens[3].dist_or_dict = 1u << 20;
        ok = run_case(env, bad, false, 0, Materializer::kErrDist) && ok;
        bad = mg::gen_cross_boundary(tables);
        bad.name = "malformed: out_size mismatch";
        ok = run_case(env, bad, false, bad.expected.size() + 5, Materializer::kErrSize) && ok;
      }
      }  // !bench_only

      const std::string sdir = VBR_SILESIA_DIR;
      std::vector<uint8_t> concat;
      if (silesia && !sdir.empty() && std::filesystem::is_directory(sdir)) {
        std::printf("silesia (%s, files capped at %llu bytes):\n", sdir.c_str(), (unsigned long long)silesia_cap);
        std::vector<std::filesystem::path> files;
        for (const auto& e : std::filesystem::directory_iterator(sdir)) {
          if (e.is_regular_file()) files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        for (const auto& f : files) {
          std::vector<uint8_t> data = read_file(f.string(), silesia_cap);
          if (concat.size() < big) concat.insert(concat.end(), data.begin(), data.begin() + std::min<size_t>(data.size(), big - concat.size()));
          if (!bench_only) ok = run_case(env, mg::greedy_lz77("lz77 " + f.filename().string(), data, tables, 31, 4000), false) && ok;
        }
      } else {
        std::printf("silesia: skipped (--no-silesia, or no directory at '%s')\n", sdir.c_str());
      }

      std::printf("big streams (%llu bytes, benchmarked):\n", (unsigned long long)big);
      if (concat.size() >= big) {
        ok = run_case(env, mg::greedy_lz77("lz77 silesia concat", concat, tables, 41, 4000), true) && ok;
      }
      concat.clear();
      concat.shrink_to_fit();
      ok = run_case(env, mg::greedy_lz77("lz77 synth text", mg::synth_text(big, 5), tables, 42, 4000), true) && ok;
      ok = run_case(env, mg::gen_rle_mix(big, 43, tables), true) && ok;
      ok = run_case(env, mg::gen_rle(1, big, 44, tables), true) && ok;
      ok = run_case(env, mg::gen_long_chain(int(big / 3072), 45, tables), true) && ok;
    }
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    ok = false;
  }

  const uint32_t verr = ctx->validation_error_count();
  std::printf("validation errors: %u\n", verr);
  if (verr > 0) ok = false;
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
