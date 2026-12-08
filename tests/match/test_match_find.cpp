// GPU match finder test (PLAN.md §5 stage 1): vbr::MatchFinder output must be IDENTICAL to the
// CPU reference (match_ref.h) on every input; also reports quality against a brute-force longest
// match and throughput on a big input. Exit 0 pass, 1 fail, 77 no usable Vulkan device.
//
// Usage: test_match_find [--size BYTES] [--seed S] [--samples N] [--iters N]
//                        [--no-small] [--no-silesia] [--no-bench] [--bench-max-len L]
//                        [--bench-R R]
//   --size     benchmark input size (default 64 MiB; Silesia files concatenated, else text)
//   --samples  positions per input sampled for the brute-force quality report (default 1000)

#include "match_finder.h"
#include "match_inputs.h"
#include "match_ref.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using vbr::MatchCandidate;
using vbr::MatchFindParams;

struct Named {
  const char* name;
  MatchFindParams p;
};

MatchFindParams mk(uint32_t lgwin, uint32_t R, uint32_t K, uint32_t max_len, uint32_t min_len) {
  MatchFindParams p;
  p.window = (1u << lgwin) - 16;
  p.R = R;
  p.K = K;
  p.max_len = max_len;
  p.min_len = min_len;
  return p;
}

const Named kQ9{"q9  lgwin22 R16 K4", mk(22, 16, 4, 65535, 4)};
const Named kQ11{"q11 lgwin22 R64 K8", mk(22, 64, 8, 65535, 4)};
const Named kSmallParams[] = {
    kQ9,
    kQ11,
    {"lgwin10 R16 K4", mk(10, 16, 4, 65535, 4)},
    {"lgwin16 R8 K2 max32 min5", mk(16, 8, 2, 32, 5)},
    {"lgwin24 R1 K1 max4", mk(24, 1, 1, 4, 4)},
    {"lgwin18 R64 K3 max300 min6", mk(18, 64, 3, 300, 6)},
};

// Device buffers, grown on demand. The candidate array is split into position ranges of at most
// kMaxOutBytes each (n * K * 8 can exceed maxBufferSize: 64 MiB x K=8 = 4 GiB).
constexpr VkDeviceSize kMaxOutBytes = VkDeviceSize(2) << 30;

struct Gpu {
  vbr::Context& ctx;
  vbr::MatchFinder mf;
  vbr::Buffer data, counts, cover;
  std::vector<vbr::Buffer> outs;  // one per position range
  explicit Gpu(vbr::Context& c) : ctx(c), mf(c) {}
  ~Gpu() {
    ctx.destroy_buffer(data);
    ctx.destroy_buffer(counts);
    ctx.destroy_buffer(cover);
    for (auto& b : outs) ctx.destroy_buffer(b);
  }
  void ensure(vbr::Buffer& b, VkDeviceSize bytes) {
    if (b.size >= bytes) return;
    ctx.destroy_buffer(b);
    b = ctx.create_device_buffer(bytes);
  }
};

struct Range {
  uint32_t begin, end;
};

// Position ranges: enough that each range's candidates fit kMaxOutBytes, at least `min_parts`.
std::vector<Range> make_ranges(uint32_t n, uint32_t K, uint32_t min_parts) {
  const VkDeviceSize bytes = VkDeviceSize(n) * K * sizeof(MatchCandidate);
  uint32_t parts = std::max<uint32_t>(min_parts, uint32_t((bytes + kMaxOutBytes - 1) / kMaxOutBytes));
  parts = std::max(1u, std::min(parts, std::max(n, 1u)));
  std::vector<Range> r;
  for (uint32_t k = 0; k < parts; ++k) {
    r.push_back({uint32_t(uint64_t(n) * k / parts), uint32_t(uint64_t(n) * (k + 1) / parts)});
  }
  return r;
}

// Grows the per-range candidate buffers, the counts buffer and the finder's scratch.
void alloc_outputs(Gpu& g, uint32_t n, const MatchFindParams& p, const std::vector<Range>& ranges) {
  if (g.outs.size() < ranges.size()) g.outs.resize(ranges.size());
  for (size_t k = 0; k < ranges.size(); ++k) {
    g.ensure(g.outs[k], std::max<VkDeviceSize>(
                            VkDeviceSize(ranges[k].end - ranges[k].begin) * p.K * sizeof(MatchCandidate), 8));
  }
  g.ensure(g.counts, std::max<VkDeviceSize>(n, 4));
  g.mf.reserve(n);
}

// Runs index + all ranges in one submission; returns wall seconds. sorted_parts > 1 (one output
// range only): the candidates come from that many ranges of the SORTED index
// (record_candidates_sorted, with coverage distances into g.cover) + one record_counts instead.
double gpu_run(Gpu& g, uint32_t n, const MatchFindParams& p, const std::vector<Range>& ranges,
               uint32_t sorted_parts = 1) {
  alloc_outputs(g, n, p, ranges);
  const auto t0 = std::chrono::steady_clock::now();
  g.ctx.submit_and_wait([&](VkCommandBuffer cmd) {
    g.mf.record_index(cmd, g.data.address, n);
    if (sorted_parts > 1 && ranges.size() == 1 && ranges[0].begin == 0 && ranges[0].end == n) {
      const vbr::MatchFinderWorkspace ws = g.mf.own_workspace();
      g.ensure(g.cover, std::max<VkDeviceSize>(VkDeviceSize(n) * 4, 4));
      for (uint32_t k = 0; k < sorted_parts; ++k) {
        // Uneven pieces (incl. empty ones) on purpose.
        const uint32_t a = uint32_t(uint64_t(n) * k * k / (uint64_t(sorted_parts) * sorted_parts));
        const uint32_t b = uint32_t(uint64_t(n) * (k + 1) * (k + 1) / (uint64_t(sorted_parts) * sorted_parts));
        g.mf.record_candidates_sorted(cmd, g.data.address, n, p, 0, n, a, b, g.outs[0].address, ws,
                                      g.cover.address);
      }
      g.mf.record_counts(cmd, g.outs[0].address, g.counts.address, n, p.K);
      return;
    }
    for (size_t k = 0; k < ranges.size(); ++k) {
      g.mf.record_candidates(cmd, g.data.address, n, p, ranges[k].begin, ranges[k].end,
                             g.outs[k].address, g.counts.address + ranges[k].begin);
    }
  });
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Quality {
  uint64_t sampled = 0, with_match = 0, exact = 0, exact_with_match = 0;
  double len_ratio_sum = 0;  // found / true over positions with a true match
  void add(const Quality& q) {
    sampled += q.sampled;
    with_match += q.with_match;
    exact += q.exact;
    exact_with_match += q.exact_with_match;
    len_ratio_sum += q.len_ratio_sum;
  }
  void print(const char* indent) const {
    if (sampled == 0) return;
    std::printf("%squality: longest found == brute-force longest at %.2f%% of %llu sampled positions"
                " (%.2f%% of the %llu with a match >= min_len; mean found/true length %.3f)\n",
                indent, 100.0 * exact / sampled, (unsigned long long)sampled,
                with_match ? 100.0 * exact_with_match / with_match : 100.0,
                (unsigned long long)with_match, with_match ? len_ratio_sum / with_match : 1.0);
  }
};

// Runs the GPU finder on `in` and compares everything with the CPU reference.
// Returns the number of mismatching positions; fills q when samples > 0.
// `in` holds n bytes followed by >= 16 zero bytes. min_parts > 1 forces split output ranges.
uint64_t run_and_verify(Gpu& g, const std::vector<uint8_t>& in, uint32_t n,
                        const std::vector<uint32_t>& prev, const MatchFindParams& p,
                        uint32_t samples, Quality& q, double* gpu_ms, uint32_t min_parts = 1,
                        uint32_t sorted_parts = 1) {
  const std::vector<Range> ranges = make_ranges(n, p.K, min_parts);
  if (n <= (1u << 20)) {  // poison, so that every slot is proven written
    alloc_outputs(g, n, p, ranges);
    std::vector<uint8_t> junk(size_t(n) * p.K * sizeof(MatchCandidate) + n + 8, 0xCD);
    for (size_t k = 0; k < ranges.size(); ++k) {
      const VkDeviceSize b = VkDeviceSize(ranges[k].end - ranges[k].begin) * p.K * sizeof(MatchCandidate);
      if (b) g.ctx.upload(g.outs[k], junk.data(), b);
    }
    if (n) g.ctx.upload(g.counts, junk.data(), n);
  }
  const double sec = gpu_run(g, n, p, ranges, sorted_parts);
  if (gpu_ms) *gpu_ms = sec * 1e3;

  // Compare in chunks of positions (each inside one range).
  const uint32_t kChunk = 1u << 20;
  std::vector<MatchCandidate> got(size_t(std::min(n, kChunk)) * p.K), want(got.size());
  std::vector<uint8_t> got_c(std::min(n, kChunk)), want_c(got_c.size());
  const uint64_t stride = std::max<uint64_t>(1, samples ? n / samples : 1);
  uint64_t bad = 0;
  for (size_t ri = 0; ri < ranges.size(); ++ri) {
    for (uint32_t b = ranges[ri].begin; b < ranges[ri].end; b += kChunk) {
      const uint32_t e = std::min(ranges[ri].end, b + kChunk), m = e - b;
      g.ctx.download(g.outs[ri], got.data(), VkDeviceSize(m) * p.K * sizeof(MatchCandidate),
                     VkDeviceSize(b - ranges[ri].begin) * p.K * sizeof(MatchCandidate));
      g.ctx.download(g.counts, got_c.data(), m, b);
      vbr_test::ref_candidates(in.data(), n, prev.data(), p, b, e, want.data(), want_c.data());
      for (uint32_t k = 0; k < m; ++k) {
        const bool same = got_c[k] == want_c[k] &&
                          std::memcmp(&got[size_t(k) * p.K], &want[size_t(k) * p.K],
                                      sizeof(MatchCandidate) * p.K) == 0;
        if (!same && bad++ < 5) {
          std::printf("    MISMATCH at %u: count got %u want %u;", b + k, got_c[k], want_c[k]);
          for (uint32_t s = 0; s < p.K; ++s) {
            const auto& x = got[size_t(k) * p.K + s];
            const auto& y = want[size_t(k) * p.K + s];
            std::printf(" [%u,%u|%u,%u]", x.length_and_flags, x.distance_or_word,
                        y.length_and_flags, y.distance_or_word);
          }
          std::printf("\n");
        }
      }
      if (samples == 0 || n < 4) continue;
      // Quality on the sampled positions of this chunk (brute force, threaded).
      std::vector<uint32_t> pos;
      for (uint64_t i = (stride / 2) % n; i < n; i += stride) {
        if (i >= b && i < e) pos.push_back(uint32_t(i));
      }
      std::vector<uint32_t> truth(pos.size());
      std::vector<std::thread> pool;
      for (unsigned t = 0; t < 8; ++t) {
        pool.emplace_back([&, t] {
          for (size_t k = t; k < pos.size(); k += 8) {
            truth[k] = vbr_test::brute_longest(in.data(), n, pos[k], p);
          }
        });
      }
      for (auto& th : pool) th.join();
      for (size_t k = 0; k < pos.size(); ++k) {
        const uint32_t i = pos[k], c = got_c[i - b];
        const uint32_t found = c ? got[size_t(i - b) * p.K + c - 1].length_and_flags : 0;
        ++q.sampled;
        q.exact += found == truth[k];
        if (truth[k] > 0) {
          ++q.with_match;
          q.exact_with_match += found == truth[k];
          q.len_ratio_sum += double(found) / truth[k];
        }
      }
    }
  }
  // Coverage (sorted runs, small inputs): every earlier occurrence j of the 4-byte key with
  // i - j <= min(cover[i], window) (0xFFFFFFFF: window) has min(lcp, cap) <= the longest kept
  // length (what zp_lmatch.comp relies on to skip them); chains checked up to 4096 steps.
  if (sorted_parts > 1 && n >= 4 && n <= 65537) {
    std::vector<uint32_t> cov(n);
    std::vector<MatchCandidate> all(size_t(n) * p.K);
    std::vector<uint8_t> cnt(n);
    g.ctx.download(g.cover, cov.data(), VkDeviceSize(n) * 4);
    g.ctx.download(g.outs[0], all.data(), VkDeviceSize(n) * p.K * sizeof(MatchCandidate));
    g.ctx.download(g.counts, cnt.data(), n);
    uint64_t cbad = 0;
    for (uint32_t i = 0; i + 4 <= n; ++i) {
      const uint32_t D = cov[i];
      if (p.min_len > 4) {
        if (D != 0 && cbad++ < 5) std::printf("    COVER at %u: %u with min_len > 4\n", i, D);
        continue;
      }
      const uint32_t limit = D == 0xFFFFFFFFu ? p.window : std::min(D, p.window);
      const uint32_t cap = std::min(p.max_len, n - i);
      const uint32_t best = cnt[i] ? (all[size_t(i) * p.K + cnt[i] - 1].length_and_flags & 0xFFFFu) : 0;
      uint32_t steps = 0;
      for (uint32_t j = prev[i]; j != vbr_test::kNone && i - j <= limit && steps < 4096; j = prev[j], ++steps) {
        const uint32_t len = vbr_test::ref_match_len(in.data(), i, j, cap);
        if (len > best) {
          if (cbad++ < 5) std::printf("    COVER at %u: cover %u, j %u len %u > kept %u\n", i, D, j, len, best);
          break;
        }
      }
    }
    bad += cbad;
  }
  return bad;
}

// Appends 16 zero bytes to `in` (the padding the GPU and CPU reference read) and uploads n + 8
// (rounded up to 8) bytes into g.data. Returns n.
uint32_t upload_input(Gpu& g, std::vector<uint8_t>& in) {
  const size_t n = in.size();
  in.resize(n + 16, 0);
  const VkDeviceSize bytes = (n + 8 + 7) & ~size_t(7);
  g.ensure(g.data, std::max<VkDeviceSize>(bytes, 16));
  g.ctx.upload(g.data, in.data(), bytes);
  return uint32_t(n);
}

// One input through a list of parameter sets. Returns failures.
int check_input(Gpu& g, const std::string& name, std::vector<uint8_t>& in, const Named* ps,
                size_t nps, uint32_t samples, bool verbose, Quality* agg) {
  const uint32_t n = upload_input(g, in);
  const std::vector<uint32_t> prev = vbr_test::build_prev_chain(in.data(), n);
  int fails = 0;
  for (size_t k = 0; k < nps; ++k) {
    Quality q;
    double ms = 0;
    // Parameter set 2: 3 position ranges; 1 and 3..5: the sorted index split into pieces.
    const uint32_t sorted_parts = (k == 1 || k >= 3) ? uint32_t(k + 2) : 1u;
    const uint64_t bad = run_and_verify(g, in, n, prev, ps[k].p, samples, q, &ms, k == 2 ? 3 : 1,
                                        sorted_parts);
    if (bad) {
      ++fails;
      std::printf("FAIL %-22s n=%-9u %-28s %llu positions differ\n", name.c_str(), n,
                  ps[k].name, (unsigned long long)bad);
    } else if (verbose) {
      std::printf("ok   %-22s n=%-9u %-28s identical (%.1f ms GPU incl. submit)\n", name.c_str(),
                  n, ps[k].name, ms);
      q.print("       ");
    }
    if (agg) agg[k].add(q);
  }
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  size_t bench_size = size_t(64) << 20;
  uint64_t seed = 1;
  uint32_t samples = 1000;
  int iters = 5;
  uint32_t bench_max_len = 65535;
  int bench_R = -1;  // >= 0 overrides R in the benchmark
  bool small = true, silesia = true, bench = true;
  for (int i = 1; i < argc; ++i) {
    auto arg = [&](const char* nm) { return std::strcmp(argv[i], nm) == 0 && i + 1 < argc; };
    if (arg("--size")) bench_size = std::strtoull(argv[++i], nullptr, 10);
    else if (arg("--seed")) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (arg("--samples")) samples = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (arg("--iters")) iters = std::max(1, std::atoi(argv[++i]));
    else if (arg("--bench-R")) bench_R = int(std::strtol(argv[++i], nullptr, 10));
    else if (arg("--bench-max-len")) bench_max_len = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (!std::strcmp(argv[i], "--no-small")) small = false;
    else if (!std::strcmp(argv[i], "--no-silesia")) silesia = false;
    else if (!std::strcmp(argv[i], "--no-bench")) bench = false;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 1;
    }
  }

  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("SKIP: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  std::printf("device: %s (subgroup %u)\n", ctx->info().name.c_str(), ctx->info().subgroup_size);

  int fails = 0;
  try {
    Gpu g(*ctx);
    const size_t nps = sizeof(kSmallParams) / sizeof(kSmallParams[0]);
    if (small) {
      // Sizes 0..n for every synthetic kind, all parameter sets.
      const uint32_t sizes[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 100, 255, 256,
                                4095, 4096, 4097, 65537, (1u << 20) + 3};
      int cases = 0;
      for (int ki = 0; ki < int(vbr_test::InputKind::kCount); ++ki) {
        const auto kind = vbr_test::InputKind(ki);
        for (uint32_t n : sizes) {
          if (kind == vbr_test::InputKind::kZeros && n > 65537) continue;
          auto in = vbr_test::make_input(kind, n, seed + n);
          fails += check_input(g, vbr_test::input_name(kind), in, kSmallParams, nps, 0, false,
                               nullptr);
          cases += int(nps);
        }
      }
      std::printf("small inputs: %d cases (6 kinds x sizes 0..1 MiB x 6 parameter sets): %s\n",
                  cases, fails ? "FAILURES" : "all identical");
      // Medium inputs: multi-tile sorts, window limits, quality.
      for (int ki = 0; ki < int(vbr_test::InputKind::kZeros); ++ki) {
        const auto kind = vbr_test::InputKind(ki);
        auto in = vbr_test::make_input(kind, size_t(8) << 20, seed);
        fails += check_input(g, std::string(vbr_test::input_name(kind)) + " 8MiB", in,
                             kSmallParams, 4, samples, true, nullptr);
      }
    }

    if (silesia) {
      const std::string dir = VBR_SILESIA_DIR;
      std::vector<std::string> files;
      std::error_code ec;
      for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (e.is_regular_file()) files.push_back(e.path().string());
      }
      std::sort(files.begin(), files.end());
      if (files.empty()) std::printf("silesia: no files in %s (skipped)\n", dir.c_str());
      Quality agg[2];
      const Named sil[2] = {kQ9, kQ11};
      for (const auto& f : files) {
        std::vector<uint8_t> in;
        vbr_test::read_file(f, in, size_t(256) << 20);
        fails += check_input(g, "silesia/" + std::filesystem::path(f).filename().string(), in,
                             sil, 2, samples, true, agg);
      }
      if (!files.empty()) {
        for (int k = 0; k < 2; ++k) {
          std::printf("silesia aggregate %s:\n", sil[k].name);
          agg[k].print("       ");
        }
      }
    }

    if (bench && bench_size > 0) {
      // Benchmark input: Silesia files concatenated (sorted by name), else synthetic text.
      std::vector<uint8_t> in;
      const std::string dir = VBR_SILESIA_DIR;
      std::vector<std::string> files;
      std::error_code ec;
      for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (e.is_regular_file()) files.push_back(e.path().string());
      }
      std::sort(files.begin(), files.end());
      for (const auto& f : files) {
        std::vector<uint8_t> part;
        vbr_test::read_file(f, part, bench_size - in.size());
        in.insert(in.end(), part.begin(), part.end());
        if (in.size() >= bench_size) break;
      }
      const char* src = files.empty() ? "synthetic text" : "Silesia concatenated";
      if (in.size() < bench_size) {
        auto txt = vbr_test::make_input(vbr_test::InputKind::kText, bench_size - in.size(), seed);
        in.insert(in.end(), txt.begin(), txt.end());
      }
      in.resize(bench_size);
      const uint32_t n = upload_input(g, in);
      std::printf("benchmark: %u bytes (%s)\n", n, src);
      const std::vector<uint32_t> prev = vbr_test::build_prev_chain(in.data(), n);
      auto median = [&](const std::function<double()>& f) {
        std::vector<double> t;
        for (int it = 0; it <= iters; ++it) {  // first run is warm-up
          const double s = f();
          if (it > 0) t.push_back(s);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
      };
      auto timed_submit = [&](const std::function<void(VkCommandBuffer)>& rec) {
        const auto t0 = std::chrono::steady_clock::now();
        ctx->submit_and_wait(rec);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      };
      g.mf.reserve(n);
      const double t_empty = median([&] { return timed_submit([](VkCommandBuffer) {}); });
      const double t_index = median(
          [&] { return timed_submit([&](VkCommandBuffer c) { g.mf.record_index(c, g.data.address, n); }); });
      std::printf("  empty submit: %.3f ms; index only (keys + 4-pass radix sort + ext gather): %.2f ms\n",
                  t_empty * 1e3, t_index * 1e3);
      for (Named np : {kQ9, kQ11}) {
        np.p.max_len = bench_max_len;
        if (bench_R >= 0) np.p.R = uint32_t(bench_R);
        const std::vector<Range> ranges = make_ranges(n, np.p.K, 1);
        const double s = median([&] { return gpu_run(g, n, np.p, ranges); });
        std::printf("  %s: %.2f ms (median of %d, %zu output range%s), %.1f Mpositions/s, "
                    "%.3f GB/s\n",
                    np.name, s * 1e3, iters, ranges.size(), ranges.size() > 1 ? "s" : "",
                    n / s / 1e6, n / s / 1e9);
        Quality q;
        const uint64_t bad = run_and_verify(g, in, n, prev, np.p, samples, q, nullptr);
        if (bad) {
          ++fails;
          std::printf("  FAIL: %llu positions differ from the CPU reference\n",
                      (unsigned long long)bad);
        } else {
          std::printf("  output identical to the CPU reference\n");
        }
        q.print("  ");
      }
    }
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    ++fails;
  }

  const uint32_t verr = ctx->validation_error_count();
  std::printf("validation errors: %u\n", verr);
  if (verr) ++fails;
  std::printf("%s\n", fails ? "FAILED" : "PASSED");
  return fails ? 1 : 0;
}
