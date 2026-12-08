// GPU test for huffman_build.comp (PLAN.md §5 stage 5).
//
// For every test histogram: GPU cost sum(count * depth) == exact CPU package-merge optimum,
// depths <= max_bits, Kraft sum == 1 when >= 2 symbols are used, 0/1-symbol special cases, and the
// bit-reversed canonical codes == libbrotli BrotliConvertBitDepthsToSymbols(GPU depths).
// Then a throughput benchmark (histograms/s).
//
// Usage: test_huffman_build [--count N] [--bench N] [--seed S] [--subgroup 0|8|16|32|64]   Exit 77 = no Vulkan device.

#include "entropy_gpu.h"
#include "vbr_entropy_abi.h"
#include "vk_context.h"

#include "enc/entropy_encode.h"  // BrotliConvertBitDepthsToSymbols (libbrotli internal)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <queue>
#include <stdexcept>
#include <random>
#include <string>
#include <vector>

namespace {

struct Hist {
  std::vector<uint32_t> counts;
  uint32_t max_bits = 15;
  std::string kind;
};

// Exact package-merge (independent of the GPU formulation: explicit item lists with child links,
// std::stable_sort merging, full max_bits levels, recursive expansion of the chosen items).
std::vector<uint8_t> ref_package_merge(const std::vector<uint32_t>& c, uint32_t L, bool* ok) {
  const size_t A = c.size();
  std::vector<uint8_t> depth(A, 0);
  struct Item { uint64_t w; int sym; int child; };
  std::vector<Item> leaves;
  for (size_t s = 0; s < A; ++s)
    if (c[s] != 0) leaves.push_back({c[s], int(s), -1});
  std::stable_sort(leaves.begin(), leaves.end(),
                   [](const Item& a, const Item& b) { return a.w < b.w; });
  const size_t n = leaves.size();
  *ok = true;
  if (n <= 1) return depth;
  if (n > (size_t(1) << L)) { *ok = false; return depth; }
  std::vector<std::vector<Item>> lists(L + 1);
  lists[L] = leaves;
  for (uint32_t j = L - 1; j >= 1; --j) {
    const auto& prev = lists[j + 1];
    std::vector<Item> merged = leaves;
    for (size_t k = 0; k + 1 < prev.size(); k += 2)
      merged.push_back({prev[k].w + prev[k + 1].w, -1, int(k)});
    std::stable_sort(merged.begin(), merged.end(),
                     [](const Item& a, const Item& b) { return a.w < b.w; });
    lists[j] = std::move(merged);
  }
  std::vector<std::pair<uint32_t, int>> stack;  // (level, index)
  for (size_t i = 0; i < 2 * n - 2; ++i) stack.push_back({1u, int(i)});
  while (!stack.empty()) {
    auto [lvl, idx] = stack.back();
    stack.pop_back();
    const Item& it = lists[lvl][size_t(idx)];
    if (it.sym >= 0) {
      ++depth[size_t(it.sym)];
    } else {
      stack.push_back({lvl + 1, it.child});
      stack.push_back({lvl + 1, it.child + 1});
    }
  }
  return depth;
}

// Unlimited Huffman cost (sum of internal node weights) for a cross-check of the reference.
uint64_t huffman_cost(const std::vector<uint32_t>& c) {
  std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<uint64_t>> q;
  for (uint32_t x : c)
    if (x) q.push(x);
  if (q.size() < 2) return 0;
  uint64_t cost = 0;
  while (q.size() > 1) {
    const uint64_t a = q.top(); q.pop();
    const uint64_t b = q.top(); q.pop();
    cost += a + b;
    q.push(a + b);
  }
  return cost;
}

std::vector<Hist> make_tests(uint32_t count, uint64_t seed) {
  std::mt19937_64 rng(seed);
  auto uni = [&](uint64_t lo, uint64_t hi) { return lo + rng() % (hi - lo + 1); };
  std::vector<Hist> t;
  auto add = [&](std::vector<uint32_t> c, uint32_t mb, const char* kind) {
    t.push_back({std::move(c), mb, kind});
  };
  const uint32_t kAlpha[] = {256, 704, 520, 64, 26, 18, 258, 2, 3, 1};
  // Special cases.
  add(std::vector<uint32_t>(256, 0), 15, "zero_used");
  add(std::vector<uint32_t>(1, 0), 15, "zero_used_a1");
  for (uint32_t A : {1u, 18u, 256u, 704u}) {
    std::vector<uint32_t> c(A, 0);
    c[A - 1] = 12345;
    add(c, 15, "one_used");
    c[A - 1] = 0x80000000u;
    add(c, 5, "one_used_big");
  }
  for (uint32_t A : {2u, 18u, 704u}) {
    std::vector<uint32_t> c(A, 0);
    c[0] = 1;
    c[A - 1] = 0x80000000u;
    add(c, 15, "two_used");
    add(c, 1, "two_used_mb1");
  }
  // All equal, all 704 used, counts up to 2^31.
  for (uint32_t A : {3u, 18u, 32u, 33u, 256u, 704u}) {
    add(std::vector<uint32_t>(A, 1), 15, "all_equal");
    add(std::vector<uint32_t>(A, 0x80000000u), 15, "all_equal_2^31");
  }
  add(std::vector<uint32_t>(32, 7), 5, "all_equal_mb5_full");
  add(std::vector<uint32_t>(128, 7), 7, "all_equal_mb7_full");
  // One huge count + many 1s (forces length limiting).
  for (uint32_t A : {18u, 64u, 256u, 704u}) {
    std::vector<uint32_t> c(A, 1);
    c[A / 3] = 0x80000000u;
    add(c, A == 18 ? 5u : 15u, "huge_plus_ones");
    add(c, 7, "huge_plus_ones_mb7");
  }
  // Fibonacci-like counts (unlimited Huffman depth n-1) with every limit.
  for (uint32_t mb : {5u, 7u, 15u}) {
    for (uint32_t A : {18u, 40u, 46u, 704u}) {
      if (A > (1u << mb)) continue;
      std::vector<uint32_t> c(A);
      uint64_t a = 1, b = 1;
      for (uint32_t i = 0; i < A; ++i) {
        c[i] = uint32_t(std::min<uint64_t>(a, 0x80000000u));
        const uint64_t nx = a + b;
        a = b;
        b = nx;
      }
      std::shuffle(c.begin(), c.end(), rng);
      add(c, mb, "fibonacci");
    }
  }
  // Error case: more used symbols than 2^max_bits.
  add(std::vector<uint32_t>(40, 3), 5, "error_too_many");
  // Random histograms.
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t A = (i % 4 == 0) ? uint32_t(uni(1, 704)) : kAlpha[i % 10];
    const uint32_t mb = (A <= 18 && i % 3 == 0) ? 5u : (A <= 128 && i % 5 == 1) ? 7u : 15u;
    std::vector<uint32_t> c(A, 0);
    const int mode = int(i % 5);
    const double density = std::ldexp(1.0, -int(uni(0, 4)));  // fraction of used symbols
    const double s = 0.5 + double(uni(0, 1000)) / 500.0;      // Zipf exponent 0.5..2.5
    const uint64_t scale = uint64_t(1) << uni(0, 31);
    for (uint32_t k = 0; k < A; ++k) {
      if (double(rng() % 1000000) / 1e6 >= density) continue;
      uint64_t v = 0;
      switch (mode) {
        case 0: v = uni(1, scale); break;                                         // uniform
        case 1: v = uint64_t(double(scale) / std::pow(double(k + 1), s)); break;   // Zipf
        case 2: v = uint64_t(std::ldexp(1.0, int(uni(0, 31)))); break;             // log-uniform
        case 3: v = (k % 7 == 0) ? uni(1, 0x80000000u) : uni(1, 4); break;        // skewed
        default: v = uni(1, 0x80000000u); break;                                   // up to 2^31
      }
      c[k] = uint32_t(std::clamp<uint64_t>(v, 1, 0x80000000u));
    }
    if (mode == 1) std::shuffle(c.begin(), c.end(), rng);
    if (A > 0 && std::count_if(c.begin(), c.end(), [](uint32_t x) { return x != 0; }) >
                     (int64_t(1) << mb))
      continue;  // would be an error case; covered explicitly above
    add(c, mb, mode == 1 ? "rand_zipf" : "rand");
  }
  return t;
}

struct GpuBatch {
  vbr::Buffer counts, jobs, depths, codes, results;
  std::vector<vbr::HuffmanJob> jobv;
  size_t total_syms = 0;
};

GpuBatch upload_batch(vbr::Context& ctx, const std::vector<Hist>& hs) {
  GpuBatch b;
  std::vector<uint32_t> flat;
  for (const Hist& h : hs) {
    vbr::HuffmanJob j{};
    j.counts_offset = uint32_t(flat.size());
    j.alphabet_size = uint32_t(h.counts.size());
    j.max_bits = h.max_bits;
    j.out_offset = uint32_t(flat.size());
    flat.insert(flat.end(), h.counts.begin(), h.counts.end());
    b.jobv.push_back(j);
  }
  b.total_syms = flat.size();
  const size_t ns = std::max<size_t>(flat.size(), 1);
  b.counts = ctx.create_device_buffer(ns * 4);
  b.jobs = ctx.create_device_buffer(b.jobv.size() * sizeof(vbr::HuffmanJob));
  b.depths = ctx.create_device_buffer((ns + 3) & ~size_t(3));
  b.codes = ctx.create_device_buffer(((ns * 2) + 3) & ~size_t(3));
  b.results = ctx.create_device_buffer(b.jobv.size() * sizeof(vbr::HuffmanResult));
  if (!flat.empty()) ctx.upload(b.counts, flat.data(), flat.size() * 4);
  ctx.upload(b.jobs, b.jobv.data(), b.jobv.size() * sizeof(vbr::HuffmanJob));
  ctx.fill_zero(b.depths);
  ctx.fill_zero(b.codes);
  ctx.fill_zero(b.results);
  return b;
}

void free_batch(vbr::Context& ctx, GpuBatch& b) {
  for (vbr::Buffer* x : {&b.counts, &b.jobs, &b.depths, &b.codes, &b.results}) ctx.destroy_buffer(*x);
}

vbr::HuffmanBuilderGpu::Args args_of(const GpuBatch& b) {
  vbr::HuffmanBuilderGpu::Args a;
  a.counts = b.counts.address;
  a.jobs = b.jobs.address;
  a.depths = b.depths.address;
  a.codes = b.codes.address;
  a.results = b.results.address;
  a.num_jobs = uint32_t(b.jobv.size());
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t count = 20000, bench = 65536, subgroup = 0;
  uint64_t seed = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--count") && i + 1 < argc) count = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--subgroup") && i + 1 < argc) subgroup = uint32_t(std::strtoul(argv[++i], nullptr, 10));
  }
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("huffman_build SKIPPED: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  try {
    std::printf("device: %s (subgroup %u, required %u)\n", ctx->info().name.c_str(),
                ctx->info().subgroup_size, subgroup);
    vbr::HuffmanBuilderGpu builder(*ctx, subgroup);
    const std::vector<Hist> hs = make_tests(count, seed);
    GpuBatch b = upload_batch(*ctx, hs);
    builder.run(args_of(b));
    std::vector<uint8_t> depths(b.total_syms);
    std::vector<uint16_t> codes(b.total_syms);
    std::vector<vbr::HuffmanResult> res(hs.size());
    if (b.total_syms) {
      ctx->download(b.depths, depths.data(), depths.size());
      ctx->download(b.codes, codes.data(), codes.size() * 2);
    }
    ctx->download(b.results, res.data(), res.size() * sizeof(vbr::HuffmanResult));

    uint64_t failures = 0, limited = 0, errors_expected = 0;
    auto fail = [&](size_t i, const char* what) {
      if (++failures <= 20)
        std::printf("FAIL hist %zu (%s, A=%zu, max_bits=%u): %s\n", i, hs[i].kind.c_str(),
                    hs[i].counts.size(), hs[i].max_bits, what);
    };
    for (size_t i = 0; i < hs.size(); ++i) {
      const Hist& h = hs[i];
      const vbr::HuffmanJob& j = b.jobv[i];
      const vbr::HuffmanResult& r = res[i];
      const size_t A = h.counts.size();
      bool ref_ok = true;
      const std::vector<uint8_t> ref = ref_package_merge(h.counts, h.max_bits, &ref_ok);
      const uint32_t n = uint32_t(std::count_if(h.counts.begin(), h.counts.end(), [](uint32_t x) { return x != 0; }));
      if (!ref_ok) {
        ++errors_expected;
        if (!(r.flags & VBR_HUFF_FLAG_ERROR)) fail(i, "expected ERROR flag");
        continue;
      }
      if (r.flags & VBR_HUFF_FLAG_ERROR) { fail(i, "unexpected ERROR flag"); continue; }
      if (r.num_used != n) { fail(i, "num_used"); continue; }
      const uint8_t* d = depths.data() + j.out_offset;
      const uint16_t* cd = codes.data() + j.out_offset;
      uint64_t gcost = 0, rcost = 0, kraft = 0;
      uint32_t maxd = 0;
      bool bad = false;
      for (size_t s = 0; s < A; ++s) {
        gcost += uint64_t(h.counts[s]) * d[s];
        rcost += uint64_t(h.counts[s]) * ref[s];
        if (d[s] > h.max_bits || (d[s] != 0) != (h.counts[s] != 0 && n >= 2)) bad = true;
        if (d[s]) kraft += uint64_t(1) << (15 - d[s]);
        maxd = std::max<uint32_t>(maxd, d[s]);
      }
      if (bad) { fail(i, "depth out of range / used-symbol mismatch"); continue; }
      if (n == 1 && (!(r.flags & VBR_HUFF_FLAG_SINGLE) || h.counts[r.single_symbol] == 0)) { fail(i, "single-symbol flag"); continue; }
      if (n != 1 && (r.flags & VBR_HUFF_FLAG_SINGLE)) { fail(i, "spurious single flag"); continue; }
      if (n >= 2 && kraft != (uint64_t(1) << 15)) { fail(i, "Kraft sum != 1"); continue; }
      if (gcost != rcost || r.cost != gcost) {
        char msg[128];
        std::snprintf(msg, sizeof(msg), "cost gpu=%llu result=%llu ref=%llu",
                      (unsigned long long)gcost, (unsigned long long)r.cost, (unsigned long long)rcost);
        fail(i, msg);
        continue;
      }
      if (r.max_depth != maxd) { fail(i, "max_depth"); continue; }
      if (n >= 2 && h.max_bits >= n - 1 && rcost != huffman_cost(h.counts)) { fail(i, "reference != Huffman"); continue; }
      if (n >= 2 && rcost != huffman_cost(h.counts)) ++limited;
      std::vector<uint16_t> want(A, 0);
      if (n >= 2) BrotliConvertBitDepthsToSymbols(d, A, want.data());
      for (size_t s = 0; s < A; ++s)
        if (cd[s] != (d[s] ? want[s] : 0)) { bad = true; break; }
      if (bad) fail(i, "canonical codes != BrotliConvertBitDepthsToSymbols");
    }
    std::printf("histograms: %zu (%llu length-limited below the Huffman optimum, %llu error cases)\n",
                hs.size(), (unsigned long long)limited, (unsigned long long)errors_expected);
    std::printf("failures: %llu\n", (unsigned long long)failures);
    free_batch(*ctx, b);

    // --- throughput (GPU timestamps): per alphabet, and the 256/704/64/18 mix ------------------
    if (bench) {
      VkQueryPoolCreateInfo qi{};
      qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = 2;
      VkQueryPool qp = VK_NULL_HANDLE;
      if (vkCreateQueryPool(ctx->device(), &qi, nullptr, &qp) != VK_SUCCESS) throw std::runtime_error("query pool");
      VkPhysicalDeviceProperties props;
      vkGetPhysicalDeviceProperties(ctx->physical_device(), &props);
      std::mt19937_64 rng(seed + 7);
      for (uint32_t alpha : {0u, 18u, 64u, 256u, 704u}) {  // 0 = mix
        std::vector<Hist> bh(bench);
        const uint32_t kA[4] = {256, 704, 64, 18};
        for (uint32_t i = 0; i < bench; ++i) {
          const uint32_t A = alpha ? alpha : kA[i % 4];
          bh[i].counts.resize(A);
          for (uint32_t k = 0; k < A; ++k)
            bh[i].counts[k] = uint32_t(rng() % 1000 < 700 ? 1 + rng() % (4096 >> (k % 12)) : 0);
          bh[i].max_bits = A == 18 ? 5 : 15;
        }
        GpuBatch bb = upload_batch(*ctx, bh);
        double best_ms = 1e30;
        for (int r = 0; r < 4; ++r) {  // first run is a warm-up
          ctx->submit_and_wait([&](VkCommandBuffer cmd) {
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
            builder.record(cmd, args_of(bb));
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
          });
          uint64_t ts[2] = {0, 0};
          vkGetQueryPoolResults(ctx->device(), qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
          const double ms = double(ts[1] - ts[0]) * props.limits.timestampPeriod * 1e-6;
          if (r > 0) best_ms = std::min(best_ms, ms);
        }
        std::printf("bench: %u histograms, alphabet %-14s %8.3f ms -> %6.2f M histograms/s\n", bench,
                    alpha ? std::to_string(alpha).c_str() : "256/704/64/18", best_ms,
                    double(bench) / best_ms / 1e3);
        free_batch(*ctx, bb);
      }
      vkDestroyQueryPool(ctx->device(), qp, nullptr);
    }
    const uint32_t verr = ctx->validation_error_count();
    std::printf("validation errors: %u (validation layer %s)\n", verr, ctx->validation_enabled() ? "on" : "OFF");
    if (failures || verr) return 1;
    std::printf("huffman_build OK\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "huffman_build FAILED: %s\n", e.what());
    return 1;
  }
}
