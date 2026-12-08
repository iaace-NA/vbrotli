// Standalone test of vbr::RadixSortGpu (stable GPU LSD radix sort of uint32 key/value pairs).
// Every result is compared with std::stable_sort on the key bits [0, key_bits).
// Exit 0 pass, 1 fail, 77 no usable Vulkan device.
//
// Usage: test_radix_sort [--max-log2 L] [--seed S] [--bench-iters N]
//   --max-log2 L   largest size tested is 2^L (default 26, max 28)

#include "match_finder.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

enum class Dist { kUniform, kFewDistinct, kSmallRange, kAllEqual, kDescending, kTextLike };
const char* dist_name(Dist d) {
  switch (d) {
    case Dist::kUniform: return "uniform";
    case Dist::kFewDistinct: return "few-distinct";
    case Dist::kSmallRange: return "small-range";
    case Dist::kAllEqual: return "all-equal";
    case Dist::kDescending: return "descending";
    case Dist::kTextLike: return "text-like";
  }
  return "?";
}

void make_keys(Dist d, uint32_t n, uint64_t seed, std::vector<uint32_t>& keys,
               std::vector<uint32_t>& vals) {
  std::mt19937_64 rng(seed + uint64_t(d) * 1000003u + n);
  keys.resize(n);
  vals.resize(n);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t k = 0;
    switch (d) {
      case Dist::kUniform: k = uint32_t(rng()); break;
      case Dist::kFewDistinct: k = uint32_t(rng() % 17) * 0x9E3779B1u; break;
      case Dist::kSmallRange: k = uint32_t(rng() % 300); break;
      case Dist::kAllEqual: k = 0xA5A5A5A5u; break;
      case Dist::kDescending: k = n - i; break;
      case Dist::kTextLike: {
        // Skewed bytes in every digit position (like 4-byte text keys).
        k = 0;
        for (int b = 0; b < 4; ++b) {
          const uint32_t r = uint32_t(rng() % 100);
          const uint32_t byte = r < 40 ? ' ' : r < 60 ? 'e' : r < 70 ? 't' : 'a' + r % 26;
          k |= byte << (8 * b);
        }
        break;
      }
    }
    keys[i] = k;
    vals[i] = uint32_t(i * 2654435761u) ^ 0x5bd1e995u;  // arbitrary payload
  }
}

struct Bufs {
  vbr::Buffer ka, va, kb, vb, scratch;
};

}  // namespace

int main(int argc, char** argv) {
  uint32_t max_log2 = 26;
  uint64_t seed = 1;
  int bench_iters = 5;
  for (int i = 1; i < argc; ++i) {
    auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0 && i + 1 < argc; };
    if (arg("--max-log2")) max_log2 = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (arg("--seed")) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (arg("--bench-iters")) bench_iters = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
      return 1;
    }
  }
  max_log2 = std::min(max_log2, 28u);

  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("SKIP: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  std::printf("device: %s (subgroup %u, range %u..%u)\n", ctx->info().name.c_str(),
              ctx->info().subgroup_size, ctx->info().min_subgroup_size,
              ctx->info().max_subgroup_size);

  int failures = 0;
  try {
    vbr::RadixSortGpu sorter(*ctx);
    const uint32_t max_n = 1u << max_log2;
    Bufs b;
    const VkDeviceSize bytes = VkDeviceSize(max_n) * 4;
    b.ka = ctx->create_device_buffer(bytes);
    b.va = ctx->create_device_buffer(bytes);
    b.kb = ctx->create_device_buffer(bytes);
    b.vb = ctx->create_device_buffer(bytes);
    b.scratch = ctx->create_device_buffer(vbr::RadixSortGpu::scratch_bytes(max_n));

    std::vector<uint32_t> sizes = {0,    1,    2,    3,    31,    255,   256,    257,
                                   4095, 4096, 4097, 8191, 12289, 65536, 100003, (1u << 20) + 13};
    for (uint32_t l = 22; l <= max_log2; l += 2) sizes.push_back((1u << l) - (l == 22 ? 7 : 0));
    if (sizes.back() != max_n) sizes.push_back(max_n);

    // Default pipelines, plus every pinned subgroup size the device supports (sizes <= 2^22).
    std::vector<uint32_t> sg_cfgs = {0};
    for (uint32_t sg = ctx->info().min_subgroup_size; sg != 0 && sg <= ctx->info().max_subgroup_size;
         sg *= 2) {
      if (ctx->info().min_subgroup_size != ctx->info().max_subgroup_size) sg_cfgs.push_back(sg);
    }
    std::vector<uint32_t> keys, vals, got_k, got_v;
    std::vector<uint32_t> perm;
    for (uint32_t req_sg : sg_cfgs) {
      vbr::RadixSortGpu cfg_sorter(*ctx, req_sg);
      for (uint32_t n : sizes) {
        if (n > max_n || (req_sg != 0 && n > (1u << 22))) continue;
        for (int di = 0; di < 6; ++di) {
          const Dist d = Dist(di);
          // Full distribution coverage up to 2^22; beyond that two distributions.
          if (n > (1u << 22) && d != Dist::kUniform && d != Dist::kTextLike) continue;
          for (uint32_t key_bits : {32u, 8u, 16u, 24u}) {
            if (key_bits != 32 && (n > (1u << 20) || d == Dist::kAllEqual)) continue;
            make_keys(d, n, seed, keys, vals);
            if (n > 0) {
              ctx->upload(b.ka, keys.data(), VkDeviceSize(n) * 4);
              ctx->upload(b.va, vals.data(), VkDeviceSize(n) * 4);
            }
            vbr::RadixSortArgs a;
            a.keys_a = b.ka.address;
            a.vals_a = b.va.address;
            a.keys_b = b.kb.address;
            a.vals_b = b.vb.address;
            a.scratch = b.scratch.address;
            a.n = n;
            a.key_bits = key_bits;
            const auto t0 = std::chrono::steady_clock::now();
            const bool in_a = cfg_sorter.sort(a);
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
            got_k.assign(n, 0);
            got_v.assign(n, 0);
            if (n > 0) {
              ctx->download(in_a ? b.ka : b.kb, got_k.data(), VkDeviceSize(n) * 4);
              ctx->download(in_a ? b.va : b.vb, got_v.data(), VkDeviceSize(n) * 4);
            }
            // Reference: stable sort of indices by masked key.
            const uint32_t mask = key_bits >= 32 ? 0xFFFFFFFFu : ((1u << key_bits) - 1);
            perm.resize(n);
            std::iota(perm.begin(), perm.end(), 0u);
            std::stable_sort(perm.begin(), perm.end(), [&](uint32_t x, uint32_t y) {
              return (keys[x] & mask) < (keys[y] & mask);
            });
            uint32_t bad = 0, first_bad = 0;
            for (uint32_t k = 0; k < n; ++k) {
              if (got_k[k] != keys[perm[k]] || got_v[k] != vals[perm[k]]) {
                if (bad++ == 0) first_bad = k;
              }
            }
            const bool expect_a = vbr::RadixSortGpu::passes(key_bits) % 2 == 0 || n <= 1;
            if (in_a != expect_a) ++bad;
            if (bad != 0) {
              ++failures;
              std::printf("FAIL sg=%u n=%u dist=%s bits=%u: %u mismatches (first at %u: got %08x/%08x "
                          "want %08x/%08x)\n",
                          req_sg, n, dist_name(d), key_bits, bad, first_bad,
                          n ? got_k[first_bad] : 0, n ? got_v[first_bad] : 0,
                          n ? keys[perm[first_bad]] : 0, n ? vals[perm[first_bad]] : 0);
            } else if (n >= (1u << 20) && key_bits == 32 && req_sg == 0) {
              std::printf("ok   n=%-9u dist=%-12s bits=%u  (%.1f ms incl. submit)\n", n,
                          dist_name(d), key_bits, ms);
            }
          }
        }
      }
      std::printf("correctness (subgroup size %s): sizes 0..%u x up to 6 distributions x key_bits "
                  "{32,8,16,24}: %s\n",
                  req_sg ? std::to_string(req_sg).c_str() : "default",
                  req_sg ? std::min(max_n, 1u << 22) : max_n,
                  failures ? "FAILED" : "all identical to std::stable_sort");
    }

    // Throughput: max_n uniform and text-like keys, 32 bits, median of bench_iters runs.
    for (Dist d : {Dist::kUniform, Dist::kTextLike}) {
      make_keys(d, max_n, seed + 7, keys, vals);
      std::vector<double> times;
      for (int it = 0; it < bench_iters; ++it) {
        ctx->upload(b.ka, keys.data(), bytes);
        ctx->upload(b.va, vals.data(), bytes);
        vbr::RadixSortArgs a{b.ka.address, b.va.address, b.kb.address, b.vb.address,
                             b.scratch.address, max_n, 32};
        const auto t0 = std::chrono::steady_clock::now();
        sorter.sort(a);
        times.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      }
      std::sort(times.begin(), times.end());
      const double t = times[times.size() / 2];
      std::printf("bench: sort %u pairs (%s, 32-bit keys): %.2f ms, %.2f Gpairs/s\n", max_n,
                  dist_name(d), t * 1e3, max_n / t / 1e9);
    }

    ctx->destroy_buffer(b.ka);
    ctx->destroy_buffer(b.va);
    ctx->destroy_buffer(b.kb);
    ctx->destroy_buffer(b.vb);
    ctx->destroy_buffer(b.scratch);
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    ++failures;
  }

  const uint32_t verr = ctx->validation_error_count();
  std::printf("validation errors: %u\n", verr);
  if (verr != 0) ++failures;
  std::printf("%s\n", failures ? "FAILED" : "PASSED");
  return failures ? 1 : 0;
}
