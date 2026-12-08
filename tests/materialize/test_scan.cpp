// test_scan — vbr::GpuScan (single-dispatch decoupled look-back exclusive scan)
// correctness + bandwidth.
//
// Sizes {0, 1, 7, 255, 256, 257, tile-1, tile, tile+1, 1e6+3, --size}, each
// out of place AND in place, with random full-range uint32 (exercises
// wrapping) and small values; plus three scans recorded into one command
// buffer through record(). Every result is compared with a CPU scan. The big
// case (--size, default 2^24) is timed with GPU timestamps (--iters runs).
// Exit: 0 pass, 1 fail, 77 no Vulkan device.
//
// Usage: test_scan [--size N] [--iters K]

#include "gpu_scan.h"
#include "gpu_timer.h"
#include "vk_context.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

uint64_t mix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

std::vector<uint32_t> make_input(uint64_t n, uint64_t seed, bool full_range) {
  std::vector<uint32_t> v(n);
  for (uint64_t i = 0; i < n; ++i) {
    const uint64_t r = mix(seed * 0x1000003ull + i);
    v[i] = full_range ? uint32_t(r) : uint32_t(r % 1000);
  }
  return v;
}

std::vector<uint32_t> cpu_scan(const std::vector<uint32_t>& in) {
  std::vector<uint32_t> out(in.size());
  uint32_t run = 0;
  for (size_t i = 0; i < in.size(); ++i) {
    out[i] = run;
    run += in[i];
  }
  return out;
}

// Returns the index of the first mismatch, or -1.
int64_t first_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] != b[i]) return int64_t(i);
  }
  return -1;
}

bool check_case(vbr::Context& ctx, vbr::GpuScan& scan, uint64_t n, bool in_place,
                bool full_range) {
  const std::vector<uint32_t> in = make_input(n, n + (in_place ? 7 : 0), full_range);
  const std::vector<uint32_t> ref = cpu_scan(in);
  const VkDeviceSize bytes = std::max<VkDeviceSize>(4, n * 4);
  vbr::Buffer a = ctx.create_device_buffer(bytes);
  vbr::Buffer b = in_place ? vbr::Buffer{} : ctx.create_device_buffer(bytes);
  if (n > 0) ctx.upload(a, in.data(), n * 4);
  scan.run(a.address, in_place ? a.address : b.address, n);
  std::vector<uint32_t> got(n);
  if (n > 0) ctx.download(in_place ? a : b, got.data(), n * 4);
  ctx.destroy_buffer(a);
  ctx.destroy_buffer(b);
  const int64_t d = first_diff(got, ref);
  const uint32_t err = n > 0 ? scan.last_error() : 0;
  std::printf("  n=%-10llu %-12s %-6s %s\n", (unsigned long long)n,
              in_place ? "in-place" : "out-of-place", full_range ? "full" : "small",
              (d < 0 && err == 0) ? "ok" : "FAIL");
  if (d >= 0) {
    std::printf("    first mismatch at %lld: got %u want %u\n", (long long)d, got[size_t(d)],
                ref[size_t(d)]);
  }
  if (err != 0) std::printf("    look-back error flag set\n");
  return d < 0 && err == 0;
}

// Three scans of different sizes recorded into ONE command buffer.
bool check_recorded(vbr::Context& ctx, vbr::GpuScan& scan) {
  const uint64_t sizes[3] = {5000, 123457, 4096 * 3 + 1};
  std::vector<std::vector<uint32_t>> ins;
  std::vector<vbr::Buffer> bufs;
  for (int i = 0; i < 3; ++i) {
    ins.push_back(make_input(sizes[i], 100 + i, true));
    bufs.push_back(ctx.create_device_buffer(sizes[i] * 4));
    ctx.upload(bufs.back(), ins.back().data(), sizes[i] * 4);
  }
  ctx.submit_and_wait([&](VkCommandBuffer cmd) {
    for (int i = 0; i < 3; ++i) {
      scan.record(cmd, bufs[i].address, bufs[i].address, sizes[i]);
      vbr::Context::cmd_barrier(cmd);
    }
  });
  bool ok = true;
  for (int i = 0; i < 3; ++i) {
    std::vector<uint32_t> got(sizes[i]);
    ctx.download(bufs[i], got.data(), sizes[i] * 4);
    ok = ok && first_diff(got, cpu_scan(ins[i])) < 0;
    ctx.destroy_buffer(bufs[i]);
  }
  std::printf("  3 scans in one command buffer: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t big = 1ull << 24;
  int iters = 20;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--size") == 0 && i + 1 < argc) {
      big = std::strtoull(argv[++i], nullptr, 0);
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = std::max(1, std::atoi(argv[++i]));
    }
  }

  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("SKIP: no usable Vulkan device: %s\n", e.what());
    return 77;
  }

  bool ok = true;
  try {
    std::printf("device: %s (subgroup %u)\n", ctx->info().name.c_str(), ctx->info().subgroup_size);
    big = std::min<uint64_t>(big, vbr::GpuScan::kMaxN);
    vbr::GpuScan scan(*ctx, std::max<uint64_t>(big, 1000003));
    const uint64_t T = vbr::GpuScan::kTileSize;
    const uint64_t sizes[] = {0, 1, 7, 255, 256, 257, T - 1, T, T + 1, 1000003, big};
    for (uint64_t n : sizes) {
      for (int mode = 0; mode < 3; ++mode) {
        ok = check_case(*ctx, scan, n, mode == 1, mode != 2) && ok;
      }
    }
    ok = check_recorded(*ctx, scan) && ok;

    // Bandwidth: out-of-place scan of `big` elements, GPU time of fill + dispatch.
    if (big > 0) {
      vbr::Buffer a = ctx->create_device_buffer(big * 4);
      vbr::Buffer b = ctx->create_device_buffer(big * 4);
      const std::vector<uint32_t> in = make_input(big, 42, false);
      ctx->upload(a, in.data(), big * 4);
      vbr::test::GpuTimer timer(*ctx);
      std::vector<double> ms;
      for (int it = 0; it < iters + 1; ++it) {
        ctx->submit_and_wait([&](VkCommandBuffer cmd) {
          timer.begin(cmd);
          scan.record(cmd, a.address, b.address, big);
          timer.end(cmd);
        });
        if (it > 0) ms.push_back(timer.ms());  // first run is warm-up
      }
      std::vector<uint32_t> got(big);
      ctx->download(b, got.data(), big * 4);
      const bool big_ok = first_diff(got, cpu_scan(in)) < 0 && scan.last_error() == 0;
      ok = ok && big_ok;
      std::sort(ms.begin(), ms.end());
      const double med = ms[ms.size() / 2];
      const double gbs = double(big) * 8.0 / (med * 1e-3) / 1e9;  // 4 B read + 4 B write
      std::printf("scan bench: n=%llu (%.1f MiB in), median %.3f ms (min %.3f) over %d runs: "
                  "%.1f GB/s (read+write), %.2f Gelem/s [%s]\n",
                  (unsigned long long)big, double(big) * 4.0 / (1 << 20), med, ms.front(), iters,
                  gbs, double(big) / (med * 1e-3) / 1e9, big_ok ? "verified" : "MISMATCH");
      ctx->destroy_buffer(a);
      ctx->destroy_buffer(b);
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
