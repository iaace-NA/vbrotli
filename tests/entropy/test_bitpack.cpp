// GPU test for the bit packer (bitpack_reduce/bitpack_scan/bitpack.comp, PLAN.md §5 stage 5).
//
// Every case is checked byte-for-byte against a sequential LSB-first bit writer (BrotliWriteBits
// semantics): header bits below the initial bit offset are preserved, words past the end stay
// zero, total_bits / overflow status are exact. Cases: empty, tile-boundary sizes, nbits all 0 /
// all 32 / mixed / garbage above nbits, initial offsets 0..>2^32 words-aligned or not, capacity
// overflow, a > 2^32-bit output (64-bit offsets) and the --size benchmark (GB/s of packed output).
//
// Usage: test_bitpack [--size N] [--reps R] [--no-huge] [--seed S] [--subgroup 0|8|16|32|64]   Exit 77 = no Vulkan device.

#include "entropy_gpu.h"
#include "vbr_entropy_abi.h"
#include "vk_context.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using vbr::BitpackEntry;

// Sequential LSB-first writer: appends min(nbits,32) low bits of each entry at bit `pos`.
uint64_t ref_write(std::vector<uint32_t>& words, uint64_t pos, const std::vector<BitpackEntry>& es) {
  for (const BitpackEntry& e : es) {
    const uint32_t nb = std::min<uint32_t>(e.nbits, 32);
    if (nb == 0) continue;
    const uint64_t bits = nb == 32 ? e.bits : (e.bits & ((1u << nb) - 1u));
    const uint64_t v = bits << (pos & 31);
    const size_t w = size_t(pos >> 5);
    words[w] |= uint32_t(v);
    if (v >> 32) words[w + 1] |= uint32_t(v >> 32);
    pos += nb;
  }
  return pos;
}

enum class Dist { Mixed, Zero, Full, One, Big, Typical };

std::vector<BitpackEntry> make_entries(size_t n, Dist d, std::mt19937_64& rng) {
  std::vector<BitpackEntry> es(n);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t r = rng();
    BitpackEntry& e = es[i];
    e.bits = uint32_t(r);  // garbage above nbits on purpose: must be masked off
    switch (d) {
      case Dist::Mixed: e.nbits = uint32_t((r >> 32) % 33); if ((r >> 40) % 97 == 0) e.nbits = 40; break;
      case Dist::Zero: e.nbits = 0; break;
      case Dist::Full: e.nbits = 32; break;
      case Dist::One: e.nbits = 1; break;
      case Dist::Big: e.nbits = 24 + uint32_t((r >> 32) % 9); break;
      case Dist::Typical: e.nbits = 1 + uint32_t((r >> 32) % 32); break;
    }
  }
  return es;
}

struct Packer {
  vbr::Context& ctx;
  vbr::BitPackerGpu gpu;
  Packer(vbr::Context& c, uint32_t subgroup) : ctx(c), gpu(c, subgroup) {}
};

// Runs one case; returns true on byte-identical output.
bool run_case(Packer& P, const char* name, const std::vector<BitpackEntry>& es, uint64_t init_off,
              bool header_bits, int64_t capacity_delta, std::mt19937_64& rng) {
  vbr::Context& ctx = P.ctx;
  uint64_t total = init_off;
  for (const BitpackEntry& e : es) total += std::min<uint32_t>(e.nbits, 32);
  const uint64_t need_words = vbr::BitPackerGpu::words_for_bits(total);
  const uint64_t alloc_words = need_words + 16;  // slack must stay zero (no OOB writes)
  const uint64_t cap_words = uint64_t(int64_t(need_words) + capacity_delta);

  std::vector<uint32_t> want(alloc_words, 0);
  if (header_bits) {  // random bits strictly below init_off
    for (uint64_t w = 0; w < (init_off >> 5); ++w) want[w] = uint32_t(rng());
    if (init_off & 31) want[init_off >> 5] = uint32_t(rng()) & ((1u << (init_off & 31)) - 1u);
  }
  vbr::Buffer out = ctx.create_device_buffer(alloc_words * 4);
  if (header_bits) ctx.upload(out, want.data(), alloc_words * 4);
  else ctx.fill_zero(out);
  const std::vector<uint32_t> initial = want;
  const uint64_t ref_total = ref_write(want, init_off, es);
  // Words at index >= capacity must not be written: they keep their initial content.
  for (uint64_t w = std::min(cap_words, alloc_words); w < alloc_words; ++w) want[w] = initial[w];

  const uint32_t n = uint32_t(es.size());
  vbr::Buffer ent = ctx.create_device_buffer(std::max<size_t>(es.size(), 1) * sizeof(BitpackEntry));
  if (n) ctx.upload(ent, es.data(), es.size() * sizeof(BitpackEntry));
  vbr::Buffer scratch = ctx.create_device_buffer(vbr::BitPackerGpu::scratch_bytes(n));
  vbr::Buffer status = ctx.create_host_buffer(sizeof(vbr::BitpackStatus), true);
  std::memset(status.mapped, 0xFF, sizeof(vbr::BitpackStatus));

  vbr::BitPackerGpu::Args a;
  a.entries = ent.address;
  a.num_entries = n;
  a.scratch = scratch.address;
  a.out = out.address;
  a.out_capacity_words = cap_words;
  a.initial_bit_offset = init_off;
  a.status = status.address;
  P.gpu.run(a);

  vbr::BitpackStatus st;
  std::memcpy(&st, status.mapped, sizeof(st));
  std::vector<uint32_t> got(alloc_words);
  ctx.download(out, got.data(), alloc_words * 4);
  bool ok = st.total_bits == ref_total && st.overflow == (capacity_delta < 0 ? 1u : 0u);
  size_t first_diff = SIZE_MAX;
  if (std::memcmp(got.data(), want.data(), alloc_words * 4) != 0) {
    ok = false;
    for (size_t i = 0; i < alloc_words; ++i)
      if (got[i] != want[i]) { first_diff = i; break; }
  }
  std::printf("%-26s n=%-10u init=%-12llu bits=%-12llu %s", name, n, (unsigned long long)init_off,
              (unsigned long long)st.total_bits, ok ? "OK" : "MISMATCH");
  if (!ok) {
    std::printf(" (want total %llu overflow %d, got overflow %u", (unsigned long long)ref_total,
                capacity_delta < 0, st.overflow);
    if (first_diff != SIZE_MAX)
      std::printf(", first diff word %zu: got %08x want %08x", first_diff, got[first_diff], want[first_diff]);
    std::printf(")");
  }
  std::printf("\n");
  for (vbr::Buffer* b : {&out, &ent, &scratch, &status}) ctx.destroy_buffer(*b);
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t size = uint64_t(1) << 26, seed = 1;
  int reps = 10;
  bool huge = true;
  uint32_t subgroup = 0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--size") && i + 1 < argc) size = std::strtoull(argv[++i], nullptr, 0);
    else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 0);
    else if (!std::strcmp(argv[i], "--no-huge")) huge = false;
    else if (!std::strcmp(argv[i], "--subgroup") && i + 1 < argc) subgroup = uint32_t(std::strtoul(argv[++i], nullptr, 10));
  }
  size = std::min<uint64_t>(size, VBR_BITPACK_MAX_ENTRIES);
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("bitpack SKIPPED: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  try {
    std::printf("device: %s (subgroup %u, required %u)\n", ctx->info().name.c_str(),
                ctx->info().subgroup_size, subgroup);
    Packer P(*ctx, subgroup);
    std::mt19937_64 rng(seed);
    int failures = 0;
    auto check = [&](const char* name, const std::vector<BitpackEntry>& es, uint64_t init,
                     bool hdr = false, int64_t cap_delta = 0) {
      if (!run_case(P, name, es, init, hdr, cap_delta, rng)) ++failures;
    };
    check("empty", {}, 0);
    check("empty_init", {}, 37, true);
    for (size_t n : {size_t(1), size_t(5), size_t(31), size_t(4095), size_t(4096), size_t(4097),
                     size_t(8192 + 77), size_t(100003)}) {
      for (uint64_t init : {uint64_t(0), uint64_t(1), uint64_t(31), uint64_t(32), uint64_t(33),
                            uint64_t(1000003)}) {
        check("mixed", make_entries(n, Dist::Mixed, rng), init, init != 0);
      }
    }
    check("all_zero_nbits", make_entries(50000, Dist::Zero, rng), 13, true);
    check("all_32", make_entries(50000, Dist::Full, rng), 0);
    check("all_32_unaligned", make_entries(50000, Dist::Full, rng), 7, true);
    check("all_1", make_entries(70001, Dist::One, rng), 3, true);
    check("typical_1M", make_entries(1 << 20, Dist::Typical, rng), 12345, true);
    check("overflow_capacity", make_entries(30000, Dist::Mixed, rng), 100, true, -5000);
    check("overflow_in_header", make_entries(3000, Dist::Mixed, rng), 100000, true,
          -int64_t(3000 * 16 / 32 + 3000));
    if (huge) {
      // > 2^32 output bits: 2^27 entries of 24..32 bits after a 2^31 + 5 bit header.
      check("huge_64bit_offsets", make_entries(size_t(1) << 27, Dist::Big, rng), (uint64_t(1) << 31) + 5);
    }

    // --- benchmark --------------------------------------------------------------------------
    {
      const uint32_t n = uint32_t(size);
      const std::vector<BitpackEntry> es = make_entries(n, Dist::Typical, rng);
      std::vector<uint32_t> want;
      uint64_t total = 0;
      for (const BitpackEntry& e : es) total += e.nbits;
      want.assign(vbr::BitPackerGpu::words_for_bits(total) + 1, 0);
      ref_write(want, 0, es);
      vbr::Buffer ent = ctx->create_device_buffer(uint64_t(n) * sizeof(BitpackEntry));
      ctx->upload(ent, es.data(), uint64_t(n) * sizeof(BitpackEntry));
      vbr::Buffer out = ctx->create_device_buffer(want.size() * 4);
      vbr::Buffer scratch = ctx->create_device_buffer(vbr::BitPackerGpu::scratch_bytes(n));
      vbr::Buffer status = ctx->create_host_buffer(sizeof(vbr::BitpackStatus), true);
      vbr::BitPackerGpu::Args a;
      a.entries = ent.address;
      a.num_entries = n;
      a.scratch = scratch.address;
      a.out = out.address;
      a.out_capacity_words = want.size();
      a.status = status.address;

      VkQueryPoolCreateInfo qi{};
      qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qi.queryCount = 2;
      VkQueryPool qp = VK_NULL_HANDLE;
      vkCreateQueryPool(ctx->device(), &qi, nullptr, &qp);
      VkPhysicalDeviceProperties props;
      vkGetPhysicalDeviceProperties(ctx->physical_device(), &props);
      double best_ms = 1e30, sum_ms = 0;
      for (int r = 0; r < reps + 1; ++r) {
        ctx->submit_and_wait([&](VkCommandBuffer cmd) {
          vkCmdResetQueryPool(cmd, qp, 0, 2);
          vkCmdFillBuffer(cmd, out.buffer, 0, VK_WHOLE_SIZE, 0);
          vbr::Context::cmd_barrier(cmd);
          vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
          P.gpu.record(cmd, a);
          vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
          vbr::Context::cmd_barrier(cmd);
        });
        uint64_t ts[2] = {0, 0};
        vkGetQueryPoolResults(ctx->device(), qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        const double ms = double(ts[1] - ts[0]) * props.limits.timestampPeriod * 1e-6;
        if (r > 0) { best_ms = std::min(best_ms, ms); sum_ms += ms; }  // r == 0: warm-up
      }
      vkDestroyQueryPool(ctx->device(), qp, nullptr);
      std::vector<uint32_t> got(want.size());
      ctx->download(out, got.data(), got.size() * 4);
      vbr::BitpackStatus st;
      std::memcpy(&st, status.mapped, sizeof(st));
      const bool ok = st.total_bits == total && std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
      if (!ok) ++failures;
      const double out_bytes = double(total) / 8.0;
      const double in_bytes = double(n) * sizeof(BitpackEntry);
      std::printf("bench n=%u (nbits 1..32): output %.1f MB, %s; best %.3f ms (avg %.3f) -> %.1f GB/s output, "
                  "%.1f GB/s entries, %.2f G entries/s\n",
                  n, out_bytes / 1e6, ok ? "byte-identical" : "MISMATCH", best_ms, sum_ms / reps,
                  out_bytes / best_ms / 1e6, in_bytes / best_ms / 1e6, double(n) / best_ms / 1e6);
      for (vbr::Buffer* b : {&out, &ent, &scratch, &status}) ctx->destroy_buffer(*b);
    }

    const uint32_t verr = ctx->validation_error_count();
    std::printf("failures: %d\n", failures);
    std::printf("validation errors: %u (validation layer %s)\n", verr, ctx->validation_enabled() ? "on" : "OFF");
    if (failures || verr) return 1;
    std::printf("bitpack OK\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bitpack FAILED: %s\n", e.what());
    return 1;
  }
}
