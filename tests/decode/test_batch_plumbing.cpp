// BatchDecoder plumbing test (Milestone 1, phase B): exercises the host-side
// batch machinery — input packing, job/result/order/counter/scratch buffers,
// one persistent-worker dispatch, result download, buffer reuse — against
// tests/decode/shaders/decode_stub.comp (a stub that "decodes" stored bytes).
//
// 2,000 random byte strings of 0..300 KiB plus a few 0-byte streams and one
// 4 MiB stream go through ONE batch; 10 streams get out_capacity = size-1 to
// produce VBR_DEC_ERR_OUTPUT_OVERFLOW. Every result is verified
// (status, out_size, in_consumed, detail, bytes == input prefix; nothing may
// remain VBR_DEC_ERR_NOT_RUN). Runs with subgroup sizes 0 (device default),
// 32 and 64 whenever the device's min/max subgroup size allows.
//
// Exit 77 = no usable Vulkan device (skipped).

#include "batch_decoder.h"

#include "vk_context.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace {

// Test-data PRNG (deliberately independent of the corpus PRNG).
struct Rng {
  uint64_t state = 0x12345678ABCDEF01ull;
  uint32_t next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<uint32_t>(state >> 32);
  }
};

void fill_random(Rng& rng, uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(rng.next());
}

struct Stream {
  std::vector<uint8_t> data;
  bool overflow = false;  // out_capacity = size-1 -> expect OVERFLOW status
};

// Verifies one decoded stream; increments `errors` on any mismatch.
void verify_stream(const vbr::BatchOutput& out, const Stream& s, int& errors) {
  const uint32_t sz = static_cast<uint32_t>(s.data.size());
  const uint32_t expect_status =
      s.overflow ? VBR_DEC_ERR_OUTPUT_OVERFLOW : VBR_DEC_OK;
  const uint32_t expect_out = s.overflow ? sz - 1 : sz;

  const char* what = nullptr;
  if (out.result.status == VBR_DEC_ERR_NOT_RUN) what = "result never run (NOT_RUN)";
  else if (out.result.status != expect_status) what = "wrong status";
  else if (out.result.out_size != expect_out) what = "wrong out_size";
  else if (out.result.in_consumed != sz) what = "wrong in_consumed";
  else if (out.result.detail != 0) what = "nonzero detail";
  else if (out.bytes.size() != out.result.out_size) what = "bytes.size() != out_size";
  else if (expect_out != 0 &&
           std::memcmp(out.bytes.data(), s.data.data(), expect_out) != 0) {
    what = "decoded bytes differ from input";
  }
  if (what != nullptr) {
    ++errors;
    if (errors <= 20) {
      std::fprintf(stderr,
                   "MISMATCH: status=%u (want %u) out_size=%u (want %u) "
                   "in_consumed=%u (want %u) detail=%u bytes=%zu: %s\n",
                   out.result.status, expect_status, out.result.out_size, expect_out,
                   out.result.in_consumed, sz, out.result.detail, out.bytes.size(), what);
    }
  }
}

int run(vbr::Context& ctx) {
  const vbr::DeviceInfo& info = ctx.info();
  std::printf("device: %s\n", info.name.c_str());
  std::printf("  subgroup size: %u (min %u, max %u)\n", info.subgroup_size,
              info.min_subgroup_size, info.max_subgroup_size);
  std::printf("  device-local:  %llu bytes\n",
              static_cast<unsigned long long>(info.device_local_bytes));
  std::printf("  validation:    %s\n", ctx.validation_enabled() ? "enabled" : "disabled");

  // --- generate the batch -----------------------------------------------------
  Rng rng;
  std::vector<Stream> streams;
  streams.reserve(2004);
  for (int i = 0; i < 2000; ++i) {
    Stream s;
    s.data.resize(rng.next() % (300u * 1024u + 1u));
    fill_random(rng, s.data.data(), s.data.size());
    streams.push_back(std::move(s));
  }
  for (int i = 0; i < 3; ++i) streams.push_back(Stream{});  // 0-byte streams
  {
    Stream big;
    big.data.resize(4ull << 20);
    fill_random(rng, big.data.data(), big.data.size());
    streams.push_back(std::move(big));
  }

  // 10 overflow streams (out_capacity = size-1): first ten >= 1 KiB, deterministic.
  int placed = 0;
  for (size_t i = 0; i < streams.size() && placed < 10; ++i) {
    if (streams[i].data.size() >= 1024) {
      streams[i].overflow = true;
      ++placed;
    }
  }
  if (placed != 10) {
    std::fprintf(stderr, "FAIL: could only place %d overflow streams\n", placed);
    return 1;
  }

  std::vector<vbr::BatchInput> inputs(streams.size());
  for (size_t i = 0; i < streams.size(); ++i) {
    inputs[i].compressed = streams[i].data;
    inputs[i].out_capacity = streams[i].overflow
                                ? static_cast<uint32_t>(streams[i].data.size()) - 1
                                : static_cast<uint32_t>(streams[i].data.size());
  }
  uint64_t total_in = 0;
  for (const auto& s : streams) total_in += s.data.size();
  std::printf("batch: %zu streams (%.1f MiB input), %zu overflow, one 4 MiB stream\n",
              streams.size(), static_cast<double>(total_in) / (1024.0 * 1024.0),
              static_cast<size_t>(placed));

  // --- decode with each subgroup size the device allows -----------------------
  const std::string stub_spv = vbr::shader_path("decode_stub.spv");
  vbr::DecodeTables tables{};  // all zeros; the stub ignores the tables
  int errors = 0;

  for (const uint32_t subgroup_size : {0u, 32u, 64u}) {
    if (subgroup_size != 0 &&
        (subgroup_size < info.min_subgroup_size || subgroup_size > info.max_subgroup_size)) {
      std::printf("subgroup size %2u: SKIPPED (device supports %u..%u)\n", subgroup_size,
                  info.min_subgroup_size, info.max_subgroup_size);
      continue;
    }
    std::printf("--- subgroup size %u%s ---\n", subgroup_size,
                subgroup_size == 0 ? " (device default)" : "");

    vbr::BatchDecoder decoder(ctx, tables, stub_spv, subgroup_size);

    vbr::BatchStats stats;
    std::vector<vbr::BatchOutput> outputs = decoder.decode(inputs, &stats);
    if (outputs.size() != inputs.size()) {
      std::fprintf(stderr, "FAIL: decode returned %zu outputs for %zu inputs\n",
                   outputs.size(), inputs.size());
      return 1;
    }
    for (size_t i = 0; i < outputs.size(); ++i) verify_stream(outputs[i], streams[i], errors);

    // Buffer-reuse path: a second, much smaller batch on the same decoder
    // (includes 0-byte streams with 0 capacity).
    const size_t reuse_base = streams.size();
    for (size_t i = 0; i < 8; ++i) {
      Stream s;
      s.data.assign(64 + i * 37, static_cast<uint8_t>(0x40 + i));
      streams.push_back(std::move(s));
    }
    for (int i = 0; i < 2; ++i) streams.push_back(Stream{});  // 0-byte streams

    std::vector<vbr::BatchInput> small;
    for (size_t i = reuse_base; i < streams.size(); ++i) {
      small.push_back(
          vbr::BatchInput{streams[i].data, static_cast<uint32_t>(streams[i].data.size())});
    }
    vbr::BatchStats small_stats;
    std::vector<vbr::BatchOutput> small_outputs = decoder.decode(small, &small_stats);
    if (small_outputs.size() != small.size()) {
      std::fprintf(stderr, "FAIL: reuse decode returned %zu outputs for %zu inputs\n",
                   small_outputs.size(), small.size());
      return 1;
    }
    for (size_t i = 0; i < small_outputs.size(); ++i) {
      verify_stream(small_outputs[i], streams[reuse_base + i], errors);
    }

    const double mib = 1024.0 * 1024.0;
    const double gb_per_s =
        stats.gpu_ms > 0.0
            ? static_cast<double>(stats.in_bytes + stats.out_bytes) / (stats.gpu_ms * 1e6)
            : 0.0;
    std::printf("  jobs: %zu, workers: %u\n", outputs.size(), stats.worker_count);
    std::printf("  in: %.1f MiB, out: %.1f MiB\n",
                static_cast<double>(stats.in_bytes) / mib,
                static_cast<double>(stats.out_bytes) / mib);
    std::printf("  upload: %.2f ms, gpu: %.2f ms, download: %.2f ms\n", stats.upload_ms,
                stats.gpu_ms, stats.download_ms);
    std::printf("  gpu throughput: %.2f GB/s (in+out over gpu time)\n", gb_per_s);
  }

  std::printf("verification errors: %d\n", errors);
  return errors == 0 ? 0 : 1;
}

}  // namespace

int main() {
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("batch_plumbing SKIPPED: no usable Vulkan device: %s\n", e.what());
    return 77;
  }

  int status = 0;
  try {
    status = run(*ctx);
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
  if (status == 0) std::printf("batch_plumbing: PASS\n");
  return status;
}