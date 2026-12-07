// GPU differential test: runs dict_transform_verify.comp over every
// dictionary word (lengths 4..24) x all 121 transforms (~1.63M queries,
// batches of <= 1M) and compares length + bytes against
// BrotliTransformDictionaryWord(). Exit 77 = no usable Vulkan device.
//
// Usage: test_gpu_transforms [--sample N]   (take every Nth query)

#include "gpu_tables.h"

#include "rfc7932_tables.h"
#include "vk_context.h"

#include "common/transform.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kStride = VBR_TRANSFORM_OUT_STRIDE;
constexpr size_t kMaxBatch = size_t(1) << 20;  // <= 1M queries per dispatch

// Must match the push-constant block of dict_transform_verify.comp
// (7 x uint64 + uint, padded to the 64-byte std430 block size).
struct PushConstants {
  uint64_t dict_addr;
  uint64_t lut_addr;
  uint64_t transforms_addr;
  uint64_t affixes_addr;
  uint64_t queries_addr;
  uint64_t out_bytes_addr;
  uint64_t out_lens_addr;
  uint32_t count;
  uint8_t pad[3];
};
static_assert(sizeof(PushConstants) == 64, "push constants must be 64 bytes");

uint32_t pack_query(uint32_t word_len, uint32_t transform_id, uint32_t word_idx) {
  return word_len | (transform_id << 5) | (word_idx << 12);
}

std::string hex_prefix(const uint8_t* p, int len, int show = 32) {
  const int n = std::min(len, show);
  std::string s;
  char buf[4];
  for (int i = 0; i < n; ++i) {
    std::snprintf(buf, sizeof(buf), "%02x", p[i]);
    s += buf;
  }
  if (len > n) s += "...";
  return s;
}

struct Mismatch {
  uint32_t word_len, word_idx, transform;
  int op;
  std::string want, got;
};

}  // namespace

int main(int argc, char** argv) {
  uint64_t sample = 1;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--sample") == 0 && i + 1 < argc) {
      sample = std::strtoull(argv[++i], nullptr, 10);
      if (sample == 0) sample = 1;
    }
  }

  try {
    const vbr::StaticTables tables = vbr::build_static_tables();
    const BrotliTransforms* bt = BrotliGetTransforms();
    if (bt == nullptr) {
      std::fprintf(stderr, "BrotliGetTransforms() is null\n");
      return 1;
    }

    // --- query list: every word x every transform ---------------------------------------
    std::vector<uint32_t> queries;
    for (int len = VBR_DICT_MIN_LEN; len <= VBR_DICT_MAX_LEN; ++len) {
      const uint32_t bits = tables.lut.size_bits_by_length[len];
      const uint64_t n = uint64_t(1) << bits;
      for (uint64_t wi = 0; wi < n; ++wi) {
        for (int tr = 0; tr < VBR_NUM_TRANSFORMS; ++tr) {
          queries.push_back(pack_query(uint32_t(len), uint32_t(tr), uint32_t(wi)));
        }
      }
    }
    std::vector<uint32_t> sel;
    sel.reserve((queries.size() + sample - 1) / sample);
    for (size_t i = 0; i < queries.size(); i += sample) sel.push_back(queries[i]);
    std::printf("queries: %zu total, %zu selected (--sample %llu)\n", queries.size(),
                sel.size(), (unsigned long long)sample);

    // --- device --------------------------------------------------------------------------
    std::unique_ptr<vbr::Context> ctx;
    try {
      ctx = vbr::Context::create();
    } catch (const std::exception& e) {
      std::printf("gpu_transforms SKIPPED: no usable Vulkan device: %s\n", e.what());
      return 77;
    }
    std::printf("device: %s\n", ctx->info().name.c_str());

    vbr::GpuStaticTables gpu = vbr::upload_static_tables(*ctx, tables);

    vbr::Pipeline pipe =
        ctx->create_compute_pipeline(vbr::shader_path("dict_transform_verify.spv"),
                                     sizeof(PushConstants));

    vbr::Buffer qbuf = ctx->create_host_buffer(sel.size() * sizeof(uint32_t));
    ctx->upload(qbuf, sel.data(), sel.size() * sizeof(uint32_t));

    // --- dispatch + verify, in batches of <= 1M ------------------------------------------
    uint64_t checked = 0, mismatched = 0;
    double gpu_ms = 0.0;
    std::vector<Mismatch> mismatches;
    std::vector<uint8_t> want(kStride);
    std::vector<uint8_t> obuf;
    std::vector<uint32_t> olens;

    for (size_t base = 0; base < sel.size(); base += kMaxBatch) {
      const size_t n = std::min(kMaxBatch, sel.size() - base);

      vbr::Buffer ob = ctx->create_host_buffer(n * kStride, true);
      vbr::Buffer ol = ctx->create_host_buffer(n * sizeof(uint32_t), true);

      PushConstants pc{};
      pc.dict_addr = gpu.dict.address;
      pc.lut_addr = gpu.lut.address;
      pc.transforms_addr = gpu.transforms.address;
      pc.affixes_addr = gpu.affixes.address;
      pc.queries_addr = qbuf.address + uint64_t(base) * sizeof(uint32_t);
      pc.out_bytes_addr = ob.address;
      pc.out_lens_addr = ol.address;
      pc.count = uint32_t(n);

      const uint32_t groups = uint32_t((n + 63) / 64);
      const auto t0 = std::chrono::steady_clock::now();
      ctx->submit_and_wait([&](VkCommandBuffer cmd) {
        vbr::Context::cmd_dispatch(cmd, pipe, &pc, groups);
        vbr::Context::cmd_barrier(cmd);
      });
      gpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();

      obuf.resize(n * kStride);
      olens.resize(n);
      ctx->download(ob, obuf.data(), n * kStride);
      ctx->download(ol, olens.data(), n * sizeof(uint32_t));

      for (size_t j = 0; j < n; ++j) {
        const uint32_t packed = sel[base + j];
        const uint32_t wlen = packed & 31u;
        const uint32_t tr = (packed >> 5) & 127u;
        const uint32_t wi = packed >> 12;
        const uint8_t* word = tables.dict.data() + tables.lut.offsets_by_length[wlen] +
                              size_t(wi) * wlen;

        want.assign(kStride, 0xA5);
        const int wl = BrotliTransformDictionaryWord(want.data(), word, int(wlen), bt, int(tr));
        const uint32_t gl = olens[j];
        const bool ok = gl == uint32_t(wl) &&
                        std::memcmp(obuf.data() + j * kStride, want.data(), size_t(wl)) == 0;
        ++checked;
        if (!ok) {
          ++mismatched;
          if (mismatches.size() < 20) {
            Mismatch m;
            m.word_len = wlen;
            m.word_idx = wi;
            m.transform = tr;
            m.op = int(tables.transforms[tr].op);
            m.want = "len=" + std::to_string(wl) + " " + hex_prefix(want.data(), wl);
            m.got = "len=" + std::to_string(gl) + " " +
                     hex_prefix(obuf.data() + j * kStride, int(std::min<uint32_t>(gl, kStride)));
            mismatches.push_back(std::move(m));
          }
        }
      }

      ctx->destroy_buffer(ob);
      ctx->destroy_buffer(ol);
    }

    // --- report ---------------------------------------------------------------------------
    for (const Mismatch& m : mismatches) {
      std::printf("MISMATCH len=%u idx=%u transform=%u op=%d expected %s | got %s\n", m.word_len,
                  m.word_idx, m.transform, m.op, m.want.c_str(), m.got.c_str());
    }
    const uint32_t verr = ctx->validation_error_count();
    std::printf("checked: %llu\n", (unsigned long long)checked);
    std::printf("mismatched: %llu\n", (unsigned long long)mismatched);
    std::printf("gpu time: %.3f ms\n", gpu_ms);
    std::printf("validation errors: %u\n", verr);

    ctx->destroy_pipeline(pipe);
    ctx->destroy_buffer(qbuf);
    vbr::destroy(*ctx, gpu);

    if (mismatched != 0 || verr != 0) return 1;
    std::printf("gpu_transforms OK\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gpu_transforms FAILED: %s\n", e.what());
    return 1;
  }
}
