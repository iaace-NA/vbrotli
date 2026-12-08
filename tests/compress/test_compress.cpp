// Milestone 3 gate: GPU quality-9 compressor (vbr::Compressor) end to end.
//
// For every input (edge cases, libbrotli testdata files, Silesia) and both stream kinds
// (normal, --self-contained):
//   1. compress on the GPU (timed),
//   2. decode with libbrotli (oracle) -> byte-identical,
//   3. decode with the Milestone 1 GPU batch decoder (vbr::BatchDecoder) -> byte-identical
//      (a NOT_RUN result is retried with the CPU reference decoder and reported),
//   4. self-contained: the block index (vbr::read_block_index) covers the input contiguously,
//      blocks start byte-aligned at their comp_offset, and every block decodes IN ISOLATION:
//      libbrotli decodes  WBITS + uncompressed meta-blocks of DIFFERENT bytes (as many as
//      needed to put the decoder at the block's absolute position, capped at the window, so
//      static-dictionary distances resolve identically) + the block's bytes + ISLAST; any
//      reference before the block start or any use of an inherited distance-ring entry shows
//      up as a mismatch.
// Reports per-file ratio vs libbrotli q9 (same lgwin) and GPU compression throughput.
// Exit 0 = all pass, 1 = failure, 77 = no Vulkan device.
//
// Options: --quick (edge cases + testdata only), --no-silesia, --no-gpu-decode,
//          --lgwin N, --block N, --only NAME (substring filter), --iters N (best-of-N timing of
//          the normal-mode compression, also checks the output is deterministic), --profile
//          (per-stage GPU timestamps).
#include "batch_decoder.h"
#include "brotli_oracle.h"
#include "brotli_refdec.h"
#include "compressor.h"
#include "gpu_tables.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "vk_context.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct Case {
  std::string name;
  std::vector<uint8_t> data;
};

struct Opts {
  bool quick = false;
  bool silesia = true;
  bool gpu_decode = true;
  bool profile = false;
  int iters = 1;  // timing repetitions of the normal-mode compression (best time reported)
  uint32_t lgwin = 22;
  uint32_t block = 1u << 20;
  std::string only;
};

std::vector<uint8_t> gen_text(size_t n, uint32_t seed) {
  static const char* words[] = {"the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ",
                                "dog ", "GPU ", "brotli ", "compression ", "vulkan ", "shader ",
                                "meta-block ", "window ", "\n", "and ", "of ", "<div>", "</div>"};
  std::mt19937 rng(seed);
  std::vector<uint8_t> v;
  v.reserve(n);
  while (v.size() < n) {
    const char* w = words[rng() % 20];
    for (const char* p = w; *p && v.size() < n; ++p) v.push_back(uint8_t(*p));
    if (rng() % 97 == 0) {  // sprinkle some noise
      for (int k = 0; k < 8 && v.size() < n; ++k) v.push_back(uint8_t(rng()));
    }
  }
  return v;
}

std::vector<uint8_t> gen_random(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (auto& b : v) b = uint8_t(rng());
  return v;
}

std::vector<Case> edge_cases() {
  std::vector<Case> c;
  c.push_back({"edge/empty", {}});
  c.push_back({"edge/1byte", {0x41}});
  c.push_back({"edge/2bytes", {0x00, 0xFF}});
  c.push_back({"edge/7bytes", {'a', 'a', 'a', 'a', 'a', 'a', 'a'}});
  c.push_back({"edge/text100", gen_text(100, 1)});
  c.push_back({"edge/random4097", gen_random(4097, 2)});
  c.push_back({"edge/zeros_5MiB", std::vector<uint8_t>(5u << 20, 0)});
  c.push_back({"edge/random_3MiB", gen_random(3u << 20, 3)});
  {
    // Period-3 pattern spanning block boundaries + a dictionary-friendly text tail.
    std::vector<uint8_t> v(2u << 20);
    for (size_t i = 0; i < v.size(); ++i) v[i] = uint8_t("abc"[i % 3]);
    const std::vector<uint8_t> t = gen_text(300000, 4);
    v.insert(v.end(), t.begin(), t.end());
    c.push_back({"edge/rle_text", std::move(v)});
  }
  {
    // > 16 MiB: text, random and zero stretches mixed (crosses the 16 MiB MLEN limit).
    std::vector<uint8_t> v = gen_text(9u << 20, 5);
    const std::vector<uint8_t> r = gen_random(3u << 20, 6);
    v.insert(v.end(), r.begin(), r.end());
    v.insert(v.end(), size_t(2u << 20), uint8_t(0));
    const std::vector<uint8_t> t = gen_text((5u << 20) + 12345, 7);
    v.insert(v.end(), t.begin(), t.end());
    c.push_back({"edge/mixed_19MiB", std::move(v)});
  }
  return c;
}

std::vector<Case> dir_cases(const std::string& dir, const std::string& prefix) {
  std::vector<Case> c;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return c;
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file()) files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  for (const auto& f : files) c.push_back({prefix + f.filename().string(), vbr::oracle::read_file(f.string())});
  return c;
}

// Synthetic stream decoding block k of a self-contained stream in isolation (see top).
std::vector<uint8_t> isolated_stream(const std::vector<uint8_t>& br, const vbr::VbrIndexEntry& e,
                                     uint32_t lgwin, std::span<const uint8_t> filler) {
  std::vector<uint8_t> s;
  uint64_t acc = 0;
  uint32_t nacc = 0;
  auto put = [&](uint32_t v, uint32_t n) {
    acc |= uint64_t(v) << nacc;
    nacc += n;
    while (nacc >= 8) {
      s.push_back(uint8_t(acc));
      acc >>= 8;
      nacc -= 8;
    }
  };
  auto flush = [&]() {
    if (nacc) s.push_back(uint8_t(acc));
    acc = 0;
    nacc = 0;
  };
  // WBITS (libbrotli EncodeWindowBits)
  if (lgwin == 16) put(0, 1);
  else if (lgwin == 17) put(1, 7);
  else if (lgwin > 17) put(((lgwin - 17) << 1) | 1, 4);
  else put(((lgwin - 8) << 4) | 1, 7);
  if (filler.empty()) {  // byte-align with an empty metadata meta-block (RFC 7932 9.2)
    put(0, 1);
    put(3, 2);
    put(0, 1);
    put(0, 2);
    flush();
  }
  // Uncompressed meta-blocks carrying the filler (fake history).
  size_t done = 0;
  while (done < filler.size()) {
    const uint32_t len = uint32_t(std::min<size_t>(filler.size() - done, 1u << 24));
    const uint32_t m = len - 1;
    const uint32_t nib = m < (1u << 16) ? 4 : (m < (1u << 20) ? 5 : 6);
    put(0, 1);
    put(nib - 4, 2);
    put(m, 4 * nib);
    put(1, 1);
    flush();
    s.insert(s.end(), filler.begin() + done, filler.begin() + done + len);
    done += len;
  }
  flush();
  s.insert(s.end(), br.begin() + e.comp_offset, br.begin() + e.comp_offset + e.comp_size);
  s.push_back(0x03);  // ISLAST = 1, ISLASTEMPTY = 1
  return s;
}

// Diagnostics for a failing stream: where the CPU reference decoder stops and why.
void report_refdec(const std::vector<uint8_t>& br, size_t expect) {
  std::vector<uint32_t> words((br.size() + 3) / 4 + 4, 0);
  std::memcpy(words.data(), br.data(), br.size());
  std::vector<uint8_t> out(std::max<size_t>(expect, 1) + 64);
  std::vector<uint32_t> scratch(VBR_DEC_SCRATCH_BYTES / 4);
  vbr::refdec::DecStats ds;
  const vbr::DecodeResult r =
      vbr::refdec::decode(words.data(), uint32_t(br.size()), out.data(), uint32_t(out.size()),
                          scratch.data(), vbr::refdec::default_tables(), &ds);
  std::printf("  refdec: status %u detail %u in_consumed %u/%zu out_size %u/%zu metablocks %llu\n",
              r.status, r.detail, r.in_consumed, br.size(), r.out_size, expect,
              (unsigned long long)ds.metablocks);
}

}  // namespace

int main(int argc, char** argv) {
  Opts o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--quick") o.quick = true;
    else if (a == "--no-silesia") o.silesia = false;
    else if (a == "--no-gpu-decode") o.gpu_decode = false;
    else if (a == "--profile") o.profile = true;
    else if (a == "--iters" && i + 1 < argc) o.iters = std::max(1, std::atoi(argv[++i]));
    else if (a == "--lgwin" && i + 1 < argc) o.lgwin = uint32_t(std::stoul(argv[++i]));
    else if (a == "--block" && i + 1 < argc) o.block = uint32_t(std::stoul(argv[++i]));
    else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }

  std::unique_ptr<vbr::Context> ctxp;
  try {
    ctxp = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("SKIP: no Vulkan device: %s\n", e.what());
    return 77;
  }
  vbr::Context& ctx = *ctxp;
  std::printf("device: %s, validation %s\n", ctx.info().name.c_str(),
              ctx.validation_enabled() ? "enabled" : "disabled");

  std::vector<Case> cases = edge_cases();
  for (auto& c : dir_cases(VBR_BROTLI_TESTDATA_DIR, "testdata/")) cases.push_back(std::move(c));
  if (!o.quick && o.silesia) {
    for (auto& c : dir_cases(VBR_SILESIA_DIR, "silesia/")) cases.push_back(std::move(c));
  }
  if (!o.only.empty()) {
    std::erase_if(cases, [&](const Case& c) { return c.name.find(o.only) == std::string::npos; });
  }

  vbr::Compressor comp(ctx);
  // Warm-up (pipeline creation / first-use allocation out of the timings).
  {
    const std::vector<uint8_t> w = gen_text(1u << 20, 99);
    vbr::Compressor::Options wo;
    wo.lgwin = o.lgwin;
    wo.block_size = o.block;
    (void)comp.compress(w, wo);
  }

  struct Item {
    std::string name;
    const std::vector<uint8_t>* original;
    std::vector<uint8_t> br;
    bool sc;
  };
  std::vector<Item> items;
  int failures = 0;
  uint64_t tot_in = 0, tot_gpu = 0, tot_sc = 0, tot_ref = 0;
  double tot_ms = 0.0, tot_gpu_ms = 0.0;
  uint64_t iso_blocks = 0;

  std::printf("\n%-28s %10s %10s %10s %8s %10s %8s %9s %6s\n", "file", "size", "libbrotli9",
              "gpu-q9", "ratio%", "gpu-sc", "sc%", "MB/s", "unc");
  for (const Case& c : cases) {
    const std::vector<uint8_t>& in = c.data;
    vbr::oracle::EncodeParams ep;
    ep.quality = 9;
    ep.lgwin = int(o.lgwin);
    const std::vector<uint8_t> ref = vbr::oracle::compress(in, ep);

    uint64_t sizes[2] = {0, 0};
    double mbps = 0.0;
    uint32_t unc = 0;
    for (int mode = 0; mode < 2; ++mode) {
      vbr::Compressor::Options co;
      co.lgwin = o.lgwin;
      co.block_size = o.block;
      co.self_contained = mode == 1;
      co.profile = o.profile;
      vbr::Compressor::Stats st;
      std::vector<uint8_t> br;
      try {
        br = comp.compress(in, co, &st);
        for (int it = 1; mode == 0 && it < o.iters; ++it) {  // best-of timing
          vbr::Compressor::Stats st2;
          const std::vector<uint8_t> br2 = comp.compress(in, co, &st2);
          if (br2 != br) throw std::runtime_error("non-deterministic output");
          if (st2.total_ms < st.total_ms) st = st2;
        }
      } catch (const std::exception& e) {
        std::printf("FAIL %s (%s): compress threw: %s\n", c.name.c_str(), mode ? "sc" : "normal",
                    e.what());
        ++failures;
        continue;
      }
      sizes[mode] = br.size();
      if (mode == 0) {
        mbps = st.total_ms > 0 ? double(in.size()) / 1e3 / st.total_ms : 0.0;
        tot_ms += st.total_ms;
        tot_gpu_ms += st.gpu_ms;
        unc = st.uncompressed_blocks;
        if (o.profile) {
          std::printf("  profile %s:", c.name.c_str());
          for (uint32_t k = 0; k < vbr::Compressor::kNumStages; ++k) {
            if (st.stage_ms[k] > 0.05) std::printf(" %s %.1f", vbr::Compressor::stage_name(k), st.stage_ms[k]);
          }
          std::printf(" ms\n");
        }
      }
      const auto dec = vbr::oracle::decompress(br);
      if (!dec || *dec != in) {
        std::printf("FAIL %s (%s): libbrotli decode %s\n", c.name.c_str(), mode ? "sc" : "normal",
                    dec ? "mismatch" : "rejected the stream");
        report_refdec(br, in.size());
        ++failures;
        continue;
      }
      if (mode == 1) {
        const auto idx = vbr::read_block_index(br);
        bool ok = idx.has_value() && idx->header.lgwin == o.lgwin;
        uint64_t uo = 0;
        if (ok) {
          for (size_t k = 0; k < idx->entries.size() && ok; ++k) {
            const auto& e = idx->entries[k];
            ok = e.uncomp_offset == uo && e.uncomp_len > 0 && e.comp_offset < br.size() &&
                 uint64_t(e.comp_offset) + e.comp_size <= br.size() &&
                 (k == 0 || e.comp_offset == idx->entries[k - 1].comp_offset +
                                                   idx->entries[k - 1].comp_size);
            uo += e.uncomp_len;
            if (!ok) break;
            // Isolated decode.
            const uint32_t window = 1u << o.lgwin;
            const uint32_t pre = std::min(e.uncomp_offset, window);
            // Fake history: the real bytes before the block XOR 0x5A (every byte differs).
            std::vector<uint8_t> filler(in.begin() + (e.uncomp_offset - pre),
                                        in.begin() + e.uncomp_offset);
            for (auto& x : filler) x ^= 0x5A;
            const std::vector<uint8_t> s = isolated_stream(br, e, o.lgwin, filler);
            const auto d = vbr::oracle::decompress(s);
            ok = d && d->size() == size_t(pre) + e.uncomp_len &&
                 std::memcmp(d->data() + pre, in.data() + e.uncomp_offset, e.uncomp_len) == 0;
            if (!ok) {
              std::printf("FAIL %s (sc): block %zu does not decode in isolation (%s)\n",
                          c.name.c_str(), k, d ? "mismatch" : "rejected");
            }
            ++iso_blocks;
          }
          ok = ok && uo == in.size();
        }
        if (!ok) {
          std::printf("FAIL %s (sc): bad block index\n", c.name.c_str());
          ++failures;
        }
      }
      items.push_back({c.name, &c.data, std::move(br), mode == 1});
    }
    tot_in += in.size();
    tot_gpu += sizes[0];
    tot_sc += sizes[1];
    tot_ref += ref.size();
    std::printf("%-28s %10zu %10zu %10llu %8.2f %10llu %8.2f %9.1f %6u\n", c.name.c_str(),
                in.size(), ref.size(), (unsigned long long)sizes[0],
                ref.empty() ? 0.0 : 100.0 * double(sizes[0]) / double(ref.size()),
                (unsigned long long)sizes[1],
                ref.empty() ? 0.0 : 100.0 * double(sizes[1]) / double(ref.size()), mbps, unc);
    std::fflush(stdout);
  }
  std::printf("%-28s %10llu %10llu %10llu %8.2f %10llu %8.2f %9.1f\n", "TOTAL",
              (unsigned long long)tot_in, (unsigned long long)tot_ref,
              (unsigned long long)tot_gpu, 100.0 * double(tot_gpu) / double(std::max<uint64_t>(tot_ref, 1)),
              (unsigned long long)tot_sc, 100.0 * double(tot_sc) / double(std::max<uint64_t>(tot_ref, 1)),
              tot_ms > 0 ? double(tot_in) / 1e3 / tot_ms : 0.0);
  std::printf("GPU compression: %.1f MB/s end to end (upload + GPU + download), %.1f MB/s GPU "
              "submissions only; isolated self-contained block decodes: %llu\n",
              tot_ms > 0 ? double(tot_in) / 1e3 / tot_ms : 0.0,
              tot_gpu_ms > 0 ? double(tot_in) / 1e3 / tot_gpu_ms : 0.0,
              (unsigned long long)iso_blocks);

  // ---- M1 GPU batch decoder --------------------------------------------------------------------
  if (o.gpu_decode) {
    const vbr::StaticTables stt = vbr::build_static_tables();
    vbr::GpuStaticTables gst = vbr::upload_static_tables(ctx, stt);
    const vbr::PrefixCodeLUT lut = vbr::build_prefix_code_lut();
    vbr::Buffer lut_buf = ctx.create_device_buffer(sizeof(lut));
    ctx.upload(lut_buf, &lut, sizeof(lut));
    vbr::DecodeTables tables{};
    tables.dict_addr = gst.dict.address;
    tables.dict_lut_addr = gst.lut.address;
    tables.transforms_addr = gst.transforms.address;
    tables.affixes_addr = gst.affixes.address;
    tables.prefix_lut_addr = lut_buf.address;
    uint64_t gpu_ok = 0, refdec_ok = 0, gpu_fail = 0;
    {
      vbr::BatchDecoder dec(ctx, tables);
      size_t i = 0;
      while (i < items.size()) {
        // Batches of <= 192 MiB decoded output.
        size_t j = i;
        uint64_t out = 0;
        while (j < items.size() && (j == i || out + items[j].original->size() <= (192ull << 20))) {
          out += items[j].original->size();
          ++j;
        }
        std::vector<vbr::BatchInput> in;
        for (size_t k = i; k < j; ++k) {
          in.push_back({items[k].br, uint32_t(items[k].original->size())});
        }
        vbr::BatchStats bst;
        const auto res = dec.decode(in, &bst);
        for (size_t k = i; k < j; ++k) {
          const auto& r = res[k - i];
          const Item& it = items[k];
          if (r.result.status == VBR_DEC_OK && r.bytes == *it.original) {
            ++gpu_ok;
            continue;
          }
          if (r.result.status == VBR_DEC_ERR_NOT_RUN) {
            const auto d = vbr::refdec::decode_bytes(it.br, std::max<size_t>(it.original->size(), 1));
            if (d && *d == *it.original) {
              ++refdec_ok;
              std::printf("note: %s (%s): GPU decoder NOT_RUN, refdec round trip OK\n",
                          it.name.c_str(), it.sc ? "sc" : "normal");
              continue;
            }
          }
          ++gpu_fail;
          ++failures;
          std::printf("FAIL %s (%s): GPU batch decode status %u out_size %u (expected %zu)%s\n",
                      it.name.c_str(), it.sc ? "sc" : "normal", r.result.status,
                      r.result.out_size, it.original->size(),
                      r.result.status == VBR_DEC_OK ? " mismatch" : "");
        }
        std::printf("GPU batch decode: %zu streams, %.1f MiB out, gpu %.1f ms\n",
                    j - i, double(out) / 1048576.0, bst.gpu_ms);
        i = j;
      }
    }
    std::printf("GPU batch decoder: %llu byte-identical, %llu via refdec (NOT_RUN), %llu failed\n",
                (unsigned long long)gpu_ok, (unsigned long long)refdec_ok,
                (unsigned long long)gpu_fail);
    ctx.destroy_buffer(lut_buf);
    vbr::destroy(ctx, gst);
  }

  const uint32_t verr = ctx.validation_error_count();
  std::printf("validation errors: %u\n", verr);
  if (verr != 0) ++failures;
  std::printf("%s: %d failure(s), %zu streams\n", failures ? "FAILED" : "PASSED", failures,
              items.size());
  return failures ? 1 : 0;
}
