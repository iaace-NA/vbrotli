// Milestone 1 gate: the GPU RFC 7932 batch decoder (src/shaders/decompress/parse_subgroup.comp).
//
//   1. Valid streams, ONE batch: every official libbrotli test vector (VBR_BROTLI_TESTDATA_DIR)
//      plus corpus::random_cases(seed, 1000) (qualities 0..11, lgwin 10..24, ~25% streamed with
//      flushes / metadata). Each output must equal the original bytes and the libbrotli oracle,
//      and the full DecodeResult must equal the CPU reference decoder's (src/refdec).
//   2. Corrupted streams (bit flips / truncation / trailing garbage) plus valid streams with a too
//      small out_capacity, one batch: GPU DecodeResult (status, out_size, in_consumed, detail)
//      and output bytes must equal the CPU refdec's exactly; acceptance is also compared with
//      libbrotli.
//   3. Throughput: GPU time + aggregate decode GB/s of batch 1 (bounded by its slowest ~4 MiB
//      stream) and of its <= 256 KiB streams; per-stream single-subgroup MB/s of one big stream
//      (a Silesia file prefix, size capped so one lane finishes in ~2 s).
//   4. Crafted adversarial streams (tests/decode/crafted.h; security audit): maximal IMTF context
//      maps at several NTREES / RLEMAX settings, the most expensive meta-block header, a long copy
//      chain. Output == libbrotli == refdec; each stream is also decoded alone (default budget,
//      then a tiny budget that suspends at every resumable point) and the longest single
//      dispatch is reported.
// Everything runs for subgroup sizes 0 (device default), 32 and 64 (when the device allows).
// Passing also requires 0 validation errors and no device loss (an exception).
//
// Options: --count N (random cases, default 1000), --seed S (default 1), --corrupt N (default
// 400), --big-mib M (max big-stream size, default 16, 0 = skip), --big FILE, --each N (also
// time the N largest valid streams one dispatch each), --corrupt-each (one dispatch per
// corrupted stream, to localise a fault), --corrupt-range A B (only items [A, B) of the
// corruption suite), --skip-valid (skip the valid batches), --crafted-only (only suite 4),
// --crafted-types T (cap NBLTYPESL / NBLTYPESD of the crafted streams, default 256),
// --crafted-chase N (copies of the copy-chain stream, default 1048576, 0 = none),
// --crafted-filter S (only crafted streams whose name contains S).
// Exit 77 = no usable Vulkan device.

#include "batch_decoder.h"
#include "brotli_oracle.h"
#include "brotli_refdec.h"
#include "corpus.h"
#include "crafted.h"
#include "gpu_tables.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "vk_context.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double secs_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

// Runs fn(i) for i in [0, n) on all hardware threads.
template <class Fn>
void parallel_for(size_t n, Fn fn) {
  const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
  std::atomic<size_t> next{0};
  std::vector<std::thread> threads;
  for (unsigned t = 0; t < nt; ++t) {
    threads.emplace_back([&] {
      for (size_t i = next++; i < n; i = next++) fn(i);
    });
  }
  for (auto& th : threads) th.join();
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

const char* status_name(uint32_t st) {
  switch (st) {
    case VBR_DEC_OK: return "OK";
    case VBR_DEC_ERR_FORMAT: return "FORMAT";
    case VBR_DEC_ERR_TRUNCATED: return "TRUNCATED";
    case VBR_DEC_ERR_OUTPUT_OVERFLOW: return "OUTPUT_OVERFLOW";
    case VBR_DEC_ERR_SCRATCH: return "SCRATCH";
    case VBR_DEC_ERR_TRAILING_DATA: return "TRAILING_DATA";
    case VBR_DEC_ERR_NOT_RUN: return "NOT_RUN";
    default: return "?";
  }
}

// One stream of a test batch plus the CPU reference decoder's verdict.
struct Item {
  std::string name;
  std::vector<uint8_t> compressed;
  uint32_t cap = 0;
  std::vector<uint8_t> original;  // expected output if the stream is valid (else empty)
  bool valid = false;             // libbrotli accepts it with output == original
  bool oracle_ok = false;         // libbrotli accepts it (corruption suite)
  std::vector<uint8_t> oracle_out;
  vbr::DecodeResult ref{};        // CPU refdec result with out_capacity = cap
  std::vector<uint8_t> ref_out;   // refdec output prefix [0, ref.out_size)
};

// CPU refdec on one item (fills ref / ref_out).
void run_refdec(Item& it) {
  std::vector<uint32_t> words((it.compressed.size() + 3) / 4 + 2, 0u);
  if (!it.compressed.empty()) std::memcpy(words.data(), it.compressed.data(), it.compressed.size());
  std::vector<uint32_t> scratch(VBR_DEC_SCRATCH_BYTES / 4);
  std::vector<uint8_t> out(std::max<uint32_t>(it.cap, 1));
  it.ref = vbr::refdec::decode(words.data(), static_cast<uint32_t>(it.compressed.size()),
                               out.data(), it.cap, scratch.data(), vbr::refdec::default_tables());
  out.resize(it.ref.out_size);
  it.ref_out = std::move(out);
}

// Compares one GPU output with the item's expectations; returns an error string or "".
std::string check(const Item& it, const vbr::BatchOutput& g) {
  char buf[512];
  const vbr::DecodeResult& r = g.result;
  if (r.status != it.ref.status || r.out_size != it.ref.out_size ||
      r.in_consumed != it.ref.in_consumed || r.detail != it.ref.detail) {
    std::snprintf(buf, sizeof buf,
                  "result differs from refdec: gpu {%s, out %u, in %u, detail %u} "
                  "cpu {%s, out %u, in %u, detail %u}",
                  status_name(r.status), r.out_size, r.in_consumed, r.detail,
                  status_name(it.ref.status), it.ref.out_size, it.ref.in_consumed,
                  it.ref.detail);
    return buf;
  }
  if (g.bytes.size() != r.out_size) return "bytes.size() != out_size";
  if (g.bytes != it.ref_out) {
    size_t k = 0;
    while (k < g.bytes.size() && g.bytes[k] == it.ref_out[k]) ++k;
    std::snprintf(buf, sizeof buf, "output bytes differ from refdec at offset %zu of %zu", k,
                  g.bytes.size());
    return buf;
  }
  if (it.valid) {
    if (r.status != VBR_DEC_OK) return std::string("valid stream not decoded: ") + status_name(r.status);
    if (g.bytes != it.original) return "output differs from the original bytes";
    if (g.bytes != it.oracle_out) return "output differs from the libbrotli oracle";
  }
  return {};
}

struct Summary {
  int errors = 0;
};

// Decodes `items` in one batch and verifies every output. Returns the batch stats.
vbr::BatchStats run_batch(vbr::BatchDecoder& dec, const std::vector<Item>& items,
                          const char* label, Summary& sum, uint64_t* status_hist = nullptr) {
  std::vector<vbr::BatchInput> inputs(items.size());
  for (size_t i = 0; i < items.size(); ++i) inputs[i] = {items[i].compressed, items[i].cap};
  vbr::BatchStats st;
  std::vector<vbr::BatchOutput> outs = dec.decode(inputs, &st);
  if (outs.size() != items.size()) {
    std::fprintf(stderr, "FAIL %s: %zu outputs for %zu inputs\n", label, outs.size(), items.size());
    ++sum.errors;
    return st;
  }
  int local = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    if (status_hist != nullptr) status_hist[std::min<uint32_t>(outs[i].result.status, 7u)]++;
    const std::string e = check(items[i], outs[i]);
    if (!e.empty()) {
      ++local;
      if (local <= 10) {
        std::fprintf(stderr, "MISMATCH %s [%s] (in %zu B, cap %u): %s\n", label,
                     items[i].name.c_str(), items[i].compressed.size(), items[i].cap, e.c_str());
      }
    }
  }
  sum.errors += local;
  std::printf("  %-10s %5zu streams, %d mismatches; in %.2f MiB, out %.2f MiB; workers %u; "
              "gpu %.2f ms -> %.3f GB/s decoded\n",
              label, items.size(), local, st.in_bytes / 1048576.0, st.out_bytes / 1048576.0,
              st.worker_count, st.gpu_ms, st.gpu_ms > 0 ? st.out_bytes / (st.gpu_ms * 1e6) : 0.0);
  return st;
}

std::vector<uint8_t> load_big(const std::string& path, size_t max_bytes) {
  std::vector<uint8_t> d = vbr::oracle::read_file(path);
  if (d.size() > max_bytes) d.resize(max_bytes);
  return d;
}

Item make_big_item(const std::string& name, std::vector<uint8_t> data) {
  Item it;
  it.name = name;
  vbr::oracle::EncodeParams p;
  p.quality = 9;
  p.lgwin = 22;
  it.compressed = vbr::oracle::compress(data, p);
  it.original = std::move(data);
  it.cap = static_cast<uint32_t>(it.original.size());
  auto o = vbr::oracle::decompress(it.compressed);
  it.oracle_ok = o.has_value();
  if (o) it.oracle_out = std::move(*o);
  it.valid = it.oracle_ok && it.oracle_out == it.original;
  run_refdec(it);
  return it;
}

int run(vbr::Context& ctx, int argc, char** argv) {
  size_t count = 1000;
  uint64_t seed = 1;
  size_t corrupt = 400;
  size_t big_mib = 16;
  size_t each = 0;
  bool corrupt_each = false;
  bool skip_valid = false;
  bool crafted_only = false;
  uint32_t crafted_types = 256;
  uint32_t crafted_chase = 1u << 20;
  std::string crafted_filter;
  size_t range_lo = 0, range_hi = SIZE_MAX;
  std::string big_file;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--count" && i + 1 < argc) count = std::stoull(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    else if (a == "--corrupt" && i + 1 < argc) corrupt = std::stoull(argv[++i]);
    else if (a == "--big-mib" && i + 1 < argc) big_mib = std::stoull(argv[++i]);
    else if (a == "--big" && i + 1 < argc) big_file = argv[++i];
    else if (a == "--each" && i + 1 < argc) each = std::stoull(argv[++i]);
    else if (a == "--corrupt-each") corrupt_each = true;
    else if (a == "--skip-valid") skip_valid = true;
    else if (a == "--crafted-only") crafted_only = true;
    else if (a == "--crafted-types" && i + 1 < argc) crafted_types = std::stoul(argv[++i]);
    else if (a == "--crafted-chase" && i + 1 < argc) crafted_chase = std::stoul(argv[++i]);
    else if (a == "--crafted-filter" && i + 1 < argc) crafted_filter = argv[++i];
    else if (a == "--corrupt-range" && i + 2 < argc) {
      range_lo = std::stoull(argv[++i]);
      range_hi = std::stoull(argv[++i]);
    }
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }

  const vbr::DeviceInfo& info = ctx.info();
  std::printf("device: %s (subgroup %u, min %u, max %u), validation %s\n", info.name.c_str(),
              info.subgroup_size, info.min_subgroup_size, info.max_subgroup_size,
              ctx.validation_enabled() ? "enabled" : "disabled");

  // ---- device tables -------------------------------------------------------------------------
  const vbr::StaticTables st = vbr::build_static_tables();
  vbr::GpuStaticTables gst = vbr::upload_static_tables(ctx, st);
  const vbr::PrefixCodeLUT lut = vbr::build_prefix_code_lut();
  vbr::Buffer lut_buf = ctx.create_device_buffer(sizeof(lut));
  ctx.upload(lut_buf, &lut, sizeof(lut));
  vbr::DecodeTables tables{};
  tables.dict_addr = gst.dict.address;
  tables.dict_lut_addr = gst.lut.address;
  tables.transforms_addr = gst.transforms.address;
  tables.affixes_addr = gst.affixes.address;
  tables.prefix_lut_addr = lut_buf.address;

  // ---- batch 1: valid streams ------------------------------------------------------------------
  auto t0 = Clock::now();
  if (crafted_only) {
    count = 0;
    corrupt = 0;
    big_mib = 0;
    skip_valid = true;
  }
  std::vector<vbr::corpus::Case> cases;
  if (!crafted_only) cases = vbr::corpus::testdata_cases(VBR_BROTLI_TESTDATA_DIR);
  const size_t n_testdata = cases.size();
  if (count != 0) {
    std::vector<vbr::corpus::Case> rnd = vbr::corpus::random_cases(seed, count);
    for (auto& c : rnd) cases.push_back(std::move(c));
  }
  std::printf("corpus: %zu official vectors + %zu random cases (seed %llu), generated in %.1f s\n",
              n_testdata, cases.size() - n_testdata, static_cast<unsigned long long>(seed),
              secs_since(t0));

  t0 = Clock::now();
  std::vector<Item> valid(cases.size());
  parallel_for(cases.size(), [&](size_t i) {
    Item& it = valid[i];
    it.name = cases[i].name;
    it.compressed = cases[i].compressed;
    it.original = cases[i].original;
    it.cap = static_cast<uint32_t>(it.original.size());
    auto o = vbr::oracle::decompress(it.compressed);
    it.oracle_ok = o.has_value();
    if (o) it.oracle_out = std::move(*o);
    it.valid = true;  // corpus guarantees the oracle round trip (re-checked in check())
    run_refdec(it);
  });
  uint64_t valid_in = 0, valid_out = 0;
  size_t valid_streamed = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    valid_in += valid[i].compressed.size();
    valid_out += valid[i].original.size();
    if (cases[i].streamed) ++valid_streamed;
  }
  std::printf("valid batch: %zu streams (%zu streamed), %.2f MiB compressed -> %.2f MiB; "
              "oracle + refdec in %.1f s\n",
              valid.size(), valid_streamed, valid_in / 1048576.0, valid_out / 1048576.0,
              secs_since(t0));

  // ---- batch 2: corrupted streams + valid streams with a too small capacity --------------------
  t0 = Clock::now();
  std::vector<Item> bad;
  {
    Rng rng{seed * 0x1234567ull + 99};
    std::vector<size_t> bases;  // base streams: compressed size <= 256 KiB (keeps the suite fast)
    for (size_t i = 0; i < cases.size(); ++i) {
      if (!cases[i].compressed.empty() && cases[i].compressed.size() <= (256u << 10)) {
        bases.push_back(i);
      }
    }
    for (size_t k = 0; k < corrupt && !bases.empty(); ++k) {
      const vbr::corpus::Case& c = cases[bases[rng.below(bases.size())]];
      Item it;
      it.compressed = c.compressed;
      const uint64_t type = rng.below(3);
      if (type == 0) {
        const int flips = 1 + static_cast<int>(rng.below(3));
        for (int f = 0; f < flips; ++f) {
          it.compressed[rng.below(it.compressed.size())] ^= static_cast<uint8_t>(1u << rng.below(8));
        }
        it.name = c.name + "/flip";
      } else if (type == 1) {
        it.compressed.resize(rng.below(it.compressed.size() + 1));
        it.name = c.name + "/trunc";
      } else {
        const size_t n = 1 + rng.below(16);
        for (size_t j = 0; j < n; ++j) it.compressed.push_back(static_cast<uint8_t>(rng.below(256)));
        it.name = c.name + "/garbage";
      }
      it.cap = static_cast<uint32_t>(c.original.size() + 4096);
      bad.push_back(std::move(it));
    }
    // Valid streams with out_capacity = size / 2 (OUTPUT_OVERFLOW somewhere in the stream).
    size_t placed = 0;
    for (size_t i = 0; i < cases.size() && placed < 24 && corrupt != 0; i += 7) {
      if (cases[i].original.size() < 2) continue;
      Item it;
      it.name = cases[i].name + "/overflow";
      it.compressed = cases[i].compressed;
      it.cap = static_cast<uint32_t>(cases[i].original.size() / 2);
      bad.push_back(std::move(it));
      ++placed;
    }
  }
  if (range_lo != 0 || range_hi != SIZE_MAX) {  // diagnostics: a slice of the suite
    std::vector<Item> slice;
    for (size_t i = range_lo; i < std::min(range_hi, bad.size()); ++i) slice.push_back(bad[i]);
    bad.swap(slice);
  }
  parallel_for(bad.size(), [&](size_t i) {
    Item& it = bad[i];
    auto o = vbr::oracle::decompress(it.compressed, size_t(1) << 28);
    it.oracle_ok = o.has_value();
    if (o) it.oracle_out = std::move(*o);
    if (it.oracle_ok && it.oracle_out.size() > it.cap && it.name.find("/overflow") == std::string::npos) {
      it.cap = static_cast<uint32_t>(it.oracle_out.size());  // flip that grew the output
    }
    run_refdec(it);
  });
  uint64_t accept_mismatch = 0;
  for (const Item& it : bad) {
    const bool fits = it.oracle_ok && it.oracle_out.size() <= it.cap;
    const bool ref_ok = it.ref.status == VBR_DEC_OK;
    if (fits != ref_ok || (ref_ok && it.ref_out != it.oracle_out)) ++accept_mismatch;
  }
  std::printf("corruption batch: %zu streams (%zu mutated, %zu capacity-limited); refdec vs "
              "libbrotli acceptance disagreements: %llu; prepared in %.1f s\n",
              bad.size(), std::min(corrupt, bad.size()), bad.size() - std::min(corrupt, bad.size()),
              static_cast<unsigned long long>(accept_mismatch), secs_since(t0));

  // ---- crafted adversarial streams (suite 4) ---------------------------------------------------
  t0 = Clock::now();
  std::vector<Item> crafted;
  {
    std::vector<vbr::crafted::Stream> cs = vbr::crafted::standard_set(crafted_types, crafted_chase);
    for (auto& c : cs) {
      if (!crafted_filter.empty() && c.name.find(crafted_filter) == std::string::npos) continue;
      Item it;
      it.name = c.name;
      it.compressed = std::move(c.compressed);
      it.original = std::move(c.expected);
      it.cap = static_cast<uint32_t>(it.original.size());
      it.oracle_ok = true;
      it.oracle_out = it.original;  // crafted streams are produced from the oracle's output
      it.valid = true;
      crafted.push_back(std::move(it));
    }
    parallel_for(crafted.size(), [&](size_t i) { run_refdec(crafted[i]); });
  }
  std::printf("crafted: %zu streams (types <= %u, chase copies %u) prepared in %.1f s\n",
              crafted.size(), crafted_types, crafted_chase, secs_since(t0));

  // ---- big stream ------------------------------------------------------------------------------
  std::string big_path = big_file;
  if (big_path.empty() && big_mib != 0) {
    for (const char* f : {"dickens", "webster", "xml", "samba", "mozilla"}) {
      const std::string p = std::string(VBR_SILESIA_DIR) + "/" + f;
      if (std::filesystem::exists(p)) {
        big_path = p;
        break;
      }
    }
  }

  Summary sum;
  sum.errors += static_cast<int>(accept_mismatch);
  const std::string spv = vbr::shader_path("parse_subgroup.spv");
  for (const uint32_t sg : {0u, 32u, 64u}) {
    if (sg != 0 && (sg < info.min_subgroup_size || sg > info.max_subgroup_size)) {
      std::printf("--- subgroup size %u: SKIPPED (device supports %u..%u)\n", sg,
                  info.min_subgroup_size, info.max_subgroup_size);
      continue;
    }
    std::printf("--- subgroup size %u%s ---\n", sg, sg == 0 ? " (device default)" : "");
    vbr::BatchDecoder dec(ctx, tables, spv, sg);
    if (!skip_valid) run_batch(dec, valid, "valid", sum);
    // Aggregate rate without the single-lane tail of the few ~4 MiB streams: the same batch
    // restricted to streams of <= 256 KiB output.
    {
      std::vector<Item> small;
      for (const Item& it : valid) {
        if (it.original.size() <= (256u << 10)) small.push_back(it);
      }
      if (!skip_valid) run_batch(dec, small, "valid<=256K", sum);
    }
    if (each != 0) {
      // Diagnostics: the `each` largest valid streams, one dispatch each (single-subgroup rate).
      std::vector<size_t> idx(valid.size());
      for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
      std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        return valid[a].original.size() > valid[b].original.size();
      });
      for (size_t k = 0; k < std::min(each, idx.size()); ++k) {
        const size_t i = idx[k];
        std::vector<vbr::BatchInput> in1{{valid[i].compressed, valid[i].cap}};
        vbr::BatchStats s1;
        std::vector<vbr::BatchOutput> o1 = dec.decode(in1, &s1);
        const std::string e = check(valid[i], o1.at(0));
        if (!e.empty()) {
          ++sum.errors;
          std::fprintf(stderr, "MISMATCH each [%s]: %s\n", valid[i].name.c_str(), e.c_str());
        }
        const vbr::corpus::Case& c = cases[i];
        std::printf("    each %-16s q%-2d lgwin %-2d %s %8.2f KiB -> %8.2f KiB: %8.2f ms, %7.2f MB/s\n",
                    c.name.c_str(), c.quality, c.lgwin, c.streamed ? "S" : "-",
                    c.compressed.size() / 1024.0, c.original.size() / 1024.0, s1.gpu_ms,
                    s1.gpu_ms > 0 ? s1.out_bytes / (s1.gpu_ms * 1e3) : 0.0);
      }
    }
    if (corrupt_each) {
      // Diagnostics: one dispatch per corrupted stream (localises a hang / fault).
      for (size_t i = 0; i < bad.size(); ++i) {
        std::printf("    corrupt-each %zu [%s]\n", i, bad[i].name.c_str());
        std::fflush(stdout);
        std::vector<vbr::BatchInput> in1{{bad[i].compressed, bad[i].cap}};
        std::vector<vbr::BatchOutput> o1 = dec.decode(in1);
        const std::string e = check(bad[i], o1.at(0));
        if (!e.empty()) {
          ++sum.errors;
          std::fprintf(stderr, "MISMATCH corrupt-each [%s]: %s\n", bad[i].name.c_str(), e.c_str());
        }
      }
    }
    if (!crafted.empty()) {
      // Suite 4: one batch, then every stream alone (default budget and a tiny budget that
      // suspends at every resumable point), reporting the longest single dispatch.
      run_batch(dec, crafted, "crafted", sum);
      vbr::BatchDecoder tiny(ctx, tables, spv, sg, 0, 61);
      double worst_ms = 0.0;
      std::string worst;
      for (const Item& it : crafted) {
        std::vector<vbr::BatchInput> in1{{it.compressed, it.cap}};
        for (int b = 0; b < 2; ++b) {
          if (b == 1 && it.original.size() > (256u << 10)) continue;  // tiny budget: small only
          vbr::BatchStats s1;
          std::vector<vbr::BatchOutput> o1 = (b == 0 ? dec : tiny).decode(in1, &s1);
          const std::string e = check(it, o1.at(0));
          if (!e.empty()) {
            ++sum.errors;
            std::fprintf(stderr, "MISMATCH crafted-each%s [%s]: %s\n", b ? "-tiny" : "",
                         it.name.c_str(), e.c_str());
          }
          std::printf("    crafted %-28s %s %8zu B -> %9zu B: %s, %6u dispatches, longest %8.2f ms, "
                      "total %9.2f ms\n",
                      it.name.c_str(), b ? "budget 61 " : "budget def", it.compressed.size(),
                      it.original.size(), e.empty() ? "ok" : "MISMATCH", s1.dispatches,
                      s1.max_dispatch_ms, s1.gpu_ms);
          if (b == 0 && s1.max_dispatch_ms > worst_ms) {
            worst_ms = s1.max_dispatch_ms;
            worst = it.name;
          }
        }
      }
      std::printf("    crafted: longest single dispatch %.2f ms (%s)\n", worst_ms, worst.c_str());
    }
    uint64_t hist[8] = {0};
    if (!bad.empty()) run_batch(dec, bad, "corrupt", sum, hist);
    std::printf("    corrupt statuses: OK=%llu FORMAT=%llu TRUNCATED=%llu OUTPUT_OVERFLOW=%llu "
                "SCRATCH=%llu TRAILING_DATA=%llu NOT_RUN/other=%llu\n",
                (unsigned long long)hist[0], (unsigned long long)hist[1],
                (unsigned long long)hist[2], (unsigned long long)hist[3],
                (unsigned long long)hist[4], (unsigned long long)hist[5],
                (unsigned long long)(hist[6] + hist[7]));

    if (!big_path.empty()) {
      // Probe with 1 MiB, then size the measured stream for ~2 s of single-lane decode (amdgpu
      // compute job timeout), capped at --big-mib.
      const std::string base = std::filesystem::path(big_path).filename().string();
      std::vector<Item> probe{make_big_item(base + "[1MiB]", load_big(big_path, 1u << 20))};
      vbr::BatchStats ps = run_batch(dec, probe, "big-probe", sum);
      const double probe_mbs = ps.gpu_ms > 0 ? ps.out_bytes / (ps.gpu_ms * 1e3) : 0.0;
      size_t want = static_cast<size_t>(probe_mbs * 2.0 * 1e6);
      want = std::min(want, big_mib << 20);
      want = std::max<size_t>(want, 1u << 20);
      std::vector<Item> big{make_big_item(base, load_big(big_path, want))};
      vbr::BatchStats bs = run_batch(dec, big, "big", sum);
      std::printf("    single stream %s: %.2f MiB (q9, lgwin 22, %.2f MiB compressed) in %.2f ms "
                  "-> %.2f MB/s per subgroup\n",
                  base.c_str(), bs.out_bytes / 1048576.0, bs.in_bytes / 1048576.0, bs.gpu_ms,
                  bs.gpu_ms > 0 ? bs.out_bytes / (bs.gpu_ms * 1e3) : 0.0);
    }
  }

  ctx.destroy_buffer(lut_buf);
  vbr::destroy(ctx, gst);
  std::printf("verification errors: %d\n", sum.errors);
  return sum.errors == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("gpu_decode SKIPPED: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  int status = 0;
  try {
    status = run(*ctx, argc, argv);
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
  if (status == 0) std::printf("gpu_decode: PASS\n");
  return status;
}
