// Exactness test + benchmark for dict_match.comp (PLAN.md §5 stage 2).
//
// For every tested position, the GPU candidate must be IDENTICAL to the brute-force best
// over all 13,504 words x 121 transforms (BrotliTransformDictionaryWord). Small synthetic
// inputs are checked at every position; Silesia files at their first --head bytes plus
// --silesia-sample random positions; the --size benchmark input at --sample random
// positions, plus a soundness check of every emitted candidate at every position.
// Exit: 0 pass, 1 fail, 77 no usable Vulkan device.
//
// Usage: test_dict_match [--size BYTES] [--sample N] [--small BYTES] [--head BYTES]
//                        [--silesia-sample N] [--silesia DIR] [--seed S] [--iters N]
//                        [--bench auto|silesia|mix|english|markup|utf8|transformed|random]
// --bench auto = Silesia concatenation if the corpus is present, else the synthetic mix.

#include "dict_matcher.h"
#include "dm_inputs.h"
#include "dm_reference.h"

#include "dict_hash.h"
#include "rfc7932_tables.h"
#include "vk_context.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace {

using vbr_test::Bytes;
using Clock = std::chrono::steady_clock;

struct Options {
  size_t size = 64ull << 20;
  size_t sample = 100000;
  size_t small = 4096;
  size_t head = 4096;
  size_t silesia_sample = 20000;
  std::string silesia = VBR_SILESIA_DIR;
  uint64_t seed = 1;
  int iters = 5;
  std::string bench = "auto";  // silesia | mix | english | markup | utf8 | transformed | random
};

double secs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

std::string cand_str(const vbr::MatchCandidate& c) {
  if (vbr::dict_cand_len(c) == 0) return "none";
  char buf[96];
  std::snprintf(buf, sizeof(buf), "len=%u tid=%u word=(%u,%u) raw=%08x:%08x", vbr::dict_cand_len(c),
                vbr::dict_cand_transform(c), vbr::dict_cand_word_len(c), vbr::dict_cand_word_idx(c),
                c.length_and_flags, c.distance_or_word);
  return buf;
}

bool same(const vbr::MatchCandidate& a, const vbr::MatchCandidate& b) {
  return a.length_and_flags == b.length_and_flags && a.distance_or_word == b.distance_or_word;
}

// Coverage accumulator.
struct Coverage {
  static constexpr int kClasses = 6;
  static constexpr const char* kNames[kClasses] = {"identity",      "identity+affix",
                                                   "uppercase-first", "uppercase-all",
                                                   "omit-first",    "omit-last"};
  uint64_t positions = 0, hit = 0, hit4 = 0, len_sum = 0;
  uint64_t cls[kClasses] = {};
  std::vector<uint64_t> per_tid = std::vector<uint64_t>(VBR_NUM_TRANSFORMS, 0);

  void add(const std::vector<vbr::MatchCandidate>& out, const vbr::StaticTables& st) {
    for (const auto& c : out) {
      ++positions;
      const uint32_t len = vbr::dict_cand_len(c);
      if (len == 0) continue;
      ++hit;
      hit4 += len >= 4;
      len_sum += len;
      const uint32_t tid = vbr::dict_cand_transform(c);
      ++per_tid[tid];
      const vbr::TransformEntry& e = st.transforms[tid];
      int k = 0;
      if (e.op == 0) k = (e.prefix_len + e.suffix_len) ? 1 : 0;
      else if (e.op == 10) k = 2;
      else if (e.op == 11) k = 3;
      else if (e.op >= 12) k = 4;
      else k = 5;
      ++cls[k];
    }
  }
  void print(const char* indent) const {
    const double p = positions ? double(positions) : 1.0;
    uint32_t distinct = 0;
    for (uint64_t v : per_tid) distinct += v != 0;
    std::printf("%scoverage: %.2f%% positions with a candidate, %.2f%% with out_len >= 4, "
                "mean out_len %.2f, %u/121 transforms hit\n",
                indent, 100.0 * double(hit) / p, 100.0 * double(hit4) / p,
                hit ? double(len_sum) / double(hit) : 0.0, distinct);
    std::printf("%stransform types:", indent);
    for (int k = 0; k < kClasses; ++k) {
      std::printf(" %s=%.2f%%", kNames[k], hit ? 100.0 * double(cls[k]) / double(hit) : 0.0);
    }
    std::printf("\n");
  }
};

struct Tester {
  const vbr::StaticTables& st;
  const vbr::DictHashTables& ht;
  const vbr_test::BruteDict& brute;
  uint64_t total_checked = 0, total_mismatch = 0;

  // Compares GPU candidates at `positions` against brute force; prints a summary line.
  uint64_t check(const std::string& name, const Bytes& data,
                 const std::vector<vbr::MatchCandidate>& gpu, const std::vector<size_t>& positions,
                 bool quiet = false) {
    std::atomic<uint64_t> bad{0};
    std::mutex mu;
    std::vector<std::string> reports;
    vbr_test::parallel_for(positions.size(), [&](size_t k) {
      const size_t i = positions[k];
      const vbr::MatchCandidate want = brute.best(data.data(), data.size(), i);
      if (same(want, gpu[i])) return;
      ++bad;
      std::lock_guard<std::mutex> lock(mu);
      if (reports.size() < 10) {
        const vbr::MatchCandidate model = vbr::dict_match_cpu(st, ht, data.data(), data.size(), i);
        reports.push_back("  MISMATCH " + name + " pos " + std::to_string(i) + ": brute " +
                          cand_str(want) + " | gpu " + cand_str(gpu[i]) + " | cpu-model " +
                          cand_str(model));
      }
    });
    for (const auto& r : reports) std::printf("%s\n", r.c_str());
    total_checked += positions.size();
    total_mismatch += bad;
    if (!quiet || bad != 0) {
      std::printf("[%s] n=%zu checked=%zu mismatched=%llu\n", name.c_str(), data.size(),
                  positions.size(), (unsigned long long)bad.load());
    }
    return bad;
  }
};

// Every reported candidate must reproduce the input (cheap; run on all positions).
uint64_t soundness(const Bytes& data, const std::vector<vbr::MatchCandidate>& out,
                   const vbr::StaticTables& st) {
  std::atomic<uint64_t> bad{0};
  vbr_test::parallel_for(out.size(), [&](size_t i) {
    const vbr::MatchCandidate& c = out[i];
    const uint32_t len = vbr::dict_cand_len(c);
    if (len == 0) {
      if (c.length_and_flags != 0 || c.distance_or_word != 0) ++bad;
      return;
    }
    const uint32_t tid = vbr::dict_cand_transform(c), wl = vbr::dict_cand_word_len(c),
                   wi = vbr::dict_cand_word_idx(c);
    if (!(c.length_and_flags & (1u << 16)) || tid >= VBR_NUM_TRANSFORMS || wl < 4 || wl > 24 ||
        wi >= (1u << st.lut.size_bits_by_length[wl]) || (c.length_and_flags >> 24) != 0) {
      ++bad;
      return;
    }
    uint8_t buf[128];
    const int n = vbr_test::BruteDict::transform(buf, wl, wi, tid);
    if (n != int(len) || i + len > data.size() || std::memcmp(buf, data.data() + i, len) != 0)
      ++bad;
  });
  return bad;
}

std::vector<size_t> all_positions(size_t n) {
  std::vector<size_t> p(n);
  for (size_t i = 0; i < n; ++i) p[i] = i;
  return p;
}

std::vector<size_t> sample_positions(size_t n, size_t head, size_t count, std::mt19937_64& rng) {
  std::vector<size_t> p;
  for (size_t i = 0; i < std::min(n, head); ++i) p.push_back(i);
  if (n > head) {
    for (size_t k = 0; k < count; ++k) p.push_back(head + rng() % (n - head));
    // Always include the tail of the input (end-of-input clamping).
    for (size_t i = n - std::min<size_t>(n - head, 64); i < n; ++i) p.push_back(i);
  }
  std::sort(p.begin(), p.end());
  p.erase(std::unique(p.begin(), p.end()), p.end());
  return p;
}

Bytes read_file(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  return Bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::vector<std::filesystem::path> silesia_files(const std::string& dir) {
  std::vector<std::filesystem::path> v;
  std::error_code ec;
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return v;
  for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    if (e.is_regular_file()) v.push_back(e.path());
  }
  std::sort(v.begin(), v.end());
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (a == "--size") o.size = std::strtoull(next(), nullptr, 0);
    else if (a == "--sample") o.sample = std::strtoull(next(), nullptr, 0);
    else if (a == "--small") o.small = std::strtoull(next(), nullptr, 0);
    else if (a == "--head") o.head = std::strtoull(next(), nullptr, 0);
    else if (a == "--silesia-sample") o.silesia_sample = std::strtoull(next(), nullptr, 0);
    else if (a == "--silesia") o.silesia = next();
    else if (a == "--seed") o.seed = std::strtoull(next(), nullptr, 0);
    else if (a == "--iters") o.iters = std::max(1, std::atoi(next()));
    else if (a == "--bench") o.bench = next();
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 1;
    }
  }
  if (o.size > (size_t(1) << 31)) {
    std::fprintf(stderr, "--size must be <= 2 GiB\n");
    return 1;
  }

  try {
    const vbr::StaticTables st = vbr::build_static_tables();

    auto t0 = Clock::now();
    const vbr_test::BruteDict brute;
    std::printf("brute force: %zu transformed outputs (%.2f s)\n", brute.num_outputs(),
                secs(t0, Clock::now()));

    std::unique_ptr<vbr::Context> ctx;
    try {
      ctx = vbr::Context::create();
    } catch (const std::exception& e) {
      std::printf("dict_match SKIPPED: no usable Vulkan device: %s\n", e.what());
      return 77;
    }
    std::printf("device: %s (subgroup %u, validation %s)\n", ctx->info().name.c_str(),
                ctx->info().subgroup_size, ctx->validation_enabled() ? "on" : "off");

    t0 = Clock::now();
    vbr::DictMatcher matcher(*ctx, st);
    const vbr::DictHashTables& ht = matcher.tables();
    std::printf("tables: %u nodes, %u terminals (max %u/node), %zu slots (load %.2f, max probe %u), "
                "%u prefixes, %.2f MiB device, built in %.2f s, kernel subgroup %u\n",
                ht.num_nodes, ht.num_terms, ht.max_terms_per_node, ht.slots.size(),
                double(ht.num_nodes) / double(ht.slots.size()), ht.meta.max_probe,
                ht.meta.num_prefixes, double(matcher.device_bytes()) / (1 << 20),
                secs(t0, Clock::now()), matcher.subgroup_size());

    Tester tester{st, ht, brute};
    std::mt19937_64 rng(o.seed);

    // --- small inputs: every position ----------------------------------------------------
    std::printf("== small inputs (all positions)\n");
    struct Named {
      std::string name;
      Bytes data;
    };
    std::vector<Named> small;
    small.push_back({"english", vbr_test::gen_english(o.small, rng)});
    small.push_back({"markup", vbr_test::gen_markup(o.small, rng)});
    small.push_back({"utf8", vbr_test::gen_utf8(o.small, rng)});
    small.push_back({"random", vbr_test::gen_random(o.small, rng)});
    small.push_back({"transformed", vbr_test::gen_transformed(o.small * 8, rng)});
    Coverage transformed_cov;
    for (const Named& in : small) {
      const auto gpu = matcher.run(in.data);
      tester.check(in.name, in.data, gpu, all_positions(in.data.size()));
      Coverage c;
      c.add(gpu, st);
      c.print("    ");
      if (in.name == "transformed") transformed_cov = c;
    }

    // Tiny inputs: end-of-input clamping at every length 0..80.
    {
      const Bytes src = vbr_test::gen_transformed(1 << 16, rng);
      const Bytes src2 = vbr_test::gen_markup(1 << 16, rng);
      uint64_t bad = 0, cnt = 0;
      for (size_t len = 0; len <= 80; ++len) {
        for (const Bytes* s : {&src, &src2}) {
          for (int rep = 0; rep < 3; ++rep) {
            const size_t off = rng() % (s->size() - len);
            const Bytes d(s->begin() + off, s->begin() + off + len);
            const auto gpu = matcher.run(d);
            bad += tester.check("tiny", d, gpu, all_positions(len), true);
            ++cnt;
          }
        }
      }
      std::printf("[tiny] %llu inputs of length 0..80 mismatched=%llu\n", (unsigned long long)cnt,
                  (unsigned long long)bad);
    }

    // --- Silesia -------------------------------------------------------------------------
    const auto files = silesia_files(o.silesia);
    if (files.empty()) {
      std::printf("== silesia: not found at '%s' (skipped)\n", o.silesia.c_str());
    } else {
      std::printf("== silesia (%s): first %zu positions + %zu random per file\n",
                  o.silesia.c_str(), o.head, o.silesia_sample);
      for (const auto& f : files) {
        const Bytes data = read_file(f);
        if (data.empty() || data.size() > (size_t(1) << 31)) continue;
        const auto gpu = matcher.run(data);
        tester.check("silesia/" + f.filename().string(), data, gpu,
                     sample_positions(data.size(), o.head, o.silesia_sample, rng));
        const uint64_t unsound = soundness(data, gpu, st);
        if (unsound != 0) {
          std::printf("  UNSOUND candidates: %llu\n", (unsigned long long)unsound);
          tester.total_mismatch += unsound;
        }
      }
    }

    // --- benchmark ------------------------------------------------------------------------
    if (o.size > 0) {
      std::string kind = o.bench;
      if (kind == "auto") kind = files.empty() ? "mix" : "silesia";
      if (kind == "silesia" && files.empty()) kind = "mix";
      std::printf("== benchmark input: %zu bytes (%s)\n", o.size, kind.c_str());
      Bytes big;
      big.reserve(o.size);
      if (kind == "silesia") {
        for (size_t k = 0; big.size() < o.size; ++k) {
          const Bytes d = read_file(files[k % files.size()]);
          big.insert(big.end(), d.begin(), d.begin() + std::min(d.size(), o.size - big.size()));
        }
      } else {
        while (big.size() < o.size) {
          const size_t chunk = std::min<size_t>(1 << 20, o.size - big.size());
          const size_t which = kind == "english"       ? 0
                               : kind == "markup"      ? 1
                               : kind == "utf8"        ? 2
                               : kind == "transformed" ? 3
                               : kind == "random"      ? 4
                                                       : big.size() / (1 << 20) % 4;  // mix
          Bytes d;
          switch (which) {
            case 0: d = vbr_test::gen_english(chunk, rng); break;
            case 1: d = vbr_test::gen_markup(chunk, rng); break;
            case 2: d = vbr_test::gen_utf8(chunk, rng); break;
            case 3: d = vbr_test::gen_transformed(chunk, rng); break;
            default: d = vbr_test::gen_random(chunk, rng); break;
          }
          big.insert(big.end(), d.begin(), d.end());
        }
      }
      const uint32_t n = uint32_t(big.size());
      vbr::Buffer in = ctx->create_device_buffer(n);
      vbr::Buffer ob = ctx->create_device_buffer(VkDeviceSize(n) * sizeof(vbr::MatchCandidate));
      ctx->upload(in, big.data(), n);
      double best = 1e30;
      for (int it = 0; it < o.iters; ++it) {
        const auto a = Clock::now();
        ctx->submit_and_wait([&](VkCommandBuffer cmd) {
          matcher.record(cmd, in.address, n, ob.address);
          vbr::Context::cmd_barrier(cmd);
        });
        best = std::min(best, secs(a, Clock::now()));
      }
      std::vector<vbr::MatchCandidate> gpu(n);
      ctx->download(ob, gpu.data(), VkDeviceSize(n) * sizeof(vbr::MatchCandidate));
      ctx->destroy_buffer(in);
      ctx->destroy_buffer(ob);
      std::printf("throughput: %.1f Mpositions/s (%.2f ms for %u positions, best of %d, "
                  "submit+wait wall time)\n",
                  double(n) / best / 1e6, best * 1e3, n, o.iters);
      const uint64_t unsound = soundness(big, gpu, st);
      std::printf("[benchmark] soundness: %u candidates checked, unsound=%llu\n", n,
                  (unsigned long long)unsound);
      tester.total_mismatch += unsound;
      tester.check("benchmark", big, gpu, sample_positions(n, 0, o.sample, rng));
      Coverage c;
      c.add(gpu, st);
      c.print("    ");
    }

    std::printf("== transformed-corpus per-transform hits: ");
    uint32_t zero = 0;
    for (uint32_t t = 0; t < VBR_NUM_TRANSFORMS; ++t) zero += transformed_cov.per_tid[t] == 0;
    std::printf("%u/121 transforms chosen as best at least once\n", 121 - zero);

    const uint32_t verr = ctx->validation_error_count();
    std::printf("positions checked against brute force: %llu\n",
                (unsigned long long)tester.total_checked);
    std::printf("mismatched: %llu\n", (unsigned long long)tester.total_mismatch);
    std::printf("validation errors: %u\n", verr);
    if (tester.total_mismatch != 0 || verr != 0) {
      std::printf("dict_match FAILED\n");
      return 1;
    }
    std::printf("dict_match OK\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "dict_match FAILED: %s\n", e.what());
    return 1;
  }
}
