// Milestone 2 gate: Tier-2 decoder (Pass 1 parse_tokens.comp + Pass 2 vbr::Materializer)
// vs the M1 batch decoder (parse_subgroup.comp), the CPU reference decoder and the original bytes.
//
//   1. valid:     official libbrotli vectors + corpus::random_cases(seed, --count) + Silesia file
//                 prefixes (--silesia-mib, default 1) at q1 / q5 / q9 / q11 (lgwin 22).
//                 Tier-2 output == M1 output == original; DecodeResult == M1 == refdec.
//   2. corrupt:   bit flips / truncations / trailing garbage / too small out_capacity; Tier-2
//                 DecodeResult + output prefix == M1 == refdec.
//   3. adversarial: deep copy chains (repeated text segments with a unique marker: copy k reads
//                 copy k-1, chain depth > 1,000, measured from the Tier-2 tokens) and dist 1..15
//                 overlapping RLE copies (incl. > 65535-byte runs, split tokens), q1 / q5 / q9 / q11.
//   4. long streams (resumable dispatches): bb.binast (12 MiB) at q0 / q1 and (--concat-mib,
//                 default 64, 0 = skip) a Silesia concatenation at q1, decoded to completion by
//                 BOTH decoders with the default per-dispatch budget; prints the dispatch count and
//                 the longest submission.
//   5. throughput: one big stream (dickens prefix, --big-mib, default 8) at q5 / q9 / q11:
//                 Pass 1 MB/s (GPU timestamps, one subgroup) vs M1 MB/s, Pass 2 GB/s (exact token
//                 count, median of 5) and Pass 2 inside the pipeline (with region padding).
//   6. crafted (tests/decode/crafted.h; security audit): maximal IMTF context maps at several
//                 NTREES / RLEMAX settings, the most expensive meta-block header and a long copy
//                 chain (one Tier-2 chase of copies / 2 steps). Tier-2 == M1 == refdec == libbrotli;
//                 each stream also alone (default budget, then budget 61 for small streams) with
//                 its longest single submission. --crafted-only (only this suite),
//                 --crafted-types T (default 256), --crafted-chase N (default 1048576, 0 = none),
//                 --crafted-filter S.
// Suites 1-3 run for the device default subgroup size; the official vectors + corrupt suite also
// for 32 and 64 when supported (--sg-all: everything). Passing also requires 0 validation errors.
// Diagnostics: --skip-valid (skip the official+random batch), --each (decode every valid /
// Silesia / adversarial stream on its own and print its dispatches and timings), environment
// VBR_T2_TRACE=1 (print which decoder runs which suite, to localise a GPU fault).
// Exit 77 = no usable Vulkan device.

#include "batch_decoder.h"
#include "brotli_oracle.h"
#include "brotli_refdec.h"
#include "corpus.h"
#include "crafted.h"
#include "gpu_tables.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "tier2_decoder.h"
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
    case VBR_DEC_IN_PROGRESS: return "IN_PROGRESS";
    case VBR_DEC_ERR_NOT_RUN: return "NOT_RUN";
    default: return "?";
  }
}

struct Item {
  std::string name;
  std::vector<uint8_t> compressed;
  uint32_t cap = 0;
  std::vector<uint8_t> original;  // expected output if valid
  bool valid = false;
  vbr::DecodeResult ref{};
  std::vector<uint8_t> ref_out;
  bool has_ref = false;
};

void run_refdec(Item& it) {
  std::vector<uint32_t> words((it.compressed.size() + 3) / 4 + 2, 0u);
  if (!it.compressed.empty()) std::memcpy(words.data(), it.compressed.data(), it.compressed.size());
  std::vector<uint32_t> scratch(VBR_DEC_SCRATCH_BYTES / 4);
  std::vector<uint8_t> out(std::max<uint32_t>(it.cap, 1));
  it.ref = vbr::refdec::decode(words.data(), static_cast<uint32_t>(it.compressed.size()),
                               out.data(), it.cap, scratch.data(), vbr::refdec::default_tables());
  out.resize(it.ref.out_size);
  it.ref_out = std::move(out);
  it.has_ref = true;
}

Item make_item(std::string name, std::vector<uint8_t> data, int quality, int lgwin,
               bool refdec = true) {
  Item it;
  it.name = std::move(name);
  vbr::oracle::EncodeParams p;
  p.quality = quality;
  p.lgwin = lgwin;
  it.compressed = vbr::oracle::compress(data, p);
  it.original = std::move(data);
  it.cap = static_cast<uint32_t>(it.original.size());
  it.valid = true;
  if (refdec) run_refdec(it);
  return it;
}

bool same(const vbr::DecodeResult& a, const vbr::DecodeResult& b) {
  return a.status == b.status && a.out_size == b.out_size && a.in_consumed == b.in_consumed &&
         a.detail == b.detail;
}

std::string fmt_result(const vbr::DecodeResult& r) {
  char b[128];
  std::snprintf(b, sizeof b, "{%s, out %u, in %u, detail %u}", status_name(r.status), r.out_size,
                r.in_consumed, r.detail);
  return b;
}

// Tier-2 vs M1 (vs refdec, vs original). Returns "" if all agree.
std::string check(const Item& it, const vbr::Tier2Output& t2, const vbr::BatchOutput& m1) {
  if (!same(t2.result, m1.result)) {
    return "result: tier2 " + fmt_result(t2.result) + " m1 " + fmt_result(m1.result);
  }
  if (it.has_ref && !same(t2.result, it.ref)) {
    return "result: tier2 " + fmt_result(t2.result) + " refdec " + fmt_result(it.ref);
  }
  if (t2.bytes != m1.bytes) {
    size_t k = 0;
    while (k < t2.bytes.size() && k < m1.bytes.size() && t2.bytes[k] == m1.bytes[k]) ++k;
    std::string who;
    if (it.has_ref) {
      who = std::string(" (tier2 ") + (t2.bytes == it.ref_out ? "==" : "!=") + " refdec, m1 " +
            (m1.bytes == it.ref_out ? "==" : "!=") + " refdec)";
    }
    return "bytes differ from M1 at " + std::to_string(k) + " of " +
           std::to_string(t2.bytes.size()) + who;
  }
  if (it.has_ref && t2.bytes != it.ref_out) return "bytes differ from refdec";
  if (it.valid) {
    if (t2.result.status != VBR_DEC_OK) return "valid stream not decoded";
    if (t2.bytes != it.original) return "output differs from the original";
  }
  return {};
}

struct Totals {
  int errors = 0;
};

// Decodes `items` with both decoders (one call each) and compares every stream.
void run_suite(vbr::Tier2Decoder& t2, vbr::BatchDecoder& m1, const std::vector<Item>& items,
               const char* label, Totals& tot, bool print_hist = false) {
  std::vector<vbr::BatchInput> in(items.size());
  for (size_t i = 0; i < items.size(); ++i) in[i] = {items[i].compressed, items[i].cap};
  vbr::Tier2Stats ts;
  vbr::BatchStats ms;
  if (std::getenv("VBR_T2_TRACE")) std::fprintf(stderr, "[%s] tier2 decode...\n", label);
  std::vector<vbr::Tier2Output> a = t2.decode(in, &ts);
  if (std::getenv("VBR_T2_TRACE")) std::fprintf(stderr, "[%s] m1 decode...\n", label);
  std::vector<vbr::BatchOutput> b = m1.decode(in, &ms);
  int bad = 0;
  uint64_t chases = 0, steps = 0, max_steps = 0;
  uint64_t hist[8] = {0};
  for (size_t i = 0; i < items.size(); ++i) {
    const std::string e = check(items[i], a[i], b[i]);
    hist[std::min<uint32_t>(a[i].result.status, 7u)]++;
    chases += a[i].chases;
    steps += a[i].chase_steps;
    max_steps = std::max<uint64_t>(max_steps, a[i].max_chase_steps);
    if (!e.empty()) {
      if (++bad <= 10) {
        std::fprintf(stderr, "MISMATCH %s [%s] (in %zu B, cap %u): %s\n", label,
                     items[i].name.c_str(), items[i].compressed.size(), items[i].cap, e.c_str());
      }
    }
  }
  tot.errors += bad;
  std::printf("  %-12s %5zu streams, %d mismatches; out %.2f MiB; tier2: %u batch(es), %u pass-1 "
              "dispatch(es), %u submission(s), max %.1f ms, wall %.1f ms (pass1 %.1f, pass2 %.1f "
              "GPU ms); m1: %u dispatch(es), wall %.1f ms; chases %llu (steps %llu, max %llu)\n",
              label, items.size(), bad, ts.out_bytes / 1048576.0, ts.batches, ts.dispatches,
              ts.submissions, ts.max_dispatch_ms, ts.wall_ms, ts.pass1_ms, ts.pass2_ms,
              ms.dispatches, ms.gpu_ms, (unsigned long long)chases, (unsigned long long)steps,
              (unsigned long long)max_steps);
  if (print_hist) {
    std::printf("    statuses: OK=%llu FORMAT=%llu TRUNCATED=%llu OUTPUT_OVERFLOW=%llu SCRATCH=%llu "
                "TRAILING_DATA=%llu other=%llu\n",
                (unsigned long long)hist[0], (unsigned long long)hist[1],
                (unsigned long long)hist[2], (unsigned long long)hist[3],
                (unsigned long long)hist[4], (unsigned long long)hist[5],
                (unsigned long long)(hist[6] + hist[7]));
  }
}

// ---- adversarial inputs ---------------------------------------------------------------------
const char* kWords[] = {"the",   "of",     "and",   "to",     "in",    "is",    "that", "for",
                        "with",  "as",     "was",   "on",     "by",    "be",    "this", "which",
                        "from",  "or",     "have",  "an",     "they",  "not",   "are",  "were",
                        "their", "brotli", "token", "stream", "chain", "depth", "copy", "window"};

std::string text(Rng& r, size_t n) {
  std::string s;
  while (s.size() < n) {
    s += kWords[r.below(32)];
    s += r.below(9) == 0 ? ". " : " ";
  }
  s.resize(n);
  return s;
}

std::vector<uint8_t> bytes_of(const std::string& s) { return {s.begin(), s.end()}; }

// Copy k of the base segment reads copy k-1 (the most recent occurrence): chain depth ~ segments.
std::vector<uint8_t> deep_chain(uint64_t seed, size_t segments, size_t seglen) {
  Rng r{seed};
  const std::string base = text(r, seglen);
  std::string s;
  for (size_t k = 0; k < segments; ++k) {
    char mark[16];
    std::snprintf(mark, sizeof mark, "<%zu>", k);
    s += mark;
    s += base;
  }
  return bytes_of(s);
}

// Like deep_chain, but every segment is the previous one with one word replaced (chains through
// the middle of earlier copies at varying offsets).
std::vector<uint8_t> drifting_chain(uint64_t seed, size_t segments, size_t seglen) {
  Rng r{seed};
  std::string seg = text(r, seglen);
  std::string s;
  for (size_t k = 0; k < segments; ++k) {
    const size_t at = r.below(seglen - 8);
    const char* w = kWords[r.below(32)];
    for (size_t j = 0; w[j] != 0 && at + j < seg.size(); ++j) seg[at + j] = w[j];
    s += seg;
  }
  return bytes_of(s);
}

// Period-p runs (RLE copies with dist p) between text, plus one long run (> 65535 bytes).
std::vector<uint8_t> rle_mix(uint64_t seed, uint32_t p, size_t long_run) {
  Rng r{seed};
  std::vector<uint8_t> out;
  for (int rep = 0; rep < 40; ++rep) {
    const std::string t = text(r, 200 + r.below(300));
    out.insert(out.end(), t.begin(), t.end());
    std::vector<uint8_t> pat(p);
    for (auto& c : pat) c = static_cast<uint8_t>(r.below(256));
    const size_t len = rep == 7 ? long_run : 50 + r.below(3000);
    for (size_t k = 0; k < len; ++k) out.push_back(pat[k % p]);
  }
  return out;
}

// Max copy-chain depth of a token stream: number of copy tokens a byte's value passes through
// before it reaches a literal / dictionary byte. An overlapping (RLE) copy byte is folded to its
// source before the copy (cs - d + kc % d), so a long RLE run counts as ONE hop, not one per
// period; the depth therefore measures chains of distinct copies (what pointer jumping resolves).
uint32_t chain_depth(const std::vector<vbr::BrotliToken>& toks, uint32_t out_size) {
  std::vector<uint32_t> depth(out_size, 0);
  uint32_t mx = 0;
  for (const vbr::BrotliToken& t : toks) {
    const uint32_t cs = t.out_offset + t.lit_len;
    if ((t.dist_or_dict & 0x80000000u) != 0) continue;
    const uint32_t d = t.dist_or_dict;
    for (uint32_t k = 0; k < t.copy_len && cs + k < out_size; ++k) {
      const uint32_t q = cs + k;
      if (d == 0 || d > cs) continue;
      const uint32_t src = cs - d + k % d;
      depth[q] = depth[src] + 1;
      mx = std::max(mx, depth[q]);
    }
  }
  return mx;
}

std::vector<uint8_t> load_prefix(const std::string& path, size_t max_bytes) {
  std::vector<uint8_t> d = vbr::oracle::read_file(path);
  if (d.size() > max_bytes) d.resize(max_bytes);
  return d;
}

const char* kSilesia[] = {"dickens", "mozilla", "mr", "nci", "ooffice", "osdb",
                          "reymont", "samba", "sao", "webster", "x-ray", "xml"};

int run(vbr::Context& ctx, int argc, char** argv) {
  size_t count = 1000, corrupt = 400, silesia_mib = 1, big_mib = 8, concat_mib = 64;
  uint64_t seed = 1;
  bool sg_all = false, skip_valid = false, each = false, crafted_only = false;
  uint32_t crafted_types = 256, crafted_chase = 1u << 20;
  std::string crafted_filter;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--count" && i + 1 < argc) count = std::stoull(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    else if (a == "--corrupt" && i + 1 < argc) corrupt = std::stoull(argv[++i]);
    else if (a == "--silesia-mib" && i + 1 < argc) silesia_mib = std::stoull(argv[++i]);
    else if (a == "--big-mib" && i + 1 < argc) big_mib = std::stoull(argv[++i]);
    else if (a == "--concat-mib" && i + 1 < argc) concat_mib = std::stoull(argv[++i]);
    else if (a == "--sg-all") sg_all = true;
    else if (a == "--skip-valid") skip_valid = true;  // diagnostics: skip the random/official batch
    else if (a == "--each") each = true;              // diagnostics: one stream per decode call
    else if (a == "--crafted-only") crafted_only = true;
    else if (a == "--crafted-types" && i + 1 < argc) crafted_types = std::stoul(argv[++i]);
    else if (a == "--crafted-chase" && i + 1 < argc) crafted_chase = std::stoul(argv[++i]);
    else if (a == "--crafted-filter" && i + 1 < argc) crafted_filter = argv[++i];
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  const vbr::DeviceInfo& info = ctx.info();
  std::printf("device: %s (subgroup %u, min %u, max %u), validation %s\n", info.name.c_str(),
              info.subgroup_size, info.min_subgroup_size, info.max_subgroup_size,
              ctx.validation_enabled() ? "enabled" : "disabled");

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

  Totals tot;
  if (crafted_only) {
    count = corrupt = silesia_mib = big_mib = concat_mib = 0;
    skip_valid = true;
  }
  // ---- corpora ---------------------------------------------------------------------------------
  auto t0 = Clock::now();
  std::vector<vbr::corpus::Case> cases;
  if (!crafted_only) cases = vbr::corpus::testdata_cases(VBR_BROTLI_TESTDATA_DIR);
  const size_t n_official = cases.size();
  if (count != 0) {
    for (auto& c : vbr::corpus::random_cases(seed, count)) cases.push_back(std::move(c));
  }
  std::vector<Item> official, valid;
  {
    std::vector<Item> all(cases.size());
    parallel_for(cases.size(), [&](size_t i) {
      Item& it = all[i];
      it.name = cases[i].name;
      it.compressed = cases[i].compressed;
      it.original = cases[i].original;
      it.cap = static_cast<uint32_t>(it.original.size());
      it.valid = true;
      run_refdec(it);
    });
    official.assign(all.begin(), all.begin() + static_cast<ptrdiff_t>(n_official));
    valid = std::move(all);
  }
  // Silesia prefixes at q1 / q5 / q9 / q11.
  std::vector<Item> silesia;
  if (silesia_mib != 0) {
    struct Job { std::string f; int q; };
    std::vector<Job> jobs;
    for (const char* f : kSilesia) {
      if (!std::filesystem::exists(std::string(VBR_SILESIA_DIR) + "/" + f)) continue;
      for (int q : {1, 5, 9, 11}) jobs.push_back({f, q});
    }
    silesia.resize(jobs.size());
    parallel_for(jobs.size(), [&](size_t i) {
      const std::string p = std::string(VBR_SILESIA_DIR) + "/" + jobs[i].f;
      silesia[i] = make_item(jobs[i].f + "/q" + std::to_string(jobs[i].q),
                             load_prefix(p, silesia_mib << 20), jobs[i].q, 22);
    });
  }
  std::printf("corpus: %zu official + %zu random + %zu silesia (%zu MiB prefixes) in %.1f s\n",
              n_official, cases.size() - n_official, silesia.size(), silesia_mib, secs_since(t0));

  // Corruption suite (as in test_gpu_decode).
  std::vector<Item> bad;
  {
    Rng rng{seed * 0x1234567ull + 99};
    std::vector<size_t> bases;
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
    parallel_for(bad.size(), [&](size_t i) { run_refdec(bad[i]); });
  }

  // Adversarial streams.
  t0 = Clock::now();
  std::vector<Item> adv;
  if (!crafted_only) {
    struct Gen { std::string name; std::vector<uint8_t> data; };
    std::vector<Gen> gens;
    gens.push_back({"deepchain-2500x120", deep_chain(seed + 11, 2500, 120)});
    gens.push_back({"deepchain-1500x900", deep_chain(seed + 12, 1500, 900)});
    gens.push_back({"drift-3000x300", drifting_chain(seed + 13, 3000, 300)});
    for (uint32_t p = 1; p <= 15; ++p) {
      gens.push_back({"rle-dist" + std::to_string(p), rle_mix(seed + 100 + p, p, 200000)});
    }
    struct Job { size_t g; int q; };
    std::vector<Job> jobs;
    for (size_t g = 0; g < gens.size(); ++g) {
      for (int q : {1, 5, 9, 11}) jobs.push_back({g, q});
    }
    adv.resize(jobs.size());
    parallel_for(jobs.size(), [&](size_t i) {
      const Gen& g = gens[jobs[i].g];
      adv[i] = make_item(g.name + "/q" + std::to_string(jobs[i].q), g.data, jobs[i].q, 22);
    });
  }
  std::printf("adversarial: %zu streams prepared in %.1f s\n", adv.size(), secs_since(t0));

  // Crafted streams (suite 6).
  t0 = Clock::now();
  std::vector<Item> crafted;
  for (auto& c : vbr::crafted::standard_set(crafted_types, crafted_chase)) {
    if (!crafted_filter.empty() && c.name.find(crafted_filter) == std::string::npos) continue;
    Item it;
    it.name = c.name;
    it.compressed = std::move(c.compressed);
    it.original = std::move(c.expected);
    it.cap = static_cast<uint32_t>(it.original.size());
    it.valid = true;
    crafted.push_back(std::move(it));
  }
  parallel_for(crafted.size(), [&](size_t i) { run_refdec(crafted[i]); });
  std::printf("crafted: %zu streams (types <= %u, chase copies %u) prepared in %.1f s\n",
              crafted.size(), crafted_types, crafted_chase, secs_since(t0));

  for (const uint32_t sg : {0u, 32u, 64u}) {
    if (sg != 0 && (sg < info.min_subgroup_size || sg > info.max_subgroup_size)) {
      std::printf("--- subgroup size %u: SKIPPED\n", sg);
      continue;
    }
    std::printf("--- subgroup size %u%s ---\n", sg, sg == 0 ? " (device default)" : "");
    vbr::Tier2Decoder::Options o;
    o.subgroup_size = sg;
    vbr::Tier2Decoder t2(ctx, tables, o);
    vbr::BatchDecoder m1(ctx, tables, vbr::shader_path("parse_subgroup.spv"), sg);
    const bool full = sg == 0 || sg_all;
    if (each) {
      for (const std::vector<Item>* v : {&valid, &silesia, &adv}) {
        for (const Item& it : *v) {
          std::printf("    each [%s] %zu B ...", it.name.c_str(), it.original.size());
          std::fflush(stdout);
          std::vector<vbr::BatchInput> in{{it.compressed, it.cap}};
          vbr::Tier2Stats ts;
          std::vector<vbr::Tier2Output> o = t2.decode(in, &ts);
          std::printf(" %s, %u dispatches, max %.1f ms, pass1 %.1f ms, pass2 %.2f ms, chases %u "
                      "steps %u max %u\n",
                      o[0].bytes == it.original ? "ok" : "MISMATCH", ts.dispatches,
                      ts.max_dispatch_ms, ts.pass1_ms, ts.pass2_ms, o[0].chases,
                      o[0].chase_steps, o[0].max_chase_steps);
          if (o[0].bytes != it.original) ++tot.errors;
        }
      }
    }
    if (full) {
      if (!skip_valid) run_suite(t2, m1, valid, "valid", tot);
      if (!silesia.empty()) run_suite(t2, m1, silesia, "silesia", tot);
      if (!adv.empty()) run_suite(t2, m1, adv, "adversarial", tot);
    } else if (!official.empty()) {
      run_suite(t2, m1, official, "official", tot);
    }
    if (!crafted.empty()) {
      // Suite 6: one batch, then every stream alone (default budget; budget 61 for small streams,
      // which suspends at every resumable point), with the longest single submission.
      run_suite(t2, m1, crafted, "crafted", tot);
      vbr::Tier2Decoder::Options ot = o;
      ot.budget = 61;
      vbr::Tier2Decoder t2tiny(ctx, tables, ot);
      vbr::BatchDecoder m1tiny(ctx, tables, vbr::shader_path("parse_subgroup.spv"), sg, 0, 61);
      double worst_t2 = 0.0, worst_m1 = 0.0;
      for (const Item& it : crafted) {
        for (int b = 0; b < 2; ++b) {
          if (b == 1 && it.original.size() > (256u << 10)) continue;
          std::vector<vbr::BatchInput> in{{it.compressed, it.cap}};
          vbr::Tier2Stats ts;
          vbr::BatchStats ms;
          std::vector<vbr::Tier2Output> a = (b == 0 ? t2 : t2tiny).decode(in, &ts);
          std::vector<vbr::BatchOutput> bo = (b == 0 ? m1 : m1tiny).decode(in, &ms);
          const std::string e = check(it, a[0], bo[0]);
          if (!e.empty()) {
            ++tot.errors;
            std::fprintf(stderr, "MISMATCH crafted%s [%s]: %s\n", b ? "-tiny" : "",
                         it.name.c_str(), e.c_str());
          }
          std::printf("    crafted %-28s %s %8zu B -> %9zu B: %s; tier2 %5u dispatches, longest "
                      "%8.2f ms, chases %u (steps %u, max %u); m1 %5u dispatches, longest %8.2f ms\n",
                      it.name.c_str(), b ? "budget 61 " : "budget def", it.compressed.size(),
                      it.original.size(), e.empty() ? "ok" : e.c_str(), ts.dispatches,
                      ts.max_dispatch_ms, a[0].chases, a[0].chase_steps, a[0].max_chase_steps,
                      ms.dispatches, ms.max_dispatch_ms);
          if (b == 0) {
            worst_t2 = std::max(worst_t2, ts.max_dispatch_ms);
            worst_m1 = std::max(worst_m1, ms.max_dispatch_ms);
          }
        }
      }
      std::printf("    crafted: longest single submission tier2 %.2f ms, m1 %.2f ms\n", worst_t2,
                  worst_m1);
    }
    if (!bad.empty()) run_suite(t2, m1, bad, "corrupt", tot, true);
  }

  // ---- adversarial details (one stream per decode: tokens downloadable) -------------------------
  if (!adv.empty()) {
    std::printf("--- adversarial chain depths (Tier-2 tokens) ---\n");
    vbr::Tier2Decoder t2(ctx, tables);
    uint32_t best_depth = 0;
    for (const Item& it : adv) {
      if (it.name.rfind("deepchain", 0) != 0 && it.name.rfind("drift", 0) != 0 &&
          it.name.rfind("rle-dist1/", 0) != 0 && it.name.rfind("rle-dist15/", 0) != 0) {
        continue;
      }
      std::vector<vbr::BatchInput> in{{it.compressed, it.cap}};
      std::vector<vbr::Tier2Output> o = t2.decode(in);
      if (o[0].bytes != it.original) {
        ++tot.errors;
        std::fprintf(stderr, "MISMATCH adversarial-single [%s]\n", it.name.c_str());
      }
      std::vector<vbr::BrotliToken> toks = t2.last_tokens(o[0].tokens);
      const uint32_t depth = chain_depth(toks, o[0].result.out_size);
      size_t split = 0;
      for (const auto& t : toks) split += (t.copy_len == 65535 && !(t.dist_or_dict >> 31)) ? 1 : 0;
      best_depth = std::max(best_depth, depth);
      std::printf("  %-24s %8u B, %7u tokens (%zu full 65535-byte copy pieces), copy-chain depth %5u, "
                  "chases %u (steps %u, max %u)\n",
                  it.name.c_str(), o[0].result.out_size, o[0].tokens, split, depth, o[0].chases,
                  o[0].chase_steps, o[0].max_chase_steps);
    }
    std::printf("  max copy-chain depth %u (gate: > 1000)\n", best_depth);
    if (best_depth <= 1000) {
      ++tot.errors;
      std::fprintf(stderr, "FAIL: no adversarial stream reached chain depth > 1000\n");
    }
  }

  // ---- long streams: resumable dispatches -------------------------------------------------------
  {
    std::printf("--- long streams (default budget %u units / worker / dispatch) ---\n",
                vbr::BatchDecoder::kDefaultBudget);
    std::vector<std::pair<std::string, std::vector<uint8_t>>> longs;
    const std::string bb = std::string(VBR_BROTLI_TESTDATA_DIR) + "/bb.binast";
    if (!crafted_only && std::filesystem::exists(bb)) {
      std::vector<uint8_t> d = vbr::oracle::read_file(bb);
      longs.push_back({"bb.binast/q0", d});
      longs.push_back({"bb.binast/q1", d});
    }
    if (concat_mib != 0) {
      std::vector<uint8_t> cat;
      for (const char* f : kSilesia) {
        const std::string p = std::string(VBR_SILESIA_DIR) + "/" + f;
        if (!std::filesystem::exists(p)) continue;
        std::vector<uint8_t> d = vbr::oracle::read_file(p);
        cat.insert(cat.end(), d.begin(), d.end());
        if (cat.size() >= (concat_mib << 20)) break;
      }
      if (cat.size() > (concat_mib << 20)) cat.resize(concat_mib << 20);
      if (!cat.empty()) longs.push_back({"silesia-concat/q1", cat});
    }
    vbr::Tier2Decoder t2(ctx, tables);
    vbr::BatchDecoder m1(ctx, tables);
    for (auto& [name, data] : longs) {
      const int q = name.back() - '0';
      Item it = make_item(name, data, q, 24, /*refdec=*/false);
      std::vector<vbr::BatchInput> in{{it.compressed, it.cap}};
      vbr::Tier2Stats ts;
      vbr::BatchStats ms;
      std::vector<vbr::Tier2Output> a = t2.decode(in, &ts);
      std::vector<vbr::BatchOutput> b = m1.decode(in, &ms);
      const std::string e = check(it, a[0], b[0]);
      if (!e.empty()) {
        ++tot.errors;
        std::fprintf(stderr, "MISMATCH long [%s]: %s\n", name.c_str(), e.c_str());
      }
      std::printf("  %-18s %7.2f MiB (%6.2f MiB compressed): %s\n"
                  "    m1:    %3u dispatches, longest %6.1f ms, total %8.1f ms -> %6.2f MB/s\n"
                  "    tier2: %3u pass-1 dispatches, longest submission %6.1f ms, pass1 %8.1f ms "
                  "(%6.2f MB/s), pass2 %6.2f ms, wall %8.1f ms\n",
                  name.c_str(), it.original.size() / 1048576.0, it.compressed.size() / 1048576.0,
                  e.empty() ? "identical (tier2 == m1 == original)" : e.c_str(), ms.dispatches,
                  ms.max_dispatch_ms, ms.gpu_ms, it.original.size() / (ms.gpu_ms * 1e3),
                  ts.dispatches, ts.max_dispatch_ms, ts.pass1_ms,
                  it.original.size() / (ts.pass1_ms * 1e3), ts.pass2_ms, ts.wall_ms);
    }
  }

  // ---- throughput -------------------------------------------------------------------------------
  if (big_mib != 0) {
    std::string big;
    for (const char* f : {"dickens", "webster", "xml"}) {
      const std::string p = std::string(VBR_SILESIA_DIR) + "/" + f;
      if (std::filesystem::exists(p)) {
        big = p;
        break;
      }
    }
    if (!big.empty()) {
      std::printf("--- throughput: one stream, %s prefix %zu MiB, lgwin 22 ---\n",
                  std::filesystem::path(big).filename().c_str(), big_mib);
      std::vector<uint8_t> data = load_prefix(big, big_mib << 20);
      std::vector<Item> bigs(3);
      const int qs[3] = {5, 9, 11};
      parallel_for(3, [&](size_t i) {
        bigs[i] = make_item("big/q" + std::to_string(qs[i]), data, qs[i], 22, false);
      });
      vbr::Tier2Decoder t2(ctx, tables);
      vbr::BatchDecoder m1(ctx, tables);
      for (const Item& it : bigs) {
        std::vector<vbr::BatchInput> in{{it.compressed, it.cap}};
        vbr::Tier2Stats ts;
        vbr::BatchStats ms;
        std::vector<vbr::Tier2Output> a = t2.decode(in, &ts);
        uint64_t p2_bytes = 0;
        const double p2 = t2.bench_pass2(5, &p2_bytes);
        std::vector<vbr::BatchOutput> b = m1.decode(in, &ms);
        const std::string e = check(it, a[0], b[0]);
        if (!e.empty()) {
          ++tot.errors;
          std::fprintf(stderr, "MISMATCH big [%s]: %s\n", it.name.c_str(), e.c_str());
        }
        const double mb = it.original.size() / 1e6;
        std::printf("  %-8s %.2f MiB, %u tokens, %u chases (steps %u, max %u):\n"
                    "    M1 (one subgroup):      %8.1f ms (%u dispatches) -> %6.2f MB/s\n"
                    "    Pass 1 (one subgroup):  %8.1f ms (%u dispatches) -> %6.2f MB/s\n"
                    "    Pass 2 (exact tokens):  %8.3f ms -> %6.2f GB/s effective (%.2f MiB)\n"
                    "    Pass 2 in pipeline:     %8.3f ms -> %6.2f GB/s (%llu token slots incl. "
                    "padding)\n",
                    it.name.c_str(), it.original.size() / 1048576.0, a[0].tokens, a[0].chases,
                    a[0].chase_steps, a[0].max_chase_steps, ms.gpu_ms, ms.dispatches,
                    mb / (ms.gpu_ms * 1e-3), ts.pass1_ms, ts.dispatches, mb / (ts.pass1_ms * 1e-3),
                    p2, p2_bytes / (p2 * 1e6), p2_bytes / 1048576.0, ts.pass2_ms,
                    it.original.size() / (ts.pass2_ms * 1e6),
                    (unsigned long long)ts.token_slots);
      }
    }
  }

  ctx.destroy_buffer(lut_buf);
  vbr::destroy(ctx, gst);
  std::printf("verification errors: %d\n", tot.errors);
  return tot.errors == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("tier2 SKIPPED: no usable Vulkan device: %s\n", e.what());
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
  if (status == 0) std::printf("tier2: PASS\n");
  return status;
}
