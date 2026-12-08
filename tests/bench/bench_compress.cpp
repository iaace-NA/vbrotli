// bench_compress — the project's headline compression table: vbrotli GPU Brotli (vbr::Compressor)
// vs. libbrotli (CPU) at qualities 9 / 10 / 11 over the Silesia corpus and a web corpus.
//
// Per (corpus, file, quality):
//   - libbrotli compressed size and single-thread compression time (BrotliEncoderCompress, same
//     lgwin, mode generic), optionally cached in --cpu-cache FILE keyed by sha256 + quality + lgwin;
//   - vbrotli GPU compressed size, % of libbrotli, end-to-end compress() wall time (best of
//     --iters; an untimed warm-up compression per quality runs first);
//   - verification: libbrotli decodes the GPU stream byte-identically (required) and, unless
//     --no-tier2, so does the Milestone 2 Tier-2 GPU decoder (vbr::Tier2Decoder);
//   - --profile: Compressor::Stats::stage_ms grouped (see kGroups below) + "other/host".
//     Block splitting and clustering are host wall times (Stats::split_ms / cluster_ms) that
//     include their own GPU submissions; the kStCtxHist submission runs inside the cluster_ms
//     window, so it is NOT added a second time (clustering = cluster_ms).
// Per (corpus, quality): CPU aggregate throughput of --threads N std::threads running libbrotli
// over the corpus files in parallel (wall clock).
// A quality the compressor does not implement yet (compress() throws std::invalid_argument) is
// reported as "n/a" in the GPU columns; it is not a failure.
//
// Output: Markdown on stdout (progress on stderr), --csv FILE for one row per (corpus, file,
// quality) plus a TOTAL row per (corpus, quality).
// Exit 0 = ok, 1 = verification failure (or Vulkan / validation error), 77 = no Vulkan device.
//
// Options: --quality 9,10,11  --only SUBSTR  --max-bytes N  --no-silesia  --no-web  --synthetic
//          --silesia-dir DIR  --web-dir DIR  (default $VBR_SILESIA_DIR / $VBR_WEB_DIR / built-in)
//          --lgwin N  --iters N  --profile  --no-tier2  --threads N  --cpu-cache FILE  --csv FILE
//          --validation (enable the Vulkan validation layer; off by default for timing)
#include "brotli_oracle.h"
#include "compressor.h"
#include "gpu_tables.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "tier2_decoder.h"
#include "vk_context.h"

#include <brotli/encode.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---- SHA-256 (FIPS 180-4), for the CPU cache keys ---------------------------------------------
std::string sha256_hex(std::span<const uint8_t> data) {
  static const uint32_t K[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
      0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
      0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
      0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
      0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
      0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
      0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
      0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
      0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  auto block = [&](const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = uint32_t(p[4 * i]) << 24 | uint32_t(p[4 * i + 1]) << 16 | uint32_t(p[4 * i + 2]) << 8 |
             uint32_t(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + mj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };
  const size_t n = data.size();
  size_t i = 0;
  for (; i + 64 <= n; i += 64) block(data.data() + i);
  uint8_t tail[128] = {};
  const size_t rem = n - i;
  if (rem) std::memcpy(tail, data.data() + i, rem);
  tail[rem] = 0x80;
  const size_t tl = rem + 9 <= 64 ? 64 : 128;
  const uint64_t bits = uint64_t(n) * 8;
  for (int k = 0; k < 8; ++k) tail[tl - 1 - k] = uint8_t(bits >> (8 * k));
  block(tail);
  if (tl == 128) block(tail + 64);
  char out[65];
  for (int k = 0; k < 8; ++k) std::snprintf(out + 8 * k, 9, "%08x", h[k]);
  return std::string(out, 64);
}

// ---- inputs ------------------------------------------------------------------------------------
struct Input {
  std::string name;
  std::vector<uint8_t> data;
  std::string sha;
};

struct Corpus {
  std::string name;
  std::vector<Input> files;
};

std::vector<uint8_t> read_file(const fs::path& p) { return vbr::oracle::read_file(p.string()); }

// Silesia: the regular files of `dir` (not recursive).
std::vector<Input> load_flat(const std::string& dir) {
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file() && e.path().filename().string()[0] != '.') files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  std::vector<Input> v;
  for (const auto& f : files) v.push_back({f.filename().string(), read_file(f), {}});
  return v;
}

// Web: every regular file below `dir` (recursive) except MANIFEST.tsv and dot files.
std::vector<Input> load_tree(const std::string& dir) {
  std::vector<fs::path> files;
  for (const auto& e : fs::recursive_directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    const std::string fn = e.path().filename().string();
    if (fn == "MANIFEST.tsv" || fn[0] == '.') continue;
    files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  std::vector<Input> v;
  for (const auto& f : files) {
    v.push_back({fs::relative(f, dir).generic_string(), read_file(f), {}});
  }
  return v;
}

std::vector<Input> synthetic_inputs() {
  std::vector<Input> v;
  {  // text-like: words, markup and some noise, 1 MiB
    static const char* words[] = {"the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ",
                                  "dog ", "GPU ", "brotli ", "compression ", "vulkan ", "shader ",
                                  "meta-block ", "window ", "\n", "and ", "of ", "<div>", "</div>",
                                  "function ", "return ", "{ ", "} ", "class=\"", "\" "};
    const size_t nw = sizeof(words) / sizeof(words[0]);
    std::mt19937 rng(11);
    std::vector<uint8_t> d;
    const size_t n = 1u << 20;
    while (d.size() < n) {
      const char* w = words[rng() % nw];
      for (const char* p = w; *p && d.size() < n; ++p) d.push_back(uint8_t(*p));
      if (rng() % 97 == 0) {
        for (int k = 0; k < 6 && d.size() < n; ++k) d.push_back(uint8_t(rng()));
      }
    }
    v.push_back({"text_1MiB", std::move(d), {}});
  }
  {  // binary: 16-byte records (counter, small-delta int, float, random), 256 KiB
    std::mt19937 rng(22);
    std::vector<uint8_t> d;
    const size_t n = 256u << 10;
    int32_t acc = 1000;
    for (uint32_t i = 0; d.size() < n; ++i) {
      acc += int32_t(rng() % 17) - 8;
      const float f = float(acc) * 0.25f;
      uint32_t fb;
      std::memcpy(&fb, &f, 4);
      const uint32_t words4[4] = {i, uint32_t(acc), fb, uint32_t(rng())};
      for (uint32_t w : words4) {
        for (int k = 0; k < 4; ++k) d.push_back(uint8_t(w >> (8 * k)));
      }
    }
    d.resize(n);
    v.push_back({"binary_256KiB", std::move(d), {}});
  }
  {  // repetitive: a 37-byte pattern with rare mutations, 64 KiB
    std::mt19937 rng(33);
    const char* pat = "repetitive pattern 0123456789 ABCDEF\n";
    std::vector<uint8_t> d(64u << 10);
    for (size_t i = 0; i < d.size(); ++i) {
      d[i] = uint8_t(pat[i % 37]);
      if (rng() % 1000 == 0) d[i] = uint8_t(rng());
    }
    v.push_back({"repetitive_64KiB", std::move(d), {}});
  }
  return v;
}

// ---- CPU (libbrotli) ---------------------------------------------------------------------------
struct CpuResult {
  uint64_t size = 0;
  double ms = 0.0;
  bool cached = false;
};

std::vector<uint8_t> lib_compress(std::span<const uint8_t> in, int quality, uint32_t lgwin) {
  size_t cap = BrotliEncoderMaxCompressedSize(in.size());
  if (cap == 0) cap = in.size() + (in.size() >> 2) + 1024;
  std::vector<uint8_t> out(cap);
  size_t outsz = cap;
  if (!BrotliEncoderCompress(quality, int(lgwin), BROTLI_MODE_GENERIC, in.size(), in.data(),
                             &outsz, out.data())) {
    throw std::runtime_error("BrotliEncoderCompress failed");
  }
  out.resize(outsz);
  return out;
}

class CpuCache {
 public:
  explicit CpuCache(std::string path) : path_(std::move(path)) {
    if (path_.empty()) return;
    std::ifstream f(path_);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream ls(line);
      std::string key;
      uint64_t size;
      double ms;
      if (ls >> key >> size >> ms) map_[key] = {size, ms, true};
    }
  }
  bool get(const std::string& key, CpuResult* r) const {
    if (path_.empty()) return false;
    const auto it = map_.find(key);
    if (it == map_.end()) return false;
    *r = it->second;
    return true;
  }
  void put(const std::string& key, const CpuResult& r) {
    if (path_.empty()) return;
    map_[key] = {r.size, r.ms, true};
    dirty_ = true;
  }
  void save() {
    if (path_.empty() || !dirty_) return;
    const std::string tmp = path_ + ".tmp";
    {
      std::ofstream f(tmp, std::ios::trunc);
      f << "# bench_compress libbrotli cache: key size ms (key = sha256:q:lgwin or "
           "mt:<sha256 of file hashes>:q:lgwin:threads)\n";
      for (const auto& [k, v] : map_) {
        char line[64];
        std::snprintf(line, sizeof(line), " %llu %.4f\n", (unsigned long long)v.size, v.ms);
        f << k << line;
      }
    }
    std::error_code ec;
    fs::rename(tmp, path_, ec);
    if (ec) std::fprintf(stderr, "warning: cannot write cpu cache %s: %s\n", path_.c_str(), ec.message().c_str());
    dirty_ = false;
  }

 private:
  std::string path_;
  std::map<std::string, CpuResult> map_;
  bool dirty_ = false;
};

// ---- stage groups ------------------------------------------------------------------------------
using C = vbr::Compressor;
struct Group {
  const char* name;
  std::vector<uint32_t> stages;
  int host;  // 0: none, 1: Stats::split_ms, 2: Stats::cluster_ms
};
const std::vector<Group>& groups() {
  static const std::vector<Group> g = {
      {"match-find", {C::kStIndex, C::kStCands}, 0},
      {"dict-match", {C::kStDict}, 0},
      {"parse/DP", {C::kStScore, C::kStParse, C::kStTokFix}, 0},
      {"cmd-encode", {C::kStCmdEnc}, 0},
      {"analysis", {C::kStAnalysis}, 0},
      {"block-split", {}, 1},
      {"clustering", {}, 2},  // cluster_ms includes the kStCtxHist submission
      {"Huffman/trees", {C::kStHist, C::kStHuffman, C::kStTrees}, 0},
      {"emit/bitpack",
       {C::kStEmit, C::kStEmitLit, C::kStBitpack, C::kStBlockFin, C::kStLayout, C::kStConcat},
       0},
  };
  return g;
}
// Stages not covered by any group (printed by Compressor::stage_name).
const std::vector<uint32_t>& unknown_stages() {
  static const std::vector<uint32_t> u = [] {
    std::vector<bool> known(C::kNumStages, false);
    known[C::kStCtxHist] = true;  // inside cluster_ms
    for (const Group& g : groups()) {
      for (uint32_t s : g.stages) known[s] = true;
    }
    std::vector<uint32_t> r;
    for (uint32_t s = 0; s < C::kNumStages; ++s) {
      if (!known[s]) r.push_back(s);
    }
    return r;
  }();
  return u;
}
size_t num_cols() { return groups().size() + unknown_stages().size() + 1; }  // + other/host
std::vector<std::string> col_names() {
  std::vector<std::string> n;
  for (const Group& g : groups()) n.push_back(g.name);
  for (uint32_t s : unknown_stages()) n.push_back(C::stage_name(s));
  n.push_back("other/host");
  return n;
}
std::vector<double> stage_cols(const C::Stats& st, double total_ms) {
  std::vector<double> v;
  double sum = 0.0;
  for (const Group& g : groups()) {
    double x = g.host == 1 ? st.split_ms : g.host == 2 ? st.cluster_ms : 0.0;
    for (uint32_t s : g.stages) x += st.stage_ms[s];
    v.push_back(x);
    sum += x;
  }
  for (uint32_t s : unknown_stages()) {
    v.push_back(st.stage_ms[s]);
    sum += st.stage_ms[s];
  }
  v.push_back(total_ms - sum);
  return v;
}

// ---- results -----------------------------------------------------------------------------------
struct Row {
  std::string corpus, file;
  size_t file_idx = 0;  // index into Corpus::files
  int quality = 9;
  uint64_t in_size = 0;
  CpuResult cpu;
  bool gpu = false;          // GPU result available
  std::string gpu_note;      // "n/a" reason / error
  uint64_t gpu_size = 0;
  double gpu_ms = 0.0;
  C::Stats st{};
  std::vector<uint8_t> br;   // GPU stream (kept until Tier-2 verification)
  std::string v_lib = "n/a", v_t2 = "n/a";
  std::vector<double> stages;  // profile only
};

struct Total {
  std::string corpus;
  int quality = 9;
  size_t files = 0, gpu_files = 0;
  uint64_t in = 0, lib = 0, gpu_in = 0, gpu_lib = 0, gpu = 0;
  double lib_ms = 0.0, gpu_ms = 0.0, gpu_lib_ms = 0.0;
  double mt_mbps = 0.0;  // --threads aggregate
  int threads = 0;
  std::vector<double> stages;
  bool profiled = false;
};

double mbps(uint64_t bytes, double ms) { return ms > 0 ? double(bytes) / 1e3 / ms : 0.0; }

std::string fmt(const char* f, double x) {
  char b[64];
  std::snprintf(b, sizeof(b), f, x);
  return b;
}
std::string fmt_mbps(double x) { return x < 10 ? fmt("%.2f", x) : fmt("%.1f", x); }
std::string fmt_u(uint64_t x) { return std::to_string(x); }
std::string fmt_x(double x) { return x < 10 ? fmt("%.2fx", x) : fmt("%.1fx", x); }

struct Opts {
  std::vector<int> qualities = {9, 10, 11};
  std::string only;
  size_t max_bytes = 0;
  bool silesia = true, web = true, synthetic = false;
  std::string silesia_dir, web_dir;
  uint32_t lgwin = 22;
  int iters = 1;
  bool profile = false, tier2 = true, validation = false;
  int threads = 8;
  std::string cpu_cache, csv;
};

std::vector<int> parse_qualities(const std::string& s) {
  std::vector<int> q;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) {
    if (t.empty()) continue;
    const int v = std::stoi(t);
    if (v < 0 || v > 11) throw std::invalid_argument("quality out of range: " + t);
    q.push_back(v);
  }
  if (q.empty()) throw std::invalid_argument("empty quality list");
  return q;
}

struct FatalGpu : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Bench {
 public:
  Bench(vbr::Context& ctx, const Opts& o) : ctx_(ctx), o_(o), cache_(o.cpu_cache), comp_(ctx) {
    if (o_.tier2) {
      const vbr::StaticTables stt = vbr::build_static_tables();
      gst_ = vbr::upload_static_tables(ctx, stt);
      const vbr::PrefixCodeLUT lut = vbr::build_prefix_code_lut();
      lut_buf_ = ctx.create_device_buffer(sizeof(lut));
      ctx.upload(lut_buf_, &lut, sizeof(lut));
      vbr::DecodeTables tables{};
      tables.dict_addr = gst_.dict.address;
      tables.dict_lut_addr = gst_.lut.address;
      tables.transforms_addr = gst_.transforms.address;
      tables.affixes_addr = gst_.affixes.address;
      tables.prefix_lut_addr = lut_buf_.address;
      t2_ = std::make_unique<vbr::Tier2Decoder>(ctx, tables);
    }
  }
  ~Bench() {
    t2_.reset();
    if (o_.tier2) {
      ctx_.destroy_buffer(lut_buf_);
      vbr::destroy(ctx_, gst_);
    }
  }

  int failures = 0;
  std::vector<Row> rows;
  std::vector<Total> totals;

  void run_corpus(Corpus& c) {
    for (int q : o_.qualities) run_quality(c, q);
    cache_.save();
  }
  void save_cache() { cache_.save(); }

 private:
  // Untimed warm-up at quality q (pipelines, first-use allocations). False = q unsupported.
  bool warm_up(int q) {
    if (auto it = warm_.find(q); it != warm_.end()) return it->second;
    std::vector<uint8_t> w(256u << 10);
    std::mt19937 rng(99);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t("abcdefgh ijk\n"[rng() % 13]);
    C::Options co;
    co.quality = q;
    co.lgwin = o_.lgwin;
    co.profile = o_.profile;
    bool ok = true;
    try {
      (void)comp_.compress(w, co);
    } catch (const std::invalid_argument& e) {
      std::fprintf(stderr, "note: GPU quality %d not available: %s\n", q, e.what());
      ok = false;
    } catch (const vbr::VulkanError& e) {
      throw FatalGpu(std::string("Vulkan error during warm-up: ") + e.what());
    }
    warm_[q] = ok;
    return ok;
  }

  CpuResult cpu_one(const Input& in, int q) {
    const std::string key = in.sha + ":" + std::to_string(q) + ":" + std::to_string(o_.lgwin);
    CpuResult r;
    if (cache_.get(key, &r)) return r;
    const auto t0 = Clock::now();
    const std::vector<uint8_t> out = lib_compress(in.data, q, o_.lgwin);
    r.ms = ms_since(t0);
    r.size = out.size();
    r.cached = false;
    cache_.put(key, r);
    return r;
  }

  // libbrotli over all files with o_.threads threads; aggregate MB/s (wall clock).
  double cpu_mt(const Corpus& c, int q) {
    if (o_.threads <= 0 || c.files.empty()) return 0.0;
    std::string hashes;
    uint64_t bytes = 0;
    for (const Input& in : c.files) {
      hashes += in.sha;
      bytes += in.data.size();
    }
    const std::string key = "mt:" +
                            sha256_hex({reinterpret_cast<const uint8_t*>(hashes.data()), hashes.size()}) +
                            ":" + std::to_string(q) + ":" + std::to_string(o_.lgwin) + ":" +
                            std::to_string(o_.threads);
    CpuResult r;
    if (cache_.get(key, &r)) return mbps(r.size, r.ms);
    std::fprintf(stderr, "  libbrotli q%d x %d threads over %zu files...\n", q, o_.threads, c.files.size());
    // Largest files first (better load balance).
    std::vector<size_t> order(c.files.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return c.files[a].data.size() > c.files[b].data.size(); });
    std::atomic<size_t> next{0};
    std::atomic<bool> err{false};
    const auto t0 = Clock::now();
    std::vector<std::thread> th;
    for (int t = 0; t < o_.threads; ++t) {
      th.emplace_back([&] {
        for (size_t i; (i = next.fetch_add(1)) < order.size();) {
          try {
            (void)lib_compress(c.files[order[i]].data, q, o_.lgwin);
          } catch (...) {
            err = true;
          }
        }
      });
    }
    for (auto& t : th) t.join();
    r.ms = ms_since(t0);
    r.size = bytes;
    if (err) throw std::runtime_error("libbrotli failed in the threaded run");
    cache_.put(key, r);
    return mbps(r.size, r.ms);
  }

  void gpu_one(const Input& in, int q, Row& row) {
    C::Options co;
    co.quality = q;
    co.lgwin = o_.lgwin;
    co.profile = o_.profile;
    try {
      for (int it = 0; it < o_.iters; ++it) {
        C::Stats st;
        const auto t0 = Clock::now();
        std::vector<uint8_t> br = comp_.compress(in.data, co, &st);
        const double ms = ms_since(t0);
        if (it == 0) {
          row.br = std::move(br);
          row.gpu_ms = ms;
          row.st = st;
        } else {
          if (br != row.br) throw std::runtime_error("non-deterministic GPU output");
          if (ms < row.gpu_ms) {
            row.gpu_ms = ms;
            row.st = st;
          }
        }
      }
      row.gpu = true;
      row.gpu_size = row.br.size();
    } catch (const std::invalid_argument& e) {
      if (q == 9) {
        row.gpu_note = std::string("FAIL: ") + e.what();
        ++failures;
        std::fprintf(stderr, "FAIL %s q%d: compress threw: %s\n", row.file.c_str(), q, e.what());
      } else {
        row.gpu_note = "n/a";
      }
    } catch (const vbr::VulkanError& e) {
      throw FatalGpu(std::string("Vulkan error compressing ") + row.file + ": " + e.what());
    } catch (const std::exception& e) {
      row.gpu_note = std::string("FAIL: ") + e.what();
      ++failures;
      std::fprintf(stderr, "FAIL %s q%d: compress threw: %s\n", row.file.c_str(), q, e.what());
    }
    if (!row.gpu) return;
    const auto dec = vbr::oracle::decompress(row.br, in.data.size() + 1);
    if (dec && *dec == in.data) {
      row.v_lib = "ok";
    } else {
      row.v_lib = dec ? "MISMATCH" : "REJECTED";
      ++failures;
      std::fprintf(stderr, "FAIL %s q%d: libbrotli decode %s\n", row.file.c_str(), q, row.v_lib.c_str());
    }
    if (o_.profile) row.stages = stage_cols(row.st, row.gpu_ms);
  }

  // Tier-2 GPU decode of every GPU stream in rows[begin, end).
  void tier2_verify(size_t begin, size_t end, const Corpus& c) {
    std::vector<vbr::BatchInput> in;
    std::vector<size_t> idx;
    for (size_t i = begin; i < end; ++i) {
      if (!rows[i].gpu) continue;
      in.push_back({rows[i].br, uint32_t(std::max<uint64_t>(rows[i].in_size, 1))});
      idx.push_back(i);
    }
    if (in.empty()) return;
    std::vector<vbr::Tier2Output> out;
    try {
      out = t2_->decode(in);
    } catch (const vbr::VulkanError& e) {
      throw FatalGpu(std::string("Vulkan error in the Tier-2 decoder: ") + e.what());
    } catch (const std::exception& e) {
      for (size_t i : idx) rows[i].v_t2 = "ERROR";
      failures += int(idx.size());
      std::fprintf(stderr, "FAIL tier2 decode (%s): %s\n", c.name.c_str(), e.what());
      return;
    }
    for (size_t k = 0; k < idx.size(); ++k) {
      Row& r = rows[idx[k]];
      const Input* src = r.file_idx < c.files.size() ? &c.files[r.file_idx] : nullptr;
      const bool ok = src && out[k].result.status == VBR_DEC_OK && out[k].bytes == src->data;
      r.v_t2 = ok ? "ok" : "FAIL(status " + std::to_string(out[k].result.status) + ")";
      if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s q%d: Tier-2 decode status %u out_size %u (expected %llu)\n",
                     r.file.c_str(), r.quality, out[k].result.status, out[k].result.out_size,
                     (unsigned long long)r.in_size);
      }
    }
  }

  void run_quality(Corpus& c, int q) {
    std::fprintf(stderr, "[%s q%d] %zu files\n", c.name.c_str(), q, c.files.size());
    const bool gpu_q = warm_up(q);
    const size_t begin = rows.size();
    Total t;
    t.corpus = c.name;
    t.quality = q;
    t.threads = o_.threads;
    t.stages.assign(num_cols(), 0.0);
    for (size_t fi = 0; fi < c.files.size(); ++fi) {
      const Input& in = c.files[fi];
      Row r;
      r.corpus = c.name;
      r.file = in.name;
      r.file_idx = fi;
      r.quality = q;
      r.in_size = in.data.size();
      r.cpu = cpu_one(in, q);
      if (gpu_q) gpu_one(in, q, r);
      else r.gpu_note = "n/a";
      if (o_.tier2) r.v_t2 = r.gpu ? "pending" : "n/a";
      else if (r.gpu) r.v_t2 = "skipped";
      std::fprintf(stderr, "  %-32s %10llu lib %10llu %8.1f ms%s | gpu %s\n", in.name.c_str(),
                   (unsigned long long)r.in_size, (unsigned long long)r.cpu.size, r.cpu.ms,
                   r.cpu.cached ? " (cached)" : "",
                   r.gpu ? (fmt_u(r.gpu_size) + " " + fmt("%.1f ms", r.gpu_ms) + " " + r.v_lib).c_str()
                         : r.gpu_note.c_str());
      t.files++;
      t.in += r.in_size;
      t.lib += r.cpu.size;
      t.lib_ms += r.cpu.ms;
      if (r.gpu) {
        t.gpu_files++;
        t.gpu_in += r.in_size;
        t.gpu_lib += r.cpu.size;
        t.gpu_lib_ms += r.cpu.ms;
        t.gpu += r.gpu_size;
        t.gpu_ms += r.gpu_ms;
        if (o_.profile) {
          t.profiled = true;
          for (size_t k = 0; k < r.stages.size(); ++k) t.stages[k] += r.stages[k];
        }
      }
      rows.push_back(std::move(r));
    }
    if (o_.tier2) tier2_verify(begin, rows.size(), c);
    for (size_t i = begin; i < rows.size(); ++i) {
      rows[i].br.clear();
      rows[i].br.shrink_to_fit();
    }
    t.mt_mbps = cpu_mt(c, q);
    totals.push_back(std::move(t));
    cache_.save();
  }

  vbr::Context& ctx_;
  const Opts& o_;
  CpuCache cache_;
  C comp_;
  std::map<int, bool> warm_;
  vbr::GpuStaticTables gst_{};
  vbr::Buffer lut_buf_{};
  std::unique_ptr<vbr::Tier2Decoder> t2_;
};

// ---- reporting ---------------------------------------------------------------------------------
std::string pct(uint64_t a, uint64_t b) { return b ? fmt("%.2f", 100.0 * double(a) / double(b)) : "-"; }

void print_tables(const Opts& o, const std::vector<Row>& rows, const std::vector<Total>& totals) {
  for (const Total& t : totals) {
    std::printf("\n### %s, quality %d (lgwin %u)\n\n", t.corpus.c_str(), t.quality, o.lgwin);
    std::printf("| file | size | libbrotli | vbrotli GPU | %% of libbrotli | CPU MB/s | GPU MB/s | "
                "speedup | libbrotli decode | Tier-2 decode |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---|---|\n");
    for (const Row& r : rows) {
      if (r.corpus != t.corpus || r.quality != t.quality) continue;
      const double cm = mbps(r.in_size, r.cpu.ms);
      if (r.gpu) {
        const double gm = mbps(r.in_size, r.gpu_ms);
        std::printf("| %s | %llu | %llu | %llu | %s | %s | %s | %s | %s | %s |\n", r.file.c_str(),
                    (unsigned long long)r.in_size, (unsigned long long)r.cpu.size,
                    (unsigned long long)r.gpu_size, pct(r.gpu_size, r.cpu.size).c_str(),
                    fmt_mbps(cm).c_str(), fmt_mbps(gm).c_str(),
                    r.gpu_ms > 0 ? fmt_x(r.cpu.ms / r.gpu_ms).c_str() : "-", r.v_lib.c_str(),
                    r.v_t2.c_str());
      } else {
        std::printf("| %s | %llu | %llu | %s | n/a | %s | n/a | n/a | n/a | n/a |\n", r.file.c_str(),
                    (unsigned long long)r.in_size, (unsigned long long)r.cpu.size,
                    r.gpu_note.c_str(), fmt_mbps(cm).c_str());
      }
    }
    const double cm = mbps(t.in, t.lib_ms);
    if (t.gpu_files > 0) {
      const bool partial = t.gpu_files != t.files;
      std::printf("| **TOTAL**%s | %llu | %llu | %llu | %s | %s | %s | %s | | |\n",
                  partial ? " (GPU subset)" : "", (unsigned long long)t.in,
                  (unsigned long long)t.lib, (unsigned long long)t.gpu,
                  pct(t.gpu, t.gpu_lib).c_str(), fmt_mbps(cm).c_str(),
                  fmt_mbps(mbps(t.gpu_in, t.gpu_ms)).c_str(),
                  t.gpu_ms > 0 ? fmt_x(t.gpu_lib_ms / t.gpu_ms).c_str() : "-");
    } else {
      std::printf("| **TOTAL** | %llu | %llu | n/a | n/a | %s | n/a | n/a | | |\n",
                  (unsigned long long)t.in, (unsigned long long)t.lib, fmt_mbps(cm).c_str());
    }
  }

  if (o.profile) {
    const std::vector<std::string> cols = col_names();
    std::vector<std::string> corpora;
    for (const Total& t : totals) {
      if (std::find(corpora.begin(), corpora.end(), t.corpus) == corpora.end()) corpora.push_back(t.corpus);
    }
    for (const std::string& cn : corpora) {
      std::vector<const Total*> ts;
      for (const Total& t : totals) {
        if (t.corpus == cn && t.profiled) ts.push_back(&t);
      }
      if (ts.empty()) continue;
      std::printf("\n### GPU stage breakdown: %s (ms summed over the corpus, %% of GPU time)\n\n", cn.c_str());
      std::printf("| stage group |");
      for (const Total* t : ts) std::printf(" q%d ms | q%d %% |", t->quality, t->quality);
      std::printf("\n|---|");
      for (size_t k = 0; k < ts.size(); ++k) std::printf("---:|---:|");
      std::printf("\n");
      for (size_t c = 0; c < cols.size(); ++c) {
        std::printf("| %s |", cols[c].c_str());
        for (const Total* t : ts) {
          std::printf(" %.1f | %.1f |", t->stages[c], t->gpu_ms > 0 ? 100.0 * t->stages[c] / t->gpu_ms : 0.0);
        }
        std::printf("\n");
      }
      std::printf("| **total** |");
      for (const Total* t : ts) std::printf(" %.1f | 100.0 |", t->gpu_ms);
      std::printf("\n");
    }
    std::printf("\nblock-split / clustering are host wall times (Stats::split_ms / cluster_ms, incl. their "
                "GPU submissions; clustering includes the ctx-hist stage); other/host = total - sum "
                "(upload, download, host recording, waits).\n");
  }

  std::printf("\n### Summary (lgwin %u)\n\n", o.lgwin);
  std::printf("| quality | corpus | bytes | %% of libbrotli | CPU 1T MB/s | CPU %dT MB/s | GPU MB/s | "
              "GPU vs %dT |\n",
              o.threads, o.threads);
  std::printf("|---:|---|---:|---:|---:|---:|---:|---:|\n");
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q) continue;
      const double g = mbps(t.gpu_in, t.gpu_ms);
      std::printf("| %d | %s | %llu | %s | %s | %s | %s | %s |\n", q, t.corpus.c_str(),
                  (unsigned long long)t.in,
                  t.gpu_files ? (pct(t.gpu, t.gpu_lib) + (t.gpu_files != t.files ? " (subset)" : "")).c_str() : "n/a",
                  fmt_mbps(mbps(t.in, t.lib_ms)).c_str(),
                  o.threads > 0 ? fmt_mbps(t.mt_mbps).c_str() : "-",
                  t.gpu_files ? fmt_mbps(g).c_str() : "n/a",
                  t.gpu_files && t.mt_mbps > 0 ? fmt_x(g / t.mt_mbps).c_str() : "-");
    }
  }
}

void write_csv(const Opts& o, const std::vector<Row>& rows, const std::vector<Total>& totals) {
  FILE* f = std::fopen(o.csv.c_str(), "w");
  if (!f) {
    std::fprintf(stderr, "warning: cannot write %s\n", o.csv.c_str());
    return;
  }
  auto q = [](const std::string& s) {
    std::string r = "\"";
    for (char ch : s) {
      if (ch == '"') r += '"';
      r += ch;
    }
    return r + "\"";
  };
  std::fprintf(f, "corpus,file,quality,lgwin,input_bytes,lib_bytes,lib_ms,lib_cached,cpu_mbps,"
                  "cpu_mt_threads,cpu_mt_mbps,gpu_bytes,pct_of_lib,gpu_ms,gpu_mbps,speedup,"
                  "verify_libbrotli,verify_tier2,gpu_upload_ms,gpu_submit_ms,gpu_download_ms,blocks,"
                  "uncompressed_blocks,submissions");
  for (const std::string& c : col_names()) std::fprintf(f, ",%s", q("ms_" + c).c_str());
  std::fprintf(f, "\n");
  auto stages = [&](const std::vector<double>& s) {
    for (size_t k = 0; k < num_cols(); ++k) {
      if (k < s.size()) std::fprintf(f, ",%.3f", s[k]);
      else std::fprintf(f, ",");
    }
  };
  for (const Row& r : rows) {
    std::fprintf(f, "%s,%s,%d,%u,%llu,%llu,%.3f,%d,%.3f,,,", q(r.corpus).c_str(), q(r.file).c_str(),
                 r.quality, o.lgwin, (unsigned long long)r.in_size, (unsigned long long)r.cpu.size,
                 r.cpu.ms, r.cpu.cached ? 1 : 0, mbps(r.in_size, r.cpu.ms));
    if (r.gpu) {
      std::fprintf(f, "%llu,%.4f,%.3f,%.3f,%.3f,%s,%s,%.3f,%.3f,%.3f,%u,%u,%u",
                   (unsigned long long)r.gpu_size, 100.0 * double(r.gpu_size) / double(std::max<uint64_t>(r.cpu.size, 1)),
                   r.gpu_ms, mbps(r.in_size, r.gpu_ms), r.gpu_ms > 0 ? r.cpu.ms / r.gpu_ms : 0.0,
                   r.v_lib.c_str(), r.v_t2.c_str(), r.st.upload_ms, r.st.gpu_ms, r.st.download_ms,
                   r.st.blocks, r.st.uncompressed_blocks, r.st.submissions);
    } else {
      std::fprintf(f, ",,,,,%s,%s,,,,,,", q(r.gpu_note).c_str(), "n/a");
    }
    stages(r.stages);
    std::fprintf(f, "\n");
  }
  for (const Total& t : totals) {
    std::fprintf(f, "%s,TOTAL,%d,%u,%llu,%llu,%.3f,,%.3f,%d,%.3f,", q(t.corpus).c_str(), t.quality,
                 o.lgwin, (unsigned long long)t.in, (unsigned long long)t.lib, t.lib_ms,
                 mbps(t.in, t.lib_ms), t.threads, t.mt_mbps);
    if (t.gpu_files) {
      std::fprintf(f, "%llu,%.4f,%.3f,%.3f,%.3f,,,,,,,,", (unsigned long long)t.gpu,
                   100.0 * double(t.gpu) / double(std::max<uint64_t>(t.gpu_lib, 1)), t.gpu_ms,
                   mbps(t.gpu_in, t.gpu_ms), t.gpu_ms > 0 ? t.gpu_lib_ms / t.gpu_ms : 0.0);
    } else {
      std::fprintf(f, ",,,,,n/a,n/a,,,,,,");
    }
    if (t.profiled) stages(t.stages);
    else stages({});
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  std::fprintf(stderr, "wrote %s\n", o.csv.c_str());
}

int usage() {
  std::fprintf(stderr,
               "usage: bench_compress [--quality 9,10,11] [--only SUBSTR] [--max-bytes N] "
               "[--no-silesia] [--no-web] [--synthetic] [--silesia-dir DIR] [--web-dir DIR] "
               "[--lgwin N] [--iters N] [--profile] [--no-tier2] [--threads N] [--cpu-cache FILE] "
               "[--csv FILE] [--validation]\n");
  return 2;
}

int run(int argc, char** argv) {
  Opts o;
  if (const char* e = std::getenv("VBR_SILESIA_DIR"); e && *e) o.silesia_dir = e;
  else o.silesia_dir = VBR_SILESIA_DIR;
  if (const char* e = std::getenv("VBR_WEB_DIR"); e && *e) o.web_dir = e;
  else o.web_dir = VBR_WEB_DIR;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const bool has = i + 1 < argc;
      if (a == "--quality" && has) o.qualities = parse_qualities(argv[++i]);
      else if (a == "--only" && has) o.only = argv[++i];
      else if (a == "--max-bytes" && has) o.max_bytes = std::stoull(argv[++i]);
      else if (a == "--no-silesia") o.silesia = false;
      else if (a == "--no-web") o.web = false;
      else if (a == "--synthetic") o.synthetic = true;
      else if (a == "--silesia-dir" && has) o.silesia_dir = argv[++i];
      else if (a == "--web-dir" && has) o.web_dir = argv[++i];
      else if (a == "--lgwin" && has) o.lgwin = uint32_t(std::stoul(argv[++i]));
      else if (a == "--iters" && has) o.iters = std::max(1, std::stoi(argv[++i]));
      else if (a == "--profile") o.profile = true;
      else if (a == "--no-tier2") o.tier2 = false;
      else if (a == "--threads" && has) o.threads = std::max(0, std::stoi(argv[++i]));
      else if (a == "--cpu-cache" && has) o.cpu_cache = argv[++i];
      else if (a == "--csv" && has) o.csv = argv[++i];
      else if (a == "--validation") o.validation = true;
      else {
        std::fprintf(stderr, "unknown or incomplete option %s\n", a.c_str());
        return usage();
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bad option value: %s\n", e.what());
    return usage();
  }
  if (o.lgwin < 10 || o.lgwin > 24) {
    std::fprintf(stderr, "--lgwin must be 10..24\n");
    return 2;
  }

  // Corpora.
  std::vector<Corpus> corpora;
  std::vector<std::string> notes;
  std::error_code ec;
  if (o.synthetic) corpora.push_back({"synthetic", synthetic_inputs()});
  if (o.silesia) {
    if (fs::is_directory(o.silesia_dir, ec)) corpora.push_back({"silesia", load_flat(o.silesia_dir)});
    else notes.push_back("Silesia corpus not found at " + o.silesia_dir + " (skipped)");
  }
  if (o.web) {
    if (fs::is_directory(o.web_dir, ec)) corpora.push_back({"web", load_tree(o.web_dir)});
    else notes.push_back("web corpus not found at " + o.web_dir + " (skipped)");
  }
  for (Corpus& c : corpora) {
    if (!o.only.empty()) {
      std::erase_if(c.files, [&](const Input& f) { return f.name.find(o.only) == std::string::npos; });
    }
    for (Input& f : c.files) {
      if (o.max_bytes > 0 && f.data.size() > o.max_bytes) f.data.resize(o.max_bytes);
      if (f.data.size() > vbr::Compressor::kMaxInput) {
        notes.push_back(c.name + "/" + f.name + " truncated to Compressor::kMaxInput");
        f.data.resize(vbr::Compressor::kMaxInput);
      }
      f.sha = sha256_hex(f.data);
    }
  }
  std::erase_if(corpora, [](const Corpus& c) { return c.files.empty(); });

  vbr::ContextOptions co;
  co.enable_validation = o.validation;
  std::unique_ptr<vbr::Context> ctxp;
  try {
    ctxp = vbr::Context::create(co);
  } catch (const std::exception& e) {
    std::printf("SKIP: no Vulkan device: %s\n", e.what());
    return 77;
  }
  vbr::Context& ctx = *ctxp;

  std::printf("# vbrotli compression benchmark\n\n");
  std::printf("- device: %s; validation %s\n", ctx.info().name.c_str(),
              ctx.validation_enabled() ? "ENABLED (timings not representative)" : "off");
  std::printf("- lgwin %u, mode generic; GPU time = vbr::Compressor::compress() wall clock (upload + GPU + "
              "download), best of %d after an untimed warm-up%s\n",
              o.lgwin, o.iters, o.profile ? ", with --profile timestamps" : "");
  std::printf("- CPU = libbrotli BrotliEncoderCompress, single thread (and %d threads over the corpus "
              "files); MB/s = 10^6 bytes per second of uncompressed input\n", o.threads);
  if (o.max_bytes) std::printf("- inputs truncated to %zu bytes (--max-bytes)\n", o.max_bytes);
  for (const std::string& n : notes) std::printf("- note: %s\n", n.c_str());
  std::fflush(stdout);

  int failures = 0;
  std::vector<Row> rows;
  std::vector<Total> totals;
  try {
    Bench b(ctx, o);
    for (Corpus& c : corpora) b.run_corpus(c);
    failures = b.failures;
    rows = std::move(b.rows);
    totals = std::move(b.totals);
  } catch (const FatalGpu& e) {
    std::printf("\nFATAL: %s\n", e.what());
    std::fprintf(stderr, "FATAL: %s\n", e.what());
    return 1;
  }
  print_tables(o, rows, totals);
  if (!o.csv.empty()) write_csv(o, rows, totals);

  const uint32_t verr = ctx.validation_error_count();
  if (ctx.validation_enabled()) std::printf("\nvalidation errors: %u\n", verr);
  if (verr != 0) ++failures;
  std::printf("\n%s: %d verification failure(s)\n", failures ? "FAILED" : "PASSED", failures);
  return failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
    return 1;
  }
}
