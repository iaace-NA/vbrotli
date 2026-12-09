// bench_compress — the project's headline compression table: vbrotli GPU Brotli (vbr::Compressor)
// vs. libbrotli (CPU) at qualities 9 / 10 / 11 over the Silesia corpus, a web corpus and the
// production match corpora (match-v4 / match-v5).
//
// Per (corpus, file, quality):
//   - libbrotli compressed size and single-thread compression time (BrotliEncoderCompress = one
//     streaming-encoder call with SIZE_HINT = input length; same lgwin; --mode generic|text for
//     silesia / web / synthetic, ALWAYS text for the match corpora), optionally cached in
//     --cpu-cache FILE keyed by sha256 + quality + lgwin (+ ":text" in text mode);
//   - vbrotli GPU compressed size, % of libbrotli, end-to-end compress() wall time (best of
//     --iters; an untimed warm-up compression per quality runs first). vbr::Compressor has no
//     mode parameter;
//   - verification: libbrotli decodes the GPU stream byte-identically (required) and, unless
//     --no-tier2, so does the Milestone 2 Tier-2 GPU decoder (vbr::Tier2Decoder);
//   - --profile: Compressor::Stats::stage_ms grouped (see groups() below) + "other/host".
//     Block splitting and clustering are host wall times (Stats::split_ms / cluster_ms) that
//     include their own GPU submissions; the kStCtxHist submission runs inside the cluster_ms
//     window, so it is NOT added a second time (clustering = cluster_ms).
// Per (corpus, quality): CPU aggregate throughput of --threads N std::threads running libbrotli
// over the corpus streams in parallel (wall clock, summed over the chunks below), and the
// per-stream latency view (streams/s, mean ms per stream) for CPU 1T, CPU NT and GPU.
// Corpora are processed in chunks of about --chunk-mib MiB (default 256) of input: load, CPU,
// GPU, verification, threaded CPU run, free; so the ~1 GiB match-v4 corpus is never resident.
//
// Match corpora (--match-dir DIR, default $VBR_MATCH_DIR or tests/vectors/match; opened
// read-only): every mid with both match/<mid>.json and match-timeline/<mid>.json; a match file
// starting with {"metadata" is match-v5, otherwise match-v4. One stream per match, packed as
// production does (production JSON packer): JSON.stringify({ s: matchText, t: timelineText })
// = {"s":"<escaped>","t":"<escaped>"} with ECMAScript QuoteJSONString escaping (json_quote below).
// Production compresses these at libbrotli q10, BROTLI_MODE_TEXT, lgwin 22, SIZE_HINT = length.
// --match-sample N: N pairs per version, evenly spaced in numeric mid order (deterministic).
// Match corpora print a distribution table instead of per-file rows (the CSV keeps every file).
//
// A quality the compressor does not implement yet (compress() throws std::invalid_argument) is
// reported as "n/a" in the GPU columns; it is not a failure.
//
// Output: Markdown on stdout (progress on stderr), --csv FILE for one row per (corpus, file,
// quality) plus a TOTAL row per (corpus, quality).
// Exit 0 = ok, 1 = verification failure (or Vulkan / validation / escaper self-test error),
// 77 = no Vulkan device.
//
// Options: --quality 9,10,11  --only SUBSTR (corpus or file name)  --max-bytes N  --no-silesia
//          --no-web  --no-match  --synthetic  --silesia-dir DIR  --web-dir DIR  --match-dir DIR
//          --match-sample N  --mode generic|text  --lgwin N  --iters N  --profile  --no-tier2
//          --threads 8,16 (list; one parallel libbrotli baseline per N)  --chunk-mib N
//          --cpu-cache FILE  --csv FILE  --no-batch  --batch-range LO-HI (KiB, default 150-800):
//            corpus "json-batch" = the match-v4 + match-v5 streams of this run whose packed size is in
//            [LO, HI] KiB, derived from their records (no extra GPU or CPU 1T compression; only the
//            parallel libbrotli baselines run over the subset); reported like the match corpora plus
//            a whole-batch MB/s headline. It needs the match corpora: skipped with a note under
//            --no-match; --only json-batch runs match-v4 / match-v5 in full as its source
//          --match-sample-v4 N / --match-sample-v5 N: per-version override of --match-sample
//          --validation (enable the Vulkan validation layer; off by default for timing)
//          --wave-log: per compress_batch wave (batch mode) one stderr line "[wave corpus qN #w] W=.. dp_tiles=..
//            kernel=tt<L>|dp: files..." (the DP kernel of its largest meta-block round, Options::zopfli_tt)
//          --sync-stats (default) / --no-sync-stats: a second, timed compress() per stream with
//            Context::set_submission_timing(true) -> GPU execution / sync overhead / host split and
//            round trips (vbr::SyncStats); every MB/s figure comes from the first, untimed pass
//          --batch W (default 0 = auto: Compressor::Options::wave_size 0, ~4,096 DP tiles per wave at
//            q10 / q11, else 8): GPU through vbr::Compressor::compress_batch in size-sorted waves of
//            up to W streams per corpus chunk (every corpus; json-batch is re-run as one batch);
//            buffers pre-sized + one untimed warm-up batch before timing; no --iters; --sync-stats
//            runs a second, timed compress_batch per chunk whose totals are attributed to the
//            streams (time per wave by wall clock, then by bytes; see Bench::attribute_batch), and
//            device memory per stream = the chunk's peak / W attributed by bytes; a "GPU batch
//            waves" table (BatchStats). --batch 1 = per-stream compress() calls as before
//          --golden-write FILE / --golden-check FILE: sha256 + size of every GPU stream (+ input
//            sha256) per (corpus, file, quality); check fails (exit 1) on any difference
//          --copt KEY=VALUE (repeatable): vbr::Compressor::Options override for every GPU compression
//            (ablation / diagnostic knobs: match_r, match_k, long_match_r, long_matches, long_match_min_bytes,
//            max_zopfli_len,
//            zopfli_passes, zopfli_region_tiles, zopfli_tile, zopfli_warm, zopfli_ncache, zopfli_counters,
//            zopfli_tt (0 off, 1 / 4 / 8 forced lanes; default auto), zopfli_tt_wave, zopfli_tt_min_tiles,
//            zopfli_tt_skip (stage C long-match interior skipping, not bit-exact), zopfli_tt_inflight,
//            zopfli_dp_fast (M7 Phase D ZopfliFast mask), zopfli_prof (DP clocks, VBR_SHADER_CLOCK=1;
//            "[zpprof ...]" line),
//            zopfli_litctx, zopfli_litctx_alpha,
//            short_mask, calibrate_costs, calibrate_mix, pass2_mix, dictionary, block_split,
//            context_modeling, distance_params, optimize_histograms, block_refine, block_refine_pre,
//            block_refine_post, block_refine_codes); with --profile / counters a
//            "[raw corpus qN]" stage line and a "[zpcount ...]" counter line per (corpus, quality) on stderr
//          --dump-parse DIR (with --batch 1): per stream DIR/<corpus>_<file>_q<q>.{in,br,tok,lit} = input,
//            GPU stream, Compressor::last_parse_output tokens + literals (offline re-encoding experiments)
//          --copt-sets FILE: one option set per line "NAME|key=value key=value ..." ('#' = comment); the
//            whole selected benchmark runs once per set in this one process (one Vulkan context, corpora
//            loaded once), the set's keys applied after --copt / tuning flags. Per set: "## option set"
//            heading, its own tables, CSV <csv stem>_<NAME><ext>, a "[set NAME]" marker on stderr and a
//            "[set NAME] PASSED|FAILED: f failure(s), v validation error(s)" line. Not with --golden-*
//          --shard K/N: keep shard K (0-based) of N size-balanced shards of all selected streams (every
//            corpus together, largest first into the lightest shard; ties by corpus order and name), so
//            one gate can run as N processes on different hosts with unchanged per-stream results and
//            golden lines (golden-check compares only the streams that ran). Apply the same corpus
//            flags, --only and --match-sample* to every shard; json-batch needs all match streams
//            (use --no-batch)
//          VBR_PROGRESS_SEC=N (default 15, 0 = off): long phases (libbrotli 1T / NT passes, GPU
//            batches) print a progress line on stderr every N seconds, and a closing line
//          --prod-dir DIR (or VBR_PROD_DIR): corpus match-v5-new = every DIR/*.json.br decompressed
//            with libbrotli (already-packed production streams, text mode, one stream per pair)
//          --match-filter: the match corpora keep only the streams inside --batch-range (so match-v4 +
//            match-v5 = json-batch; use with --no-batch to skip the json-batch re-run)
//          GPU tuning (vbr::Compressor::Options overrides for every GPU run; default = the
//            compressor's own defaults, so without them the output is unchanged): --match-r N
//            (match_r) --long-match-r N --no-long-matches --short-mask MASK (decimal or 0x hex)
//            --no-dictionary --no-calibrate (calibrate_costs) --calibrate-mix F --pass2-mix F
//            --region-tiles N (zopfli_region_tiles) --block-size N --no-block-split
//            --no-context-modeling --no-distance-params --no-optimize-histograms
//
// Device memory: every (corpus, quality) gets a fresh Compressor, match corpora run in ascending
// stream size, and the Tier-2 verification decoder lives only per chunk, so the per-stream peak of
// Context::memory_in_use_bytes() above the post-constructor level is the stream's own working set.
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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <random>
#include <span>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef VBR_MATCH_DIR
#define VBR_MATCH_DIR "tests/vectors/match"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---- live progress on stderr (VBR_PROGRESS_SEC, default 15; 0 = off) ----------------------------
// Long phases (libbrotli passes, GPU batches) print a line every interval while they run, plus a
// closing line when they printed at least one, so a phase shorter than the interval stays silent.
double progress_interval_s() {
  static const double s = [] {
    const char* e = std::getenv("VBR_PROGRESS_SEC");
    return (e != nullptr && *e != '\0') ? std::atof(e) : 15.0;
  }();
  return s;
}

std::string fmt_secs(double s) {
  char b[32];
  if (s < 90.0) std::snprintf(b, sizeof b, "%.0f s", s);
  else std::snprintf(b, sizeof b, "%dm%02ds", int(s) / 60, int(s) % 60);
  return b;
}

// Counted progress (streams + bytes): tick() from one thread after each item.
class Progress {
 public:
  Progress(std::string label, size_t total_n, uint64_t total_b)
      : label_(std::move(label)), total_n_(total_n), total_b_(total_b), t0_(Clock::now()), last_(t0_) {}
  ~Progress() { finish(); }
  void tick(size_t n, uint64_t b) {
    n_ = n;
    b_ = b;
    const double iv = progress_interval_s();
    if (iv <= 0.0) return;
    const auto now = Clock::now();
    if (std::chrono::duration<double>(now - last_).count() < iv) return;
    last_ = now;
    const bool all = n_ >= total_n_;
    print(all ? " done" : "");
    finished_ = all;
  }
  void finish() {
    if (printed_ && !finished_) print(" done");
    finished_ = true;
  }

 private:
  void print(const char* tag) {
    printed_ = true;
    const double el = std::chrono::duration<double>(Clock::now() - t0_).count();
    const double mbs = el > 0.0 ? double(b_) / 1e6 / el : 0.0;
    std::string eta;
    if (b_ > 0 && b_ < total_b_ && el > 0.0) eta = ", ETA " + fmt_secs(el * double(total_b_ - b_) / double(b_));
    std::fprintf(stderr, "    %s%s: %zu/%zu streams, %.1f/%.1f MiB, %.2f MB/s, %s elapsed%s\n", label_.c_str(), tag,
                 n_, total_n_, double(b_) / 1048576.0, double(total_b_) / 1048576.0, mbs, fmt_secs(el).c_str(),
                 eta.c_str());
    std::fflush(stderr);
  }
  std::string label_;
  size_t total_n_, n_ = 0;
  uint64_t total_b_, b_ = 0;
  Clock::time_point t0_, last_;
  bool printed_ = false, finished_ = false;
};

// Uncounted progress (one blocking call, e.g. compress_batch): a watcher thread prints
// "<label>: running, N elapsed" every interval until destruction, then a closing line.
class Heartbeat {
 public:
  explicit Heartbeat(std::string label) : label_(std::move(label)), t0_(Clock::now()) {
    const double iv = progress_interval_s();
    if (iv <= 0.0) return;
    th_ = std::thread([this, iv] {
      std::unique_lock<std::mutex> lk(m_);
      while (!cv_.wait_for(lk, std::chrono::duration<double>(iv), [this] { return stop_; })) {
        printed_ = true;
        std::fprintf(stderr, "    %s: running, %s elapsed\n", label_.c_str(), fmt_secs(elapsed()).c_str());
        std::fflush(stderr);
      }
    });
  }
  ~Heartbeat() {
    if (!th_.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    cv_.notify_all();
    th_.join();
    if (printed_) {
      std::fprintf(stderr, "    %s: done in %s\n", label_.c_str(), fmt_secs(elapsed()).c_str());
      std::fflush(stderr);
    }
  }
  Heartbeat(const Heartbeat&) = delete;
  Heartbeat& operator=(const Heartbeat&) = delete;

 private:
  double elapsed() const { return std::chrono::duration<double>(Clock::now() - t0_).count(); }
  std::string label_;
  Clock::time_point t0_;
  std::thread th_;
  std::mutex m_;
  std::condition_variable cv_;
  bool stop_ = false, printed_ = false;
};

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
// One stream of a corpus. Flat corpora (silesia / web / synthetic) hold their bytes in `data`;
// match corpora load + pack them per chunk from the (match, timeline) file pair.
struct Entry {
  std::string name;
  std::vector<uint8_t> data;   // preloaded bytes (flat corpora)
  std::string sha;             // sha256 of the stream (after packing / truncation)
  fs::path match{}, timeline{};  // match corpora
  uint64_t est = 0;            // estimated stream bytes (chunking)
  bool invalid_utf8 = false;   // match corpora: a source file is not valid UTF-8
};

struct Corpus {
  std::string name;
  std::vector<Entry> files;
  bool packed = false;        // match corpus (load + pack per chunk)
  bool distribution = false;  // print a distribution table instead of per-file rows
  bool batch = false;         // json-batch: + whole-batch throughput headline
  int mode = BROTLI_MODE_GENERIC;
};

// Read-only (std::ifstream) whole-file read.
std::vector<uint8_t> read_file(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p.string());
  f.seekg(0, std::ios::end);
  const std::streamoff n = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> v(size_t(std::max<std::streamoff>(n, 0)));
  if (n > 0 && !f.read(reinterpret_cast<char*>(v.data()), n)) {
    throw std::runtime_error("cannot read " + p.string());
  }
  return v;
}

// Silesia: the regular files of `dir` (not recursive).
std::vector<Entry> load_flat(const std::string& dir) {
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file() && e.path().filename().string()[0] != '.') files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  std::vector<Entry> v;
  for (const auto& f : files) v.push_back({f.filename().string(), read_file(f), {}});
  return v;
}

// Production streams (Milestone 7 Phase C): every DIR/*.json.br, already packed ({"s","t"}) and
// Brotli-compressed; each is decompressed with libbrotli (read-only) and compressed as one stream.
std::vector<Entry> load_br_dir(const std::string& dir) {
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(dir)) {
    const std::string n = e.path().filename().string();
    if (e.is_regular_file() && n.size() > 3 && n.compare(n.size() - 3, 3, ".br") == 0) files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  std::vector<Entry> v;
  for (const auto& f : files) {
    const std::vector<uint8_t> br = read_file(f);
    auto d = vbr::oracle::decompress(br, size_t(256) << 20);
    if (!d) throw std::runtime_error("cannot decompress " + f.string());
    std::string name = f.filename().string();
    name.resize(name.size() - 3);
    v.push_back({name, std::move(*d), {}});
  }
  return v;
}

// Web: every regular file below `dir` (recursive) except MANIFEST.tsv and dot files.
std::vector<Entry> load_tree(const std::string& dir) {
  std::vector<fs::path> files;
  for (const auto& e : fs::recursive_directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    const std::string fn = e.path().filename().string();
    if (fn == "MANIFEST.tsv" || fn[0] == '.') continue;
    files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  std::vector<Entry> v;
  for (const auto& f : files) {
    v.push_back({fs::relative(f, dir).generic_string(), read_file(f), {}});
  }
  return v;
}

// ECMAScript JSON.stringify QuoteJSONString on UTF-8 bytes: '"' and '\' escaped, \b \f \n \r \t,
// other code units < 0x20 as \u00xx (lowercase hex); every other byte (incl. '/', 0x7F and all
// UTF-8 sequences, U+2028 / U+2029 too) unchanged. (Lone surrogates cannot occur in valid UTF-8.)
void json_quote(std::vector<uint8_t>& out, std::span<const uint8_t> s) {
  static const char hex[] = "0123456789abcdef";
  out.push_back('"');
  for (const uint8_t c : s) {
    char e = 0;
    switch (c) {
      case '"': e = '"'; break;
      case '\\': e = '\\'; break;
      case 0x08: e = 'b'; break;
      case 0x0C: e = 'f'; break;
      case 0x0A: e = 'n'; break;
      case 0x0D: e = 'r'; break;
      case 0x09: e = 't'; break;
      default: break;
    }
    if (e) {
      out.push_back('\\');
      out.push_back(uint8_t(e));
    } else if (c < 0x20) {
      const uint8_t u[6] = {'\\', 'u', '0', '0', uint8_t(hex[c >> 4]), uint8_t(hex[c & 15])};
      out.insert(out.end(), u, u + 6);
    } else {
      out.push_back(c);
    }
  }
  out.push_back('"');
}

// JSON.stringify({ s, t }).
std::vector<uint8_t> pack_match(std::span<const uint8_t> s, std::span<const uint8_t> t) {
  std::vector<uint8_t> out;
  out.reserve(s.size() + t.size() + (s.size() + t.size()) / 4 + 16);
  static const char a[] = "{\"s\":", b[] = ",\"t\":";
  out.insert(out.end(), a, a + 5);
  json_quote(out, s);
  out.insert(out.end(), b, b + 5);
  json_quote(out, t);
  out.push_back('}');
  return out;
}

// Strict UTF-8 (no overlongs, no surrogates, <= U+10FFFF).
bool valid_utf8(std::span<const uint8_t> s) {
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const uint8_t c = s[i];
    if (c < 0x80) {
      ++i;
      continue;
    }
    size_t len;
    uint32_t cp;
    if ((c & 0xE0) == 0xC0) len = 2, cp = c & 0x1F;
    else if ((c & 0xF0) == 0xE0) len = 3, cp = c & 0x0F;
    else if ((c & 0xF8) == 0xF0) len = 4, cp = c & 0x07;
    else return false;
    if (i + len > n) return false;
    for (size_t k = 1; k < len; ++k) {
      if ((s[i + k] & 0xC0) != 0x80) return false;
      cp = cp << 6 | (s[i + k] & 0x3F);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) ||
        cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
      return false;
    }
    i += len;
  }
  return true;
}

std::span<const uint8_t> bytes_of(const std::string& s) {
  return {reinterpret_cast<const uint8_t*>(s.data()), s.size()};
}

// Hand-written cases for the escaper and the UTF-8 check. Returns the number of failures.
int escaper_selftest() {
  struct Case {
    std::string s, t, expect;
  };
  const std::vector<Case> cases = {
      {"a\"b\\c/d", "", R"({"s":"a\"b\\c/d","t":""})"},
      {std::string("\b\f\n\r\t\x01\x1f\x7f x"), std::string("\0", 1),
       std::string(R"({"s":"\b\f\n\r\t\u0001\u001f)") + "\x7f" + R"( x","t":"\u0000"})"},
      {"\xc3\xa9\xf0\x9f\x98\x80 \xe2\x80\xa8", "{\"k\": [1, 2]}\n",
       std::string("{\"s\":\"\xc3\xa9\xf0\x9f\x98\x80 \xe2\x80\xa8\",") + R"("t":"{\"k\": [1, 2]}\n"})"},
      {"\x0b\x0e\x10", "\\\\\"", R"({"s":"\u000b\u000e\u0010","t":"\\\\\""})"},
  };
  int fails = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    const std::vector<uint8_t> got = pack_match(bytes_of(cases[i].s), bytes_of(cases[i].t));
    if (std::string(got.begin(), got.end()) != cases[i].expect) {
      std::fprintf(stderr, "FAIL escaper self-test case %zu: got [%s] expected [%s]\n", i,
                   std::string(got.begin(), got.end()).c_str(), cases[i].expect.c_str());
      ++fails;
    }
  }
  const std::pair<std::string, bool> utf[] = {
      {"plain ascii", true},          {"\xc3\xa9\xf0\x9f\x98\x80\xe2\x80\xa8", true},
      {"\xff", false},                {"\xc0\xaf", false} /* overlong */,
      {"\xed\xa0\x80", false} /* surrogate */, {"\xe2\x82", false} /* truncated */,
      {"\xf4\x90\x80\x80", false} /* > U+10FFFF */};
  for (const auto& [s, ok] : utf) {
    if (valid_utf8(bytes_of(s)) != ok) {
      std::fprintf(stderr, "FAIL UTF-8 self-test: expected %s\n", ok ? "valid" : "invalid");
      ++fails;
    }
  }
  return fails;
}

// Scans DIR/match and DIR/match-timeline (read-only) -> match-v4 / match-v5 entries, numeric mid
// order, optionally sampled to N per version (evenly spaced indices).
void scan_match(const std::string& dir, size_t sample4, size_t sample5, Corpus& v4, Corpus& v5,
                std::vector<std::string>& notes) {
  const fs::path md = fs::path(dir) / "match", td = fs::path(dir) / "match-timeline";
  struct Pair {
    std::string mid;
    fs::path m, t;
    uint64_t sz;
  };
  std::vector<Pair> pairs;
  size_t no_timeline = 0;
  for (const auto& e : fs::directory_iterator(md)) {
    if (!e.is_regular_file() || e.path().extension() != ".json") continue;
    const fs::path t = td / e.path().filename();
    std::error_code ec;
    if (!fs::is_regular_file(t, ec)) {
      ++no_timeline;
      continue;
    }
    pairs.push_back({e.path().stem().string(), e.path(), t, e.file_size() + fs::file_size(t)});
  }
  size_t timelines = 0;
  for (const auto& e : fs::directory_iterator(td)) {
    if (e.is_regular_file() && e.path().extension() == ".json") ++timelines;
  }
  std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {
    if (a.mid.size() != b.mid.size()) return a.mid.size() < b.mid.size();  // numeric order
    return a.mid < b.mid;
  });
  std::vector<Pair> p4, p5;
  for (Pair& p : pairs) {
    char head[11] = {};
    std::ifstream f(p.m, std::ios::binary);
    f.read(head, sizeof(head));
    const bool is_v5 = f.gcount() == 11 && std::memcmp(head, "{\"metadata\"", 11) == 0;
    (is_v5 ? p5 : p4).push_back(std::move(p));
  }
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "match corpus %s: %zu pairs (%zu match-v4, %zu match-v5); %zu match files without "
                "timeline, %zu timelines without match skipped",
                dir.c_str(), pairs.size(), p4.size(), p5.size(), no_timeline,
                timelines >= pairs.size() ? timelines - pairs.size() : size_t(0));
  notes.push_back(buf);
  auto fill = [&](std::vector<Pair>& src, Corpus& c, size_t sample) {
    c.packed = true;
    c.distribution = true;
    c.mode = BROTLI_MODE_TEXT;
    const size_t n = src.size();
    const size_t take = sample > 0 ? std::min(sample, n) : n;
    for (size_t i = 0; i < take; ++i) {
      Pair& p = src[sample > 0 ? size_t(uint64_t(i) * n / take) : i];
      Entry e;
      e.name = p.mid;
      e.match = p.m;
      e.timeline = p.t;
      e.est = p.sz + p.sz / 4 + 16;
      c.files.push_back(std::move(e));
    }
    // Ascending size (the per-stream device-memory numbers rely on it, see print_sizing).
    std::stable_sort(c.files.begin(), c.files.end(),
                     [](const Entry& a, const Entry& b) { return a.est < b.est; });
    if (sample > 0) {
      std::snprintf(buf, sizeof(buf), "%s: --match-sample %zu -> %zu of %zu pairs", c.name.c_str(),
                    sample, take, n);
      notes.push_back(buf);
    }
  };
  fill(p4, v4, sample4);
  fill(p5, v5, sample5);
}

std::vector<Entry> synthetic_inputs() {
  std::vector<Entry> v;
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

// BrotliEncoderCompress: one streaming-encoder call with QUALITY, LGWIN, MODE and
// SIZE_HINT = input length (what production's zlib.brotliCompress(buf, {params}) does too).
std::vector<uint8_t> lib_compress(std::span<const uint8_t> in, int quality, uint32_t lgwin, int mode) {
  size_t cap = BrotliEncoderMaxCompressedSize(in.size());
  if (cap == 0) cap = in.size() + (in.size() >> 2) + 1024;
  std::vector<uint8_t> out(cap);
  size_t outsz = cap;
  if (!BrotliEncoderCompress(quality, int(lgwin), BrotliEncoderMode(mode), in.size(), in.data(),
                             &outsz, out.data())) {
    throw std::runtime_error("BrotliEncoderCompress failed");
  }
  out.resize(outsz);
  return out;
}

const char* mode_name(int mode) {
  return mode == BROTLI_MODE_TEXT ? "text" : mode == BROTLI_MODE_FONT ? "font" : "generic";
}
std::string mode_suffix(int mode) { return mode == BROTLI_MODE_GENERIC ? "" : std::string(":") + mode_name(mode); }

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
// Grouped by Compressor::stage_name (the q10/q11 work keeps adding stages); a name that matches no
// group gets its own column. The mapping is printed with the stage tables.
using C = vbr::Compressor;
const std::vector<std::string>& group_names() {
  static const std::vector<std::string> g = {
      "match-find", "longer-match", "dict-match", "parse / Zopfli DP", "cmd-encode / analysis",
      "block-split + cluster", "Huffman / trees / rle-opt", "emit / bitpack"};
  return g;
}
constexpr int kGrpSplitCluster = 5;  // GPU timestamps of block split, ctx hist and cluster
constexpr int kInCluster = -2;       // (unused since M7: split / cluster are GPU-timed stages)
constexpr int kUnknown = -1;
int stage_group(const std::string& n) {
  auto has = [&](const char* k) { return n.find(k) != std::string::npos; };
  if (has("lmatch") || has("lkeys") || has("merge") || has("zp_l") || has("long match")) return 1;
  if (n == "ctx hist" || n == "block split" || n == "cluster") return kGrpSplitCluster;
  if (n == "index" || n == "candidates") return 0;
  if (has("dict")) return 2;
  if (n == "score" || has("parse") || n == "tokfix" || has("zopfli") || has("zp_") || has("cost")) return 3;
  if (has("cmd encode") || n == "analysis") return 4;
  if (has("hist") || has("huffman") || has("tree") || has("rle")) return 6;
  if (has("emit") || n == "bitpack" || n == "blockfin" || n == "layout" || n == "concat") return 7;
  return kUnknown;
}
const std::vector<uint32_t>& unknown_stages() {
  static const std::vector<uint32_t> u = [] {
    std::vector<uint32_t> r;
    for (uint32_t s = 0; s < C::kNumStages; ++s) {
      if (stage_group(C::stage_name(s)) == kUnknown) r.push_back(s);
    }
    return r;
  }();
  return u;
}
size_t num_cols() { return group_names().size() + unknown_stages().size() + 1; }  // + other/host
std::vector<std::string> col_names() {
  std::vector<std::string> n = group_names();
  for (uint32_t s : unknown_stages()) n.push_back(C::stage_name(s));
  n.push_back("other/host");
  return n;
}
std::string stage_mapping() {
  std::string m;
  for (uint32_t s = 0; s < C::kNumStages; ++s) {
    const int g = stage_group(C::stage_name(s));
    m += std::string(s ? "; " : "") + C::stage_name(s) + " -> " +
         (g >= 0 ? group_names()[size_t(g)] : g == kInCluster ? "(inside cluster_ms)" : "own column");
  }
  return m;
}
std::vector<double> stage_cols(const double* stage_ms, double total_ms) {
  const size_t ng = group_names().size();
  std::vector<double> v(num_cols(), 0.0);
  size_t u = 0;
  for (uint32_t s = 0; s < C::kNumStages; ++s) {
    const int g = stage_group(C::stage_name(s));
    if (g >= 0) v[size_t(g)] += stage_ms[s];
    else if (g == kUnknown) v[ng + u++] += stage_ms[s];
  }
  double sum = 0.0;
  for (size_t k = 0; k + 1 < v.size(); ++k) sum += v[k];
  v.back() = total_ms - sum;
  return v;
}

// ---- results -----------------------------------------------------------------------------------
struct Row {
  std::string corpus, file;
  int quality = 9;
  int mode = BROTLI_MODE_GENERIC;
  uint64_t in_size = 0;
  CpuResult cpu;
  bool gpu = false;          // GPU result available
  std::string gpu_note;      // "n/a" reason / error
  uint64_t gpu_size = 0;
  double gpu_ms = 0.0;
  C::Stats st{};
  std::vector<uint8_t> br;   // GPU stream (kept until the chunk's Tier-2 verification)
  std::string v_lib = "n/a", v_t2 = "n/a";
  std::vector<double> stages;  // profile only
  // Untimed (headline) pass: host blocks on the GPU and device memory.
  vbr::SyncStats sync0{};
  uint64_t ws_bytes = 0;     // peak in-use during compress - in-use right after the Compressor ctor
  uint64_t delta_bytes = 0;  // peak in-use during compress - in-use right before this compress
  // --sync-stats timed pass (set_submission_timing(true)).
  bool timed = false;
  double t_wall_ms = 0.0;
  vbr::SyncStats sync1{};
  std::string gpu_sha;       // sha256 of the GPU stream (golden files)
  std::string in_sha;
  // --batch W > 1 with --sync-stats: the stream's share of its compress_batch chunk's timed pass
  // (see Bench::attribute_batch): ms components, MB moved, round trips and waits by kind.
  bool battr = false;
  double b_total = 0, b_up_ms = 0, b_dn_ms = 0, b_up_mb = 0, b_dn_mb = 0, b_compute = 0, b_sync = 0,
         b_host = 0, b_gpu_exec = 0, b_rt = 0, b_sw = 0, b_uw = 0, b_dw = 0;
};

struct Total {
  std::string corpus;
  int quality = 9;
  int mode = BROTLI_MODE_GENERIC;
  bool distribution = false;
  size_t files = 0, gpu_files = 0, lib_ok = 0, t2_ok = 0, invalid_utf8 = 0;
  uint64_t in = 0, lib = 0, gpu_in = 0, gpu_lib = 0, gpu = 0;
  double lib_ms = 0.0, gpu_ms = 0.0, gpu_lib_ms = 0.0;
  // --threads runs, one per N of Opts::threads: wall (sum over chunks), sum of stream latencies.
  std::vector<double> mt_ms, mt_lat_ms;
  bool batch = false;
  // --batch W != 1: GPU through Compressor::compress_batch (sums over the corpus chunks).
  bool batched = false;
  uint32_t wave = 0;          // --batch W (0 = auto)
  uint64_t peak_bytes = 0;    // largest device-memory high-water mark of a chunk (reserve + batch)
  C::BatchStats bst{};
  std::vector<double> stages;
  bool profiled = false;
  uint64_t ctx_fixed_bytes = 0;   // in use after Context::create (staging rings)
  uint64_t comp_fixed_bytes = 0;  // allocated by the Compressor constructor
  uint64_t bench_bytes = 0;       // bench-only buffers alive meanwhile (Tier-2 static tables)
  double mt_mbps(size_t k) const {
    return k < mt_ms.size() && mt_ms[k] > 0 ? double(in) / 1e3 / mt_ms[k] : 0.0;
  }
};

double mbps(uint64_t bytes, double ms) { return ms > 0 ? double(bytes) / 1e3 / ms : 0.0; }
double per_s(size_t n, double ms) { return ms > 0 ? double(n) * 1e3 / ms : 0.0; }

std::string fmt(const char* f, double x) {
  char b[64];
  std::snprintf(b, sizeof(b), f, x);
  return b;
}
std::string fmt_mbps(double x) { return x < 10 ? fmt("%.2f", x) : fmt("%.1f", x); }
std::string fmt_u(uint64_t x) { return std::to_string(x); }
std::string fmt_x(double x) { return x < 10 ? fmt("%.2fx", x) : fmt("%.1fx", x); }
std::string fmt_ms(double x) { return x < 10 ? fmt("%.2f", x) : fmt("%.1f", x); }

struct Opts {
  std::vector<int> qualities = {9, 10, 11};
  std::string only;
  size_t max_bytes = 0;
  bool silesia = true, web = true, match = true, synthetic = false;
  std::string silesia_dir, web_dir, match_dir;
  std::string prod_dir;  // --prod-dir DIR: *.json.br production streams (corpus match-v5-new)
  size_t match_sample = 0;
  size_t match_sample_v4 = SIZE_MAX, match_sample_v5 = SIZE_MAX;  // per-version overrides
  int mode = BROTLI_MODE_GENERIC;  // silesia / web / synthetic (match corpora: always text)
  uint32_t lgwin = 22;
  int iters = 1;
  bool profile = false, tier2 = true, validation = false;
  std::vector<int> threads = {8, 16};  // parallel libbrotli baselines (--threads 8,16)
  bool batch = true;                   // json-batch corpus
  uint32_t wave = 0;                   // --batch W: compress_batch waves of W (0 = auto, 1 = compress() per stream)
  uint64_t batch_lo = 150 * 1024, batch_hi = 800 * 1024;
  uint64_t chunk_bytes = 256ull << 20;
  std::string cpu_cache, csv;
  bool sync_stats = true;  // separate timed pass per stream (set_submission_timing)
  bool wave_log = false;   // --wave-log: per compress_batch wave its DP kernel and streams (stderr)
  std::string golden_write, golden_check;
  bool golden_any() const { return !golden_write.empty() || !golden_check.empty(); }
  // Ablation (Milestone 7 Phase B): Compressor::Options overrides (--copt key=value, repeatable)
  // and --match-filter (match corpora keep only the streams inside --batch-range).
  std::vector<std::pair<std::string, std::string>> copts;
  bool match_filter = false;
  std::string dump_parse;  // --dump-parse DIR (requires --batch 1)
  std::string copt_sets;   // --copt-sets FILE (one process, several option sets)
  uint32_t shard_k = 0, shard_n = 1;  // --shard K/N (size-balanced 1/N of the selected streams)
  // Compressor::Options overrides (Phase B tuning sweeps). Starts as Compressor::Options{}, so
  // without tuning flags every GPU run uses the compressor's own defaults; quality / lgwin /
  // profile / wave_size are always set by the bench itself.
  C::Options tune{};
  std::vector<std::string> tune_desc;  // the tuning flags given (header line)
};

// --copt key=value -> vbr::Compressor::Options (ablation / diagnostic knobs; see compressor.h).
void apply_copts(const Opts& o, vbr::Compressor::Options& co) {
  for (const auto& [k, v] : o.copts) {
    const uint32_t u = uint32_t(std::stoul(v, nullptr, 0));
    if (k == "match_r") co.match_r = u;
    else if (k == "match_k") co.match_k = u;
    else if (k == "long_match_r") co.long_match_r = u;
    else if (k == "long_matches") co.long_matches = u != 0;
    else if (k == "long_match_min_bytes") co.long_match_min_bytes = u;
    else if (k == "max_zopfli_len") co.max_zopfli_len = u;
    else if (k == "zopfli_passes") co.zopfli_passes = u;
    else if (k == "zopfli_region_tiles") co.zopfli_region_tiles = u;
    else if (k == "zopfli_tile") co.zopfli_tile = u;
    else if (k == "zopfli_warm") co.zopfli_warm = u;
    else if (k == "zopfli_ncache") co.zopfli_ncache = u;
    else if (k == "zopfli_counters") co.zopfli_counters = u != 0;
    else if (k == "zopfli_tt") co.zopfli_tt = u;
    else if (k == "zopfli_tt_wave") co.zopfli_tt_wave = u;
    else if (k == "zopfli_tt_min_tiles") co.zopfli_tt_min_tiles = u;
    else if (k == "zopfli_tt_skip") co.zopfli_tt_skip = u;
    else if (k == "zopfli_tt_skip_mode") co.zopfli_tt_skip_mode = u;
    else if (k == "zopfli_tt_nokey") co.zopfli_tt_nokey = u != 0;
    else if (k == "zopfli_tt_inflight") co.zopfli_tt_inflight = u;
    else if (k == "zopfli_dp_fast") co.zopfli_dp_fast = u;
    else if (k == "zopfli_prof") co.zopfli_prof = u;
    else if (k == "zopfli_litctx") co.zopfli_litctx = u;
    else if (k == "zopfli_litctx_alpha") co.zopfli_litctx_alpha = std::stof(v);
    else if (k == "short_mask") co.short_mask = u;
    else if (k == "calibrate_costs") co.calibrate_costs = u != 0;
    else if (k == "calibrate_mix") co.calibrate_mix = std::stof(v);
    else if (k == "pass2_mix") co.pass2_mix = std::stof(v);
    else if (k == "dictionary") co.dictionary = u != 0;
    else if (k == "block_split") co.block_split = u != 0;
    else if (k == "context_modeling") co.context_modeling = u != 0;
    else if (k == "distance_params") co.distance_params = u != 0;
    else if (k == "optimize_histograms") co.optimize_histograms = u != 0;
    else if (k == "block_refine") co.block_refine = u;
    else if (k == "block_refine_pre") co.block_refine_pre = u;
    else if (k == "block_refine_post") co.block_refine_post = u;
    else if (k == "block_refine_codes") co.block_refine_codes = u;
    else throw std::invalid_argument("--copt: unknown key " + k);
  }
}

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
  // ctx_fixed: memory in use right after Context::create (staging rings).
  Bench(vbr::Context& ctx, const Opts& o, uint64_t ctx_fixed)
      : ctx_(ctx), o_(o), cache_(o.cpu_cache), ctx_fixed_(ctx_fixed) {
    const uint64_t before = ctx.memory_in_use_bytes();
    if (o_.tier2) {
      const vbr::StaticTables stt = vbr::build_static_tables();
      gst_ = vbr::upload_static_tables(ctx, stt);
      const vbr::PrefixCodeLUT lut = vbr::build_prefix_code_lut();
      lut_buf_ = ctx.create_device_buffer(sizeof(lut));
      ctx.upload(lut_buf_, &lut, sizeof(lut));
      tables_.dict_addr = gst_.dict.address;
      tables_.dict_lut_addr = gst_.lut.address;
      tables_.transforms_addr = gst_.transforms.address;
      tables_.affixes_addr = gst_.affixes.address;
      tables_.prefix_lut_addr = lut_buf_.address;
    }
    bench_bytes_ = ctx.memory_in_use_bytes() - before;
  }
  ~Bench() {
    comp_.reset();
    if (o_.tier2) {
      ctx_.destroy_buffer(lut_buf_);
      vbr::destroy(ctx_, gst_);
    }
  }

  // golden lines "corpus\tfile\tquality\tgpu_sha256\tgpu_size\tinput_sha256"
  std::vector<std::string> golden;

  int failures = 0;
  std::vector<Row> rows;
  std::vector<Total> totals;

  // Ablation diagnostics on stderr: raw per-stage GPU ms (BatchStats::stage_ms, --profile) and
  // the zopfli_dp edge counters (--copt zopfli_counters=1) of a (corpus, quality) total.
  void print_raw(const Total& t) const {
    const C::BatchStats& b = t.bst;
    if (b.streams == 0) return;
    std::fprintf(stderr, "[raw %s q%d] streams %u MB %.3f wall_ms %.1f max_submit_ms %.1f |", t.corpus.c_str(),
                 t.quality, b.streams, double(b.input_bytes) / 1e6, b.total_ms, b.max_submit_ms);
    if (b.waves > 0) {
      std::fprintf(stderr, " waves=%u max_W=%u peak_MiB=%.0f dp_sub=%u dp_tt_sub=%u dp_tiles=%llu dp_tt_tiles=%llu |",
                   b.waves, b.max_wave, double(t.peak_bytes) / 1048576.0, b.dp_submissions, b.dp_tt_submissions,
                   (unsigned long long)b.dp_tiles, (unsigned long long)b.dp_tt_tiles);
    }
    for (uint32_t k = 0; k < C::kNumStages; ++k) {
      if (b.stage_ms[k] > 0.0) std::fprintf(stderr, " %s=%.1f", C::stage_name(k), b.stage_ms[k]);
    }
    std::fprintf(stderr, "\n");
    if (b.zp_counters[0] != 0) {
      static const char* names[16] = {"nodes", "edges", "over_nodes", "over_edges", "rounds", "over_rounds",
                                      "cand_edges", "ring_edges", "short_edges", "edges_gt150", "chunks",
                                      "long_edges", "nodes_r1", "nodes_r2", "nodes_r3", "nodes_r4p"};
      std::fprintf(stderr, "[zpcount %s q%d]", t.corpus.c_str(), t.quality);
      for (int k = 0; k < 16; ++k) std::fprintf(stderr, " %s=%llu", names[k], (unsigned long long)b.zp_counters[k]);
      std::fprintf(stderr, "\n");
    }
    if (b.zp_prof[0] != 0) {
      const std::string tag = "[zpprof " + t.corpus + " q" + std::to_string(t.quality) + "]";
      print_prof(tag.c_str(), b);
    }
  }

  static void add_prof(C::BatchStats& a, const C::BatchStats& b) {
    constexpr size_t nw = sizeof(b.zp_prof) / 8;
    if (b.zp_prof[0] != 0) a.zp_prof[0] = b.zp_prof[0];
    for (size_t k = 1; k < nw; ++k) a.zp_prof[k] += b.zp_prof[k];
  }

  // --copt zopfli_prof=1: per-phase DP clocks, realtime ticks per 4-node chunk, per chunk node
  // (mean over the node's subgroups), and the share of the slot in the subgroup's DP time.
  static void print_prof(const char* tag, const C::BatchStats& b) {
    const uint64_t S = b.zp_prof[0];
    if (S == 0 || S > 512) return;
    const uint32_t waves = uint32_t(512 / S);
    const double chunks = double(b.zp_prof[1 + 15]);
    if (chunks <= 0) return;
    static const char* nm[15] = {"setup", "X1", "B1wait", "X2ring", "probes", "short23", "B2wait",
                                 "scan", "A", "B3wait", "B", "BBwait", "C", "B4wait", "out"};
    double tot = 0;
    for (uint32_t w = 0; w < waves && w < 64; ++w) {
      for (int k = 0; k < 15; ++k) tot += double(b.zp_prof[1 + 16 * w + k]);
    }
    std::fprintf(stderr, "%s subgroup %llu, %.0f chunks, %.1f ticks/chunk (mean subgroup) | ticks/chunk "
                 "node0/1/2/3 (share):", tag, (unsigned long long)S, chunks, tot / waves / chunks);
    for (int k = 0; k < 15; ++k) {
      double nodev[4] = {}, all = 0;
      uint32_t cnt[4] = {};
      for (uint32_t w = 0; w < waves && w < 64; ++w) {
        const uint32_t q = uint32_t(w * S / 128);
        const double v = double(b.zp_prof[1 + 16 * w + k]);
        if (q < 4) {
          nodev[q] += v;
          ++cnt[q];
        }
        all += v;
      }
      if (all == 0) continue;
      std::fprintf(stderr, " %s=", nm[k]);
      for (int q = 0; q < 4; ++q) {
        std::fprintf(stderr, "%s%.1f", q ? "/" : "", cnt[q] ? nodev[q] / cnt[q] / chunks : 0.0);
      }
      std::fprintf(stderr, "(%.1f%%)", 100.0 * all / tot);
    }
    std::fprintf(stderr, "\n");
  }

  void run_corpus(Corpus& c) {
    for (int q : o_.qualities) run_quality(c, q);
    cache_.save();
  }

  // json-batch at quality q: the match-v4 / match-v5 streams already compressed in this run whose
  // size is in [batch_lo, batch_hi]. Rows are copies of the match rows (no GPU / CPU 1T work, no
  // golden lines); only the parallel libbrotli baselines run again, over exactly this subset.
  void run_batch(std::vector<Corpus>& corpora, int q) {
    Total t;
    t.corpus = "json-batch";
    t.quality = q;
    t.mode = BROTLI_MODE_TEXT;
    t.distribution = t.batch = true;
    t.mt_ms.assign(o_.threads.size(), 0.0);
    t.mt_lat_ms.assign(o_.threads.size(), 0.0);
    t.stages.assign(num_cols(), 0.0);
    std::map<std::pair<std::string, std::string>, size_t> idx;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (rows[i].quality == q) idx[{rows[i].corpus, rows[i].file}] = i;
    }
    for (const Total& m : totals) {
      if (m.quality == q && (m.corpus == "match-v4" || m.corpus == "match-v5")) {
        t.ctx_fixed_bytes = m.ctx_fixed_bytes;
        t.comp_fixed_bytes = m.comp_fixed_bytes;
        t.bench_bytes = m.bench_bytes;
      }
    }
    std::vector<Row> sub;
    std::vector<Entry*> ents;
    for (Corpus& c : corpora) {
      if (!c.packed) continue;
      for (Entry& e : c.files) {
        const auto it = idx.find({c.name, e.name});
        if (it == idx.end()) continue;
        const Row& r = rows[it->second];
        if (r.in_size < o_.batch_lo || r.in_size > o_.batch_hi) continue;
        Row x = r;
        x.corpus = t.corpus;
        t.files++;
        t.in += x.in_size;
        t.lib += x.cpu.size;
        t.lib_ms += x.cpu.ms;
        t.invalid_utf8 += e.invalid_utf8;
        if (x.gpu) {
          t.gpu_files++;
          t.gpu_in += x.in_size;
          t.gpu_lib += x.cpu.size;
          t.gpu_lib_ms += x.cpu.ms;
          t.gpu += x.gpu_size;
          t.gpu_ms += x.gpu_ms;
          t.lib_ok += x.v_lib == "ok";
          t.t2_ok += x.v_t2 == "ok";
          if (o_.profile && !x.stages.empty()) {
            t.profiled = true;
            for (size_t s = 0; s < x.stages.size(); ++s) t.stages[s] += x.stages[s];
          }
        }
        sub.push_back(std::move(x));
        ents.push_back(&e);
      }
    }
    const bool waves = o_.wave != 1 && t.gpu_files > 0;
    std::fprintf(stderr, "[json-batch q%d] %zu streams from match-v4 / match-v5 (%sCPU %s)\n", q,
                 sub.size(), waves ? "GPU compress_batch re-run, " : "",
                 o_.threads.empty() ? "nothing" : "parallel baselines");
    if (waves) {
      // The batch figure comes from a real compress_batch run over the subset (chunk by chunk).
      t.gpu_ms = 0.0;
      t.stages.assign(num_cols(), 0.0);
      t.profiled = false;
      comp_.reset();
      comp_ = std::make_unique<C>(ctx_);
      comp_base_ = ctx_.memory_in_use_bytes();
      if (!warm_up(q)) throw std::runtime_error("json-batch: GPU quality unavailable");
    }
    const size_t sub_base = rows.size();
    // Parallel libbrotli over exactly the subset, chunk by chunk (match-v4 order, then match-v5).
    size_t i = 0;
    while (i < ents.size()) {
      size_t j = i;
      uint64_t bytes = 0;
      while (j < ents.size() && (j == i || bytes + sub[j].in_size <= o_.chunk_bytes)) bytes += sub[j++].in_size;
      std::vector<std::vector<uint8_t>> owned;
      owned.reserve(j - i);
      std::vector<std::span<const uint8_t>> data;
      std::vector<Entry> ce;
      for (size_t k = i; k < j; ++k) {
        data.push_back(load(*ents[k], true, owned));
        ce.push_back(*ents[k]);
      }
      if (waves) {
        // gpu_batch works on rows[]: stage the chunk's copies there temporarily.
        std::vector<std::span<const uint8_t>> gd;
        std::vector<size_t> gi;
        const size_t base = rows.size();
        for (size_t k = i; k < j; ++k) {
          if (!sub[k].gpu) continue;
          gd.push_back(data[k - i]);
          gi.push_back(k);
          rows.push_back(sub[k]);
        }
        Total tmp;
        tmp.stages.assign(num_cols(), 0.0);
        gpu_batch(gd, q, base, tmp, false);
        // gpu_ms, st, device memory and the --sync-stats split of the re-run replace the match rows'.
        for (size_t n = 0; n < gi.size(); ++n) sub[gi[n]] = std::move(rows[base + n]);
        rows.resize(base);
        t.gpu_ms += tmp.bst.total_ms;
        t.wave = tmp.wave;
        t.batched = tmp.batched;
        t.peak_bytes = std::max(t.peak_bytes, tmp.peak_bytes);
        C::BatchStats& a = t.bst;
        const C::BatchStats& b = tmp.bst;
        a.streams += b.streams;
        a.waves += b.waves;
        a.max_wave = std::max(a.max_wave, b.max_wave);
        a.multi_block_streams += b.multi_block_streams;
        a.input_bytes += b.input_bytes;
        a.output_bytes += b.output_bytes;
        a.total_ms += b.total_ms;
        a.dp_submissions += b.dp_submissions;
        a.dp_tt_submissions += b.dp_tt_submissions;
        a.dp_tiles += b.dp_tiles;
        a.dp_tt_tiles += b.dp_tt_tiles;
        a.upload_ms += b.upload_ms;
        a.download_ms += b.download_ms;
        a.upload_bytes += b.upload_bytes;
        a.download_bytes += b.download_bytes;
        a.gpu_ms += b.gpu_ms;
        a.max_submit_ms = std::max(a.max_submit_ms, b.max_submit_ms);
        a.submissions += b.submissions;
        a.round_trips += b.round_trips;
        a.queue_waits += b.queue_waits;
        a.split_steps += b.split_steps;
        a.cluster_steps += b.cluster_steps;
        for (uint32_t k = 0; k < C::kNumStages; ++k) a.stage_ms[k] += b.stage_ms[k];
        for (uint32_t k = 0; k < 16; ++k) a.zp_counters[k] += b.zp_counters[k];
        add_prof(a, b);
        if (tmp.profiled) {
          t.profiled = true;
          for (size_t c2 = 0; c2 < t.stages.size() && c2 < tmp.stages.size(); ++c2) t.stages[c2] += tmp.stages[c2];
        }
      }
      cpu_mt(data, ce, q, t.mode, t);
      cache_.save();
      i = j;
    }
    (void)sub_base;
    rows.insert(rows.end(), std::make_move_iterator(sub.begin()), std::make_move_iterator(sub.end()));
    print_raw(t);
    totals.push_back(std::move(t));
  }

 private:
  // Untimed warm-up at quality q (pipelines, first-use allocations). False = q unsupported.
  bool warm_up(int q) {
    std::vector<uint8_t> w(32u << 10);
    std::mt19937 rng(99);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t("abcdefgh ijk\n"[rng() % 13]);
    C::Options co = o_.tune;
    co.quality = q;
    co.lgwin = o_.lgwin;
    co.profile = o_.profile;
    apply_copts(o_, co);
    try {
      (void)comp_->compress(w, co);
    } catch (const std::invalid_argument& e) {
      std::fprintf(stderr, "note: GPU quality %d not available: %s\n", q, e.what());
      return false;
    } catch (const vbr::VulkanError& e) {
      throw FatalGpu(std::string("Vulkan error during warm-up: ") + e.what());
    }
    return true;
  }

  // Stream bytes of entry e (match corpora: read read-only + pack; sha / UTF-8 flag on first use).
  std::span<const uint8_t> load(Entry& e, bool packed, std::vector<std::vector<uint8_t>>& owned) {
    if (!packed) return e.data;
    const std::vector<uint8_t> m = read_file(e.match), t = read_file(e.timeline);
    const bool first = e.sha.empty();
    if (first) e.invalid_utf8 = !valid_utf8(m) || !valid_utf8(t);
    std::vector<uint8_t> s = pack_match(m, t);
    if (o_.max_bytes > 0 && s.size() > o_.max_bytes) s.resize(o_.max_bytes);
    if (s.size() > C::kMaxInput) s.resize(C::kMaxInput);
    if (first) e.sha = sha256_hex(s);
    owned.push_back(std::move(s));
    return owned.back();
  }

  CpuResult cpu_one(std::span<const uint8_t> in, const std::string& sha, int q, int mode) {
    const std::string key = sha + ":" + std::to_string(q) + ":" + std::to_string(o_.lgwin) + mode_suffix(mode);
    CpuResult r;
    if (cache_.get(key, &r)) return r;
    const auto t0 = Clock::now();
    const std::vector<uint8_t> out = lib_compress(in, q, o_.lgwin, mode);
    r.ms = ms_since(t0);
    r.size = out.size();
    r.cached = false;
    cache_.put(key, r);
    return r;
  }

  // libbrotli over the chunk's streams with o_.threads threads: adds the wall time and the sum of
  // the per-stream latencies to t.
  void cpu_mt(std::span<const std::span<const uint8_t>> data, std::span<const Entry> ents, int q,
              int mode, Total& t) {
    t.mt_ms.resize(o_.threads.size(), 0.0);
    t.mt_lat_ms.resize(o_.threads.size(), 0.0);
    for (size_t k = 0; k < o_.threads.size(); ++k) {
      if (o_.threads[k] > 0 && !data.empty())
        cpu_mt_n(data, ents, q, mode, o_.threads[k], t.mt_ms[k], t.mt_lat_ms[k], "[" + t.corpus + " q" + std::to_string(q) + "] ");
    }
  }
  void cpu_mt_n(std::span<const std::span<const uint8_t>> data, std::span<const Entry> ents, int q,
                int mode, int nthreads, double& t_ms, double& t_lat_ms, const std::string& where = "") {
    std::string hashes;
    uint64_t bytes = 0;
    for (size_t i = 0; i < data.size(); ++i) {
      hashes += ents[i].sha;
      bytes += data[i].size();
    }
    const std::string key = sha256_hex(bytes_of(hashes)) + ":" + std::to_string(q) + ":" +
                            std::to_string(o_.lgwin) + ":" + std::to_string(nthreads) +
                            mode_suffix(mode);
    CpuResult wall, lat;
    if (cache_.get("mt:" + key, &wall) && cache_.get("mtlat:" + key, &lat)) {
      t_ms += wall.ms;
      t_lat_ms += lat.ms;
      return;
    }
    std::vector<size_t> order(data.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return data[a].size() > data[b].size(); });  // big first
    std::atomic<size_t> next{0}, done_n{0};
    std::atomic<uint64_t> done_b{0};
    std::atomic<bool> err{false};
    std::vector<double> lat_ms(data.size(), 0.0);
    const auto t0 = Clock::now();
    std::vector<std::thread> th;
    for (int k = 0; k < nthreads; ++k) {
      th.emplace_back([&] {
        for (size_t i; (i = next.fetch_add(1)) < order.size();) {
          try {
            const auto s0 = Clock::now();
            (void)lib_compress(data[order[i]], q, o_.lgwin, mode);
            lat_ms[order[i]] = ms_since(s0);
          } catch (...) {
            err = true;
          }
          done_b += data[order[i]].size();
          ++done_n;
        }
      });
    }
    {  // progress from this thread while the workers run (timing unaffected: it only sleeps)
      Progress prog(where + "libbrotli " + std::to_string(nthreads) + "T", data.size(), bytes);
      while (done_n.load() < data.size()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        prog.tick(done_n.load(), done_b.load());
      }
    }
    for (auto& x : th) x.join();
    wall.ms = ms_since(t0);
    wall.size = bytes;
    if (err) throw std::runtime_error("libbrotli failed in the threaded run");
    lat.size = data.size();
    lat.ms = 0.0;
    for (double x : lat_ms) lat.ms += x;
    cache_.put("mt:" + key, wall);
    cache_.put("mtlat:" + key, lat);
    t_ms += wall.ms;
    t_lat_ms += lat.ms;
  }

  // --dump-parse DIR (with --batch 1): input, GPU stream and the parse the command encoder consumed
  // (Compressor::last_parse_output; single-meta-block streams only) per stream, for offline
  // re-encoding experiments: DIR/<corpus>_<file>_q<q>.{in,br,tok,lit}.
  void dump_parse(std::span<const uint8_t> in, int q, const Row& row) {
    std::vector<uint8_t> tok, lit;
    comp_->last_parse_output(tok, lit);
    const std::string base = o_.dump_parse + "/" + row.corpus + "_" + row.file + "_q" + std::to_string(q);
    fs::create_directories(fs::path(base).parent_path());
    auto put = [&](const std::string& ext, const uint8_t* p, size_t n) {
      std::ofstream f(base + ext, std::ios::binary | std::ios::trunc);
      f.write(reinterpret_cast<const char*>(p), std::streamsize(n));
      if (!f) throw std::runtime_error("cannot write " + base + ext);
    };
    put(".in", in.data(), in.size());
    put(".br", row.br.data(), row.br.size());
    put(".tok", tok.data(), tok.size());
    put(".lit", lit.data(), lit.size());
    // M5 entropy-coding statistics of the stream (Compressor::Stats), one text line.
    const C::Stats& st = row.st;
    const std::string line =
        "block_types " + std::to_string(st.block_types[0]) + " " + std::to_string(st.block_types[1]) + " " +
        std::to_string(st.block_types[2]) + " block_switches " + std::to_string(st.block_switches[0]) + " " +
        std::to_string(st.block_switches[1]) + " " + std::to_string(st.block_switches[2]) + " lit_trees " +
        std::to_string(st.lit_trees) + " npostfix_blocks " + std::to_string(st.npostfix_blocks) +
        " ndirect_blocks " + std::to_string(st.ndirect_blocks) + " ctx_mode " + std::to_string(st.ctx_mode_blocks[0]) +
        " " + std::to_string(st.ctx_mode_blocks[1]) + " " + std::to_string(st.ctx_mode_blocks[2]) + " " +
        std::to_string(st.ctx_mode_blocks[3]) + " tokens " + std::to_string(st.tokens) + "\n";
    put(".st", reinterpret_cast<const uint8_t*>(line.data()), line.size());
  }

  void gpu_one(std::span<const uint8_t> in, int q, Row& row) {
    C::Options co = o_.tune;
    co.quality = q;
    co.lgwin = o_.lgwin;
    co.profile = o_.profile;
    apply_copts(o_, co);
    try {
      const uint64_t before = ctx_.memory_in_use_bytes();
      ctx_.reset_sync_stats();
      for (int it = 0; it < o_.iters; ++it) {
        C::Stats st;
        const auto t0 = Clock::now();
        std::vector<uint8_t> br = comp_->compress(in, co, &st);
        if (it == 0) {
          row.sync0 = ctx_.sync_stats();
          row.ws_bytes = row.sync0.peak_bytes - comp_base_;
          row.delta_bytes = row.sync0.peak_bytes - before;
        }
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
      if (!o_.dump_parse.empty()) dump_parse(in, q, row);
      if (o_.sync_stats) {  // separate timed pass: GPU timestamps around every submission
        ctx_.reset_sync_stats();
        ctx_.set_submission_timing(true);
        std::vector<uint8_t> br;
        try {
          const auto t0 = Clock::now();
          br = comp_->compress(in, co);
          row.t_wall_ms = ms_since(t0);
        } catch (...) {
          ctx_.set_submission_timing(false);
          throw;
        }
        ctx_.set_submission_timing(false);
        row.sync1 = ctx_.sync_stats();
        row.timed = row.sync1.timed_submissions > 0;
        if (br != row.br) throw std::runtime_error("timed (--sync-stats) pass output differs");
      }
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
    verify_row(in, q, row);
    if (o_.profile) row.stages = stage_cols(row.st.stage_ms, row.gpu_ms);
  }

  // sha256 + libbrotli decode check of row.br.
  void verify_row(std::span<const uint8_t> in, int q, Row& row) {
    row.gpu_sha = sha256_hex(row.br);
    const auto dec = vbr::oracle::decompress(row.br, in.size() + 1);
    if (dec && dec->size() == in.size() && std::equal(dec->begin(), dec->end(), in.begin())) {
      row.v_lib = "ok";
    } else {
      row.v_lib = dec ? "MISMATCH" : "REJECTED";
      ++failures;
      std::fprintf(stderr, "FAIL %s q%d: libbrotli decode %s\n", row.file.c_str(), q, row.v_lib.c_str());
    }
  }

  // --batch W > 1: the streams data[k] -> rows[begin + k] through Compressor::compress_batch.
  // Buffers are pre-sized (Compressor::reserve for the largest stream) and one untimed warm-up
  // batch with the largest stream runs first; the timed figure is the wall clock of the whole
  // compress_batch call (upload + GPU + readback), shared by the streams in proportion to size.
  // verify = false: only compare with the rows' existing sha256 (json-batch re-run).
  bool gpu_batch(std::span<const std::span<const uint8_t>> data, int q, size_t begin, Total& t,
                 bool verify) {
    if (data.empty()) return true;
    C::Options co = o_.tune;
    co.quality = q;
    co.lgwin = o_.lgwin;
    co.profile = o_.profile;
    apply_copts(o_, co);
    co.wave_size = o_.wave;
    size_t big = 0;
    uint64_t bytes = 0;
    for (size_t k = 0; k < data.size(); ++k) {
      if (data[k].size() > data[big].size()) big = k;
      bytes += data[k].size();
    }
    std::vector<std::vector<uint8_t>> out;
    C::BatchStats bs, tbs;
    vbr::SyncStats tss{};
    double wall = 0.0, twall = 0.0;
    uint32_t W = 0;
    uint64_t peak = 0;
    try {
      ctx_.reset_sync_stats();  // peak_bytes: high-water mark of reserve + warm-up + the batch
      W = comp_->reserve(uint32_t(data[big].size()), co, o_.wave);
      const std::span<const uint8_t> one[1] = {data[big]};
      (void)comp_->compress_batch(one, co);  // untimed warm-up
      const auto t0 = Clock::now();
      out = comp_->compress_batch(data, co, &bs);
      wall = ms_since(t0);
      peak = ctx_.sync_stats().peak_bytes;
      if (o_.sync_stats) {  // separate timed pass: GPU timestamps around every submission
        ctx_.reset_sync_stats();
        ctx_.set_submission_timing(true);
        std::vector<std::vector<uint8_t>> out2;
        try {
          const auto t1 = Clock::now();
          out2 = comp_->compress_batch(data, co, &tbs);
          twall = ms_since(t1);
        } catch (...) {
          ctx_.set_submission_timing(false);
          throw;
        }
        ctx_.set_submission_timing(false);
        tss = ctx_.sync_stats();
        if (out2 != out) throw std::runtime_error("timed (--sync-stats) compress_batch output differs");
      }
    } catch (const std::invalid_argument& e) {
      for (size_t k = 0; k < data.size(); ++k) {
        Row& r = rows[begin + k];
        if (q == 9) {
          r.gpu_note = std::string("FAIL: ") + e.what();
          ++failures;
        } else {
          r.gpu_note = "n/a";
        }
      }
      return false;
    } catch (const vbr::VulkanError& e) {
      throw FatalGpu(std::string("Vulkan error in compress_batch: ") + e.what());
    } catch (const std::exception& e) {
      for (size_t k = 0; k < data.size(); ++k) rows[begin + k].gpu_note = std::string("FAIL: ") + e.what();
      failures += int(data.size());
      std::fprintf(stderr, "FAIL compress_batch q%d: %s\n", q, e.what());
      return false;
    }
    t.wave = o_.wave;
    t.batched = true;
    t.peak_bytes = std::max(t.peak_bytes, peak);
    C::BatchStats& a = t.bst;
    a.streams += bs.streams;
    a.waves += bs.waves;
    a.max_wave = std::max(a.max_wave, bs.max_wave);
    a.dp_submissions += bs.dp_submissions;
    a.dp_tt_submissions += bs.dp_tt_submissions;
    a.dp_tiles += bs.dp_tiles;
    a.dp_tt_tiles += bs.dp_tt_tiles;
    a.multi_block_streams += bs.multi_block_streams;
    a.input_bytes += bs.input_bytes;
    a.output_bytes += bs.output_bytes;
    a.total_ms += wall;
    a.upload_ms += bs.upload_ms;
    a.download_ms += bs.download_ms;
    a.upload_bytes += bs.upload_bytes;
    a.download_bytes += bs.download_bytes;
    a.gpu_ms += bs.gpu_ms;
    a.max_submit_ms = std::max(a.max_submit_ms, bs.max_submit_ms);
    a.submissions += bs.submissions;
    a.round_trips += bs.round_trips;
    a.queue_waits += bs.queue_waits;
    a.split_steps += bs.split_steps;
    a.cluster_steps += bs.cluster_steps;
    for (uint32_t k = 0; k < C::kNumStages; ++k) a.stage_ms[k] += bs.stage_ms[k];
    for (uint32_t k = 0; k < 16; ++k) a.zp_counters[k] += bs.zp_counters[k];
    add_prof(a, bs);
    if (o_.profile) {
      t.profiled = true;
      const std::vector<double> v = stage_cols(bs.stage_ms, wall);
      if (t.stages.size() < v.size()) t.stages.resize(v.size(), 0.0);
      for (size_t c = 0; c < v.size(); ++c) t.stages[c] += v[c];
    }
    // Device memory per stream: the chunk's peak in-use above the post-constructor level is the
    // W wave slots (+ wave-shared scratch), all sized for the chunk's largest stream; divided by W
    // and attributed to each stream by bytes (x n / largest n).
    const uint64_t slots = peak > comp_base_ ? peak - comp_base_ : 0;
    const uint32_t Wmax = std::max(W, bs.max_wave);  // auto W: smaller streams run in larger waves
    const double per_slot = Wmax ? double(slots) / double(Wmax) : 0.0;
    for (size_t k = 0; k < data.size(); ++k) {
      Row& r = rows[begin + k];
      r.ws_bytes = data[big].empty() ? 0 : uint64_t(per_slot * double(data[k].size()) / double(data[big].size()));
      r.delta_bytes = 0;
    }
    if (o_.sync_stats) attribute_batch(data, co, tbs, tss, twall, begin);
    if (o_.wave_log) log_waves(data, co, bs, begin, q);
    for (size_t k = 0; k < data.size(); ++k) {
      Row& r = rows[begin + k];
      r.gpu_ms = bytes ? wall * double(data[k].size()) / double(bytes) : 0.0;
      r.st = bs.stream[k];
      if (verify) {
        r.gpu = true;
        r.br = std::move(out[k]);
        r.gpu_size = r.br.size();
        verify_row(data[k], q, r);
      } else if (sha256_hex(out[k]) != r.gpu_sha || out[k].size() != r.gpu_size) {
        ++failures;
        std::fprintf(stderr, "FAIL %s q%d: json-batch compress_batch output differs from the match run\n",
                     r.file.c_str(), q);
      }
    }
    return true;
  }

  // --sync-stats in batch mode: splits the timed compress_batch pass (wall twall, SyncStats ss of
  // the whole chunk) over its streams rows[begin + k]. Waves are reconstructed from bs.wave with
  // compress_batch's own order (stable sort: single-meta-block streams first, ascending size; W
  // from bs.wave[w].streams); every time component of the chunk goes to the waves in proportion
  // to their wall clock (BatchStats::Wave::wall_ms) and within a wave to its streams by bytes.
  // MB moved: by bytes over the chunk. Round trips: the wave's host waits (its submissions + its
  // share of the downloads) divided by its streams; waits by kind likewise. If the waves cannot
  // be matched (should not happen), the whole chunk is treated as one wave (pure byte share).
  // --wave-log: compress_batch's waves (same order reconstruction as attribute_batch).
  void log_waves(std::span<const std::span<const uint8_t>> data, const C::Options& co,
                 const C::BatchStats& bs, size_t begin, int q) const {
    const size_t n = data.size();
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    auto multi = [&](uint32_t i) { return data[i].size() > co.block_size; };
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      const bool ma = multi(a), mb = multi(b);
      if (ma != mb) return !ma;
      return data[a].size() < data[b].size();
    });
    size_t i = 0;
    for (size_t w = 0; w < bs.wave.size(); ++w) {
      const C::BatchStats::Wave& bw = bs.wave[w];
      std::string f;
      for (size_t k = 0; k < bw.streams && i < n; ++k, ++i) {
        const Row& r = rows[begin + order[i]];
        f += " " + r.file + "(" + std::to_string(data[order[i]].size()) + ")";
      }
      std::fprintf(stderr, "[wave %s q%d #%zu] W=%u max_n=%u blocks=%u dp_tiles=%u kernel=%s max_submit_ms=%.1f:%s\n",
                   rows[begin].corpus.c_str(), q, w, bw.streams, bw.max_n, bw.blocks, bw.dp_tiles,
                   bw.dp_tt != 0 ? ("tt" + std::to_string(bw.dp_tt)).c_str() : "dp", bw.max_submit_ms, f.c_str());
    }
  }

  void attribute_batch(std::span<const std::span<const uint8_t>> data, const C::Options& co,
                       const C::BatchStats& bs, const vbr::SyncStats& ss, double twall, size_t begin) {
    const size_t n = data.size();
    uint64_t bytes = 0;
    for (const auto& d : data) bytes += d.size();
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    auto multi = [&](uint32_t i) { return data[i].size() > co.block_size; };
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      const bool ma = multi(a), mb = multi(b);
      if (ma != mb) return !ma;
      return data[a].size() < data[b].size();
    });
    struct WaveShare {
      size_t first = 0, count = 0;
      uint64_t bytes = 0;
      double wall = 0, rt = 0, sub = 0, dl = 0;  // host waits: all / compute submissions / downloads
    };
    std::vector<WaveShare> waves;
    bool ok = true;
    {
      size_t i = 0;
      for (const C::BatchStats::Wave& bw : bs.wave) {
        WaveShare w;
        w.first = i;
        w.count = bw.streams;
        if (w.count == 0 || i + w.count > n) {
          ok = false;
          break;
        }
        uint32_t mx = 0;
        for (size_t k = i; k < i + w.count; ++k) {
          w.bytes += data[order[k]].size();
          mx = std::max<uint32_t>(mx, uint32_t(data[order[k]].size()));
        }
        ok &= w.bytes == bw.bytes && mx == bw.max_n;
        w.wall = bw.wall_ms;
        // Host waits of the wave: its compute sync points (queued submissions: readbacks and
        // queue-depth waits, not one per submission) + its one output download.
        w.rt = double(bw.round_trips);
        w.sub = double(bw.round_trips > 0 ? bw.round_trips - 1 : 0);
        w.dl = bw.round_trips > 0 ? 1.0 : 0.0;
        waves.push_back(w);
        i += w.count;
      }
      ok &= i == n && !waves.empty();
    }
    if (ok) {
      // Host waits outside the waves (none expected): spread evenly per wave.
      double in_waves = 0;
      for (const WaveShare& w : waves) in_waves += w.rt;
      const double extra = (double(bs.round_trips) - in_waves) / double(waves.size());
      for (WaveShare& w : waves) {
        w.rt += extra;
        w.dl += extra;
      }
    } else {
      std::fprintf(stderr, "note: batch time split: waves not matched, attributing by bytes only\n");
      waves.assign(1, WaveShare{0, n, bytes, 1.0, double(bs.round_trips),
                                double(bs.round_trips) - double(bs.wave.size()), double(bs.wave.size())});
    }
    double wall_sum = 0, rt_sum = 0;
    for (const WaveShare& w : waves) {
      wall_sum += w.wall;
      rt_sum += w.rt;
    }
    // compress_batch moves data through host-visible buffers, not the staging ring: transfer =
    // BatchStats upload_ms (host packing; the device copy rides in each wave's first submission)
    // + download_ms (output-download submissions incl. their waits + unpacking). The rest of the
    // wall clock: GPU compute = timestamps of every submission (incl. the download copies, also
    // inside download_ms: microseconds per wave), sync = the other blocked time, host = the rest.
    const double up = bs.upload_ms, dn = bs.download_ms;
    const double compute = ss.gpu_ms;
    const double sync = ss.wait_ms - dn - compute;
    const double host = twall - ss.wait_ms - up;
    for (const WaveShare& w : waves) {
      const double fw = wall_sum > 0 ? w.wall / wall_sum : 0.0;
      const double fr = rt_sum > 0 ? w.rt / rt_sum : 0.0;
      for (size_t k = w.first; k < w.first + w.count; ++k) {
        const uint32_t idx = order[k];
        Row& r = rows[begin + idx];
        const double nb = double(data[idx].size());
        const double s = w.bytes ? fw * nb / double(w.bytes) : 0.0;  // time share
        const double sb = bytes ? nb / double(bytes) : 0.0;            // byte share of the chunk
        r.battr = r.timed = true;
        r.t_wall_ms = twall * s;
        r.b_total = twall * s;
        r.b_up_ms = up * s;
        r.b_dn_ms = dn * s;
        r.b_up_mb = double(bs.upload_bytes) / 1e6 * sb;
        r.b_dn_mb = double(bs.download_bytes) / 1e6 * sb;
        r.b_compute = compute * s;
        r.b_sync = sync * s;
        r.b_host = host * s;
        r.b_gpu_exec = ss.gpu_ms * s;
        r.b_rt = w.rt / double(w.count);
        r.b_sw = w.sub / double(w.count);
        r.b_uw = double(ss.upload_waits) * fr / double(w.count);
        r.b_dw = (w.dl + double(ss.download_waits) * fr) / double(w.count);
      }
    }
  }

  // Tier-2 GPU decode of every GPU stream in rows[begin, begin + data.size()) (one chunk).
  void tier2_verify(size_t begin, std::span<const std::span<const uint8_t>> data, const Corpus& c) {
    std::vector<vbr::BatchInput> in;
    std::vector<size_t> idx;
    for (size_t k = 0; k < data.size(); ++k) {
      Row& r = rows[begin + k];
      if (!r.gpu) continue;
      in.push_back({r.br, uint32_t(std::max<uint64_t>(r.in_size, 1))});
      idx.push_back(k);
    }
    if (in.empty()) return;
    std::vector<vbr::Tier2Output> out;
    try {
      // A decoder per chunk: its buffers are freed before the next chunk's compressions, so they
      // never show up in the per-stream device-memory numbers.
      vbr::Tier2Decoder t2(ctx_, tables_);
      out = t2.decode(in);
    } catch (const vbr::VulkanError& e) {
      throw FatalGpu(std::string("Vulkan error in the Tier-2 decoder: ") + e.what());
    } catch (const std::exception& e) {
      for (size_t k : idx) rows[begin + k].v_t2 = "ERROR";
      failures += int(idx.size());
      std::fprintf(stderr, "FAIL tier2 decode (%s): %s\n", c.name.c_str(), e.what());
      return;
    }
    for (size_t n = 0; n < idx.size(); ++n) {
      Row& r = rows[begin + idx[n]];
      const std::span<const uint8_t> src = data[idx[n]];
      const bool ok = out[n].result.status == VBR_DEC_OK && out[n].bytes.size() == src.size() &&
                      std::equal(src.begin(), src.end(), out[n].bytes.begin());
      r.v_t2 = ok ? "ok" : "FAIL(status " + std::to_string(out[n].result.status) + ")";
      if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s q%d: Tier-2 decode status %u out_size %u (expected %llu)\n",
                     r.file.c_str(), r.quality, out[n].result.status, out[n].result.out_size,
                     (unsigned long long)r.in_size);
      }
    }
  }

  void run_quality(Corpus& c, int q) {
    std::fprintf(stderr, "[%s q%d] %zu streams, libbrotli mode %s\n", c.name.c_str(), q,
                 c.files.size(), mode_name(c.mode));
    // A fresh Compressor per (corpus, quality): its buffers only grow, so this keeps the
    // per-stream memory numbers of one corpus independent of the previous ones.
    comp_.reset();
    const uint64_t before_ctor = ctx_.memory_in_use_bytes();
    comp_ = std::make_unique<C>(ctx_);
    comp_base_ = ctx_.memory_in_use_bytes();
    const bool gpu_q = warm_up(q);
    Total t;
    t.ctx_fixed_bytes = ctx_fixed_;
    t.comp_fixed_bytes = comp_base_ - before_ctor;
    t.bench_bytes = bench_bytes_;
    t.corpus = c.name;
    t.quality = q;
    t.mode = c.mode;
    t.distribution = c.distribution;
    t.batch = c.batch;
    t.mt_ms.assign(o_.threads.size(), 0.0);
    t.mt_lat_ms.assign(o_.threads.size(), 0.0);
    t.stages.assign(num_cols(), 0.0);
    size_t i = 0;
    while (i < c.files.size()) {
      // Chunk [i, j): about o_.chunk_bytes of input.
      size_t j = i;
      uint64_t est = 0;
      while (j < c.files.size()) {
        const uint64_t e = c.packed ? c.files[j].est : c.files[j].data.size();
        if (j > i && est + e > o_.chunk_bytes) break;
        est += e;
        ++j;
      }
      std::vector<std::vector<uint8_t>> owned;
      owned.reserve(j - i);
      std::vector<std::span<const uint8_t>> data;
      std::vector<Entry> fents;  // --match-filter: the chunk's entries that are kept
      for (size_t k = i; k < j; ++k) {
        const std::span<const uint8_t> in = load(c.files[k], c.packed, owned);
        if (o_.match_filter && c.packed && (in.size() < o_.batch_lo || in.size() > o_.batch_hi)) continue;
        data.push_back(in);
        fents.push_back(c.files[k]);
      }
      const size_t begin = rows.size();
      uint64_t chunk_bytes = 0;
      const bool waves = o_.wave != 1;
      uint64_t chunk_total = 0;
      for (const auto& d : data) chunk_total += d.size();
      const std::string where = "[" + c.name + " q" + std::to_string(q) + "] streams " + std::to_string(i) + ".." +
                                std::to_string(j - 1);
      Progress prog(where + (gpu_q && !waves ? " libbrotli 1T + GPU" : " libbrotli 1T"), data.size(), chunk_total);
      for (size_t k = 0; k < data.size(); ++k) {
        const Entry& fe = fents[k];
        const std::span<const uint8_t> in = data[k];
        chunk_bytes += in.size();
        Row r;
        r.corpus = c.name;
        r.file = fe.name;
        r.quality = q;
        r.mode = c.mode;
        r.in_size = in.size();
        r.in_sha = fe.sha;
        r.cpu = cpu_one(in, fe.sha, q, c.mode);
        if (!gpu_q) r.gpu_note = "n/a";
        else if (!waves) gpu_one(in, q, r);
        rows.push_back(std::move(r));
        prog.tick(k + 1, chunk_bytes);
      }
      prog.finish();
      if (gpu_q && waves) {
        Heartbeat hb(where + " GPU compress_batch (" + fmt("%.1f MiB", double(chunk_total) / 1048576.0) + ")");
        gpu_batch(data, q, begin, t, true);
      }
      for (size_t k = begin; k < rows.size(); ++k) {
        Row& r = rows[k];
        if (o_.tier2) r.v_t2 = r.gpu ? "pending" : "n/a";
        else if (r.gpu) r.v_t2 = "skipped";
        if (!c.distribution) {
          std::fprintf(stderr, "  %-32s %10llu lib %10llu %8.1f ms%s | gpu %s\n", r.file.c_str(),
                       (unsigned long long)r.in_size, (unsigned long long)r.cpu.size, r.cpu.ms,
                       r.cpu.cached ? " (cached)" : "",
                       r.gpu ? (fmt_u(r.gpu_size) + " " + fmt("%.1f ms", r.gpu_ms) + " " + r.v_lib).c_str()
                             : r.gpu_note.c_str());
        }
      }
      if (o_.tier2) tier2_verify(begin, data, c);
      size_t ok_lib = 0, ok_t2 = 0, ngpu = 0;
      for (size_t k = begin; k < rows.size(); ++k) {
        Row& r = rows[k];
        if (o_.golden_any()) {
          golden.push_back(r.corpus + "\t" + r.file + "\t" + std::to_string(r.quality) + "\t" +
                           (r.gpu ? r.gpu_sha : std::string("n/a")) + "\t" +
                           (r.gpu ? std::to_string(r.gpu_size) : std::string("n/a")) + "\t" + r.in_sha);
        }
        r.br.clear();
        r.br.shrink_to_fit();
        t.files++;
        t.in += r.in_size;
        t.lib += r.cpu.size;
        t.lib_ms += r.cpu.ms;
        if (!r.gpu) continue;
        ++ngpu;
        ok_lib += r.v_lib == "ok";
        ok_t2 += r.v_t2 == "ok";
        t.gpu_files++;
        t.gpu_in += r.in_size;
        t.gpu_lib += r.cpu.size;
        t.gpu_lib_ms += r.cpu.ms;
        t.gpu += r.gpu_size;
        t.gpu_ms += r.gpu_ms;
        if (o_.profile) {
          t.profiled = true;
          for (size_t s = 0; s < r.stages.size(); ++s) t.stages[s] += r.stages[s];
        }
      }
      t.lib_ok += ok_lib;
      t.t2_ok += ok_t2;
      cpu_mt(data, std::span<const Entry>(fents), q, c.mode, t);
      if (c.distribution) {
        std::fprintf(stderr, "  streams %zu..%zu (%.1f MiB): gpu %zu, libbrotli-decode ok %zu, tier2 ok %zu\n",
                     i, j - 1, double(chunk_bytes) / 1048576.0, ngpu, ok_lib, ok_t2);
      }
      i = j;
      cache_.save();
    }
    for (const Entry& e : c.files) t.invalid_utf8 += e.invalid_utf8;
    print_raw(t);
    totals.push_back(std::move(t));
  }

  vbr::Context& ctx_;
  const Opts& o_;
  CpuCache cache_;
  uint64_t ctx_fixed_ = 0, bench_bytes_ = 0, comp_base_ = 0;
  std::unique_ptr<C> comp_;
  vbr::GpuStaticTables gst_{};
  vbr::Buffer lut_buf_{};
  vbr::DecodeTables tables_{};
};

// ---- reporting ---------------------------------------------------------------------------------
std::string pct(uint64_t a, uint64_t b) { return b ? fmt("%.2f", 100.0 * double(a) / double(b)) : "-"; }

// Nearest-rank percentile of a sorted vector.
double pctl(const std::vector<double>& v, double p) {
  if (v.empty()) return 0.0;
  size_t k = size_t(p / 100.0 * double(v.size()) + 0.999999);
  k = std::clamp<size_t>(k, 1, v.size());
  return v[k - 1];
}

void print_file_table(const Opts& o, const std::vector<Row>& rows, const Total& t) {
  std::printf("\n### %s, quality %d (lgwin %u, libbrotli mode %s)\n\n", t.corpus.c_str(), t.quality,
              o.lgwin, mode_name(t.mode));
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
                  (unsigned long long)r.in_size, (unsigned long long)r.cpu.size, r.gpu_note.c_str(),
                  fmt_mbps(cm).c_str());
    }
  }
  const double cm = mbps(t.in, t.lib_ms);
  if (t.gpu_files > 0) {
    const bool partial = t.gpu_files != t.files;
    std::printf("| **TOTAL**%s | %llu | %llu | %llu | %s | %s | %s | %s | | |\n",
                partial ? " (GPU subset)" : "", (unsigned long long)t.in, (unsigned long long)t.lib,
                (unsigned long long)t.gpu, pct(t.gpu, t.gpu_lib).c_str(), fmt_mbps(cm).c_str(),
                fmt_mbps(mbps(t.gpu_in, t.gpu_ms)).c_str(),
                t.gpu_ms > 0 ? fmt_x(t.gpu_lib_ms / t.gpu_ms).c_str() : "-");
  } else {
    std::printf("| **TOTAL** | %llu | %llu | n/a | n/a | %s | n/a | n/a | | |\n",
                (unsigned long long)t.in, (unsigned long long)t.lib, fmt_mbps(cm).c_str());
  }
}

// Compressed KiB (1024 bytes) per stream = per match.json.br pair for the match corpora.
struct PairStats {
  size_t n = 0, ng = 0;
  double raw_mean = 0, lib_mean = 0, gpu_mean = 0, diff_mean = 0;  // diff over the GPU subset
  double lib_p50 = 0, lib_p90 = 0, gpu_p50 = 0, gpu_p90 = 0;
};
PairStats pair_stats(const std::vector<Row>& rows, const Total& t) {
  PairStats ps;
  std::vector<double> lib, gpu;
  double raw = 0, diff = 0;
  for (const Row& r : rows) {
    if (r.corpus != t.corpus || r.quality != t.quality) continue;
    raw += double(r.in_size) / 1024.0;
    lib.push_back(double(r.cpu.size) / 1024.0);
    if (r.gpu) {
      gpu.push_back(double(r.gpu_size) / 1024.0);
      diff += (double(r.gpu_size) - double(r.cpu.size)) / 1024.0;
    }
  }
  ps.n = lib.size();
  ps.ng = gpu.size();
  if (ps.n) {
    ps.raw_mean = raw / double(ps.n);
    for (double x : lib) ps.lib_mean += x / double(ps.n);
  }
  if (ps.ng) {
    for (double x : gpu) ps.gpu_mean += x / double(ps.ng);
    ps.diff_mean = diff / double(ps.ng);
  }
  std::sort(lib.begin(), lib.end());
  std::sort(gpu.begin(), gpu.end());
  ps.lib_p50 = pctl(lib, 50);
  ps.lib_p90 = pctl(lib, 90);
  ps.gpu_p50 = pctl(gpu, 50);
  ps.gpu_p90 = pctl(gpu, 90);
  return ps;
}

void print_pair_header() {
  std::printf("| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | "
              "vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | %% of libbrotli |\n");
  std::printf("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
}
void print_pair_row(const std::vector<Row>& rows, const Total& t) {
  const PairStats ps = pair_stats(rows, t);
  if (ps.ng) {
    std::printf("| %d | %s | %zu | %.1f | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %+.2f%s | %s |\n",
                t.quality, t.corpus.c_str(), ps.n, ps.raw_mean, ps.lib_mean, ps.lib_p50, ps.lib_p90,
                ps.gpu_mean, ps.gpu_p50, ps.gpu_p90, ps.diff_mean,
                ps.ng != ps.n ? " (GPU subset)" : "", pct(t.gpu, t.gpu_lib).c_str());
  } else {
    std::printf("| %d | %s | %zu | %.1f | %.2f | %.2f | %.2f | n/a | n/a | n/a | n/a | n/a |\n",
                t.quality, t.corpus.c_str(), ps.n, ps.raw_mean, ps.lib_mean, ps.lib_p50, ps.lib_p90);
  }
}

void print_distribution(const Opts& o, const std::vector<Row>& rows, const Total& t) {
  std::printf("\n### %s, quality %d (lgwin %u, libbrotli mode %s): distribution over %zu streams\n\n",
              t.corpus.c_str(), t.quality, o.lgwin, mode_name(t.mode), t.files);
  if (t.batch) {
    std::printf("**Batch throughput** (%zu streams, %.1f MB, whole batch, wall clock): GPU %s MB/s "
                "(%s)", t.files, double(t.in) / 1e6,
                t.gpu_files ? fmt_mbps(mbps(t.gpu_in, t.gpu_ms)).c_str() : "n/a",
                t.batched ? fmt(t.wave != 0 ? "Compressor::compress_batch, W <= %.0f, incl. upload + readback"
                                            : "Compressor::compress_batch, auto W <= %.0f, incl. upload + readback",
                                double(t.wave != 0 ? t.wave : t.bst.max_wave)).c_str()
                           : "sequential compress() calls");
    for (size_t k = 0; k < o.threads.size(); ++k) {
      std::printf(", CPU %dT %s MB/s", o.threads[k], fmt_mbps(t.mt_mbps(k)).c_str());
    }
    std::printf(", CPU 1T %s MB/s\n\n", fmt_mbps(mbps(t.in, t.lib_ms)).c_str());
  }
  std::printf("Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):\n\n");
  print_pair_header();
  print_pair_row(rows, t);
  std::printf("\n");
  std::vector<double> p, cpu_m, gpu_m, sizes;
  std::vector<const Row*> worst;
  for (const Row& r : rows) {
    if (r.corpus != t.corpus || r.quality != t.quality) continue;
    cpu_m.push_back(mbps(r.in_size, r.cpu.ms));
    sizes.push_back(double(r.in_size));
    if (!r.gpu) continue;
    p.push_back(r.cpu.size ? 100.0 * double(r.gpu_size) / double(r.cpu.size) : 0.0);
    gpu_m.push_back(mbps(r.in_size, r.gpu_ms));
    worst.push_back(&r);
  }
  for (auto* v : {&p, &cpu_m, &gpu_m, &sizes}) std::sort(v->begin(), v->end());
  std::printf("| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU "
              "bytes | %% of libbrotli (total) | per-file %% p10 | p50 | p90 | max | CPU MB/s p50 | "
              "GPU MB/s p50 | libbrotli decode | Tier-2 decode |\n");
  std::printf("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|\n");
  const std::string sz = fmt("%.0f", pctl(sizes, 10) / 1024) + " / " + fmt("%.0f", pctl(sizes, 50) / 1024) +
                         " / " + fmt("%.0f", pctl(sizes, 90) / 1024) + " / " +
                         fmt("%.0f", sizes.empty() ? 0.0 : sizes.back() / 1024);
  if (t.gpu_files > 0) {
    std::printf("| %zu | %llu | %s | %llu | %llu | %s%s | %.2f | %.2f | %.2f | %.2f | %s | %s | %zu/%zu ok | %s |\n",
                t.files, (unsigned long long)t.in, sz.c_str(), (unsigned long long)t.lib,
                (unsigned long long)t.gpu, pct(t.gpu, t.gpu_lib).c_str(),
                t.gpu_files != t.files ? " (GPU subset)" : "", pctl(p, 10), pctl(p, 50), pctl(p, 90),
                p.back(), fmt_mbps(pctl(cpu_m, 50)).c_str(), fmt_mbps(pctl(gpu_m, 50)).c_str(),
                t.lib_ok, t.gpu_files,
                o.tier2 ? (std::to_string(t.t2_ok) + "/" + std::to_string(t.gpu_files) + " ok").c_str()
                        : "skipped");
  } else {
    std::printf("| %zu | %llu | %s | %llu | n/a | n/a | n/a | n/a | n/a | n/a | %s | n/a | n/a | n/a |\n",
                t.files, (unsigned long long)t.in, sz.c_str(), (unsigned long long)t.lib,
                fmt_mbps(pctl(cpu_m, 50)).c_str());
  }
  if (t.invalid_utf8) {
    std::printf("\nnote: %zu %s source file pair(s) are not valid UTF-8 (bytes passed through unescaped)\n",
                t.invalid_utf8, t.corpus.c_str());
  }
  if (worst.empty()) return;
  std::sort(worst.begin(), worst.end(), [](const Row* a, const Row* b) {
    return double(a->gpu_size) * double(b->cpu.size) > double(b->gpu_size) * double(a->cpu.size);
  });
  std::printf("\nWorst %zu by %% of libbrotli:\n\n| mid | size | libbrotli | vbrotli GPU | %% of libbrotli |\n"
              "|---|---:|---:|---:|---:|\n",
              std::min<size_t>(5, worst.size()));
  for (size_t k = 0; k < worst.size() && k < 5; ++k) {
    const Row& r = *worst[k];
    std::printf("| %s | %llu | %llu | %llu | %s |\n", r.file.c_str(), (unsigned long long)r.in_size,
                (unsigned long long)r.cpu.size, (unsigned long long)r.gpu_size,
                pct(r.gpu_size, r.cpu.size).c_str());
  }
}

// --batch W > 1: Compressor::BatchStats per (corpus, quality).
void print_waves(const Opts& o, const std::vector<Total>& totals) {
  bool any = false;
  for (const Total& t : totals) any |= t.batched && t.bst.waves > 0;
  if (!any) return;
  std::printf("\n### GPU batch waves (Compressor::compress_batch, --batch %s; timed runs only)\n\n",
              o.wave != 0 ? std::to_string(o.wave).c_str() : "auto");
  std::printf("| quality | corpus | streams | waves | max W | multi-block streams | MB | wall ms | MB/s | "
              "upload ms | upload MB | download ms | download MB | submissions / wave | round trips / wave | "
              "of which queue waits / wave | "
              "split steps / wave | cluster steps / wave | max submission ms |\n");
  std::printf("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q || !t.batched || t.bst.waves == 0) continue;
      const C::BatchStats& b = t.bst;
      const double w = double(b.waves);
      std::printf("| %d | %s | %u | %u | %u | %u | %.1f | %.1f | %s | %.1f | %.1f | %.1f | %.2f | %.1f | %.1f | "
                  "%.1f | %.1f | %.1f | %.1f |\n",
                  q, t.corpus.c_str(), b.streams, b.waves, b.max_wave, b.multi_block_streams,
                  double(b.input_bytes) / 1e6, b.total_ms, fmt_mbps(mbps(b.input_bytes, b.total_ms)).c_str(),
                  b.upload_ms, double(b.upload_bytes) / 1e6, b.download_ms, double(b.download_bytes) / 1e6,
                  b.submissions / w, b.round_trips / w, b.queue_waits / w, b.split_steps / w, b.cluster_steps / w,
                  b.max_submit_ms);
    }
  }
}

// Per-stream time split of the timed (--sync-stats) pass (vbr::SyncStats):
//   transfer      = host blocked in upload / download staging waits
//   GPU compute   = GPU execution (timestamps) of the non-transfer submissions (submit_and_wait)
//   sync overhead = remaining blocked time (submit_and_wait waits - GPU compute)
//   host          = compress() wall - all blocked time
struct TimeSplit {
  double total = 0, transfer = 0, up_ms = 0, dn_ms = 0, up_mb = 0, dn_mb = 0, compute = 0, sync = 0,
         host = 0;
};
TimeSplit time_split(const Row& r) {
  TimeSplit t;
  if (r.battr) {  // batch mode: the stream's attributed share (Bench::attribute_batch)
    t.total = r.b_total;
    t.up_ms = r.b_up_ms;
    t.dn_ms = r.b_dn_ms;
    t.transfer = t.up_ms + t.dn_ms;
    t.up_mb = r.b_up_mb;
    t.dn_mb = r.b_dn_mb;
    t.compute = r.b_compute;
    t.sync = r.b_sync;
    t.host = r.b_host;
    return t;
  }
  const vbr::SyncStats& x = r.sync1;
  t.total = r.t_wall_ms;
  t.up_ms = x.upload_wait_ms;
  t.dn_ms = x.download_wait_ms;
  t.transfer = t.up_ms + t.dn_ms;
  t.up_mb = double(x.upload_bytes) / 1e6;
  t.dn_mb = double(x.download_bytes) / 1e6;
  t.compute = x.gpu_ms - x.transfer_gpu_ms;
  t.sync = x.submit_wait_ms - t.compute;
  t.host = r.t_wall_ms - x.wait_ms;
  return t;
}

void print_time_breakdown(const Opts& o, const std::vector<Row>& rows, const std::vector<Total>& totals) {
  std::printf("\n### Time per stream: transfer / GPU compute / sync overhead / host (timed --sync-stats "
              "pass, means per stream)\n\n");
  std::printf("| quality | corpus | streams | total ms | p95 | transfer ms | %% | upload ms | upload MB | "
              "download ms | download MB | GPU compute ms | %% | sync overhead ms | %% | host ms | %% | "
              "round trips mean | p95 | submit | upload | download |\n");
  std::printf("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
  size_t mism = 0, untimed = 0, battr = 0;
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q) continue;
      TimeSplit sum;
      double sw = 0, uw = 0, dw = 0;
      std::vector<double> rt, walls;
      for (const Row& r : rows) {
        if (r.corpus != t.corpus || r.quality != q || !r.gpu) continue;
        if (!r.timed) {
          ++untimed;
          continue;
        }
        const TimeSplit x = time_split(r);
        sum.total += x.total;
        sum.transfer += x.transfer;
        sum.up_ms += x.up_ms;
        sum.dn_ms += x.dn_ms;
        sum.up_mb += x.up_mb;
        sum.dn_mb += x.dn_mb;
        sum.compute += x.compute;
        sum.sync += x.sync;
        sum.host += x.host;
        walls.push_back(x.total);
        if (r.battr) {
          ++battr;
          rt.push_back(r.b_rt);
          sw += r.b_sw;
          uw += r.b_uw;
          dw += r.b_dw;
          continue;
        }
        rt.push_back(double(r.sync1.waits));
        sw += double(r.sync1.submit_waits);
        uw += double(r.sync1.upload_waits);
        dw += double(r.sync1.download_waits);
        mism += r.sync1.waits != r.sync0.waits;
      }
      const size_t n = rt.size();
      if (n == 0) {
        std::printf("| %d | %s | 0 | n/a |||||||||||||||||||\n", q, t.corpus.c_str());
        continue;
      }
      std::sort(rt.begin(), rt.end());
      std::sort(walls.begin(), walls.end());
      const double dn = double(n);
      auto pc = [&](double x) { return sum.total > 0 ? 100.0 * x / sum.total : 0.0; };
      double rtm = 0;
      for (double x : rt) rtm += x / dn;
      std::printf("| %d | %s | %zu | %s | %s | %s | %.1f | %s | %.2f | %s | %.3f | %s | %.1f | %s | %.1f | %s | "
                  "%.1f | %.1f | %.0f | %.1f | %.1f | %.1f |\n",
                  q, t.corpus.c_str(), n, fmt_ms(sum.total / dn).c_str(), fmt_ms(pctl(walls, 95)).c_str(),
                  fmt_ms(sum.transfer / dn).c_str(), pc(sum.transfer), fmt_ms(sum.up_ms / dn).c_str(),
                  sum.up_mb / dn, fmt_ms(sum.dn_ms / dn).c_str(), sum.dn_mb / dn,
                  fmt_ms(sum.compute / dn).c_str(), pc(sum.compute), fmt_ms(sum.sync / dn).c_str(),
                  pc(sum.sync), fmt_ms(sum.host / dn).c_str(), pc(sum.host), rtm, pctl(rt, 95), sw / dn,
                  uw / dn, dw / dn);
    }
  }
  std::printf("\ntransfer = host blocked in upload()/download() staging-ring waits (incl. the copies' GPU "
              "time; MB = bytes moved through the staging ring); GPU compute = GPU timestamps of the "
              "non-transfer submissions (submit_and_wait); sync overhead = remaining blocked time "
              "(submission latency, fence signalling, GPU idle while the host waits); host = compress() "
              "wall - all blocked time. Timestamps are on in this pass only; every MB/s figure comes from "
              "the untimed pass. Round trips = host blocks on the GPU per stream (timed pass");
  if (mism) {
    std::printf("; the untimed pass differs for %zu stream(s): its first compress() of a larger input "
                "also grows / initializes buffers", mism);
  }
  if (untimed) std::printf("; %zu stream(s) without timestamps", untimed);
  std::printf(").\n");
  if (battr) {
    std::printf("\nBatch mode (--batch %s, %zu stream(s)): a second, timed compress_batch run per corpus chunk "
                "(timestamps on; output checked identical); its chunk totals (wall clock, SyncStats) are "
                "ATTRIBUTED to the streams: to each wave in proportion to its wall clock "
                "(BatchStats::Wave::wall_ms), within the wave by bytes; MB moved by bytes over the chunk. So "
                "per-stream ms are amortized shares of the batch (mean = batch time / streams), not the "
                "latency of a single stream. compress_batch bypasses the staging ring: upload = host packing "
                "into the host-visible input buffer (BatchStats::upload_ms; the device copy runs inside the "
                "wave's first submission), download = the output-download submissions incl. waits + "
                "unpacking (BatchStats::download_ms), MB = BatchStats bytes; GPU compute = timestamps of every "
                "submission; sync overhead = blocked time - download - GPU compute; host = the rest. Round "
                "trips = the wave's host waits (its submissions + its output download) divided by the wave's "
                "streams; submit = compute submissions, download = output downloads.\n",
                o.wave != 0 ? std::to_string(o.wave).c_str() : "auto", battr);
  }
}

// Device memory per stream (match corpora; streams run in ascending size order and every
// (corpus, quality) gets a fresh Compressor, so the high-water mark is the stream's own need).
void print_sizing(const Opts& o, const std::vector<Row>& rows, const std::vector<Total>& totals) {
  bool any = false;
  for (const Total& t : totals) any |= t.distribution && t.gpu_files > 0;
  if (!any) return;
  const double mib = 1048576.0;
  std::printf("\n### Workload sizing (device memory per stream)\n\n");
  std::printf("| quality | corpus | streams | packed KiB mean | p95 | max | device MiB/stream mean | p95 "
              "| max | fixed MiB: context (staging) | Compressor ctor | streams in 4 GiB (p95) |\n");
  std::printf("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q || !t.distribution || t.gpu_files == 0) continue;
      std::vector<double> sz, ws;
      for (const Row& r : rows) {
        if (r.corpus != t.corpus || r.quality != q || !r.gpu) continue;
        sz.push_back(double(r.in_size) / 1024.0);
        ws.push_back(double(r.ws_bytes));
      }
      std::sort(sz.begin(), sz.end());
      std::sort(ws.begin(), ws.end());
      double szm = 0, wsm = 0;
      for (double x : sz) szm += x / double(sz.size());
      for (double x : ws) wsm += x / double(ws.size());
      const double fixed = double(t.ctx_fixed_bytes + t.comp_fixed_bytes);
      const double p95 = pctl(ws, 95);
      const double fit = p95 > 0 ? std::floor((4096.0 * mib - fixed) / p95) : 0.0;
      std::printf("| %d | %s | %zu | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.0f |\n", q,
                  t.corpus.c_str(), ws.size(), szm, pctl(sz, 95), sz.back(), wsm / mib, p95 / mib,
                  ws.back() / mib, double(t.ctx_fixed_bytes) / mib, double(t.comp_fixed_bytes) / mib, fit);
    }
  }
  std::printf("\nDevice MiB/stream = peak memory_in_use during the stream's compress() minus the in-use bytes "
              "right after the Compressor constructor (the buffers compress() sizes for that input; they "
              "persist and only grow, hence the ascending-size order; streams below the 32 KiB warm-up input "
              "report the warm-up's size). Fixed = context staging ring (2 x 3 slots) + buffers the Compressor "
              "constructor allocates (tables etc.); bench-only Tier-2 tables (%.1f MiB) excluded. Streams in "
              "4 GiB = floor((4096 MiB - fixed) / p95 MiB/stream).\n",
              totals.empty() ? 0.0 : double(totals.front().bench_bytes) / mib);
  if (o.wave != 1) {
    std::printf("\nBatch mode (--batch %s): per corpus chunk the peak in-use during reserve + warm-up + "
                "compress_batch minus the in-use bytes after the Compressor constructor = the W wave slots "
                "(and wave-shared scratch) sized for the chunk's largest stream; divided by W (Compressor::reserve) "
                "and ATTRIBUTED to each stream by bytes (x stream bytes / largest stream bytes), so the max "
                "column is the real per-slot footprint and smaller streams get a linear share.\n",
                o.wave != 0 ? std::to_string(o.wave).c_str() : "auto");
  }
}

void print_tables(const Opts& o, const std::vector<Row>& rows, const std::vector<Total>& totals) {
  for (const Total& t : totals) {
    if (t.distribution) print_distribution(o, rows, t);
    else print_file_table(o, rows, t);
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
      for (const Total* t : ts) std::printf(" q%d ms | q%d ms/MB | q%d %% |", t->quality, t->quality, t->quality);
      std::printf("\n|---|");
      for (size_t k = 0; k < ts.size(); ++k) std::printf("---:|---:|---:|");
      std::printf("\n");
      for (size_t c = 0; c < cols.size(); ++c) {
        // Stages outside the known groups (e.g. q10/q11-only stages) only when they took time.
        const bool extra = c >= group_names().size() && c + 1 < cols.size();
        bool any = false;
        for (const Total* t : ts) any |= t->stages[c] != 0.0;
        if (extra && !any) continue;
        std::printf("| %s |", cols[c].c_str());
        for (const Total* t : ts) {
          std::printf(" %.1f | %.2f | %.1f |", t->stages[c], t->gpu_in ? t->stages[c] / (double(t->gpu_in) / 1e6) : 0.0,
                      t->gpu_ms > 0 ? 100.0 * t->stages[c] / t->gpu_ms : 0.0);
        }
        std::printf("\n");
      }
      std::printf("| **total** |");
      for (const Total* t : ts) {
        std::printf(" %.1f | %.2f | 100.0 |", t->gpu_ms, t->gpu_in ? t->gpu_ms / (double(t->gpu_in) / 1e6) : 0.0);
      }
      std::printf("\n");
    }
    std::printf("\nStage -> group: %s.\n", stage_mapping().c_str());
    std::printf("\nblock-split + cluster = GPU timestamps of the block-split, ctx-hist and cluster "
                "stages; other/host = total - sum (upload, download, host recording, waits, "
                "host round trips).\n");
  }
  print_waves(o, totals);

  if (o.sync_stats) print_time_breakdown(o, rows, totals);
  print_sizing(o, rows, totals);

  std::printf("\n### Per-stream throughput and latency (lgwin %u)\n\n", o.lgwin);
  std::printf("| quality | corpus | streams | mean KiB | CPU 1T MB/s | 1T streams/s | 1T ms/stream |");
  for (int n : o.threads) std::printf(" CPU %dT MB/s | %dT streams/s | %dT ms/stream |", n, n, n);
  std::printf(" GPU MB/s | GPU streams/s | GPU ms/stream |");
  for (int n : o.threads) std::printf(" GPU vs %dT |", n);
  std::printf("\n|---:|---|---:|---:|---:|---:|---:|");
  for (size_t k = 0; k < o.threads.size(); ++k) std::printf("---:|---:|---:|");
  std::printf("---:|---:|---:|");
  for (size_t k = 0; k < o.threads.size(); ++k) std::printf("---:|");
  std::printf("\n");
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q) continue;
      const bool g = t.gpu_files > 0;
      const double nf = double(std::max<size_t>(t.files, 1)), gm = mbps(t.gpu_in, t.gpu_ms);
      std::printf("| %d | %s | %zu | %.1f | %s | %s | %s |", q, t.corpus.c_str(), t.files,
                  t.files ? double(t.in) / 1024.0 / double(t.files) : 0.0,
                  fmt_mbps(mbps(t.in, t.lib_ms)).c_str(), fmt_mbps(per_s(t.files, t.lib_ms)).c_str(),
                  fmt_ms(t.lib_ms / nf).c_str());
      for (size_t k = 0; k < o.threads.size(); ++k) {
        const bool mt = k < t.mt_ms.size() && t.mt_ms[k] > 0;
        std::printf(" %s | %s | %s |", mt ? fmt_mbps(t.mt_mbps(k)).c_str() : "-",
                    mt ? fmt_mbps(per_s(t.files, t.mt_ms[k])).c_str() : "-",
                    mt ? fmt_ms(t.mt_lat_ms[k] / nf).c_str() : "-");
      }
      std::printf(" %s | %s | %s |", g ? fmt_mbps(gm).c_str() : "n/a",
                  g ? fmt_mbps(per_s(t.gpu_files, t.gpu_ms)).c_str() : "n/a",
                  g ? fmt_ms(t.gpu_ms / double(t.gpu_files)).c_str() : "n/a");
      for (size_t k = 0; k < o.threads.size(); ++k) {
        std::printf(" %s |", g && t.mt_mbps(k) > 0 ? fmt_x(gm / t.mt_mbps(k)).c_str() : "-");
      }
      std::printf("\n");
    }
  }
  std::printf("\nCPU NT: streams compressed in parallel by N std::threads (wall clock); ms/stream = mean "
              "single-stream latency inside the threads. GPU: one compress() call per stream, sequential.\n");

  std::printf("\n### Summary (lgwin %u)\n\n", o.lgwin);
  std::printf("| quality | corpus | libbrotli mode | bytes | %% of libbrotli | CPU 1T MB/s |");
  for (int n : o.threads) std::printf(" CPU %dT MB/s |", n);
  std::printf(" GPU MB/s | GPU vs 1T |");
  for (int n : o.threads) std::printf(" GPU vs %dT |", n);
  std::printf("\n|---:|---|---|---:|---:|---:|");
  for (size_t k = 0; k < o.threads.size(); ++k) std::printf("---:|");
  std::printf("---:|---:|");
  for (size_t k = 0; k < o.threads.size(); ++k) std::printf("---:|");
  std::printf("\n");
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q) continue;
      const double g = mbps(t.gpu_in, t.gpu_ms), c1 = mbps(t.gpu_in, t.gpu_lib_ms);
      std::printf("| %d | %s | %s | %llu | %s | %s |", q, t.corpus.c_str(), mode_name(t.mode),
                  (unsigned long long)t.in,
                  t.gpu_files ? (pct(t.gpu, t.gpu_lib) + (t.gpu_files != t.files ? " (subset)" : "")).c_str() : "n/a",
                  fmt_mbps(mbps(t.in, t.lib_ms)).c_str());
      for (size_t k = 0; k < o.threads.size(); ++k) {
        std::printf(" %s |", t.mt_mbps(k) > 0 ? fmt_mbps(t.mt_mbps(k)).c_str() : "-");
      }
      std::printf(" %s | %s |", t.gpu_files ? fmt_mbps(g).c_str() : "n/a",
                  t.gpu_files && c1 > 0 ? fmt_x(g / c1).c_str() : "-");
      for (size_t k = 0; k < o.threads.size(); ++k) {
        std::printf(" %s |", t.gpu_files && t.mt_mbps(k) > 0 ? fmt_x(g / t.mt_mbps(k)).c_str() : "-");
      }
      std::printf("\n");
    }
  }
  std::printf("\nGPU vs 1T / NT = GPU MB/s / libbrotli MB/s (end-to-end wall clock, untimed pass).\n");
  bool any_pairs = false;
  for (const Total& t : totals) any_pairs |= t.distribution;
  if (any_pairs) {
    std::printf("\n### Summary: compressed KiB per match.json.br pair (KiB = 1024 bytes)\n\n");
    print_pair_header();
    for (int q : o.qualities) {
      for (const Total& t : totals) {
        if (t.quality == q && t.distribution) print_pair_row(rows, t);
      }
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
  auto d = [](double x, const char* f = "%.3f") { return fmt(f, x); };
  auto u = [](uint64_t x) { return std::to_string(x); };
  std::vector<std::string> head = {
      "corpus", "file", "quality", "lgwin", "lib_mode", "input_bytes", "lib_bytes", "lib_ms", "lib_cached",
      "cpu_mbps", "gpu_bytes", "pct_of_lib", "gpu_ms", "gpu_mbps", "speedup_vs_1t", "verify_libbrotli",
      "verify_tier2", "gpu_upload_ms", "gpu_submit_ms", "gpu_download_ms", "blocks",
      "uncompressed_blocks", "submissions", "streams", "cpu_streams_per_s", "cpu_ms_per_stream"};
  for (int n : o.threads) {
    const std::string p = "cpu_" + std::to_string(n) + "t_";
    for (const char* x : {"mbps", "streams_per_s", "ms_per_stream"}) head.push_back(p + x);
    head.push_back("gpu_vs_" + std::to_string(n) + "t");
  }
  for (const char* x :
       {"gpu_streams_per_s", "gpu_ms_per_stream", "untimed_round_trips", "submit_waits", "upload_waits",
        "download_waits", "untimed_wait_ms", "timed_total_ms", "timed_transfer_ms", "timed_upload_ms",
        "timed_upload_bytes", "timed_download_ms", "timed_download_bytes", "timed_gpu_compute_ms",
        "timed_sync_overhead_ms", "timed_host_ms", "timed_gpu_exec_ms", "timed_round_trips",
        "device_ws_bytes", "device_growth_bytes", "ctx_fixed_bytes", "comp_fixed_bytes", "gpu_sha256",
        "input_sha256"}) {
    head.push_back(x);
  }
  for (const std::string& c : col_names()) head.push_back("ms_" + c);
  using Rec = std::map<std::string, std::string>;
  auto emit = [&](const Rec& r) {
    for (size_t i = 0; i < head.size(); ++i) {
      if (i) std::fputc(',', f);
      const auto it = r.find(head[i]);
      if (it != r.end()) std::fputs(it->second.c_str(), f);
    }
    std::fputc('\n', f);
  };
  for (size_t i = 0; i < head.size(); ++i) std::fprintf(f, "%s%s", i ? "," : "", q(head[i]).c_str());
  std::fputc('\n', f);
  const std::vector<std::string> cols = col_names();
  for (const Row& r : rows) {
    Rec v = {{"corpus", q(r.corpus)}, {"file", q(r.file)}, {"quality", u(uint64_t(r.quality))},
             {"lgwin", u(o.lgwin)}, {"lib_mode", mode_name(r.mode)}, {"input_bytes", u(r.in_size)},
             {"lib_bytes", u(r.cpu.size)}, {"lib_ms", d(r.cpu.ms)}, {"lib_cached", r.cpu.cached ? "1" : "0"},
             {"cpu_mbps", d(mbps(r.in_size, r.cpu.ms))}, {"input_sha256", r.in_sha}};
    if (r.gpu) {
      v["gpu_bytes"] = u(r.gpu_size);
      v["pct_of_lib"] = d(100.0 * double(r.gpu_size) / double(std::max<uint64_t>(r.cpu.size, 1)), "%.4f");
      v["gpu_ms"] = d(r.gpu_ms);
      v["gpu_mbps"] = d(mbps(r.in_size, r.gpu_ms));
      v["speedup_vs_1t"] = d(r.gpu_ms > 0 ? r.cpu.ms / r.gpu_ms : 0.0);
      v["verify_libbrotli"] = r.v_lib;
      v["verify_tier2"] = r.v_t2;
      v["gpu_upload_ms"] = d(r.st.upload_ms);
      v["gpu_submit_ms"] = d(r.st.gpu_ms);
      v["gpu_download_ms"] = d(r.st.download_ms);
      v["blocks"] = u(r.st.blocks);
      v["uncompressed_blocks"] = u(r.st.uncompressed_blocks);
      v["submissions"] = u(r.st.submissions);
      v["untimed_round_trips"] = u(r.sync0.waits);
      v["submit_waits"] = u(r.sync0.submit_waits);
      v["upload_waits"] = u(r.sync0.upload_waits);
      v["download_waits"] = u(r.sync0.download_waits);
      v["untimed_wait_ms"] = d(r.sync0.wait_ms);
      if (r.timed) {
        const TimeSplit x = time_split(r);
        v["timed_total_ms"] = d(x.total);
        v["timed_transfer_ms"] = d(x.transfer);
        v["timed_upload_ms"] = d(x.up_ms);
        v["timed_upload_bytes"] = u(r.battr ? uint64_t(std::llround(x.up_mb * 1e6)) : r.sync1.upload_bytes);
        v["timed_download_ms"] = d(x.dn_ms);
        v["timed_download_bytes"] = u(r.battr ? uint64_t(std::llround(x.dn_mb * 1e6)) : r.sync1.download_bytes);
        v["timed_gpu_compute_ms"] = d(x.compute);
        v["timed_sync_overhead_ms"] = d(x.sync);
        v["timed_host_ms"] = d(x.host);
        v["timed_gpu_exec_ms"] = d(r.battr ? r.b_gpu_exec : r.sync1.gpu_ms);
        v["timed_round_trips"] = r.battr ? d(r.b_rt) : u(r.sync1.waits);
      }
      v["device_ws_bytes"] = u(r.ws_bytes);
      v["device_growth_bytes"] = u(r.delta_bytes);
      v["gpu_sha256"] = r.gpu_sha;
    } else {
      v["verify_libbrotli"] = q(r.gpu_note);
      v["verify_tier2"] = "n/a";
    }
    for (size_t k = 0; k < r.stages.size() && k < cols.size(); ++k) v["ms_" + cols[k]] = d(r.stages[k]);
    emit(v);
  }
  for (const Total& t : totals) {
    const double nf = double(std::max<size_t>(t.files, 1)), g = mbps(t.gpu_in, t.gpu_ms);
    Rec v = {{"corpus", q(t.corpus)}, {"file", "TOTAL"}, {"quality", u(uint64_t(t.quality))},
             {"lgwin", u(o.lgwin)}, {"lib_mode", mode_name(t.mode)}, {"input_bytes", u(t.in)},
             {"lib_bytes", u(t.lib)}, {"lib_ms", d(t.lib_ms)}, {"cpu_mbps", d(mbps(t.in, t.lib_ms))},
             {"streams", u(t.files)}, {"cpu_streams_per_s", d(per_s(t.files, t.lib_ms))},
             {"cpu_ms_per_stream", d(t.lib_ms / nf)}, {"ctx_fixed_bytes", u(t.ctx_fixed_bytes)},
             {"comp_fixed_bytes", u(t.comp_fixed_bytes)}};
    for (size_t k = 0; k < o.threads.size(); ++k) {
      const std::string p = "cpu_" + std::to_string(o.threads[k]) + "t_";
      if (k < t.mt_ms.size() && t.mt_ms[k] > 0) {
        v[p + "mbps"] = d(t.mt_mbps(k));
        v[p + "streams_per_s"] = d(per_s(t.files, t.mt_ms[k]));
        v[p + "ms_per_stream"] = d(t.mt_lat_ms[k] / nf);
        if (t.gpu_files) v["gpu_vs_" + std::to_string(o.threads[k]) + "t"] = d(g / t.mt_mbps(k));
      }
    }
    if (t.gpu_files) {
      v["gpu_bytes"] = u(t.gpu);
      v["pct_of_lib"] = d(100.0 * double(t.gpu) / double(std::max<uint64_t>(t.gpu_lib, 1)), "%.4f");
      v["gpu_ms"] = d(t.gpu_ms);
      v["gpu_mbps"] = d(g);
      v["speedup_vs_1t"] = d(t.gpu_ms > 0 ? t.gpu_lib_ms / t.gpu_ms : 0.0);
      v["verify_libbrotli"] = u(t.lib_ok) + "/" + u(t.gpu_files);
      v["verify_tier2"] = o.tier2 ? u(t.t2_ok) + "/" + u(t.gpu_files) : std::string("skipped");
      v["gpu_streams_per_s"] = d(per_s(t.gpu_files, t.gpu_ms));
      v["gpu_ms_per_stream"] = d(t.gpu_ms / double(t.gpu_files));
    } else {
      v["verify_libbrotli"] = "n/a";
      v["verify_tier2"] = "n/a";
    }
    if (t.profiled) {
      for (size_t k = 0; k < t.stages.size() && k < cols.size(); ++k) v["ms_" + cols[k]] = d(t.stages[k]);
    }
    emit(v);
  }
  std::fclose(f);
  std::fprintf(stderr, "wrote %s\n", o.csv.c_str());
}

// --golden-write / --golden-check. Returns the number of differences (check).
int golden(const Opts& o, const std::vector<std::string>& lines) {
  if (!o.golden_write.empty()) {
    FILE* f = std::fopen(o.golden_write.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + o.golden_write);
    std::fprintf(f, "# bench_compress golden: corpus\tfile\tquality\tgpu_sha256\tgpu_size\tinput_sha256\n");
    for (const std::string& l : lines) std::fprintf(f, "%s\n", l.c_str());
    std::fclose(f);
    std::printf("\ngolden: wrote %zu lines to %s\n", lines.size(), o.golden_write.c_str());
  }
  if (o.golden_check.empty()) return 0;
  std::ifstream in(o.golden_check);
  if (!in) throw std::runtime_error("cannot read " + o.golden_check);
  std::map<std::string, std::string> ref;         // "corpus\tfile\tquality" -> rest
  std::map<std::string, std::string> ref_by_sha;  // "corpus\tquality\tinput_sha256" -> rest
  auto split_golden = [](const std::string& row, std::string& key_file, std::string& key_sha,
                         std::string& val) -> bool {
    size_t p1 = row.find('\t');
    size_t p2 = p1 == std::string::npos ? std::string::npos : row.find('\t', p1 + 1);
    size_t p3 = p2 == std::string::npos ? std::string::npos : row.find('\t', p2 + 1);
    if (p3 == std::string::npos) return false;
    key_file = row.substr(0, p3);
    val = row.substr(p3 + 1);
    size_t p4 = row.find('\t', p3 + 1);
    size_t p5 = p4 == std::string::npos ? std::string::npos : row.find('\t', p4 + 1);
    if (p5 != std::string::npos) {
      const std::string corpus = row.substr(0, p1);
      const std::string qual = row.substr(p2 + 1, p3 - p2 - 1);
      const std::string in_sha = row.substr(p5 + 1);
      if (!in_sha.empty()) key_sha = corpus + "\t" + qual + "\t" + in_sha;
    } else {
      key_sha.clear();
    }
    return true;
  };
  std::string l;
  while (std::getline(in, l)) {
    if (l.empty() || l[0] == '#') continue;
    std::string kf, ks, val;
    if (!split_golden(l, kf, ks, val)) continue;
    ref[kf] = val;
    if (!ks.empty()) ref_by_sha[ks] = val;
  }
  int diffs = 0;
  std::vector<std::string> shown;
  for (const std::string& line : lines) {
    std::string key, key_sha, val;
    if (!split_golden(line, key, key_sha, val)) continue;
    auto it = ref.find(key);
    bool found = (it != ref.end());
    if (!found && !key_sha.empty()) {
      it = ref_by_sha.find(key_sha);
      found = (it != ref_by_sha.end());
    }
    if (found && it->second == val) continue;
    ++diffs;
    if (shown.size() < 20) {
      std::string k = key;
      std::replace(k.begin(), k.end(), '\t', ' ');
      std::string a = !found ? std::string("(missing in golden)") : it->second, b = val;
      std::replace(a.begin(), a.end(), '\t', ' ');
      std::replace(b.begin(), b.end(), '\t', ' ');
      shown.push_back(k + ": golden " + a + " | now " + b);
    }
  }
  std::printf("\ngolden check (%s): %zu streams compared, %d difference(s)%s\n", o.golden_check.c_str(),
              lines.size(), diffs, diffs ? " (first 20 below)" : "");
  for (const std::string& x : shown) std::printf("- %s\n", x.c_str());
  return diffs;
}

int usage() {
  std::fprintf(stderr,
               "usage: bench_compress [--quality 9,10,11] [--only SUBSTR] [--max-bytes N] "
               "[--no-silesia] [--no-web] [--no-match] [--synthetic] [--silesia-dir DIR] "
               "[--web-dir DIR] [--match-dir DIR] [--match-sample N] [--mode generic|text] "
               "[--lgwin N] [--iters N] [--profile] [--no-tier2] [--threads 8,16] [--chunk-mib N] "
               "[--no-batch] [--batch W] [--batch-range LO-HI] [--match-sample-v4 N] [--match-sample-v5 N] "
               "[--cpu-cache FILE] [--csv FILE] [--validation] [--sync-stats|--no-sync-stats] "
               "[--golden-write FILE] [--golden-check FILE] "
               "[--match-r N] [--long-match-r N] [--no-long-matches] [--short-mask MASK] [--no-dictionary] "
               "[--no-calibrate] [--calibrate-mix F] [--pass2-mix F] [--region-tiles N] [--block-size N] "
               "[--no-block-split] [--no-context-modeling] [--no-distance-params] [--no-optimize-histograms]\n");
  return 2;
}

// Synthetic production-shaped stream: JSON.stringify({s, t}) of two JSON-ish texts with quotes,
// backslashes, newlines, tabs, a control character and UTF-8.
std::vector<uint8_t> synthetic_packed() {
  std::mt19937 rng(44);
  auto doc = [&](size_t n, const char* kind) {
    std::string s = "{\"metadata\": {\"kind\": \"" + std::string(kind) + "\"}, \"frames\": [\n";
    for (uint32_t i = 0; s.size() < n; ++i) {
      s += "\t{\"id\": " + std::to_string(i) + ", \"x\": " + std::to_string(rng() % 15000) +
           ", \"name\": \"Jos\xc3\xa9 \\\"q\\\" \xe2\x98\x85\", \"path\": \"C:\\\\a\\\\b\", \"ev\": [" +
           std::to_string(rng() % 7) + ", " + std::to_string(rng() % 300) + "]}" +
           (rng() % 50 == 0 ? std::string("\x01") : std::string()) + ",\n";
    }
    return s + "]}";
  };
  const std::string s = doc(40000, "match"), t = doc(90000, "timeline");
  return pack_match(bytes_of(s), bytes_of(t));
}

int run(int argc, char** argv) {
  Opts o;
  if (const char* e = std::getenv("VBR_SILESIA_DIR"); e && *e) o.silesia_dir = e;
  else o.silesia_dir = VBR_SILESIA_DIR;
  if (const char* e = std::getenv("VBR_WEB_DIR"); e && *e) o.web_dir = e;
  else o.web_dir = VBR_WEB_DIR;
  if (const char* e = std::getenv("VBR_MATCH_DIR"); e && *e) o.match_dir = e;
  else o.match_dir = VBR_MATCH_DIR;
  if (const char* e = std::getenv("VBR_PROD_DIR"); e && *e) o.prod_dir = e;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const bool has = i + 1 < argc;
      if (a == "--quality" && has) o.qualities = parse_qualities(argv[++i]);
      else if (a == "--only" && has) o.only = argv[++i];
      else if (a == "--max-bytes" && has) o.max_bytes = std::stoull(argv[++i]);
      else if (a == "--no-silesia") o.silesia = false;
      else if (a == "--no-web") o.web = false;
      else if (a == "--prod-dir" && has) o.prod_dir = argv[++i];
      else if (a == "--no-match") o.match = false;
      else if (a == "--synthetic") o.synthetic = true;
      else if (a == "--silesia-dir" && has) o.silesia_dir = argv[++i];
      else if (a == "--web-dir" && has) o.web_dir = argv[++i];
      else if (a == "--match-dir" && has) o.match_dir = argv[++i];
      else if (a == "--match-sample" && has) o.match_sample = std::stoull(argv[++i]);
      else if (a == "--match-sample-v4" && has) o.match_sample_v4 = std::stoull(argv[++i]);
      else if (a == "--match-sample-v5" && has) o.match_sample_v5 = std::stoull(argv[++i]);
      else if (a == "--mode" && has) {
        const std::string m = argv[++i];
        if (m == "generic") o.mode = BROTLI_MODE_GENERIC;
        else if (m == "text") o.mode = BROTLI_MODE_TEXT;
        else throw std::invalid_argument("--mode must be generic or text");
      }
      else if (a == "--lgwin" && has) o.lgwin = uint32_t(std::stoul(argv[++i]));
      else if (a == "--iters" && has) o.iters = std::max(1, std::stoi(argv[++i]));
      else if (a == "--profile") o.profile = true;
      else if (a == "--no-tier2") o.tier2 = false;
      else if (a == "--threads" && has) {
        o.threads.clear();
        std::stringstream ss(argv[++i]);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
          if (!tok.empty() && std::stoi(tok) > 0) o.threads.push_back(std::stoi(tok));
        }
      }
      else if (a == "--no-batch") o.batch = false;
      else if (a == "--batch" && has) {
        const std::string w = argv[++i];
        o.wave = w == "auto" ? 0u : uint32_t(std::stoul(w));
      }
      else if (a == "--batch-range" && has) {
        const std::string r = argv[++i];
        const size_t dash = r.find('-');
        if (dash == std::string::npos) throw std::invalid_argument("--batch-range LO-HI (KiB)");
        o.batch_lo = std::stoull(r.substr(0, dash)) * 1024;
        o.batch_hi = std::stoull(r.substr(dash + 1)) * 1024;
      }
      else if (a == "--chunk-mib" && has) o.chunk_bytes = std::max<uint64_t>(1, std::stoull(argv[++i])) << 20;
      else if (a == "--cpu-cache" && has) o.cpu_cache = argv[++i];
      else if (a == "--csv" && has) o.csv = argv[++i];
      else if (a == "--validation") o.validation = true;
      else if (a == "--sync-stats") o.sync_stats = true;
      else if (a == "--no-sync-stats") o.sync_stats = false;
      else if (a == "--wave-log") o.wave_log = true;
      else if (a == "--golden-write" && has) o.golden_write = argv[++i];
      else if (a == "--golden-check" && has) o.golden_check = argv[++i];
      else if (a == "--copt" && has) {
        const std::string kv = argv[++i];
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("--copt needs key=value");
        o.copts.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        if (kv.substr(0, eq) == "zopfli_prof") setenv("VBR_SHADER_CLOCK", "1", 1);  // DP clocks
      }
      else if (a == "--match-filter") o.match_filter = true;
      else if (a == "--dump-parse" && has) o.dump_parse = argv[++i];
      else if (a == "--copt-sets" && has) o.copt_sets = argv[++i];
      else if (a == "--shard" && has) {
        const std::string v = argv[++i];
        const size_t sl = v.find('/');
        if (sl == std::string::npos) throw std::invalid_argument("--shard needs K/N");
        o.shard_k = uint32_t(std::stoul(v.substr(0, sl)));
        o.shard_n = uint32_t(std::stoul(v.substr(sl + 1)));
        if (o.shard_n == 0 || o.shard_k >= o.shard_n) throw std::invalid_argument("--shard K/N needs 0 <= K < N");
      }
      // Compressor::Options tuning overrides (defaults: the compressor's own).
      else if (a == "--match-r" && has) {
        o.tune.match_r = uint32_t(std::stoul(argv[++i]));
        o.tune_desc.push_back(a + " " + argv[i]);
      } else if (a == "--long-match-r" && has) {
        o.tune.long_match_r = uint32_t(std::stoul(argv[++i]));
        o.tune_desc.push_back(a + " " + argv[i]);
      } else if (a == "--short-mask" && has) {
        o.tune.short_mask = uint32_t(std::stoul(argv[++i], nullptr, 0));
        o.tune_desc.push_back(a + " " + argv[i]);
      } else if (a == "--region-tiles" && has) {
        o.tune.zopfli_region_tiles = uint32_t(std::stoul(argv[++i]));
        o.tune_desc.push_back(a + " " + argv[i]);
      } else if (a == "--block-size" && has) {
        o.tune.block_size = uint32_t(std::stoul(argv[++i]));
        o.tune_desc.push_back(a + " " + argv[i]);
      } else if (a == "--calibrate-mix" && has) {
        o.tune.calibrate_mix = std::stof(argv[++i]);
        o.tune_desc.push_back(a + " " + argv[i]);
      } else if (a == "--pass2-mix" && has) {
        o.tune.pass2_mix = std::stof(argv[++i]);
        o.tune_desc.push_back(a + " " + argv[i]);
      } else if (a == "--no-long-matches") {
        o.tune.long_matches = false;
        o.tune_desc.push_back(a);
      } else if (a == "--no-dictionary") {
        o.tune.dictionary = false;
        o.tune_desc.push_back(a);
      } else if (a == "--no-calibrate") {
        o.tune.calibrate_costs = false;
        o.tune_desc.push_back(a);
      } else if (a == "--no-block-split") {
        o.tune.block_split = false;
        o.tune_desc.push_back(a);
      } else if (a == "--no-context-modeling") {
        o.tune.context_modeling = false;
        o.tune_desc.push_back(a);
      } else if (a == "--no-distance-params") {
        o.tune.distance_params = false;
        o.tune_desc.push_back(a);
      } else if (a == "--no-optimize-histograms") {
        o.tune.optimize_histograms = false;
        o.tune_desc.push_back(a);
      }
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

  const int esc_fail = escaper_selftest();

  // Corpora.
  std::vector<Corpus> corpora;
  std::vector<std::string> notes;
  std::error_code ec;
  if (o.synthetic) {
    Corpus c{"synthetic", synthetic_inputs()};
    c.files.push_back({"packed_json", synthetic_packed(), {}});
    corpora.push_back(std::move(c));
  }
  if (o.silesia) {
    if (fs::is_directory(o.silesia_dir, ec)) corpora.push_back({"silesia", load_flat(o.silesia_dir)});
    else notes.push_back("Silesia corpus not found at " + o.silesia_dir + " (skipped)");
  }
  if (o.web) {
    if (fs::is_directory(o.web_dir, ec)) corpora.push_back({"web", load_tree(o.web_dir)});
    else notes.push_back("web corpus not found at " + o.web_dir + " (skipped)");
  }
  for (Corpus& c : corpora) c.mode = o.mode;
  if (!o.prod_dir.empty()) {
    if (fs::is_directory(o.prod_dir, ec)) {
      Corpus c{"match-v5-new", load_br_dir(o.prod_dir)};
      c.distribution = true;  // one stream per match: KiB per pair + distribution tables
      c.mode = BROTLI_MODE_TEXT;
      corpora.push_back(std::move(c));
    } else {
      notes.push_back("production corpus not found at " + o.prod_dir + " (skipped)");
    }
  }
  // --only selecting json-batch alone keeps its source corpora (match-v4 / match-v5) whole.
  const bool only_batch = !o.only.empty() && std::string("json-batch").find(o.only) != std::string::npos &&
                          std::string("match-v4").find(o.only) == std::string::npos &&
                          std::string("match-v5").find(o.only) == std::string::npos;
  if (o.match || (o.batch && only_batch)) {
    if (fs::is_directory(fs::path(o.match_dir) / "match", ec) &&
        fs::is_directory(fs::path(o.match_dir) / "match-timeline", ec)) {
      Corpus v4{"match-v4", {}}, v5{"match-v5", {}};
      scan_match(o.match_dir, o.match_sample_v4 != SIZE_MAX ? o.match_sample_v4 : o.match_sample,
                 o.match_sample_v5 != SIZE_MAX ? o.match_sample_v5 : o.match_sample, v4, v5, notes);
      corpora.push_back(std::move(v4));
      corpora.push_back(std::move(v5));
      if (only_batch) notes.push_back("--only " + o.only + ": match-v4 / match-v5 run in full as the source of json-batch");
    } else {
      notes.push_back("match corpus not found at " + o.match_dir + " (skipped)");
    }
  }
  for (Corpus& c : corpora) {
    if (!o.only.empty() && c.name.find(o.only) == std::string::npos &&
        !(only_batch && c.packed)) {
      std::erase_if(c.files, [&](const Entry& f) { return f.name.find(o.only) == std::string::npos; });
    }
  }
  if (o.shard_n > 1) {
    struct Item {
      uint64_t bytes;
      size_t corpus;
      std::string name;
    };
    std::vector<Item> items;
    for (size_t ci = 0; ci < corpora.size(); ++ci) {
      for (const Entry& f : corpora[ci].files) {
        uint64_t b = corpora[ci].packed ? f.est : uint64_t(f.data.size());
        if (o.max_bytes > 0) b = std::min<uint64_t>(b, o.max_bytes);
        items.push_back({b, ci, f.name});
      }
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
      if (a.bytes != b.bytes) return a.bytes > b.bytes;
      if (a.corpus != b.corpus) return a.corpus < b.corpus;
      return a.name < b.name;
    });
    std::vector<uint64_t> load(o.shard_n, 0);
    std::set<std::pair<size_t, std::string>> keep;
    size_t kept_bytes = 0;
    for (const Item& it : items) {
      const uint32_t s = uint32_t(std::min_element(load.begin(), load.end()) - load.begin());
      load[s] += it.bytes + 1;
      if (s == o.shard_k) {
        keep.insert({it.corpus, it.name});
        kept_bytes += it.bytes;
      }
    }
    for (size_t ci = 0; ci < corpora.size(); ++ci) {
      std::erase_if(corpora[ci].files, [&](const Entry& f) { return !keep.count({ci, f.name}); });
    }
    notes.push_back("shard " + std::to_string(o.shard_k) + "/" + std::to_string(o.shard_n) + ": " +
                    std::to_string(keep.size()) + " of " + std::to_string(items.size()) + " streams, " +
                    std::to_string(kept_bytes) + " bytes");
  }
  for (Corpus& c : corpora) {
    if (c.packed) continue;  // loaded, truncated and hashed per chunk
    for (Entry& f : c.files) {
      if (o.max_bytes > 0 && f.data.size() > o.max_bytes) f.data.resize(o.max_bytes);
      if (f.data.size() > vbr::Compressor::kMaxInput) {
        notes.push_back(c.name + "/" + f.name + " truncated to Compressor::kMaxInput");
        f.data.resize(vbr::Compressor::kMaxInput);
      }
      f.sha = sha256_hex(f.data);
    }
  }
  std::erase_if(corpora, [](const Corpus& c) { return c.files.empty(); });
  bool have_match = false;
  for (const Corpus& c : corpora) have_match |= c.packed;
  const bool run_batch = o.batch && have_match;
  if (o.batch && !have_match) {
    notes.push_back("json-batch skipped: it is derived from the match-v4 / match-v5 streams of the same "
                    "run, which are not part of this run (drop --no-match / adjust --only)");
  }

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
  const uint64_t ctx_fixed = ctx.memory_in_use_bytes();

  std::printf("# vbrotli compression benchmark\n\n");
  std::printf("- device: %s; validation %s\n", ctx.info().name.c_str(),
              ctx.validation_enabled() ? "ENABLED (timings not representative)" : "off");
  std::printf("- device memory: %.0f MiB device-local (VBR_MAX_VRAM_MB-capped), %.0f MiB available at start "
              "(VK_EXT_memory_budget %s)\n",
              double(ctx.info().device_local_bytes) / 1048576.0, double(ctx.memory_available_bytes()) / 1048576.0,
              ctx.memory_budget_ext() ? "on" : "off");
  if (o.wave != 1) {
    std::printf("- lgwin %u; GPU time = vbr::Compressor::compress_batch() wall clock (waves of W <= %s "
                "size-sorted streams; upload + GPU + readback) per corpus chunk, buffers pre-sized "
                "(Compressor::reserve) and one untimed warm-up batch first; per-stream GPU ms = the "
                "chunk's wall clock shared in proportion to size%s\n",
                o.lgwin, o.wave != 0 ? std::to_string(o.wave).c_str() : "auto",
                o.profile ? ", with --profile timestamps" : "");
  } else {
    std::printf("- lgwin %u; GPU time = vbr::Compressor::compress() wall clock (upload + GPU + "
                "download), best of %d after an untimed warm-up%s\n",
                o.lgwin, o.iters, o.profile ? ", with --profile timestamps" : "");
  }
  {
    std::string ts;
    for (int n : o.threads) ts += (ts.empty() ? "" : ", ") + std::to_string(n);
    std::printf("- CPU = libbrotli BrotliEncoderCompress (size hint = input length), single thread and "
                "%s std::threads over the corpus streams (%u hardware threads); MB/s = 10^6 bytes per "
                "second of uncompressed input\n",
                ts.empty() ? "no" : ts.c_str(), std::thread::hardware_concurrency());
  }
  std::printf("- libbrotli mode: %s for silesia / web / synthetic; ALWAYS text for match-v4 / match-v5 "
              "(production: q10, BROTLI_MODE_TEXT, lgwin 22). vbr::Compressor has no mode parameter.\n",
              mode_name(o.mode));
  if (run_batch) {
    std::printf("- json-batch: production batch profile = the match-v4 / match-v5 streams of this run with "
                "packed (compressed-input) size in [%llu, %llu] KiB. No extra compression: every per-stream "
                "number is reused from the match records; GPU / CPU 1T batch MB/s = subset bytes / sum of "
                "the subset's times; CPU NT = a real parallel libbrotli run over exactly the subset\n",
                (unsigned long long)(o.batch_lo / 1024), (unsigned long long)(o.batch_hi / 1024));
  }
  if (o.match) {
    std::printf("- match-v4 / match-v5: one stream per match = JSON.stringify({ s: match file, t: "
                "timeline file }) as in production (production JSON packer)\n");
  }
  if (o.max_bytes) std::printf("- inputs truncated to %zu bytes (--max-bytes)\n", o.max_bytes);
  if (!o.tune_desc.empty()) {
    std::string ts;
    for (const std::string& x : o.tune_desc) ts += (ts.empty() ? "" : ", ") + x;
    std::printf("- GPU tuning (vbr::Compressor::Options overrides, every GPU run): %s%s\n", ts.c_str(),
                o.golden_any() ? "; golden files hold default-option streams, so differences are expected" : "");
  }
  std::printf("- escaper self-test: %s\n", esc_fail ? "FAILED" : "ok");
  for (const std::string& n : notes) std::printf("- note: %s\n", n.c_str());
  std::fflush(stdout);

  // --copt-sets: several option sets in this one process (see the header comment).
  struct OptSet {
    std::string name;
    std::vector<std::pair<std::string, std::string>> kv;
  };
  std::vector<OptSet> sets;
  if (!o.copt_sets.empty()) {
    if (o.golden_any()) throw std::invalid_argument("--copt-sets cannot be combined with --golden-*");
    std::ifstream f(o.copt_sets);
    if (!f) throw std::runtime_error("cannot open --copt-sets file " + o.copt_sets);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      const size_t bar = line.find('|');
      OptSet st;
      st.name = line.substr(0, bar);
      if (st.name.empty()) throw std::invalid_argument("--copt-sets: empty set name in: " + line);
      std::istringstream kvs(bar == std::string::npos ? std::string() : line.substr(bar + 1));
      std::string kv;
      while (kvs >> kv) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("--copt-sets: " + kv + " needs key=value");
        st.kv.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
      }
      sets.push_back(std::move(st));
    }
    if (sets.empty()) throw std::invalid_argument("--copt-sets: no option sets in " + o.copt_sets);
  } else {
    sets.push_back(OptSet{});
  }

  int failures = esc_fail;
  for (const OptSet& st : sets) {
    Opts os = o;
    for (const auto& kv : st.kv) os.copts.push_back(kv);
    if (!st.name.empty()) {
      if (!os.csv.empty()) {
        const fs::path p(os.csv);
        os.csv = (p.parent_path() / (p.stem().string() + "_" + st.name + p.extension().string())).string();
      }
      std::string d;
      for (const auto& [k, v] : st.kv) d += " " + k + "=" + v;
      std::printf("\n## option set %s:%s\n", st.name.c_str(), d.empty() ? " (no overrides)" : d.c_str());
      std::fflush(stdout);
      std::fprintf(stderr, "[set %s]%s\n", st.name.c_str(), d.c_str());
    }
    const uint32_t verr0 = ctx.validation_error_count();
    int set_failures = 0;
    std::vector<std::string> golden_lines;
    std::vector<Row> rows;
    std::vector<Total> totals;
    try {
      Bench b(ctx, os, ctx_fixed);
      for (Corpus& c : corpora) b.run_corpus(c);
      if (run_batch) {
        for (int q : os.qualities) b.run_batch(corpora, q);
      }
      set_failures += b.failures;
      rows = std::move(b.rows);
      totals = std::move(b.totals);
      golden_lines = std::move(b.golden);
    } catch (const FatalGpu& e) {
      std::printf("\nFATAL: %s\n", e.what());
      std::fprintf(stderr, "FATAL: %s\n", e.what());
      return 1;
    }
    print_tables(os, rows, totals);
    if (!os.csv.empty()) write_csv(os, rows, totals);
    set_failures += golden(os, golden_lines);
    const uint32_t set_verr = ctx.validation_error_count() - verr0;
    if (set_verr != 0) ++set_failures;
    if (!st.name.empty()) {
      std::printf("\n[set %s] %s: %d failure(s), %u validation error(s)\n", st.name.c_str(),
                  set_failures ? "FAILED" : "PASSED", set_failures, set_verr);
    }
    failures += set_failures;
  }

  const uint32_t verr = ctx.validation_error_count();
  if (ctx.validation_enabled()) std::printf("\nvalidation errors: %u\n", verr);
  if (verr != 0 && failures == 0) ++failures;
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
