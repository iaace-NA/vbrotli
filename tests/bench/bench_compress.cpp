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
//          --threads N  --chunk-mib N  --cpu-cache FILE  --csv FILE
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

#ifndef VBR_MATCH_DIR
#define VBR_MATCH_DIR "tests/vectors/match"
#endif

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
void scan_match(const std::string& dir, size_t sample, Corpus& v4, Corpus& v5,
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
  auto fill = [&](std::vector<Pair>& src, Corpus& c) {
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
    if (sample > 0) {
      std::snprintf(buf, sizeof(buf), "%s: --match-sample %zu -> %zu of %zu pairs", c.name.c_str(),
                    sample, take, n);
      notes.push_back(buf);
    }
  };
  fill(p4, v4);
  fill(p5, v5);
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
};

struct Total {
  std::string corpus;
  int quality = 9;
  int mode = BROTLI_MODE_GENERIC;
  bool distribution = false;
  size_t files = 0, gpu_files = 0, lib_ok = 0, t2_ok = 0, invalid_utf8 = 0;
  uint64_t in = 0, lib = 0, gpu_in = 0, gpu_lib = 0, gpu = 0;
  double lib_ms = 0.0, gpu_ms = 0.0, gpu_lib_ms = 0.0;
  double mt_ms = 0.0, mt_lat_ms = 0.0;  // --threads run: wall (sum over chunks), sum of latencies
  int threads = 0;
  std::vector<double> stages;
  bool profiled = false;
  double mt_mbps() const { return mt_ms > 0 ? double(in) / 1e3 / mt_ms : 0.0; }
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
  size_t match_sample = 0;
  int mode = BROTLI_MODE_GENERIC;  // silesia / web / synthetic (match corpora: always text)
  uint32_t lgwin = 22;
  int iters = 1;
  bool profile = false, tier2 = true, validation = false;
  int threads = 8;
  uint64_t chunk_bytes = 256ull << 20;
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
    if (o_.threads <= 0 || data.empty()) return;
    std::string hashes;
    uint64_t bytes = 0;
    for (size_t i = 0; i < data.size(); ++i) {
      hashes += ents[i].sha;
      bytes += data[i].size();
    }
    const std::string key = sha256_hex(bytes_of(hashes)) + ":" + std::to_string(q) + ":" +
                            std::to_string(o_.lgwin) + ":" + std::to_string(o_.threads) +
                            mode_suffix(mode);
    CpuResult wall, lat;
    if (cache_.get("mt:" + key, &wall) && cache_.get("mtlat:" + key, &lat)) {
      t.mt_ms += wall.ms;
      t.mt_lat_ms += lat.ms;
      return;
    }
    std::vector<size_t> order(data.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return data[a].size() > data[b].size(); });  // big first
    std::atomic<size_t> next{0};
    std::atomic<bool> err{false};
    std::vector<double> lat_ms(data.size(), 0.0);
    const auto t0 = Clock::now();
    std::vector<std::thread> th;
    for (int k = 0; k < o_.threads; ++k) {
      th.emplace_back([&] {
        for (size_t i; (i = next.fetch_add(1)) < order.size();) {
          try {
            const auto s0 = Clock::now();
            (void)lib_compress(data[order[i]], q, o_.lgwin, mode);
            lat_ms[order[i]] = ms_since(s0);
          } catch (...) {
            err = true;
          }
        }
      });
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
    t.mt_ms += wall.ms;
    t.mt_lat_ms += lat.ms;
  }

  void gpu_one(std::span<const uint8_t> in, int q, Row& row) {
    C::Options co;
    co.quality = q;
    co.lgwin = o_.lgwin;
    co.profile = o_.profile;
    try {
      for (int it = 0; it < o_.iters; ++it) {
        C::Stats st;
        const auto t0 = Clock::now();
        std::vector<uint8_t> br = comp_.compress(in, co, &st);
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
    const auto dec = vbr::oracle::decompress(row.br, in.size() + 1);
    if (dec && dec->size() == in.size() && std::equal(dec->begin(), dec->end(), in.begin())) {
      row.v_lib = "ok";
    } else {
      row.v_lib = dec ? "MISMATCH" : "REJECTED";
      ++failures;
      std::fprintf(stderr, "FAIL %s q%d: libbrotli decode %s\n", row.file.c_str(), q, row.v_lib.c_str());
    }
    if (o_.profile) row.stages = stage_cols(row.st, row.gpu_ms);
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
      out = t2_->decode(in);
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
    const bool gpu_q = warm_up(q);
    Total t;
    t.corpus = c.name;
    t.quality = q;
    t.mode = c.mode;
    t.distribution = c.distribution;
    t.threads = o_.threads;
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
      for (size_t k = i; k < j; ++k) data.push_back(load(c.files[k], c.packed, owned));
      const size_t begin = rows.size();
      uint64_t chunk_bytes = 0;
      for (size_t k = i; k < j; ++k) {
        const std::span<const uint8_t> in = data[k - i];
        chunk_bytes += in.size();
        Row r;
        r.corpus = c.name;
        r.file = c.files[k].name;
        r.quality = q;
        r.mode = c.mode;
        r.in_size = in.size();
        r.cpu = cpu_one(in, c.files[k].sha, q, c.mode);
        if (gpu_q) gpu_one(in, q, r);
        else r.gpu_note = "n/a";
        if (o_.tier2) r.v_t2 = r.gpu ? "pending" : "n/a";
        else if (r.gpu) r.v_t2 = "skipped";
        if (!c.distribution) {
          std::fprintf(stderr, "  %-32s %10llu lib %10llu %8.1f ms%s | gpu %s\n", r.file.c_str(),
                       (unsigned long long)r.in_size, (unsigned long long)r.cpu.size, r.cpu.ms,
                       r.cpu.cached ? " (cached)" : "",
                       r.gpu ? (fmt_u(r.gpu_size) + " " + fmt("%.1f ms", r.gpu_ms) + " " + r.v_lib).c_str()
                             : r.gpu_note.c_str());
        }
        rows.push_back(std::move(r));
      }
      if (o_.tier2) tier2_verify(begin, data, c);
      size_t ok_lib = 0, ok_t2 = 0, ngpu = 0;
      for (size_t k = begin; k < rows.size(); ++k) {
        Row& r = rows[k];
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
      cpu_mt(data, std::span<const Entry>(c.files).subspan(i, j - i), q, c.mode, t);
      if (c.distribution) {
        std::fprintf(stderr, "  streams %zu..%zu (%.1f MiB): gpu %zu, libbrotli-decode ok %zu, tier2 ok %zu\n",
                     i, j - 1, double(chunk_bytes) / 1048576.0, ngpu, ok_lib, ok_t2);
      }
      i = j;
      cache_.save();
    }
    for (const Entry& e : c.files) t.invalid_utf8 += e.invalid_utf8;
    totals.push_back(std::move(t));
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
      for (const Total* t : ts) std::printf(" q%d ms | q%d %% |", t->quality, t->quality);
      std::printf("\n|---|");
      for (size_t k = 0; k < ts.size(); ++k) std::printf("---:|---:|");
      std::printf("\n");
      for (size_t c = 0; c < cols.size(); ++c) {
        // Stages outside the known groups (e.g. q10/q11-only stages) only when they took time.
        const bool extra = c >= groups().size() && c + 1 < cols.size();
        bool any = false;
        for (const Total* t : ts) any |= t->stages[c] != 0.0;
        if (extra && !any) continue;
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

  std::printf("\n### Per-stream throughput and latency (lgwin %u)\n\n", o.lgwin);
  std::printf("| quality | corpus | streams | mean KiB | CPU 1T MB/s | 1T streams/s | 1T ms/stream | "
              "CPU %dT MB/s | %dT streams/s | %dT ms/stream | GPU MB/s | GPU streams/s | GPU ms/stream |\n",
              o.threads, o.threads, o.threads);
  std::printf("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q) continue;
      const bool g = t.gpu_files > 0, mt = o.threads > 0 && t.mt_ms > 0;
      std::printf("| %d | %s | %zu | %.1f | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n", q,
                  t.corpus.c_str(), t.files, t.files ? double(t.in) / 1024.0 / double(t.files) : 0.0,
                  fmt_mbps(mbps(t.in, t.lib_ms)).c_str(), fmt_mbps(per_s(t.files, t.lib_ms)).c_str(),
                  fmt_ms(t.files ? t.lib_ms / double(t.files) : 0.0).c_str(),
                  mt ? fmt_mbps(t.mt_mbps()).c_str() : "-",
                  mt ? fmt_mbps(per_s(t.files, t.mt_ms)).c_str() : "-",
                  mt ? fmt_ms(t.mt_lat_ms / double(std::max<size_t>(t.files, 1))).c_str() : "-",
                  g ? fmt_mbps(mbps(t.gpu_in, t.gpu_ms)).c_str() : "n/a",
                  g ? fmt_mbps(per_s(t.gpu_files, t.gpu_ms)).c_str() : "n/a",
                  g ? fmt_ms(t.gpu_ms / double(t.gpu_files)).c_str() : "n/a");
    }
  }
  std::printf("\nCPU %dT: streams compressed in parallel (wall clock); ms/stream = mean single-stream "
              "latency inside the threads. GPU: one compress() call per stream, sequential.\n",
              o.threads);

  std::printf("\n### Summary (lgwin %u)\n\n", o.lgwin);
  std::printf("| quality | corpus | libbrotli mode | bytes | %% of libbrotli | CPU 1T MB/s | CPU %dT MB/s | "
              "GPU MB/s | GPU vs %dT |\n",
              o.threads, o.threads);
  std::printf("|---:|---|---|---:|---:|---:|---:|---:|---:|\n");
  for (int q : o.qualities) {
    for (const Total& t : totals) {
      if (t.quality != q) continue;
      const double g = mbps(t.gpu_in, t.gpu_ms);
      std::printf("| %d | %s | %s | %llu | %s | %s | %s | %s | %s |\n", q, t.corpus.c_str(),
                  mode_name(t.mode), (unsigned long long)t.in,
                  t.gpu_files ? (pct(t.gpu, t.gpu_lib) + (t.gpu_files != t.files ? " (subset)" : "")).c_str() : "n/a",
                  fmt_mbps(mbps(t.in, t.lib_ms)).c_str(),
                  o.threads > 0 ? fmt_mbps(t.mt_mbps()).c_str() : "-",
                  t.gpu_files ? fmt_mbps(g).c_str() : "n/a",
                  t.gpu_files && t.mt_mbps() > 0 ? fmt_x(g / t.mt_mbps()).c_str() : "-");
    }
  }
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
  std::fprintf(f, "corpus,file,quality,lgwin,lib_mode,input_bytes,lib_bytes,lib_ms,lib_cached,cpu_mbps,"
                  "cpu_mt_threads,cpu_mt_mbps,gpu_bytes,pct_of_lib,gpu_ms,gpu_mbps,speedup,"
                  "verify_libbrotli,verify_tier2,gpu_upload_ms,gpu_submit_ms,gpu_download_ms,blocks,"
                  "uncompressed_blocks,submissions,streams,cpu_streams_per_s,cpu_ms_per_stream,"
                  "cpu_mt_streams_per_s,cpu_mt_ms_per_stream,gpu_streams_per_s,gpu_ms_per_stream");
  for (const std::string& c : col_names()) std::fprintf(f, ",%s", q("ms_" + c).c_str());
  std::fprintf(f, "\n");
  auto stages = [&](const std::vector<double>& s) {
    for (size_t k = 0; k < num_cols(); ++k) {
      if (k < s.size()) std::fprintf(f, ",%.3f", s[k]);
      else std::fprintf(f, ",");
    }
  };
  for (const Row& r : rows) {
    std::fprintf(f, "%s,%s,%d,%u,%s,%llu,%llu,%.3f,%d,%.3f,,,", q(r.corpus).c_str(), q(r.file).c_str(),
                 r.quality, o.lgwin, mode_name(r.mode), (unsigned long long)r.in_size,
                 (unsigned long long)r.cpu.size, r.cpu.ms, r.cpu.cached ? 1 : 0, mbps(r.in_size, r.cpu.ms));
    if (r.gpu) {
      std::fprintf(f, "%llu,%.4f,%.3f,%.3f,%.3f,%s,%s,%.3f,%.3f,%.3f,%u,%u,%u",
                   (unsigned long long)r.gpu_size, 100.0 * double(r.gpu_size) / double(std::max<uint64_t>(r.cpu.size, 1)),
                   r.gpu_ms, mbps(r.in_size, r.gpu_ms), r.gpu_ms > 0 ? r.cpu.ms / r.gpu_ms : 0.0,
                   r.v_lib.c_str(), r.v_t2.c_str(), r.st.upload_ms, r.st.gpu_ms, r.st.download_ms,
                   r.st.blocks, r.st.uncompressed_blocks, r.st.submissions);
    } else {
      std::fprintf(f, ",,,,,%s,n/a,,,,,,", q(r.gpu_note).c_str());
    }
    std::fprintf(f, ",,,,,,,");
    stages(r.stages);
    std::fprintf(f, "\n");
  }
  for (const Total& t : totals) {
    std::fprintf(f, "%s,TOTAL,%d,%u,%s,%llu,%llu,%.3f,,%.3f,%d,%.3f,", q(t.corpus).c_str(), t.quality,
                 o.lgwin, mode_name(t.mode), (unsigned long long)t.in, (unsigned long long)t.lib,
                 t.lib_ms, mbps(t.in, t.lib_ms), t.threads, t.mt_mbps());
    if (t.gpu_files) {
      std::fprintf(f, "%llu,%.4f,%.3f,%.3f,%.3f,%zu/%zu,%zu/%zu,,,,,,", (unsigned long long)t.gpu,
                   100.0 * double(t.gpu) / double(std::max<uint64_t>(t.gpu_lib, 1)), t.gpu_ms,
                   mbps(t.gpu_in, t.gpu_ms), t.gpu_ms > 0 ? t.gpu_lib_ms / t.gpu_ms : 0.0, t.lib_ok,
                   t.gpu_files, t.t2_ok, t.gpu_files);
    } else {
      std::fprintf(f, ",,,,,n/a,n/a,,,,,,");
    }
    const double nf = double(std::max<size_t>(t.files, 1));
    std::fprintf(f, ",%zu,%.3f,%.3f,%.3f,%.3f,", t.files, per_s(t.files, t.lib_ms), t.lib_ms / nf,
                 per_s(t.files, t.mt_ms), t.mt_lat_ms / nf);
    if (t.gpu_files) {
      std::fprintf(f, "%.3f,%.3f", per_s(t.gpu_files, t.gpu_ms), t.gpu_ms / double(t.gpu_files));
    } else {
      std::fprintf(f, ",");
    }
    stages(t.profiled ? t.stages : std::vector<double>{});
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  std::fprintf(stderr, "wrote %s\n", o.csv.c_str());
}

int usage() {
  std::fprintf(stderr,
               "usage: bench_compress [--quality 9,10,11] [--only SUBSTR] [--max-bytes N] "
               "[--no-silesia] [--no-web] [--no-match] [--synthetic] [--silesia-dir DIR] "
               "[--web-dir DIR] [--match-dir DIR] [--match-sample N] [--mode generic|text] "
               "[--lgwin N] [--iters N] [--profile] [--no-tier2] [--threads N] [--chunk-mib N] "
               "[--cpu-cache FILE] [--csv FILE] [--validation]\n");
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
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      const bool has = i + 1 < argc;
      if (a == "--quality" && has) o.qualities = parse_qualities(argv[++i]);
      else if (a == "--only" && has) o.only = argv[++i];
      else if (a == "--max-bytes" && has) o.max_bytes = std::stoull(argv[++i]);
      else if (a == "--no-silesia") o.silesia = false;
      else if (a == "--no-web") o.web = false;
      else if (a == "--no-match") o.match = false;
      else if (a == "--synthetic") o.synthetic = true;
      else if (a == "--silesia-dir" && has) o.silesia_dir = argv[++i];
      else if (a == "--web-dir" && has) o.web_dir = argv[++i];
      else if (a == "--match-dir" && has) o.match_dir = argv[++i];
      else if (a == "--match-sample" && has) o.match_sample = std::stoull(argv[++i]);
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
      else if (a == "--threads" && has) o.threads = std::max(0, std::stoi(argv[++i]));
      else if (a == "--chunk-mib" && has) o.chunk_bytes = std::max<uint64_t>(1, std::stoull(argv[++i])) << 20;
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
  if (o.match) {
    if (fs::is_directory(fs::path(o.match_dir) / "match", ec) &&
        fs::is_directory(fs::path(o.match_dir) / "match-timeline", ec)) {
      Corpus v4{"match-v4", {}}, v5{"match-v5", {}};
      scan_match(o.match_dir, o.match_sample, v4, v5, notes);
      corpora.push_back(std::move(v4));
      corpora.push_back(std::move(v5));
    } else {
      notes.push_back("match corpus not found at " + o.match_dir + " (skipped)");
    }
  }
  for (Corpus& c : corpora) {
    if (!o.only.empty() && c.name.find(o.only) == std::string::npos) {
      std::erase_if(c.files, [&](const Entry& f) { return f.name.find(o.only) == std::string::npos; });
    }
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
  std::printf("- lgwin %u; GPU time = vbr::Compressor::compress() wall clock (upload + GPU + "
              "download), best of %d after an untimed warm-up%s\n",
              o.lgwin, o.iters, o.profile ? ", with --profile timestamps" : "");
  std::printf("- CPU = libbrotli BrotliEncoderCompress (size hint = input length), single thread (and "
              "%d threads over the corpus streams); MB/s = 10^6 bytes per second of uncompressed input\n",
              o.threads);
  std::printf("- libbrotli mode: %s for silesia / web / synthetic; ALWAYS text for match-v4 / match-v5 "
              "(production: q10, BROTLI_MODE_TEXT, lgwin 22). vbr::Compressor has no mode parameter.\n",
              mode_name(o.mode));
  if (o.match) {
    std::printf("- match-v4 / match-v5: one stream per match = JSON.stringify({ s: match file, t: "
                "timeline file }) as in production (production JSON packer)\n");
  }
  if (o.max_bytes) std::printf("- inputs truncated to %zu bytes (--max-bytes)\n", o.max_bytes);
  std::printf("- escaper self-test: %s\n", esc_fail ? "FAILED" : "ok");
  for (const std::string& n : notes) std::printf("- note: %s\n", n.c_str());
  std::fflush(stdout);

  int failures = esc_fail;
  std::vector<Row> rows;
  std::vector<Total> totals;
  try {
    Bench b(ctx, o);
    for (Corpus& c : corpora) b.run_corpus(c);
    failures += b.failures;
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
