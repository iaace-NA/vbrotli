// Implementation of the differential decode corpus. See corpus.h.
#include "corpus.h"

#include "brotli_oracle.h"

#include <brotli/encode.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

namespace vbr::corpus {
namespace {

// ---------------------------------------------------------------------------
// Deterministic PRNG (splitmix64). All randomness in this file flows through it,
// so random_cases(seed, ...) is reproducible bit-for-bit.
// ---------------------------------------------------------------------------
struct Rng {
  uint64_t state;

  explicit Rng(uint64_t seed) : state(seed != 0 ? seed : 0x9E3779B97F4A7C15ull) {}

  uint64_t next() {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }

  // Uniform in [0, n). n <= 1 returns 0.
  uint32_t below(uint32_t n) {
    if (n <= 1) return 0;
    return static_cast<uint32_t>(next() % n);
  }

  // Uniform in [lo, hi] inclusive (returns lo when hi <= lo).
  size_t range(size_t lo, size_t hi) {
    if (hi <= lo) return lo;
    return lo + static_cast<size_t>(next() % static_cast<uint64_t>(hi - lo + 1));
  }

  // True with the given percent probability.
  bool chance(uint32_t percent) { return below(100) < percent; }
};

// ---------------------------------------------------------------------------
// Input-kind generators. Each fills `out` with `size` bytes (kSingle/kEmpty are
// the documented exceptions: 1 byte / 0 bytes); `min_lgwin` reports the window
// log the structure needs (0 = no preference).
// ---------------------------------------------------------------------------

constexpr const char* kWords[] = {
    "the",  "quick",   "brown",     "fox",    "jumps",   "over",   "lazy",
    "dog",  "and",     "then",      "it",     "was",     "brought", "to",
    "the",  "archive", "where",     "every",  "byte",    "matters", "when",
    "the",  "window",  "is",        "wide",   "enough",  "to",     "reach",
    "back", "to",      "the",       "repeat", "that",    "keeps",  "the",
    "match", "alive",  "across",    "pages",  "of",      "plain",  "english",
    "text", "with",    "punctuation", "and",  "the",     "newline", "or",
    "tab",  "separator", "between", "words",
};
constexpr size_t kWordCount = sizeof(kWords) / sizeof(kWords[0]);

// 2-byte (U+00A0..U+07FF) and 3-byte (U+4E00..U+9FFF etc.) UTF-8 fragments.
constexpr const char* kUtf8_2byte[] = {
    "\xc3\xa9", "\xc3\xa8", "\xc3\xbc", "\xc3\xb1", "\xc3\xa7", "\xc3\xa2",
    "\xc2\xa1", "\xc2\xbf", "\xc2\xb0", "\xcd\xb1", "\xce\xb2", "\xc5\x82",
};
constexpr size_t kUtf8_2byteCount = sizeof(kUtf8_2byte) / sizeof(kUtf8_2byte[0]);
constexpr const char* kUtf8_3byte[] = {
    "\xe4\xb8\xad", "\xe6\x96\x87", "\xe6\xb1\x89", "\xe6\xbc\xa2",
    "\xe5\xad\x97", "\xe3\x83\x86", "\xe3\x82\x8c", "\xe4\xbb\x8a",
    "\xe4\xb8\x96", "\xe7\x95\x8c",
};
constexpr size_t kUtf8_3byteCount = sizeof(kUtf8_3byte) / sizeof(kUtf8_3byte[0]);

void fill_random(Rng& rng, uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>(rng.next());
}

void gen_random_bytes(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)min_lgwin;
  out.resize(size);
  fill_random(rng, out.data(), size);
}

void gen_english(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)min_lgwin;
  out.clear();
  out.reserve(size + 16);
  while (out.size() < size) {
    const char* w = kWords[rng.below(static_cast<uint32_t>(kWordCount))];
    const size_t wl = std::strlen(w);
    if (rng.chance(8)) {  // occasional capitalisation
      out.push_back(static_cast<uint8_t>(
          std::toupper(static_cast<unsigned char>(w[0]))));
      out.insert(out.end(), w + 1, w + wl);
    } else {
      out.insert(out.end(), w, w + wl);
    }
    switch (rng.below(10)) {
      case 0: out.push_back('.'); break;
      case 1: out.push_back(','); break;
      case 2: out.push_back(';'); break;
      case 3: out.push_back('\n'); break;
      case 4: out.push_back(' '); break;
      case 5: out.push_back('\t'); break;
      case 6: out.push_back('!'); break;
      case 7: out.push_back('?'); break;
      case 8: out.push_back('"'); break;
      default: out.push_back('-'); break;
    }
    if (rng.chance(5)) out.push_back(' ');
  }
  out.resize(size);
}

void gen_utf8(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)min_lgwin;
  out.clear();
  out.reserve(size + 16);
  while (out.size() < size) {
    if (rng.chance(60)) {
      const char* w = kWords[rng.below(static_cast<uint32_t>(kWordCount))];
      out.insert(out.end(), w, w + std::strlen(w));
    } else if (rng.chance(2)) {
      const char* c = kUtf8_3byte[rng.below(static_cast<uint32_t>(kUtf8_3byteCount))];
      out.insert(out.end(), c, c + 3);
    } else {
      const char* c = kUtf8_2byte[rng.below(static_cast<uint32_t>(kUtf8_2byteCount))];
      out.insert(out.end(), c, c + 2);
    }
    if (rng.chance(30)) out.push_back(' ');
    if (rng.chance(5)) out.push_back('\n');
  }
  out.resize(size);
}

// Runs with short periods 1..16: each segment repeats a random 1..16-byte
// pattern (the decoder sees overlapping copies, dist < copy_len).
void gen_periodic(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)min_lgwin;
  out.resize(size);
  size_t i = 0;
  while (i < size) {
    const uint32_t period = 1 + rng.below(16);
    uint8_t pattern[16];
    fill_random(rng, pattern, period);
    const size_t seg = std::min<size_t>(size - i, rng.range(16, 64 * 1024));
    for (size_t k = 0; k < seg; ++k) out[i + k] = pattern[k % period];
    i += seg;
  }
}

// A random block placed once at offset 0 and again `dist` bytes later: long
// distances that need a large window (lgwin 22..24).
void gen_far_blocks(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  min_lgwin = 0;
  out.resize(size);
  fill_random(rng, out.data(), size);
  if (size < 4096) return;  // too small to place anything far apart
  const size_t block = std::min<size_t>(rng.range(1024, 64 * 1024), size / 4);
  const size_t dist = rng.range(size / 4, size - block);
  if (dist + block > size) return;
  // Keep the block, refill the tail with fresh noise, then re-place the block
  // far away so the copy is real but only reachable with a big window.
  std::vector<uint8_t> saved(block);
  std::memcpy(saved.data(), out.data(), block);
  fill_random(rng, out.data() + dist, size - dist);
  std::memcpy(out.data() + dist, saved.data(), block);
  int bits = 0;
  for (uint64_t d = dist; d != 0; d >>= 1) ++bits;
  min_lgwin = bits;
}

// Binary fixed-size records: [u32 counter][small-alphabet payload], repeated.
void gen_records(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)min_lgwin;
  const size_t record = static_cast<size_t>(1u << (2 + rng.below(5)));  // 4..64 bytes
  out.resize(size);
  uint32_t counter = rng.below(1u << 16);
  for (size_t i = 0; i < size; i += record) {
    const size_t n = std::min(record, size - i);
    if (n >= 4) {
      const uint32_t le = counter++;
      out[i + 0] = static_cast<uint8_t>(le);
      out[i + 1] = static_cast<uint8_t>(le >> 8);
      out[i + 2] = static_cast<uint8_t>(le >> 16);
      out[i + 3] = static_cast<uint8_t>(le >> 24);
    }
    for (size_t k = 4; k < n; ++k) out[i + k] = static_cast<uint8_t>(rng.below(16));
  }
}

void gen_zeros(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)rng;
  (void)min_lgwin;
  out.assign(size, 0);
}

void gen_single(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)size;
  (void)min_lgwin;
  out.assign(1, static_cast<uint8_t>(rng.next()));
}

void gen_empty(Rng& rng, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  (void)rng;
  (void)size;
  (void)min_lgwin;
  out.clear();
}

enum Kind {
  kRandom = 0,
  kEnglish,
  kUtf8,
  kPeriodic,
  kFarBlocks,
  kRecords,
  kZeros,
  kSingle,
  kEmpty,
  kMixed,
  kKindCount,
};

constexpr const char* kKindNames[kKindCount] = {
    "random",   "text_en",  "text_utf8", "periodic", "farblocks",
    "records",  "zeros",    "single",    "empty",    "mixed",
};

void generate(Rng& rng, Kind kind, size_t size, std::vector<uint8_t>& out, int& min_lgwin) {
  min_lgwin = 0;
  switch (kind) {
    case kRandom: gen_random_bytes(rng, size, out, min_lgwin); break;
    case kEnglish: gen_english(rng, size, out, min_lgwin); break;
    case kUtf8: gen_utf8(rng, size, out, min_lgwin); break;
    case kPeriodic: gen_periodic(rng, size, out, min_lgwin); break;
    case kFarBlocks: gen_far_blocks(rng, size, out, min_lgwin); break;
    case kRecords: gen_records(rng, size, out, min_lgwin); break;
    case kZeros: gen_zeros(rng, size, out, min_lgwin); break;
    case kSingle: gen_single(rng, size, out, min_lgwin); break;
    case kEmpty: gen_empty(rng, size, out, min_lgwin); break;
    case kMixed: {
      // Concatenation of 2..5 random segments of the other kinds, padded or
      // trimmed to exactly `size` bytes.
      out.clear();
      const size_t segments = rng.range(2, 5);
      for (size_t s = 0; s < segments; ++s) {
        const Kind part = static_cast<Kind>(rng.below(kMixed));  // never kMixed itself
        std::vector<uint8_t> piece;
        int piece_lgwin = 0;
        generate(rng, part, size / segments, piece, piece_lgwin);
        out.insert(out.end(), piece.begin(), piece.end());
        min_lgwin = std::max(min_lgwin, piece_lgwin);
      }
      if (out.size() < size) {
        const size_t have = out.size();
        out.resize(size);
        fill_random(rng, out.data() + have, size - have);
      } else if (out.size() > size) {
        out.resize(size);
      }
      break;
    }
    case kKindCount:  // sentinel, never generated
      break;
  }
}

// ---------------------------------------------------------------------------
// Streaming compression with injected FLUSH / EMIT_METADATA operations.
// ---------------------------------------------------------------------------

struct EncoderDeleter {
  void operator()(BrotliEncoderState* s) const noexcept { BrotliEncoderDestroyInstance(s); }
};

// Runs one encoder operation to completion, appending every output byte to
// `out`. The operation is always called at least once, even with zero input
// (needed for EMIT_METADATA of an empty payload, which still emits a metadata
// block). Once the operation's input is consumed, the remaining output is
// drained with PROCESS (re-calling FLUSH/EMIT_METADATA with empty input would
// emit further blocks).
void pump(BrotliEncoderState* enc, std::vector<uint8_t>& out, BrotliEncoderOperation op,
          const uint8_t* data, size_t len) {
  std::vector<uint8_t> buf(1 << 16);
  size_t avail_in = len;
  const uint8_t* next_in = data;
  bool first = true;
  uint64_t iterations = 0;
  do {
    if (++iterations > (1ull << 24)) {
      throw std::runtime_error("corpus: streaming encoder made no progress");
    }
    size_t avail_out = buf.size();
    uint8_t* next_out = buf.data();
    const BrotliEncoderOperation cur =
        (!first && avail_in == 0) ? BROTLI_OPERATION_PROCESS : op;
    if (!BrotliEncoderCompressStream(enc, cur, &avail_in, &next_in, &avail_out, &next_out,
                                     nullptr)) {
      throw std::runtime_error("corpus: BrotliEncoderCompressStream failed");
    }
    first = false;
    const size_t produced = buf.size() - avail_out;
    out.insert(out.end(), buf.begin(), buf.begin() + static_cast<ptrdiff_t>(produced));
  } while (avail_in > 0 || BrotliEncoderHasMoreOutput(enc) != BROTLI_FALSE);
}

std::vector<uint8_t> compress_streamed(Rng& rng, std::span<const uint8_t> in, int quality,
                                       int lgwin, int mode) {
  std::unique_ptr<BrotliEncoderState, EncoderDeleter> enc(
      BrotliEncoderCreateInstance(nullptr, nullptr, nullptr));
  if (!enc) throw std::runtime_error("corpus: BrotliEncoderCreateInstance failed");

  auto set_param = [&enc](BrotliEncoderParameter param, uint32_t value) {
    if (!BrotliEncoderSetParameter(enc.get(), param, value)) {
      throw std::runtime_error("corpus: BrotliEncoderSetParameter failed");
    }
  };
  set_param(BROTLI_PARAM_QUALITY, static_cast<uint32_t>(quality));
  set_param(BROTLI_PARAM_LARGE_WINDOW, 0);
  set_param(BROTLI_PARAM_LGWIN, static_cast<uint32_t>(lgwin));
  set_param(BROTLI_PARAM_MODE, static_cast<uint32_t>(mode));

  std::vector<uint8_t> out;
  out.reserve(std::max<size_t>(in.size() / 2, 1024));

  size_t pos = 0;
  while (pos < in.size()) {
    const size_t chunk = std::min<size_t>(rng.range(1, 64 * 1024), in.size() - pos);
    pump(enc.get(), out, BROTLI_OPERATION_PROCESS, in.data() + pos, chunk);
    pos += chunk;
    if (pos == in.size()) break;
    // Between chunks: sometimes force a flush, sometimes inject a metadata
    // block (payload 0..300 bytes, including empty), sometimes both.
    switch (rng.below(4)) {
      case 1:
        pump(enc.get(), out, BROTLI_OPERATION_FLUSH, nullptr, 0);
        break;
      case 2: {
        const size_t meta_len = static_cast<size_t>(rng.below(301));
        std::vector<uint8_t> meta(meta_len);
        fill_random(rng, meta.data(), meta_len);
        pump(enc.get(), out, BROTLI_OPERATION_EMIT_METADATA, meta.data(), meta_len);
        break;
      }
      case 3: {
        pump(enc.get(), out, BROTLI_OPERATION_FLUSH, nullptr, 0);
        const size_t meta_len = static_cast<size_t>(rng.below(301));
        std::vector<uint8_t> meta(meta_len);
        fill_random(rng, meta.data(), meta_len);
        pump(enc.get(), out, BROTLI_OPERATION_EMIT_METADATA, meta.data(), meta_len);
        break;
      }
      default:
        break;
    }
  }
  pump(enc.get(), out, BROTLI_OPERATION_FINISH, nullptr, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Shared verification: libbrotli must round-trip every case we hand out.
// ---------------------------------------------------------------------------

void verify_round_trip(const Case& c) {
  const std::optional<std::vector<uint8_t>> rt = oracle::decompress(c.compressed);
  if (!rt.has_value() || rt->size() != c.original.size() ||
      (c.original.size() != 0 &&
       std::memcmp(rt->data(), c.original.data(), c.original.size()) != 0)) {
    throw std::runtime_error("corpus: case '" + c.name +
                             "' does not round-trip through libbrotli");
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// random_cases
// ---------------------------------------------------------------------------

std::vector<Case> random_cases(uint64_t seed, size_t count, size_t max_bytes) {
  if (max_bytes == 0) throw std::invalid_argument("corpus: max_bytes must be > 0");
  Rng rng(seed);
  std::vector<Case> cases;
  cases.reserve(count);

  for (size_t i = 0; i < count; ++i) {
    Case c;
    const Kind kind = static_cast<Kind>(rng.below(kKindCount));
    c.name = std::string(kKindNames[kind]) + "_" + std::to_string(i);

    // Size distribution: ~85% in [0, 256 KiB], ~15% in (256 KiB, max_bytes].
    size_t target;
    if (rng.chance(15)) {
      const size_t lo = std::min<size_t>(256 * 1024, max_bytes);
      target = rng.range(lo, max_bytes);
    } else {
      target = static_cast<size_t>(rng.below(256 * 1024 + 1));
    }
    if (kind == kSingle) target = 1;
    if (kind == kEmpty) target = 0;
    if (kind == kFarBlocks) {
      // Guarantee room to place a block far apart when max_bytes allows it.
      target = std::max(target, std::min<size_t>(512 * 1024, max_bytes));
    }

    // Compression parameters: quality 0..11 roughly uniformly, lgwin 10..24,
    // mode generic/text/font. farblocks demands a large window.
    c.quality = static_cast<int>(rng.below(12));
    c.lgwin = 10 + static_cast<int>(rng.below(15));
    c.mode = static_cast<int>(rng.below(3));  // BROTLI_MODE_GENERIC/TEXT/FONT
    if (kind == kFarBlocks) c.lgwin = 22 + static_cast<int>(rng.below(3));

    int min_lgwin = 0;
    std::vector<uint8_t> original;
    generate(rng, kind, target, original, min_lgwin);
    c.original = std::move(original);
    if (min_lgwin > 0) c.lgwin = std::max(c.lgwin, std::min(min_lgwin, 24));

    // Compress: ~25% through the streaming encoder with injected ops.
    c.streamed = rng.chance(25);
    if (c.streamed) {
      c.compressed = compress_streamed(rng, c.original, c.quality, c.lgwin, c.mode);
    } else {
      oracle::EncodeParams p;
      p.quality = c.quality;
      p.lgwin = c.lgwin;
      p.mode = c.mode;
      p.large_window = false;
      c.compressed = oracle::compress(c.original, p);
    }

    verify_round_trip(c);
    cases.push_back(std::move(c));
  }
  return cases;
}

// ---------------------------------------------------------------------------
// testdata_cases
// ---------------------------------------------------------------------------

std::vector<Case> testdata_cases(const std::string& dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) {
    throw std::runtime_error("corpus: testdata directory not found: " + dir);
  }

  std::vector<std::pair<std::string, std::string>> found;  // (case name, original path)
  for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string base = entry.path().filename().string();
    const size_t pos = base.find(".compressed");
    if (pos == std::string::npos || pos == 0) continue;  // not X.compressed[.NN]
    // Accept "X.compressed" and "X.compressed.NN" (NN = one or more digits).
    const std::string tail = base.substr(pos + std::strlen(".compressed"));
    bool tail_ok = true;
    if (!tail.empty()) {
      tail_ok = tail.size() >= 2 && tail[0] == '.';
      for (size_t k = 1; tail_ok && k < tail.size(); ++k) {
        tail_ok = tail[k] >= '0' && tail[k] <= '9';
      }
    }
    if (!tail_ok) continue;
    const std::string original_path = dir + "/" + base.substr(0, pos);
    std::error_code rec;
    if (!fs::is_regular_file(original_path, rec)) continue;
    found.emplace_back(base, original_path);
  }
  std::sort(found.begin(), found.end());

  std::vector<Case> cases;
  cases.reserve(found.size());
  for (const auto& [name, original_path] : found) {
    Case c;
    c.name = name;
    c.original = oracle::read_file(original_path);
    c.compressed = oracle::read_file(dir + "/" + name);
    c.quality = -1;  // official vectors: encoder parameters unknown
    c.lgwin = -1;
    c.mode = -1;
    c.streamed = false;
    verify_round_trip(c);
    cases.push_back(std::move(c));
  }
  return cases;
}

}  // namespace vbr::corpus