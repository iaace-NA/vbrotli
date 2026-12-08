// Differential tests for the CPU reference decoder (Milestone 1 phase A).
//
// Ground truth: vbr::oracle (Google libbrotli). Three suites:
//   1. every X.compressed / X.compressed.NN in VBR_BROTLI_TESTDATA_DIR must
//      decode to the bytes of X and agree with vbr::oracle::decompress;
//   2. random differential corpus (deterministic seed): varied input kinds at
//      random quality/lgwin/mode, ~20% through a streaming encoder with
//      random FLUSH / EMIT_METADATA operations; every stream must decode
//      identically. Prints per-feature coverage counts.
//   3. corruption suite: bit flips / truncations / appended garbage must not
//      crash or write out of bounds (out is allocated at exactly out_capacity,
//      run under ASan), and acceptance must agree with libbrotli.
//
// Modes: default = suites 1-3; --silesia DIR = decode libbrotli -q{1,5,9,11}
// outputs of every file in DIR (exit 77 if DIR missing).

#include "brotli_refdec.h"

#include "brotli_oracle.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"

#include <brotli/encode.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void fail(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "test_refdec FAILED: ");
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "\n");
  ++g_failures;
}

// ---- tables (built once) ------------------------------------------------------------------------------
struct TestTables {
  vbr::StaticTables st;
  vbr::PrefixCodeLUT lut;
  vbr::refdec::Tables t;
  TestTables() : st(vbr::build_static_tables()), lut(vbr::build_prefix_code_lut()) {
    t.dict = st.dict.data();
    t.dict_lut = &st.lut;
    t.transforms = st.transforms.data();
    t.affixes = st.affixes.data();
    t.prefix = &lut;
  }
};
const TestTables& tables() {
  static const TestTables tt;
  return tt;
}

// ---- refdec invocation over the raw ABI -------------------------------------------------------------------
// Pads the input into words (+8 zero bytes per the ABI), allocates the exact
// scratch arena, and decodes into caller-provided `out` of exactly `cap`
// bytes (ASan-visible bounds).
// The scratch arena is poisoned (not zeroed) so that any read of a region the decoder did not
// write first shows up as a mismatch. Optionally returns the time spent inside decode().
vbr::DecodeResult refdec_decode(const std::vector<uint8_t>& in, size_t cap,
                                uint8_t* out, vbr::refdec::DecStats* stats,
                                double* seconds = nullptr) {
  size_t n_words = (in.size() + 3u) / 4u + 2u;
  std::vector<uint32_t> in_words(n_words, 0u);
  if (!in.empty()) std::memcpy(in_words.data(), in.data(), in.size());
  static std::vector<uint32_t> scratch(VBR_DEC_SCRATCH_BYTES / 4u);
  std::fill(scratch.begin(), scratch.end(), 0xDEADBEEFu);
  auto t0 = std::chrono::steady_clock::now();
  vbr::DecodeResult r = vbr::refdec::decode(in_words.data(), static_cast<uint32_t>(in.size()),
                                            out, static_cast<uint32_t>(cap), scratch.data(),
                                            tables().t, stats);
  if (seconds) {
    *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  return r;
}

std::string status_name(uint32_t s) {
  switch (s) {
    case VBR_DEC_OK: return "OK";
    case VBR_DEC_ERR_FORMAT: return "FORMAT";
    case VBR_DEC_ERR_TRUNCATED: return "TRUNCATED";
    case VBR_DEC_ERR_OUTPUT_OVERFLOW: return "OUTPUT_OVERFLOW";
    case VBR_DEC_ERR_SCRATCH: return "SCRATCH";
    case VBR_DEC_ERR_TRAILING_DATA: return "TRAILING_DATA";
    default: return "UNKNOWN";
  }
}

// ---- suite 1: libbrotli official test vectors -------------------------------------------------------------------
size_t count_compressed_files(const std::filesystem::path& dir) {
  size_t n = 0;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.is_regular_file() &&
        e.path().filename().string().rfind(".compressed") != std::string::npos) {
      ++n;
    }
  }
  return n;
}

void run_testdata() {
  namespace fs = std::filesystem;
  fs::path dir = VBR_BROTLI_TESTDATA_DIR;
  size_t total = count_compressed_files(dir);
  int n = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    std::string name = e.path().filename().string();
    size_t pos = name.rfind(".compressed");
    if (pos == std::string::npos) continue;
    std::string base = name.substr(0, pos);  // strips ".compressed" and ".NN"
    fs::path base_path = dir / base;
    if (!fs::exists(base_path)) {
      fail("%s: no base file %s", name.c_str(), base.c_str());
      continue;
    }
    std::vector<uint8_t> comp = vbr::oracle::read_file(e.path().string());
    std::vector<uint8_t> want = vbr::oracle::read_file(base_path.string());
    auto o = vbr::oracle::decompress(comp);
    if (!o) {
      fail("%s: oracle rejects its own test vector", name.c_str());
      continue;
    }
    if (*o != want) {
      fail("%s: oracle output != testdata file %s", name.c_str(), base.c_str());
      continue;
    }
    // refdec with the EXACT decoded size as capacity.
    std::vector<uint8_t> out(want.size());
    vbr::refdec::DecStats stats;
    vbr::DecodeResult r = refdec_decode(comp, want.size(), out.data(), &stats);
    if (r.status != VBR_DEC_OK) {
      fail("%s: refdec status %s (%u) detail %u, out_size %u", name.c_str(),
           status_name(r.status).c_str(), r.status, r.detail, r.out_size);
      continue;
    }
    if (r.out_size != want.size() ||
        (want.size() != 0 && std::memcmp(out.data(), want.data(), want.size()) != 0)) {
      fail("%s: refdec bytes differ (out_size %u vs %zu)", name.c_str(),
           r.out_size, want.size());
      continue;
    }
    if (r.in_consumed != comp.size()) {
      fail("%s: in_consumed %u != %zu", name.c_str(), r.in_consumed, comp.size());
      continue;
    }
    // Also exercise the convenience wrapper.
    auto o2 = vbr::refdec::decode_bytes(comp, want.size());
    if (!o2 || *o2 != want) {
      fail("%s: decode_bytes mismatch", name.c_str());
      continue;
    }
    ++n;
  }
  std::printf("testdata: %d/%zu vectors decode identically\n", n, total);
}

// ---- random corpus --------------------------------------------------------------------------------------
std::mt19937_64 g_rng(0x5EED'2026'1207ULL);

uint64_t rnd(uint64_t n) { return g_rng() % n; }  // [0, n)
uint64_t rnd_range(uint64_t lo, uint64_t hi) { return lo + rnd(hi - lo + 1); }

const char* const kWords[] = {
    "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "and",
    "then", "it", "slept", "for", "a", "while", "because", "of", "rain",
    "windows", "were", "closed", "she", "had", "already", "left", "with",
    "her", "two", "cats", "under", "the", "table", "while", "numbers",
    "grow", "every", "day", "data", "is", "not", "just", "stored", "but",
    "also", "processed", "in", "many", "different", "ways", "this", "that",
    "those", "these", "there", "their", "about", "would", "could", "should",
    "make", "will", "have", "been", "were", "says", "said", "tells", "asked"};
constexpr int kNumWords = int(sizeof(kWords) / sizeof(kWords[0]));

std::vector<uint8_t> gen_random(uint64_t n) {
  std::vector<uint8_t> v(n);
  for (uint64_t i = 0; i < n; ++i) v[i] = (uint8_t)rnd(256);
  return v;
}

std::vector<uint8_t> gen_text(uint64_t n) {
  std::vector<uint8_t> v;
  v.reserve(n + 64);
  while (v.size() < n) {
    const char* w = kWords[rnd(kNumWords)];
    int len = (int)std::strlen(w);
    bool upper = rnd(4) == 0;
    for (int i = 0; i < len && v.size() < n; ++i) {
      v.push_back(upper ? (uint8_t)(w[i] & ~32) : (uint8_t)w[i]);
    }
    uint64_t sep = rnd(10);
    if (sep < 6) v.push_back(' ');
    else if (sep == 6) v.push_back('.');
    else if (sep == 7) v.push_back(',');
    else if (sep == 8) v.push_back('\n');
    else v.push_back(' ');
  }
  v.resize(n);
  return v;
}

std::vector<uint8_t> gen_rep_short(uint64_t n) {
  uint64_t p = rnd_range(1, 16);
  std::vector<uint8_t> pattern(p);
  for (auto& b : pattern) b = (uint8_t)rnd(256);
  std::vector<uint8_t> v(n);
  for (uint64_t i = 0; i < n; ++i) v[i] = pattern[i % p];
  if (n > 16 && rnd(2) == 0) {  // occasional mutation
    for (uint64_t k = rnd(4); k < n; k += rnd_range(7, 64)) v[k] = (uint8_t)rnd(256);
  }
  return v;
}

std::vector<uint8_t> gen_rep_long(uint64_t n) {
  uint64_t bs = rnd_range(1024, 65536);
  if (bs > n && n > 0) bs = n;
  std::vector<uint8_t> block;
  if (rnd(2) == 0) {
    block = gen_rep_short(bs ? bs : 1);
  } else {
    block.resize(bs);
    for (auto& b : block) b = (uint8_t)rnd(256);
  }
  std::vector<uint8_t> v(n);
  for (uint64_t i = 0; i < n; ++i) v[i] = block[i % block.size()];
  return v;
}

void put_utf8(std::vector<uint8_t>& v, uint32_t cp) {
  if (cp < 0x80) {
    v.push_back((uint8_t)cp);
  } else if (cp < 0x800) {
    v.push_back((uint8_t)(0xC0 | (cp >> 6)));
    v.push_back((uint8_t)(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    v.push_back((uint8_t)(0xE0 | (cp >> 12)));
    v.push_back((uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
    v.push_back((uint8_t)(0x80 | (cp & 0x3F)));
  } else {
    v.push_back((uint8_t)(0xF0 | (cp >> 18)));
    v.push_back((uint8_t)(0x80 | ((cp >> 12) & 0x3F)));
    v.push_back((uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
    v.push_back((uint8_t)(0x80 | (cp & 0x3F)));
  }
}

std::vector<uint8_t> gen_utf8(uint64_t n) {
  std::vector<uint8_t> v;
  v.reserve(n + 16);
  while (v.size() < n) {
    uint64_t k = rnd(10);
    if (k < 5) {
      v.push_back((uint8_t)rnd_range(0x20, 0x7F));
    } else if (k < 7) {
      put_utf8(v, rnd_range(0x80, 0x7FF));
    } else if (k < 9) {
      put_utf8(v, rnd_range(0x4E00, 0x9FFF));  // CJK
    } else {
      put_utf8(v, rnd_range(0x1F600, 0x1F64F));  // emoji
    }
    if (rnd(8) == 0) v.push_back('\n');
  }
  v.resize(n);
  return v;
}

std::vector<uint8_t> gen_records(uint64_t n) {
  uint64_t rs = rnd(3) == 0 ? 16 : (rnd(3) == 1 ? 32 : 64);
  std::vector<uint8_t> v;
  v.reserve(n);
  uint32_t key = (uint32_t)rnd(1000);
  while (v.size() < n) {
    uint64_t rec_start = v.size();
    for (uint64_t i = 0; i < rs && v.size() < n; ++i) {
      if (i + 4 <= rs) {
        uint32_t f = (i == 0) ? key : (uint32_t)rnd(100000);
        v.push_back((uint8_t)(f & 0xFF));
        v.push_back((uint8_t)((f >> 8) & 0xFF));
        v.push_back((uint8_t)((f >> 16) & 0xFF));
        v.push_back((uint8_t)((f >> 24) & 0xFF));
        i += 3;
      } else {
        v.push_back((uint8_t)rnd(256));
      }
    }
    if (rnd(4) == 0) key += rnd(3);  // some keys repeat
    (void)rec_start;
  }
  v.resize(n);
  return v;
}

std::vector<uint8_t> gen_concat(uint64_t n) {
  std::vector<uint8_t> v;
  int chunks = (int)rnd_range(2, 8);
  for (int i = 0; i < chunks && v.size() < n; ++i) {
    uint64_t cn = rnd_range(0, n / (uint64_t)(chunks - i) + 16);
    if (v.size() + cn > n) cn = n - v.size();
    std::vector<uint8_t> c;
    switch (rnd(6)) {
      case 0: c = gen_random(cn); break;
      case 1: c = gen_text(cn); break;
      case 2: c = gen_rep_short(cn); break;
      case 3: c = gen_rep_long(cn); break;
      case 4: c = gen_utf8(cn); break;
      default: c = gen_records(cn); break;
    }
    v.insert(v.end(), c.begin(), c.end());
  }
  v.resize(n);
  return v;
}

std::vector<uint8_t> gen_input(uint64_t size) {
  uint64_t kind = rnd(7);
  switch (kind) {
    case 0: return gen_random(size);
    case 1: return gen_text(size);
    case 2: return gen_rep_short(size);
    case 3: return gen_rep_long(size);
    case 4: return gen_utf8(size);
    case 5: return gen_records(size);
    default: return gen_concat(size);
  }
}

// ---- streaming encoder with random FLUSH / EMIT_METADATA ----------------------------------------------------
struct EncoderDeleter {
  void operator()(BrotliEncoderState* s) const noexcept {
    BrotliEncoderDestroyInstance(s);
  }
};

// Compresses `in` through BrotliEncoderCompressStream with a random schedule
// of PROCESS chunks interleaved with FLUSH and EMIT_METADATA (random payload,
// possibly empty) operations. Counts the injected ops.
std::vector<uint8_t> compress_streaming(const std::vector<uint8_t>& in,
                                        const vbr::oracle::EncodeParams& p,
                                        uint64_t* n_meta, uint64_t* n_flush) {
  *n_meta = 0;
  *n_flush = 0;
  std::unique_ptr<BrotliEncoderState, EncoderDeleter> enc(
      BrotliEncoderCreateInstance(nullptr, nullptr, nullptr));
  if (!enc) throw std::runtime_error("encoder create failed");
  if (!BrotliEncoderSetParameter(enc.get(), BROTLI_PARAM_QUALITY,
                                 (uint32_t)p.quality) ||
      !BrotliEncoderSetParameter(enc.get(), BROTLI_PARAM_LGWIN,
                                 (uint32_t)p.lgwin) ||
      !BrotliEncoderSetParameter(enc.get(), BROTLI_PARAM_MODE, (uint32_t)p.mode) ||
      !BrotliEncoderSetParameter(enc.get(), BROTLI_PARAM_LARGE_WINDOW, 0u)) {
    throw std::runtime_error("encoder params failed");
  }

  struct Op {
    BrotliEncoderOperation op;
    std::vector<uint8_t> data;
  };
  std::vector<Op> ops;
  size_t pos = 0;
  bool first = true;
  while (pos < in.size()) {
    if (!first && rnd(100) < 30) {
      if (rnd(2) == 0) {
        ops.push_back({BROTLI_OPERATION_FLUSH, {}});
        ++*n_flush;
      } else {
        std::vector<uint8_t> meta(rnd(65));  // 0..64 bytes, empty allowed
        for (auto& b : meta) b = (uint8_t)rnd(256);
        ops.push_back({BROTLI_OPERATION_EMIT_METADATA, std::move(meta)});
        ++*n_meta;
      }
    }
    first = false;
    uint64_t cn = rnd_range(1, 256 * 1024);
    if (cn > in.size() - pos) cn = in.size() - pos;
    ops.push_back({BROTLI_OPERATION_PROCESS,
                   std::vector<uint8_t>(in.begin() + (long)pos,
                                        in.begin() + (long)(pos + cn))});
    pos += (size_t)cn;
  }
  ops.push_back({BROTLI_OPERATION_FINISH, {}});

  std::vector<uint8_t> out;
  size_t written = 0;
  for (const Op& op : ops) {
    size_t avail_in = op.data.size();
    const uint8_t* next_in = op.data.data();
    uint64_t guard = 0;
    for (;;) {
      if (++guard > 1000000) throw std::runtime_error("op loop stuck");
      if (written == out.size()) {
        out.resize(out.size() + std::max<size_t>(1 << 16, out.size() / 2));
      }
      size_t avail_out = out.size() - written;
      uint8_t* next_out = out.data() + written;
      size_t total_out = 0;
      if (!BrotliEncoderCompressStream(enc.get(), op.op, &avail_in, &next_in,
                                       &avail_out, &next_out, &total_out)) {
        throw std::runtime_error("CompressStream failed");
      }
      written = out.size() - avail_out;
      // Completion: the op's input is drained and the output buffer is not
      // full (a full buffer means "grow and call again"). PROCESS may leave
      // buffered output for later ops; FLUSH/META/FINISH must fully complete.
      bool drained = (avail_in == 0);
      bool not_full = (avail_out != 0);
      if (op.op == BROTLI_OPERATION_PROCESS) {
        if (drained) break;
      } else if (drained && not_full) {
        if (op.op == BROTLI_OPERATION_FINISH &&
            !BrotliEncoderIsFinished(enc.get())) {
          continue;
        }
        break;
      }
    }
  }
  if (!BrotliEncoderIsFinished(enc.get())) {
    throw std::runtime_error("encoder not finished");
  }
  out.resize(written);
  return out;
}

// ---- suite 2: random differential corpus -------------------------------------------------------------------
struct Coverage {
  vbr::refdec::DecStats s;
  uint64_t streams = 0;
  uint64_t streams_with_meta = 0;
  uint64_t streams_with_uncompressed = 0;
  uint64_t streams_with_nbltypes_gt1 = 0;
  uint64_t streams_with_dict = 0;
  uint64_t streams_with_ctxmap = 0;
  uint64_t streams_with_mtf = 0;
  uint64_t streams_with_rle = 0;
  uint64_t streaming_cases = 0;
  uint64_t encoder_meta_blocks = 0;
  uint64_t encoder_flushes = 0;
  uint64_t total_in = 0, total_out = 0;
  uint32_t min_window_bits = 99;
  uint64_t overflow_checks = 0;
};

void accumulate(Coverage* cov, const vbr::refdec::DecStats& s) {
  cov->s.metablocks += s.metablocks;
  cov->s.metadata_blocks += s.metadata_blocks;
  cov->s.uncompressed_blocks += s.uncompressed_blocks;
  cov->s.commands += s.commands;
  cov->s.dict_ref_commands += s.dict_ref_commands;
  cov->s.complex_prefix_codes += s.complex_prefix_codes;
  cov->s.simple_prefix_codes += s.simple_prefix_codes;
  cov->s.literal_block_switches += s.literal_block_switches;
  cov->s.command_block_switches += s.command_block_switches;
  cov->s.distance_block_switches += s.distance_block_switches;
  cov->s.context_maps_nontrivial += s.context_maps_nontrivial;
  cov->s.context_map_imtf += s.context_map_imtf;
  cov->s.context_map_rle += s.context_map_rle;
  if (s.max_num_block_types > cov->s.max_num_block_types) {
    cov->s.max_num_block_types = s.max_num_block_types;
  }
  if (s.window_bits > cov->s.window_bits) cov->s.window_bits = s.window_bits;
  if (s.window_bits < cov->min_window_bits) cov->min_window_bits = s.window_bits;
  if (s.max_npostfix > cov->s.max_npostfix) cov->s.max_npostfix = s.max_npostfix;
  if (s.max_ndirect > cov->s.max_ndirect) cov->s.max_ndirect = s.max_ndirect;
}

// Generates one random input (size distribution: mostly 0..2 MiB, a few up to
// 8 MiB).
uint64_t g_max_size = ~0ull;  // --max-size: caps random input sizes (fuzzing)

std::vector<uint8_t> gen_case_input(bool quick) {
  uint64_t size;
  uint64_t roll = rnd(100);
  if (!quick && roll < 4) {
    size = rnd_range(2u << 20, 8u << 20);  // a few up to 8 MiB
  } else if (roll < 35) {
    size = rnd_range(0, 64u << 10);
  } else {
    size = rnd_range(0, 2u << 20);
  }
  if (size > g_max_size) size = rnd_range(0, g_max_size);
  return gen_input(size);
}

void run_random(uint64_t count, bool quick, Coverage* cov,
                std::vector<std::vector<uint8_t>>* saved_streams) {
  for (uint64_t i = 0; i < count; ++i) {
    std::vector<uint8_t> in = gen_case_input(quick);
    vbr::oracle::EncodeParams p;
    p.quality = (int)rnd(12);       // 0..11
    p.lgwin = (int)rnd_range(10, 24);
    p.mode = (int)rnd(3);           // generic / text / font
    p.large_window = false;

    std::vector<uint8_t> comp;
    bool streaming = rnd(100) < 20;
    try {
      if (streaming) {
        uint64_t nm = 0, nf = 0;
        comp = compress_streaming(in, p, &nm, &nf);
        cov->streaming_cases++;
        cov->encoder_meta_blocks += nm;
        cov->encoder_flushes += nf;
      } else {
        comp = vbr::oracle::compress(in, p);
      }
    } catch (const std::exception& e) {
      fail("case %llu: compress threw: %s", (unsigned long long)i, e.what());
      continue;
    }

    auto o = vbr::oracle::decompress(comp);
    if (!o) {
      fail("case %llu: oracle rejects encoder output (q=%d lgwin=%d mode=%d)",
           (unsigned long long)i, p.quality, p.lgwin, p.mode);
      continue;
    }
    if (*o != in) {
      fail("case %llu: oracle roundtrip differs from input", (unsigned long long)i);
      continue;
    }

    std::vector<uint8_t> out(o->size());
    vbr::refdec::DecStats stats;
    vbr::DecodeResult r = refdec_decode(comp, o->size(), out.data(), &stats);
    bool bad = r.status != VBR_DEC_OK || r.out_size != o->size() ||
               (o->size() != 0 && std::memcmp(out.data(), o->data(), o->size()) != 0);
    if (bad && std::getenv("VBR_REFDEC_DUMP_DIR")) {
      std::string path = std::string(std::getenv("VBR_REFDEC_DUMP_DIR")) + "/fail_" +
                         std::to_string(i) + ".br";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (f) {
        std::fwrite(comp.data(), 1, comp.size(), f);
        std::fclose(f);
      }
    }
    if (r.status != VBR_DEC_OK) {
      fail("case %llu (q=%d lgwin=%d mode=%d size=%zu streaming=%d): refdec %s "
           "detail %u out_size %u",
           (unsigned long long)i, p.quality, p.lgwin, p.mode, in.size(),
           (int)streaming, status_name(r.status).c_str(), r.detail, r.out_size);
      continue;
    }
    if (r.out_size != o->size() ||
        (o->size() != 0 &&
         std::memcmp(out.data(), o->data(), o->size()) != 0)) {
      fail("case %llu: refdec bytes differ from oracle", (unsigned long long)i);
      continue;
    }
    if (r.in_consumed != comp.size()) {
      fail("case %llu: in_consumed %u != %zu", (unsigned long long)i,
           r.in_consumed, comp.size());
      continue;
    }
    // One byte too little output capacity must be OUTPUT_OVERFLOW (out is allocated at exactly
    // the capacity, so ASan catches any write past it), with a correct output prefix.
    if (!o->empty() && rnd(4) == 0) {
      std::vector<uint8_t> small(o->size() - 1);
      vbr::DecodeResult r2 = refdec_decode(comp, small.size(), small.data(), nullptr);
      if (r2.status != VBR_DEC_ERR_OUTPUT_OVERFLOW || r2.out_size > small.size() ||
          (r2.out_size != 0 && std::memcmp(small.data(), o->data(), r2.out_size) != 0)) {
        fail("case %llu: capacity size-1 gave %s (out_size %u), want OUTPUT_OVERFLOW",
             (unsigned long long)i, status_name(r2.status).c_str(), r2.out_size);
        continue;
      }
      cov->overflow_checks++;
    }
    cov->streams++;
    cov->total_in += in.size();
    cov->total_out += o->size();
    if (stats.metadata_blocks > 0) cov->streams_with_meta++;
    if (stats.uncompressed_blocks > 0) cov->streams_with_uncompressed++;
    if (stats.max_num_block_types > 1) cov->streams_with_nbltypes_gt1++;
    if (stats.dict_ref_commands > 0) cov->streams_with_dict++;
    if (stats.context_maps_nontrivial > 0) cov->streams_with_ctxmap++;
    if (stats.context_map_imtf > 0) cov->streams_with_mtf++;
    if (stats.context_map_rle > 0) cov->streams_with_rle++;
    accumulate(cov, stats);
    if (saved_streams && saved_streams->size() < 400) {
      saved_streams->push_back(comp);
    }
  }
}

void print_coverage(const Coverage& cov) {
  auto u = [](uint64_t v) { return (unsigned long long)v; };
  std::printf(
      "coverage: streams=%llu streaming=%llu encoder_meta_ops=%llu encoder_flushes=%llu "
      "overflow_checks=%llu\n"
      "  in=%llu B out=%llu B window_bits=%u..%u\n"
      "  metablocks=%llu metadata_blocks=%llu uncompressed_blocks=%llu\n"
      "  prefix codes: simple=%llu complex=%llu\n"
      "  commands=%llu dict_ref_commands=%llu\n"
      "  block_switches L=%llu I=%llu D=%llu max_num_block_types=%u\n"
      "  context_maps(nontrivial)=%llu rle=%llu imtf=%llu max_npostfix=%u max_ndirect=%u\n"
      "  streams with: metadata=%llu uncompressed=%llu nbltypes>1=%llu dict=%llu "
      "ctxmap=%llu imtf=%llu rle=%llu\n",
      u(cov.streams), u(cov.streaming_cases), u(cov.encoder_meta_blocks),
      u(cov.encoder_flushes), u(cov.overflow_checks), u(cov.total_in), u(cov.total_out),
      cov.min_window_bits, cov.s.window_bits, u(cov.s.metablocks), u(cov.s.metadata_blocks),
      u(cov.s.uncompressed_blocks), u(cov.s.simple_prefix_codes),
      u(cov.s.complex_prefix_codes), u(cov.s.commands), u(cov.s.dict_ref_commands),
      u(cov.s.literal_block_switches), u(cov.s.command_block_switches),
      u(cov.s.distance_block_switches), cov.s.max_num_block_types,
      u(cov.s.context_maps_nontrivial), u(cov.s.context_map_rle), u(cov.s.context_map_imtf),
      cov.s.max_npostfix, cov.s.max_ndirect, u(cov.streams_with_meta),
      u(cov.streams_with_uncompressed), u(cov.streams_with_nbltypes_gt1),
      u(cov.streams_with_dict), u(cov.streams_with_ctxmap), u(cov.streams_with_mtf),
      u(cov.streams_with_rle));
}

// ---- suite 3: corruption -------------------------------------------------------------------------------------
void run_corruption(uint64_t count,
                    const std::vector<std::vector<uint8_t>>& base_streams) {
  uint64_t mism_refdec_ok_oracle_no = 0;   // must be 0
  uint64_t mism_oracle_ok_refdec_no = 0;   // should be 0
  uint64_t mism_bytes = 0;                 // must be 0
  uint64_t statuses[8] = {0};
  int reported = 0;
  for (uint64_t i = 0; i < count; ++i) {
    if (base_streams.empty()) break;
    const std::vector<uint8_t>& base = base_streams[rnd(base_streams.size())];
    std::vector<uint8_t> mut = base;
    uint64_t type = rnd(3);
    if (type == 0) {  // flip 1..3 random bits
      int flips = (int)rnd_range(1, 3);
      for (int f = 0; f < flips && !mut.empty(); ++f) {
        size_t pos = rnd(mut.size());
        mut[pos] ^= (uint8_t)(1u << rnd(8));
      }
    } else if (type == 1) {  // truncate at a random point
      size_t cut = mut.empty() ? 0 : rnd(mut.size() + 1);
      mut.resize(cut);
    } else {  // append garbage
      size_t n = rnd_range(1, 16);
      for (size_t k = 0; k < n; ++k) mut.push_back((uint8_t)rnd(256));
    }

    auto o = vbr::oracle::decompress(mut, 1u << 28);
    // Exact capacity when libbrotli accepts; otherwise 32 MiB (> two maximal meta-blocks), so
    // most rejections come from the format checks rather than OUTPUT_OVERFLOW. Allocated
    // uninitialised at exactly `cap` bytes (ASan-visible bounds, cheap for large caps).
    size_t cap = o ? o->size() : (size_t(1) << 25);
    std::unique_ptr<uint8_t[]> out(new uint8_t[cap]);
    vbr::refdec::DecStats stats;
    vbr::DecodeResult r = refdec_decode(mut, cap, out.get(), &stats);
    statuses[r.status & 7]++;

    bool refdec_ok = (r.status == VBR_DEC_OK);
    if (refdec_ok && !o) {
      ++mism_refdec_ok_oracle_no;
      if (reported++ < 5) {
        std::fprintf(stderr,
                     "corruption mismatch: refdec OK (out %u) but oracle "
                     "rejects; input size %zu, first bytes: ",
                     r.out_size, mut.size());
        for (size_t k = 0; k < std::min<size_t>(16, mut.size()); ++k)
          std::fprintf(stderr, "%02x", mut[k]);
        std::fprintf(stderr, "\n");
      }
    } else if (!refdec_ok && o) {
      ++mism_oracle_ok_refdec_no;
      if (reported++ < 5) {
        std::fprintf(stderr,
                     "corruption mismatch: oracle OK (out %zu) but refdec %s "
                     "(detail %u, out_size %u); input size %zu, first bytes: ",
                     o->size(), status_name(r.status).c_str(), r.detail,
                     r.out_size, mut.size());
        for (size_t k = 0; k < std::min<size_t>(16, mut.size()); ++k)
          std::fprintf(stderr, "%02x", mut[k]);
        std::fprintf(stderr, "\n");
      }
    } else if (refdec_ok && o) {
      if (r.out_size != o->size() ||
          (o->size() != 0 &&
           std::memcmp(out.get(), o->data(), o->size()) != 0)) {
        ++mism_bytes;
      }
    }
  }
  std::printf(
      "corruption: %llu streams; acceptance disagreements: refdec_ok_oracle_no="
      "%llu oracle_ok_refdec_no=%llu bytes_differ=%llu\n",
      (unsigned long long)count,
      (unsigned long long)mism_refdec_ok_oracle_no,
      (unsigned long long)mism_oracle_ok_refdec_no,
      (unsigned long long)mism_bytes);
  std::printf("  refdec status histogram: OK=%llu FORMAT=%llu TRUNCATED=%llu "
              "OUTPUT_OVERFLOW=%llu SCRATCH=%llu TRAILING_DATA=%llu\n",
              (unsigned long long)statuses[0], (unsigned long long)statuses[1],
              (unsigned long long)statuses[2],
              (unsigned long long)statuses[3], (unsigned long long)statuses[4],
              (unsigned long long)statuses[5]);
  if (mism_refdec_ok_oracle_no || mism_oracle_ok_refdec_no || mism_bytes) {
    ++g_failures;
  }
}

// ---- silesia mode ----------------------------------------------------------------------------------------
// Compresses every file of DIR with libbrotli at q1/5/9/11 (lgwin 24; files compressed in
// parallel), then decodes each stream single-threaded with refdec and libbrotli and reports the
// decode throughput (MB/s of decompressed output).
int run_silesia(const std::string& dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
    std::fprintf(stderr, "silesia dir not found: %s\n", dir.c_str());
    return 77;
  }
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file()) files.push_back(e.path());
  }
  std::sort(files.begin(), files.end());
  const int kQualities[4] = {1, 5, 9, 11};
  struct Item {
    std::vector<uint8_t> data;
    std::vector<uint8_t> comp[4];
    std::string error;
  };
  std::vector<Item> items(files.size());
  {
    std::vector<std::thread> threads;
    for (size_t f = 0; f < files.size(); ++f) {
      threads.emplace_back([&, f] {
        try {
          items[f].data = vbr::oracle::read_file(files[f].string());
          for (int qi = 0; qi < 4; ++qi) {
            vbr::oracle::EncodeParams p;
            p.quality = kQualities[qi];
            p.lgwin = 24;
            items[f].comp[qi] = vbr::oracle::compress(items[f].data, p);
          }
        } catch (const std::exception& ex) {
          items[f].error = ex.what();
        }
      });
    }
    for (auto& t : threads) t.join();
  }
  int nstreams = 0;
  double ref_s[4] = {0, 0, 0, 0}, lib_s[4] = {0, 0, 0, 0};
  uint64_t bytes[4] = {0, 0, 0, 0}, comp_bytes[4] = {0, 0, 0, 0};
  for (size_t f = 0; f < files.size(); ++f) {
    std::string name = files[f].filename().string();
    if (!items[f].error.empty()) {
      fail("silesia %s: %s", name.c_str(), items[f].error.c_str());
      continue;
    }
    for (int qi = 0; qi < 4; ++qi) {
      const std::vector<uint8_t>& comp = items[f].comp[qi];
      auto t0 = std::chrono::steady_clock::now();
      auto o = vbr::oracle::decompress(comp);
      lib_s[qi] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (!o || *o != items[f].data) {
        fail("silesia %s q%d: oracle roundtrip failed", name.c_str(), kQualities[qi]);
        continue;
      }
      std::vector<uint8_t> out(o->size());
      double sec = 0;
      vbr::DecodeResult r = refdec_decode(comp, o->size(), out.data(), nullptr, &sec);
      if (r.status != VBR_DEC_OK || r.out_size != o->size() ||
          (o->size() != 0 && std::memcmp(out.data(), o->data(), o->size()) != 0)) {
        fail("silesia %s q%d: refdec %s detail %u", name.c_str(), kQualities[qi],
             status_name(r.status).c_str(), r.detail);
        continue;
      }
      ref_s[qi] += sec;
      bytes[qi] += o->size();
      comp_bytes[qi] += comp.size();
      ++nstreams;
    }
  }
  std::printf("silesia: %zu files x q{1,5,9,11} = %d streams decode identically\n",
              files.size(), nstreams);
  for (int qi = 0; qi < 4; ++qi) {
    double mb = (double)bytes[qi] / 1e6;
    std::printf("  q%-2d %8.1f MB -> %7.1f MB  refdec %7.1f MB/s  libbrotli %7.1f MB/s\n",
                kQualities[qi], mb, (double)comp_bytes[qi] / 1e6,
                ref_s[qi] > 0 ? mb / ref_s[qi] : 0.0, lib_s[qi] > 0 ? mb / lib_s[qi] : 0.0);
  }
  return g_failures ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  uint64_t count = 600;
  uint64_t corruption = 300;
  std::string silesia_dir;
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--count" && i + 1 < argc) {
      count = std::stoull(argv[++i]);
    } else if (a == "--seed" && i + 1 < argc) {
      g_rng.seed(std::stoull(argv[++i]));
    } else if (a == "--corruption" && i + 1 < argc) {
      corruption = std::stoull(argv[++i]);
    } else if (a == "--silesia" && i + 1 < argc) {
      silesia_dir = argv[++i];
    } else if (a == "--max-size" && i + 1 < argc) {
      g_max_size = std::stoull(argv[++i]);
    } else if (a == "--quick") {
      quick = true;
    } else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      return 1;
    }
  }

  if (!silesia_dir.empty()) {
    return run_silesia(silesia_dir);
  }

  if (!quick) {
    run_testdata();
  }
  Coverage cov;
  std::vector<std::vector<uint8_t>> saved_streams;
  run_random(count, quick, &cov, &saved_streams);
  print_coverage(cov);
  run_corruption(corruption, saved_streams);

  if (g_failures) {
    std::fprintf(stderr, "test_refdec: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_refdec OK\n");
  return 0;
}