// Differential round-trip tests for the libbrotli oracle: synthetic inputs
// x quality 0..11 x lgwin {10, 16, 22, 24}, plus corrupt-input handling.
//
// Exit code: 0 = pass, 1 = fail. (77 is reserved for "skipped" per repo
// convention; this test never skips.)
#include "brotli_oracle.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr size_t KiB = 1024;
constexpr size_t MiB = 1024 * KiB;

// Deterministic xorshift64 PRNG with a fixed seed.
struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed) : s(seed == 0 ? 0x9E3779B97F4A7C15ull : seed) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  uint8_t byte() { return static_cast<uint8_t>(next() >> 32); }
};

std::vector<uint8_t> random_bytes(size_t n, uint64_t seed) {
  XorShift64 rng(seed);
  std::vector<uint8_t> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = rng.byte();
  return out;
}

std::vector<uint8_t> english_like(size_t n) {
  static const char* const kSentences[] = {
      "The quick brown fox jumps over the lazy dog. ",
      "Brotli combines a modern LZ77 variant with context modelling and "
      "Huffman coding to compress web content. ",
      "The Silesia corpus is used to benchmark lossless compression "
      "algorithms against real world data. ",
      "Every valid stream must decode byte-identically under the reference "
      "implementation before the GPU codec is trusted. ",
      "Deterministic test vectors keep the differential oracle reproducible "
      "across machines and compilers. ",
  };
  constexpr size_t kNumSentences = sizeof(kSentences) / sizeof(kSentences[0]);
  XorShift64 rng(0x5EED2026ull);
  std::vector<uint8_t> out;
  out.reserve(n);
  size_t si = 0;
  while (out.size() < n) {
    const std::string s(kSentences[si++ % kNumSentences]);
    for (size_t k = 0; k < s.size() && out.size() < n; ++k) {
      uint8_t b = static_cast<uint8_t>(s[k]);
      if ((rng.next() & 0x3F) == 0) b = rng.byte();  // small mutation
      out.push_back(b);
    }
  }
  out.resize(n);
  return out;
}

// Runs where byte i = (i / 7) % 13: exercises short-distance overlap copies.
std::vector<uint8_t> runs_pattern(size_t n) {
  std::vector<uint8_t> out(n);
  for (size_t i = 0; i < n; ++i) {
    out[i] = static_cast<uint8_t>((i / 7) % 13);
  }
  return out;
}

std::vector<uint8_t> make_mix(size_t n) {
  std::vector<uint8_t> out;
  out.reserve(n);
  auto append = [&out](const std::vector<uint8_t>& v) {
    out.insert(out.end(), v.begin(), v.end());
  };
  append(std::vector<uint8_t>(100 * KiB, 0));
  append(random_bytes(150 * KiB, 0xA11CE00Dull));
  append(english_like(250 * KiB));
  append(runs_pattern(50 * KiB));
  append(random_bytes(120 * KiB, 0xBEEF1234ull));
  append(std::vector<uint8_t>(200 * KiB, 0xAB));
  uint64_t seed = 0xF00Dull;
  while (out.size() < n) {
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    append(random_bytes(64 * KiB, seed));
  }
  out.resize(n);
  return out;
}

struct InputCase {
  std::string name;
  std::vector<uint8_t> data;
};

// Round-trip one input across the quality x lgwin grid. Skips (quality >= 10,
// input > 1 MiB) to keep the runtime bounded.
void check_roundtrip(const InputCase& c, int& combos, int& bad) {
  for (int quality = 0; quality <= 11; ++quality) {
    for (int lgwin : {10, 16, 22, 24}) {
      if (quality >= 10 && c.data.size() > MiB) continue;
      ++combos;
      std::vector<uint8_t> comp;
      try {
        comp = vbr::oracle::compress(c.data, {quality, lgwin, 0, false});
      } catch (const std::exception& e) {
        std::fprintf(stderr, "  ERROR compress %s q%d lgwin%d: %s\n", c.name.c_str(),
                     quality, lgwin, e.what());
        ++bad;
        continue;
      }
      const auto dec = vbr::oracle::decompress(comp);
      if (!dec || *dec != c.data) {
        std::fprintf(stderr, "  FAIL roundtrip %s q%d lgwin%d\n", c.name.c_str(), quality,
                     lgwin);
        ++bad;
      }
    }
  }
}

}  // namespace

int main() {
  int total_bad = 0;

  std::vector<InputCase> inputs;
  inputs.push_back({"empty", {}});
  inputs.push_back({"one_byte", std::vector<uint8_t>{0x42}});
  inputs.push_back({"zeros_64k", std::vector<uint8_t>(64 * KiB, 0)});
  inputs.push_back({"random_1m", random_bytes(1 * MiB, 0x1234ABCDull)});
  inputs.push_back({"text_1m", english_like(1 * MiB)});
  inputs.push_back({"mix_3m", make_mix(3 * MiB)});
  inputs.push_back({"runs_300k", runs_pattern(300 * KiB)});

  int total_combos = 0;
  for (const InputCase& c : inputs) {
    int combos = 0;
    int bad = 0;
    check_roundtrip(c, combos, bad);
    total_bad += bad;
    total_combos += combos;
    std::printf("input=%-10s bytes=%8zu combos=%3d fail=%d\n", c.name.c_str(),
                c.data.size(), combos, bad);
  }

  // Truncated stream: dropping the last byte of a nonempty stream must fail.
  {
    auto comp = vbr::oracle::compress(std::vector<uint8_t>(64 * KiB, 7), {9, 20, 0, false});
    comp.pop_back();
    if (vbr::oracle::decompress(comp)) {
      std::printf("FAIL truncated stream was accepted\n");
      ++total_bad;
    } else {
      std::printf("ok   truncated stream rejected\n");
    }
  }

  // Corrupted stream: one flipped byte in the middle must not crash; the
  // result is either nullopt or (valid but different) bytes.
  {
    const std::vector<uint8_t> data = english_like(256 * KiB);
    auto comp = vbr::oracle::compress(data, {7, 22, 0, false});
    if (!comp.empty()) comp[comp.size() / 2] ^= 0x40;
    const auto dec = vbr::oracle::decompress(comp);
    std::printf("ok   corrupted stream exercised (rejected=%s)\n", dec ? "no" : "yes");
  }

  // Trailing garbage after a complete stream must be rejected.
  {
    const std::vector<uint8_t> data = random_bytes(100 * KiB, 0xC0FFEEull);
    auto comp = vbr::oracle::compress(data, {5, 18, 0, false});
    comp.push_back(0x00);
    if (vbr::oracle::decompress(comp)) {
      std::printf("FAIL trailing garbage was accepted\n");
      ++total_bad;
    } else {
      std::printf("ok   trailing garbage rejected\n");
    }
  }

  // max_output cap: below the true size must fail, exact size must pass.
  {
    const std::vector<uint8_t> data = random_bytes(100 * KiB, 0x5EED1234ull);
    const auto comp = vbr::oracle::compress(data, {5, 20, 0, false});
    if (vbr::oracle::decompress(comp, data.size() - 1)) {
      std::printf("FAIL max_output cap not enforced\n");
      ++total_bad;
    } else if (!vbr::oracle::decompress(comp, data.size())) {
      std::printf("FAIL max_output exact size rejected valid stream\n");
      ++total_bad;
    } else {
      std::printf("ok   max_output cap enforced\n");
    }
  }

  // max_output exactly equal to the decoded size: the decoder can finish the
  // stream without emitting more bytes, so this must succeed and return the
  // original bytes; one byte less must be rejected.
  {
    const std::vector<uint8_t> data = random_bytes(150 * KiB, 0xD00DF00Dull);
    const auto comp = vbr::oracle::compress(data, {6, 21, 0, false});
    const auto exact = vbr::oracle::decompress(comp, data.size());
    if (!exact) {
      std::printf("FAIL max_output exact size rejected valid stream\n");
      ++total_bad;
    } else if (*exact != data) {
      std::printf("FAIL max_output exact size returned wrong bytes\n");
      ++total_bad;
    } else if (vbr::oracle::decompress(comp, data.size() - 1)) {
      std::printf("FAIL max_output size-1 accepted\n");
      ++total_bad;
    } else {
      std::printf("ok   max_output exact size round-trips\n");
    }
  }

  // Empty input to the decoder is not a valid stream.
  {
    const std::vector<uint8_t> empty;
    if (vbr::oracle::decompress(empty)) {
      std::printf("FAIL empty input accepted by decoder\n");
      ++total_bad;
    } else {
      std::printf("ok   empty input rejected by decoder\n");
    }
  }

  std::printf("%s: %zu inputs, %d combos, %d failures\n", total_bad ? "FAIL" : "PASS",
              inputs.size(), total_combos, total_bad);
  return total_bad == 0 ? 0 : 1;
}
