// Deterministic test inputs for the match finder tests.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace vbr_test {

enum class InputKind { kRandom, kText, kRuns, kFarRepeats, kDna, kZeros, kCount };

inline const char* input_name(InputKind k) {
  switch (k) {
    case InputKind::kRandom: return "random";
    case InputKind::kText: return "text";
    case InputKind::kRuns: return "runs";
    case InputKind::kFarRepeats: return "far-repeats";
    case InputKind::kDna: return "dna";
    case InputKind::kZeros: return "zeros";
    default: return "?";
  }
}

// English-like text: Zipf-ish word choice from a fixed vocabulary, punctuation, newlines.
inline void gen_text(std::mt19937_64& rng, std::vector<uint8_t>& out, size_t n) {
  static const char* kWords[] = {
      "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as", "was", "with", "be",
      "by", "on", "not", "he", "this", "are", "or", "his", "from", "at", "which", "but", "have",
      "an", "had", "they", "you", "were", "their", "one", "all", "we", "can", "her", "has",
      "there", "been", "if", "more", "when", "will", "would", "who", "so", "no", "compression",
      "algorithm", "dictionary", "window", "distance", "literal", "context", "Brotli", "Vulkan",
      "parallel", "histogram", "candidate", "position", "between", "through", "however",
      "government", "development", "information", "experience", "remarkable", "particularly"};
  constexpr size_t kNumWords = sizeof(kWords) / sizeof(kWords[0]);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  bool cap = true;
  while (out.size() < n) {
    const size_t w = std::min(kNumWords - 1, size_t(kNumWords * u(rng) * u(rng)));
    std::string word = kWords[w];
    if (cap) word[0] = char(std::toupper(uint8_t(word[0])));
    cap = false;
    out.insert(out.end(), word.begin(), word.end());
    const double r = u(rng);
    if (r < 0.06) {
      out.push_back('.');
      cap = true;
      if (u(rng) < 0.2) out.push_back('\n');
      else out.push_back(' ');
    } else if (r < 0.12) {
      out.push_back(',');
      out.push_back(' ');
    } else {
      out.push_back(' ');
    }
  }
  out.resize(n);
}

// Builds `n` bytes of the given kind (deterministic for a seed).
inline std::vector<uint8_t> make_input(InputKind kind, size_t n, uint64_t seed) {
  std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + uint64_t(kind));
  std::vector<uint8_t> out;
  out.reserve(n + 64);
  switch (kind) {
    case InputKind::kRandom:
      while (out.size() < n) out.push_back(uint8_t(rng()));
      break;
    case InputKind::kText:
      gen_text(rng, out, n);
      break;
    case InputKind::kRuns:
      // Byte runs (1..3000), short periodic patterns, and bits of noise.
      while (out.size() < n) {
        const uint32_t sel = uint32_t(rng() % 3);
        const size_t len = 1 + rng() % 3000;
        if (sel == 0) {
          out.insert(out.end(), len, uint8_t(rng() % 4));
        } else if (sel == 1) {
          const size_t period = 2 + rng() % 13;
          uint8_t pat[16];
          for (auto& b : pat) b = uint8_t('a' + rng() % 26);
          for (size_t k = 0; k < len; ++k) out.push_back(pat[k % period]);
        } else {
          for (size_t k = 0; k < len % 64; ++k) out.push_back(uint8_t(rng()));
        }
      }
      break;
    case InputKind::kFarRepeats: {
      // Random blocks (4..64 KiB) re-copied at far distances with sparse mutations.
      std::vector<std::vector<uint8_t>> blocks;
      while (out.size() < n) {
        if (blocks.empty() || rng() % 3 == 0) {
          std::vector<uint8_t> b(4096 + rng() % 61440);
          for (auto& x : b) x = uint8_t(rng());
          blocks.push_back(b);
          out.insert(out.end(), b.begin(), b.end());
        } else {
          std::vector<uint8_t> b = blocks[rng() % blocks.size()];
          for (size_t m = rng() % 8; m > 0; --m) b[rng() % b.size()] ^= uint8_t(1 + rng() % 255);
          out.insert(out.end(), b.begin(), b.end());
          // Filler so later copies land farther away.
          for (size_t k = rng() % 200000; k > 0; --k) out.push_back(uint8_t(rng()));
        }
      }
      break;
    }
    case InputKind::kDna:
      while (out.size() < n) out.push_back("ACGT"[rng() % 4]);
      break;
    case InputKind::kZeros:
    default:
      out.assign(n, 0);
      break;
  }
  out.resize(n);
  return out;
}

inline bool read_file(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  out.clear();
  uint8_t buf[1 << 16];
  size_t got;
  while (out.size() < max_bytes && (got = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    out.insert(out.end(), buf, buf + std::min(got, max_bytes - out.size()));
  }
  std::fclose(f);
  return true;
}

}  // namespace vbr_test
