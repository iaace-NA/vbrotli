// Corpus test (Milestone 1, phase B): checks that random_cases() is
// deterministic for a given seed and prints a summary table (count per quality
// level, per input kind, streamed count, total sizes) for the random corpus
// and for the official libbrotli test vectors.
//
// Every case handed back by either generator has already been verified to
// round-trip through the libbrotli oracle (corpus.cpp throws otherwise).

#include "corpus.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

// Input-kind label = name prefix before the LAST '_' (indices are appended
// after the kind, and kind names never contain a trailing underscore).
std::string kind_of(const std::string& name) {
  const size_t pos = name.rfind('_');
  return pos == std::string::npos ? name : name.substr(0, pos);
}

void print_totals(const char* label, const std::vector<vbr::corpus::Case>& cases) {
  size_t streamed = 0;
  uint64_t orig = 0;
  uint64_t comp = 0;
  for (const auto& c : cases) {
    streamed += c.streamed ? 1 : 0;
    orig += c.original.size();
    comp += c.compressed.size();
  }
  std::printf("%s: %zu cases, %zu streamed, total original %.2f MiB, total compressed "
              "%.2f MiB\n",
              label, cases.size(), streamed, static_cast<double>(orig) / (1024.0 * 1024.0),
              static_cast<double>(comp) / (1024.0 * 1024.0));
}

}  // namespace

int main() {
  try {
    constexpr size_t kCount = 300;
    constexpr size_t kMaxBytes = size_t(1) << 20;

    // --- random corpus ---------------------------------------------------------
    const std::vector<vbr::corpus::Case> cases =
        vbr::corpus::random_cases(1, kCount, kMaxBytes);
    if (cases.size() != kCount) {
      std::fprintf(stderr, "FAIL: random_cases returned %zu cases, want %zu\n",
                   cases.size(), kCount);
      return 1;
    }

    // Determinism: same seed -> identical cases (byte-for-byte).
    const std::vector<vbr::corpus::Case> again =
        vbr::corpus::random_cases(1, kCount, kMaxBytes);
    if (again.size() != cases.size()) {
      std::fprintf(stderr, "FAIL: determinism: size mismatch\n");
      return 1;
    }
    for (size_t i = 0; i < cases.size(); ++i) {
      const auto& a = cases[i];
      const auto& b = again[i];
      if (a.name != b.name || a.original != b.original || a.compressed != b.compressed ||
          a.quality != b.quality || a.lgwin != b.lgwin || a.mode != b.mode ||
          a.streamed != b.streamed) {
        std::fprintf(stderr, "FAIL: determinism: case %zu ('%s') differs for the same seed\n",
                     i, a.name.c_str());
        return 1;
      }
    }
    std::printf("determinism: OK (%zu cases byte-identical for seed 1)\n", kCount);

    // Summary table.
    std::map<int, size_t> per_level;
    std::map<std::string, size_t> per_kind;
    std::map<int, size_t> per_mode;
    int min_lgwin = 100;
    int max_lgwin = -1;
    for (const auto& c : cases) {
      per_level[c.quality]++;
      per_kind[kind_of(c.name)]++;
      per_mode[c.mode]++;
      min_lgwin = std::min(min_lgwin, c.lgwin);
      max_lgwin = std::max(max_lgwin, c.lgwin);
    }
    print_totals("random", cases);
    std::printf("  per quality level:");
    for (int q = 0; q <= 11; ++q) std::printf(" %d:%zu", q, per_level[q]);
    std::printf("\n");
    std::printf("  per input kind:");
    for (const auto& [kind, n] : per_kind) std::printf(" %s:%zu", kind.c_str(), n);
    std::printf("\n");
    std::printf("  per mode (0=generic,1=text,2=font):");
    for (const auto& [mode, n] : per_mode) std::printf(" %d:%zu", mode, n);
    std::printf("\n  lgwin range: %d..%d\n", min_lgwin, max_lgwin);

    // --- official libbrotli test vectors ------------------------------------------
    const std::vector<vbr::corpus::Case> td =
        vbr::corpus::testdata_cases(VBR_BROTLI_TESTDATA_DIR);
    if (td.empty()) {
      std::fprintf(stderr, "FAIL: no official test vectors found in %s\n",
                   VBR_BROTLI_TESTDATA_DIR);
      return 1;
    }
    print_totals("testdata", td);
    std::printf("  (source: %s)\n", VBR_BROTLI_TESTDATA_DIR);
    std::printf("  first few:");
    for (size_t i = 0; i < td.size() && i < 5; ++i) {
      std::printf(" %s(%zu->%zu)", td[i].name.c_str(), td[i].original.size(),
                  td[i].compressed.size());
    }
    std::printf("\n");

    std::printf("corpus: PASS\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "corpus FAILED: %s\n", e.what());
    return 1;
  }
}