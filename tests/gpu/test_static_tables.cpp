// CPU-only verification of the RFC 7932 table encoding:
//  1. table sizes / LUT consistency / affix ranges,
//  2. a CPU re-implementation driven ONLY by vbr::TransformEntry + the affix
//     buffer reproduces BrotliTransformDictionaryWord() for every dictionary
//     word x all 121 transforms — this is the same algorithm the GLSL in
//     src/shaders/common/static_dict.glsl mirrors, so a pass here proves the
//     table encoding the GPU consumes.

#include "rfc7932_tables.h"

#include "common/dictionary.h"
#include "common/transform.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

// Exact copy of brotli transform.c's ToUpperCase().
int to_upper_case(uint8_t* p) {
  if (p[0] < 0xC0) {
    if (p[0] >= 'a' && p[0] <= 'z') {
      p[0] ^= 32;
    }
    return 1;
  }
  if (p[0] < 0xE0) {
    p[1] ^= 32;
    return 2;
  }
  p[2] ^= 5;
  return 3;
}

// CPU re-implementation of BrotliTransformDictionaryWord using the vbr table
// encoding. Mirrors transform.c line-for-line (prefix, signed-length word
// copy, uppercase over already-written dst bytes, suffix).
int transform_word_ref(uint8_t* dst, const uint8_t* word, int len,
                       const vbr::StaticTables& t, int transform_idx) {
  const vbr::TransformEntry& te = t.transforms[transform_idx];
  int idx = 0;
  for (uint8_t k = 0; k < te.prefix_len; ++k) {
    dst[idx++] = t.affixes[te.prefix_off + k];
  }
  int op = te.op;
  int woff = 0;  // word offset within `word` (OMIT_FIRST advances it)
  if (op >= 1 && op <= 9) {
    len -= op;  // OMIT_LAST_N; len may go <= 0 -> copies nothing
  } else if (op >= 12 && op <= 20) {
    int skip = op - 11;  // OMIT_FIRST_N
    woff = skip;
    len -= skip;
  }
  for (int i = 0; i < len; ++i) dst[idx++] = word[woff + i];
  if (op == 10) {  // UPPERCASE_FIRST
    to_upper_case(&dst[idx - len]);
  } else if (op == 11) {  // UPPERCASE_ALL
    uint8_t* p = &dst[idx - len];
    while (len > 0) {
      int step = to_upper_case(p);
      p += step;
      len -= step;
    }
  }
  for (uint8_t k = 0; k < te.suffix_len; ++k) {
    dst[idx++] = t.affixes[te.suffix_off + k];
  }
  return idx;
}

int fail(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::fprintf(stderr, "static_tables FAILED: ");
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "\n");
  return 1;
}

}  // namespace

int main() {
  try {
    const vbr::StaticTables t = vbr::build_static_tables();

    // --- sizes / counts ---------------------------------------------------------------
    if (t.dict.size() != VBR_DICT_SIZE) {
      return fail("dict size %zu != %d", t.dict.size(), VBR_DICT_SIZE);
    }
    if (t.transforms.size() != VBR_NUM_TRANSFORMS) {
      return fail("transforms size %zu != %d", t.transforms.size(), VBR_NUM_TRANSFORMS);
    }

    // --- LUT: every length bucket fits inside the dictionary ---------------------------
    for (int len = VBR_DICT_MIN_LEN; len <= VBR_DICT_MAX_LEN; ++len) {
      const uint32_t bits = t.lut.size_bits_by_length[len];
      const uint64_t words = uint64_t(1) << bits;
      const uint64_t end = uint64_t(t.lut.offsets_by_length[len]) + words * uint64_t(len);
      if (end > t.dict.size()) {
        return fail("len %d bucket [%u, %llu) exceeds dict", len,
                    t.lut.offsets_by_length[len], (unsigned long long)end);
      }
    }

    // --- every transform's affix ranges are inside `affixes` ----------------------------
    for (size_t i = 0; i < t.transforms.size(); ++i) {
      const vbr::TransformEntry& e = t.transforms[i];
      if (uint64_t(e.prefix_off) + e.prefix_len > t.affixes.size() ||
          uint64_t(e.suffix_off) + e.suffix_len > t.affixes.size()) {
        return fail("transform %zu affix range outside affix buffer", i);
      }
      if (e.op > 20) {
        return fail("transform %zu has SHIFT op %d", i, e.op);
      }
    }

    // --- differential check vs the brotli oracle ----------------------------------------
    const BrotliTransforms* bt = BrotliGetTransforms();
    if (bt == nullptr) return fail("BrotliGetTransforms() is null");

    std::vector<uint8_t> got(VBR_TRANSFORM_OUT_STRIDE), want(VBR_TRANSFORM_OUT_STRIDE);
    uint64_t words = 0, checked = 0;
    for (int len = VBR_DICT_MIN_LEN; len <= VBR_DICT_MAX_LEN; ++len) {
      const uint32_t bits = t.lut.size_bits_by_length[len];
      const uint64_t n = uint64_t(1) << bits;
      for (uint64_t wi = 0; wi < n; ++wi) {
        const uint8_t* word =
            t.dict.data() + t.lut.offsets_by_length[len] + wi * uint64_t(len);
        for (int tr = 0; tr < VBR_NUM_TRANSFORMS; ++tr) {
          // Poison both buffers so any read/write outside the produced range
          // would show up as a mismatch.
          got.assign(VBR_TRANSFORM_OUT_STRIDE, 0xA5);
          want.assign(VBR_TRANSFORM_OUT_STRIDE, 0xA5);
          const int gl = transform_word_ref(got.data(), word, len, t, tr);
          const int wl = BrotliTransformDictionaryWord(want.data(), word, len, bt, tr);
          if (gl < 0 || gl > VBR_TRANSFORM_OUT_STRIDE || wl != gl ||
              std::memcmp(got.data(), want.data(), size_t(wl)) != 0) {
            return fail("word (len=%d idx=%llu) transform %d: ref len %d vs oracle %d",
                        len, (unsigned long long)wi, tr, gl, wl);
          }
          ++checked;
        }
        ++words;
      }
    }

    std::printf("static_tables OK: dict=%zu bytes, %llu words x %d transforms = %llu "
                "differential checks passed\n",
                t.dict.size(), (unsigned long long)words, VBR_NUM_TRANSFORMS,
                (unsigned long long)checked);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "static_tables FAILED: %s\n", e.what());
    return 1;
  }
}
