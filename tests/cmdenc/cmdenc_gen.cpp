// Token stream generators for the command encoder test (random + adversarial profiles).
// Every stream is valid: out_offset = running position, backward distances in
// [1, min(copy position, (1 << lgwin) - 16)], dictionary refs carry the real transformed
// length (libbrotli BrotliTransformDictionaryWord) as copy_len.

#include "cmdenc_ref.h"

#include "common/transform.h"

#include <algorithm>

namespace vbr {
namespace cmdenc {
namespace {

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x2545F4914F6CDD1Dull) {}
  uint64_t next() {  // splitmix64
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return n ? uint32_t(next() % n) : 0u; }
  bool chance(uint32_t percent) { return below(100u) < percent; }
};

class Gen {
 public:
  Gen(const GenOptions& o, const DictLUT& lut, const uint8_t* dict, const BrotliTransforms* tr)
      : opt_(o), rng_(o.seed), lut_(lut), dict_(dict), tr_(tr), pos_(o.start_pos) {
    max_back_ = (1u << o.lgwin) - 16u;
    for (uint32_t l = VBR_DICT_MIN_LEN; l <= VBR_DICT_MAX_LEN; ++l) {
      if (lut.size_bits_by_length[l] != 0u) lens_.push_back(l);
    }
  }

  Rng& rng() { return rng_; }
  size_t size() const { return out_.size(); }
  std::vector<BrotliToken>& tokens() { return out_; }
  uint32_t max_distance(uint32_t lit) const { return std::min(pos_ + lit, max_back_); }

  // A distance near recently used ones (exact, +-1..3), else `fallback`.
  uint32_t recent_or(uint32_t fallback, uint32_t exact_pct, uint32_t near_pct) {
    if (recent_.empty()) return fallback;
    const uint32_t r = rng_.below(100u);
    const uint32_t d = recent_[rng_.below(uint32_t(recent_.size()))];
    if (r < exact_pct) return d;
    if (r < exact_pct + near_pct) {
      const uint32_t delta = 1u + rng_.below(3u);
      return rng_.chance(50) ? (d > delta ? d - delta : 1u) : d + delta;
    }
    return fallback;
  }

  // Keeps absolute positions far below 2^32 for long streams (the encoder works on uint32
  // positions; a real meta-block spans at most 2^24 bytes).
  uint32_t cap(uint32_t len, uint32_t small) const { return pos_ > (1u << 31) ? std::min(len, small) : len; }

  void lit(uint32_t lit_len) {
    lit_len = cap(lit_len, 15u);
    BrotliToken t{};
    t.out_offset = pos_;
    t.lit_len = uint16_t(lit_len);
    pos_ += lit_len;
    out_.push_back(t);
  }

  // Backward copy; d is clamped into the valid range (falls back to a dict ref at pos 0).
  void copy(uint32_t lit_len, uint32_t d, uint32_t len) {
    lit_len = cap(lit_len, 15u);
    len = cap(len, 64u);
    const uint32_t maxd = max_distance(lit_len);
    if (maxd == 0u) {
      dict(lit_len);
      return;
    }
    d = std::clamp(d, 1u, maxd);
    len = std::clamp(len, 2u, 65535u);
    BrotliToken t{};
    t.out_offset = pos_;
    t.lit_len = uint16_t(lit_len);
    t.copy_len = uint16_t(len);
    t.dist_or_dict = d;
    pos_ += lit_len + len;
    out_.push_back(t);
    recent_.push_back(d);
    if (recent_.size() > 6u) recent_.erase(recent_.begin());
  }

  void dict(uint32_t lit_len) {
    lit_len = cap(lit_len, 15u);
    uint8_t scratch[VBR_TRANSFORM_OUT_STRIDE];
    const uint32_t wl = lens_[rng_.below(uint32_t(lens_.size()))];
    const uint32_t bits = lut_.size_bits_by_length[wl];
    const uint32_t widx = uint32_t(rng_.next() & ((1ull << bits) - 1ull));
    uint32_t tr = rng_.chance(30) ? 0u : rng_.below(VBR_NUM_TRANSFORMS);
    const uint8_t* word = dict_ + lut_.offsets_by_length[wl] + size_t(widx) * wl;
    int tlen = BrotliTransformDictionaryWord(scratch, word, int(wl), tr_, int(tr));
    if (tlen <= 0) {  // a transform erased the whole word: use the identity transform
      tr = 0u;
      tlen = int(wl);
    }
    BrotliToken t{};
    t.out_offset = pos_;
    t.lit_len = uint16_t(lit_len);
    t.copy_len = uint16_t(tlen);
    t.dist_or_dict = 0x80000000u | (tr << 24) | (wl << 16) | widx;
    pos_ += lit_len + uint32_t(tlen);
    out_.push_back(t);
  }

  uint32_t lit_len_mixed() {
    const uint32_t r = rng_.below(100u);
    if (r < 40u) return rng_.below(6u);
    if (r < 80u) return rng_.below(130u);
    if (r < 95u) return rng_.below(6300u);
    return rng_.below(65536u);
  }
  uint32_t copy_len_mixed() {
    const uint32_t r = rng_.below(100u);
    if (r < 45u) return 2u + rng_.below(8u);
    if (r < 80u) return 2u + rng_.below(140u);
    if (r < 95u) return 2u + rng_.below(2200u);
    return 2u + rng_.below(65534u);
  }

 private:
  GenOptions opt_;
  Rng rng_;
  const DictLUT& lut_;
  const uint8_t* dict_;
  const BrotliTransforms* tr_;
  uint32_t pos_;
  uint32_t max_back_;
  std::vector<uint32_t> lens_;
  std::vector<uint32_t> recent_;
  std::vector<BrotliToken> out_;
};

void step(Gen& g, Profile p) {
  Rng& r = g.rng();
  switch (p) {
    case Profile::kMixed: {
      const uint32_t kind = r.below(100u);
      const uint32_t lit = g.lit_len_mixed();
      if (kind < 4u) return g.lit(lit);
      if (kind < 6u) return g.lit(0u);
      if (kind < 18u) return g.dict(lit);
      const uint32_t maxd = g.max_distance(lit);
      uint32_t d;
      const uint32_t dk = r.below(100u);
      if (dk < 10u) d = 1u + r.below(20u);                       // ring-init / short range
      else if (dk < 20u) d = 1u + r.below(130u);                 // direct-code range
      else if (dk < 27u) d = maxd - r.below(4u);                 // at the window edge
      else if (dk < 75u) d = g.recent_or(1u + r.below(maxd), 55, 45);
      else d = 1u + r.below(maxd);
      return g.copy(lit, d, g.copy_len_mixed());
    }
    case Profile::kRle: {
      const uint32_t kind = r.below(1000u);
      if (kind < 20u) return g.dict(r.below(4u));
      if (kind < 40u) return g.lit(r.below(3u) ? r.below(10u) : 0u);
      const uint32_t d = kind < 42u ? 1u + r.below(4u) : g.recent_or(1u, 100, 0);
      return g.copy(r.chance(80) ? 0u : r.below(5u), d, r.chance(70) ? 65535u : 2u + r.below(64u));
    }
    case Profile::kAlternate: {
      if (r.chance(3)) return g.dict(r.below(8u));
      const uint32_t lit = r.below(8u);
      const uint32_t maxd = g.max_distance(lit);
      const uint32_t d = g.recent_or(1u + r.below(std::min(maxd, 5000u)), 85, 10);
      return g.copy(lit, d, 2u + r.below(30u));
    }
    case Profile::kRingInit: {
      if (r.chance(5)) return g.dict(r.below(3u));
      const uint32_t lit = r.below(3u);
      static const uint32_t kInit[4] = {4u, 11u, 15u, 16u};
      uint32_t d = kInit[r.below(4u)] + r.below(7u) - 3u;
      d = g.recent_or(d, 20, 20);
      return g.copy(lit, d, 2u + r.below(4u));
    }
    case Profile::kLiterals: {
      const uint32_t kind = r.below(100u);
      if (kind < 30u) return g.lit(r.chance(30) ? 65535u : r.below(65536u));
      if (kind < 45u) return g.lit(0u);
      if (kind < 55u) return g.dict(r.below(65536u));
      return g.copy(r.below(65536u), g.recent_or(1u + r.below(1u << 20), 50, 30),
                    g.copy_len_mixed());
    }
    case Profile::kDictHeavy: {
      if (r.chance(70)) return g.dict(r.below(4u) ? r.below(10u) : g.lit_len_mixed());
      const uint32_t lit = r.below(10u);
      return g.copy(lit, g.recent_or(1u + r.below(g.max_distance(lit)), 70, 20),
                    2u + r.below(50u));
    }
    case Profile::kWindowEdge: {
      if (r.chance(8)) return g.dict(r.below(20u));
      const uint32_t lit = r.below(40u);
      const uint32_t maxd = g.max_distance(lit);
      const uint32_t dk = r.below(100u);
      uint32_t d;
      if (dk < 40u) d = maxd - r.below(4u);
      else if (dk < 80u) d = g.recent_or(maxd, 50, 50);
      else d = 1u + r.below(maxd);
      return g.copy(lit, d, 2u + r.below(r.chance(10) ? 65534u : 300u));
    }
    case Profile::kBench: {
      if (r.chance(5)) return g.dict(r.below(8u));
      const uint32_t lit = r.below(16u);
      const uint32_t maxd = std::min(g.max_distance(lit), 65536u);
      return g.copy(lit, g.recent_or(1u + r.below(maxd), 40, 15), 2u + r.below(32u));
    }
  }
}

}  // namespace

const char* profile_name(Profile p) {
  switch (p) {
    case Profile::kMixed: return "mixed";
    case Profile::kRle: return "rle";
    case Profile::kAlternate: return "alternate";
    case Profile::kRingInit: return "ring-init";
    case Profile::kLiterals: return "literals";
    case Profile::kDictHeavy: return "dict-heavy";
    case Profile::kWindowEdge: return "window-edge";
    case Profile::kBench: return "bench";
  }
  return "?";
}

std::vector<BrotliToken> generate_tokens(const GenOptions& opt, const DictLUT& dict_lut,
                                         const uint8_t* dict_data,
                                         const BrotliTransforms* transforms) {
  Gen g(opt, dict_lut, dict_data, transforms);
  // Trailing shape (not for the benchmark): plain / literal tail / empty tail.
  const uint32_t tail = opt.profile == Profile::kBench ? 0u : g.rng().below(3u);
  const size_t tail_len = tail == 0u ? 0u : std::min<size_t>(opt.num_tokens, 1u + g.rng().below(3u));
  const size_t body = opt.num_tokens - tail_len;
  while (g.size() < body) step(g, opt.profile);
  while (g.size() < opt.num_tokens) g.lit(tail == 1u ? g.rng().below(70000u) % 65536u : 0u);
  return std::move(g.tokens());
}

}  // namespace cmdenc
}  // namespace vbr
