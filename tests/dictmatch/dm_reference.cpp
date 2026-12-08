#include "dm_reference.h"

#include "common/dictionary.h"
#include "common/transform.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace vbr_test {

int BruteDict::transform(uint8_t* dst, uint32_t word_len, uint32_t word_idx, uint32_t tid) {
  const BrotliDictionary* d = BrotliGetDictionary();
  const uint8_t* w = d->data + d->offsets_by_length[word_len] + size_t(word_idx) * word_len;
  return BrotliTransformDictionaryWord(dst, w, int(word_len), BrotliGetTransforms(), int(tid));
}

BruteDict::BruteDict() {
  const BrotliDictionary* d = BrotliGetDictionary();
  const BrotliTransforms* t = BrotliGetTransforms();
  if (d == nullptr || t == nullptr) throw std::runtime_error("brotli tables unavailable");
  std::vector<Rec> all;
  uint8_t buf[128];
  for (uint32_t len = VBR_DICT_MIN_LEN; len <= VBR_DICT_MAX_LEN; ++len) {
    const uint32_t count = 1u << d->size_bits_by_length[len];
    for (uint32_t idx = 0; idx < count; ++idx) {
      for (uint32_t tid = 0; tid < t->num_transforms; ++tid) {
        std::memset(buf, 0, sizeof(buf));
        const int n = transform(buf, len, idx, tid);
        if (n <= 0) continue;
        Rec r{uint32_t(pool_.size()), uint8_t(n), uint8_t(tid), uint8_t(len), 0, uint16_t(idx)};
        pool_.insert(pool_.end(), buf, buf + n);
        all.push_back(r);
      }
    }
  }
  // Counting sort into the two bucket arrays.
  start1_.assign(257, 0);
  start2_.assign(65537, 0);
  for (const Rec& r : all) {
    const uint8_t* p = pool_.data() + r.off;
    if (r.len == 1) ++start1_[p[0] + 1];
    else ++start2_[(uint32_t(p[0]) << 8 | p[1]) + 1];
  }
  for (size_t i = 1; i < start1_.size(); ++i) start1_[i] += start1_[i - 1];
  for (size_t i = 1; i < start2_.size(); ++i) start2_[i] += start2_[i - 1];
  recs1_.resize(start1_[256]);
  recs2_.resize(start2_[65536]);
  std::vector<uint32_t> f1(start1_.begin(), start1_.end() - 1), f2(start2_.begin(), start2_.end() - 1);
  for (const Rec& r : all) {
    const uint8_t* p = pool_.data() + r.off;
    if (r.len == 1) recs1_[f1[p[0]]++] = r;
    else recs2_[f2[uint32_t(p[0]) << 8 | p[1]]++] = r;
  }
}

vbr::MatchCandidate BruteDict::best(const uint8_t* data, size_t n, size_t i) const {
  vbr::MatchCandidate out{0u, 0u};
  if (i >= n) return out;
  const size_t avail = n - i;
  const uint8_t* q = data + i;
  // Independent statement of the rule: longest output, then lower transform id, shorter
  // word, lower word index.
  const Rec* best = nullptr;
  auto consider = [&](const Rec& r) {
    if (r.len > avail || std::memcmp(pool_.data() + r.off, q, r.len) != 0) return;
    if (best == nullptr ||
        std::make_tuple(-int(r.len), r.tid, r.wlen, r.widx) <
            std::make_tuple(-int(best->len), best->tid, best->wlen, best->widx)) {
      best = &r;
    }
  };
  for (uint32_t k = start1_[q[0]]; k < start1_[q[0] + 1]; ++k) consider(recs1_[k]);
  if (avail >= 2) {
    const uint32_t b = uint32_t(q[0]) << 8 | q[1];
    for (uint32_t k = start2_[b]; k < start2_[b + 1]; ++k) consider(recs2_[k]);
  }
  if (best != nullptr) {
    out.length_and_flags = uint32_t(best->len) | (1u << 16) | (uint32_t(best->tid) << 17);
    out.distance_or_word = (uint32_t(best->wlen) << 16) | best->widx;
  }
  return out;
}

void parallel_for(size_t count, const std::function<void(size_t)>& fn) {
  const unsigned nt = std::max(1u, std::thread::hardware_concurrency());
  std::atomic<size_t> next{0};
  constexpr size_t kBlock = 256;
  std::vector<std::thread> th;
  for (unsigned t = 0; t < nt; ++t) {
    th.emplace_back([&] {
      for (;;) {
        const size_t b = next.fetch_add(kBlock);
        if (b >= count) break;
        const size_t e = std::min(count, b + kBlock);
        for (size_t i = b; i < e; ++i) fn(i);
      }
    });
  }
  for (auto& x : th) x.join();
}

}  // namespace vbr_test
