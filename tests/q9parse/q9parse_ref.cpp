// CPU reference of the q9 parallel lazy parser — see q9parse_ref.h.
#include "q9parse_ref.h"

#include "common/transform.h"

#include <algorithm>

namespace vbr {

void q9_parse_ref(const Q9CandInputs& in, uint32_t delta, Q9ParseResult& out) {
  const uint32_t n = in.n;
  out.best_score.assign(n, VBR_Q9_NO_SCORE);
  out.best_len.assign(n, 0);
  out.best_key.assign(n, 0);

  // Scoring.
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t room = n - i;
    int32_t best = VBR_Q9_NO_SCORE;
    uint32_t best_len = 0, best_key = 0;
    const uint32_t cnt = std::min<uint32_t>({in.counts[i], in.K, 8u});
    for (uint32_t k = 0; k < cnt; ++k) {
      const MatchCandidate& c = in.cands[size_t(i) * in.K + k];
      const uint32_t len = c.length_and_flags & 0xFFFFu, dist = c.distance_or_word;
      if (len < VBR_Q9_MIN_BACKWARD_LEN || len > room || dist == 0 || dist > i ||
          dist > in.window) {
        continue;
      }
      const int32_t s = vbr_q9_score(len, dist);
      if (s > VBR_Q9_MIN_SCORE && vbr_q9_better(s, len, dist, best, best_len, best_key)) {
        best = s;
        best_len = len;
        best_key = dist;
      }
    }
    if (in.dcands) {
      const MatchCandidate& d = in.dcands[i];
      const uint32_t len = d.length_and_flags & 0xFFFFu, wl = d.distance_or_word >> 16;
      if (((d.length_and_flags >> 16) & 1u) && len >= VBR_Q9_MIN_DICT_LEN && len <= room &&
          wl >= VBR_DICT_MIN_LEN && wl <= VBR_DICT_MAX_LEN) {
        const uint32_t key =
            (1u << 31) | (((d.length_and_flags >> 17) & 0x7Fu) << 24) | d.distance_or_word;
        const int32_t s = vbr_q9_score(len, vbr_q9_dict_distance(key, i, in.window));
        if (s > VBR_Q9_MIN_SCORE && vbr_q9_better(s, len, key, best, best_len, best_key)) {
          best = s;
          best_len = len;
          best_key = key;
        }
      }
    }
    out.best_score[i] = best;
    out.best_len[i] = best_len;
    out.best_key[i] = best_key;
  }

  // Lazy rule.
  out.take.assign(size_t(n) + 1, 0);
  for (uint32_t i = 0; i < n; ++i) {
    bool take = out.best_len[i] != 0;
    if (take && i + 1 < n) {
      take = !(int64_t(out.best_score[i + 1]) > int64_t(out.best_score[i]) + int64_t(delta));
    }
    out.take[i] = take ? 1 : 0;
  }

  // Sequential walk + emission.
  out.reached.assign(size_t(n) + 1, 0);
  out.tokens.clear();
  out.literals.clear();
  out.num_copies = 0;
  auto emit = [&](uint32_t lit, uint32_t p, uint32_t copy_len, uint32_t key) {
    const uint32_t litlen = p - lit;
    const uint32_t cnt = std::max(1u, (litlen + VBR_Q9_MAX_RUN - 1) / VBR_Q9_MAX_RUN);
    for (uint32_t c = 0; c < cnt; ++c) {
      const uint32_t off = c * VBR_Q9_MAX_RUN;
      const bool last = c + 1 == cnt;
      BrotliToken t{};
      t.out_offset = lit + off;
      t.lit_offset = uint32_t(out.literals.size());
      t.lit_len = uint16_t(std::min<uint32_t>(litlen - off, VBR_Q9_MAX_RUN));
      t.copy_len = uint16_t(last ? copy_len : 0);
      t.dist_or_dict = last ? key : 0;
      out.literals.insert(out.literals.end(), in.data + t.out_offset,
                          in.data + t.out_offset + t.lit_len);
      out.tokens.push_back(t);
    }
  };
  uint32_t lit = 0;
  for (uint32_t p = 0; p < n;) {
    out.reached[p] = 1;
    if (out.take[p]) {
      emit(lit, p, out.best_len[p], out.best_key[p]);
      ++out.num_copies;
      p += out.best_len[p];
      lit = p;
    } else {
      ++p;
    }
  }
  if (lit < n) emit(lit, n, 0, 0);
}

bool q9_expand(const std::vector<BrotliToken>& tokens, const std::vector<uint8_t>& lits,
               const uint8_t* dict, const DictLUT& lut, const BrotliTransforms* bt,
               std::vector<uint8_t>& out, std::string* err) {
  out.clear();
  uint8_t word_buf[128];
  for (size_t t = 0; t < tokens.size(); ++t) {
    const BrotliToken& tok = tokens[t];
    const std::string at = "token " + std::to_string(t) + ": ";
    if (tok.out_offset != out.size()) {
      *err = at + "out_offset " + std::to_string(tok.out_offset) + " != produced " +
             std::to_string(out.size());
      return false;
    }
    if (uint64_t(tok.lit_offset) + tok.lit_len > lits.size()) {
      *err = at + "literal run out of bounds";
      return false;
    }
    out.insert(out.end(), lits.begin() + tok.lit_offset,
               lits.begin() + tok.lit_offset + tok.lit_len);
    if (tok.copy_len == 0 && (tok.dist_or_dict >> 31) == 0) continue;
    if ((tok.dist_or_dict >> 31) != 0) {
      const uint32_t d = tok.dist_or_dict;
      const uint32_t tid = (d >> 24) & 0x7F, wlen = (d >> 16) & 0x1F, widx = d & 0xFFFF;
      if (wlen < VBR_DICT_MIN_LEN || wlen > VBR_DICT_MAX_LEN || tid >= VBR_NUM_TRANSFORMS ||
          widx >= (1u << lut.size_bits_by_length[wlen])) {
        *err = at + "bad dictionary reference " + std::to_string(d);
        return false;
      }
      const uint8_t* word = dict + lut.offsets_by_length[wlen] + size_t(widx) * wlen;
      const int wl = BrotliTransformDictionaryWord(word_buf, word, int(wlen), bt, int(tid));
      if (wl != int(tok.copy_len)) {
        *err = at + "dictionary word transforms to " + std::to_string(wl) + " bytes, token says " +
               std::to_string(tok.copy_len);
        return false;
      }
      out.insert(out.end(), word_buf, word_buf + wl);
    } else {
      const uint32_t dist = tok.dist_or_dict;
      if (dist == 0 || dist > out.size()) {
        *err = at + "bad backward distance " + std::to_string(dist);
        return false;
      }
      for (uint32_t k = 0; k < tok.copy_len; ++k) out.push_back(out[out.size() - dist]);
    }
  }
  return true;
}

bool q9_check_contract(const std::vector<BrotliToken>& tokens, size_t num_lits, uint32_t n,
                       uint32_t window, std::string* err) {
  uint64_t pos = 0, lpos = 0;
  for (size_t t = 0; t < tokens.size(); ++t) {
    const BrotliToken& k = tokens[t];
    const std::string at = "token " + std::to_string(t) + ": ";
    if (k.out_offset != pos || k.lit_offset != lpos) {
      *err = at + "out_offset/lit_offset not contiguous";
      return false;
    }
    const bool dict = (k.dist_or_dict >> 31) != 0;
    if (!dict && k.copy_len == 1) {
      *err = at + "copy_len 1";
      return false;
    }
    if (dict && k.copy_len < VBR_Q9_MIN_DICT_LEN) {
      *err = at + "short dictionary reference";
      return false;
    }
    const uint64_t p = pos + k.lit_len;
    if (!dict && k.copy_len != 0 &&
        (k.dist_or_dict == 0 || k.dist_or_dict > std::min<uint64_t>(p, window))) {
      *err = at + "distance outside the window";
      return false;
    }
    if (!dict && k.copy_len == 0 && k.dist_or_dict != 0) {
      *err = at + "literal-only token with a distance";
      return false;
    }
    pos = p + k.copy_len;
    lpos += k.lit_len;
  }
  if (pos != n || lpos != num_lits) {
    *err = "tokens cover " + std::to_string(pos) + " bytes / " + std::to_string(lpos) +
           " literals, expected " + std::to_string(n) + " / " + std::to_string(num_lits);
    return false;
  }
  return true;
}

double q9_rough_bits(const std::vector<BrotliToken>& tokens, uint32_t window) {
  double bits = 0;
  for (const BrotliToken& t : tokens) {
    bits += 8.0 * t.lit_len;
    if (t.copy_len == 0) continue;
    const uint32_t pos = t.out_offset + t.lit_len;
    const uint32_t d = (t.dist_or_dict >> 31) ? vbr_q9_dict_distance(t.dist_or_dict, pos, window)
                                              : t.dist_or_dict;
    bits += 10.0 + vbr_q9_ilog2(t.copy_len) + 6.0 + vbr_q9_ilog2(d);
  }
  return bits;
}

}  // namespace vbr
