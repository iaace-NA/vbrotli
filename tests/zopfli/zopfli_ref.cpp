#include "zopfli_ref.h"

#include "common/dictionary.h"
#include "common/transform.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <unordered_map>

namespace vbr::zref {

namespace {

constexpr uint32_t T = VBR_ZP_TILE;
constexpr uint32_t W = VBR_ZP_WARM;

struct CandList {
  uint32_t len[9];
  uint32_t dist[9];
};

CandList load_cands(const CandView& cv, const Params& p, uint32_t pos) {
  CandList c{};
  if (pos >= cv.base && pos < cv.end) {
    for (uint32_t k = 0; k < p.K && k < 8; ++k) {
      const MatchCandidate& mc = cv.cands[size_t(pos - cv.base) * p.K + k];
      if ((mc.length_and_flags & 0x10000u) == 0) {
        c.len[k] = mc.length_and_flags & 0xFFFFu;
        c.dist[k] = mc.distance_or_word;
      }
    }
  }
  if (cv.dcands != nullptr) {
    const MatchCandidate& mc = cv.dcands[pos];
    if (mc.length_and_flags & 0x10000u) {
      c.len[8] = mc.length_and_flags & 0xFFFFu;
      c.dist[8] = vbr_zp_dict_token(mc.length_and_flags, mc.distance_or_word);
    }
  }
  return c;
}

struct Ring {
  uint32_t r[4] = {0, 0, 0, 0};  // 0 = no entry
};

// Distance of ring probe r (short code r), 0 = invalid.
uint32_t ring_dist(const Ring& rg, uint32_t r) {
  const uint32_t base = rg.r[vbr_zp_ring_idx(r)];
  return base == 0 ? 0 : uint32_t(int32_t(base) + vbr_zp_ring_off(r));
}

uint32_t edge_cost(const uint32_t* tab, const CandList& c, uint32_t len, uint32_t cand,
                   uint32_t pos, uint32_t ins, const Ring& rg, uint32_t window, uint32_t& dist) {
  uint32_t d, lcode;
  const bool dict = cand == VBR_ZP_CAND_DICT;
  if (dict) {
    dist = c.dist[8];
    d = vbr_zp_dict_distance(dist, pos, window);
    lcode = (dist >> 16) & 0x1Fu;
  } else {
    d = cand >= VBR_ZP_CAND_RING ? ring_dist(rg, cand - VBR_ZP_CAND_RING) : c.dist[cand];
    dist = d;
    lcode = len;
  }
  const ZpCopySyms sy = vbr_zp_copy_syms(ins, lcode, d, rg.r[0], rg.r[1], rg.r[2], rg.r[3], dict);
  uint32_t cost = tab[VBR_ZP_TAB_CMD + sy.cmd] + vbr_zp_cmd_extra_cost(ins, lcode);
  if (sy.has_dist) cost += tab[VBR_ZP_TAB_DIST + sy.dsym] + VBR_ZP_ONE * sy.dnbits;
  return cost;
}

uint32_t ring_probe(const uint8_t* data, uint32_t pos, uint32_t d, uint32_t cap, uint32_t window) {
  if (d == 0 || d > pos || d > window || cap < VBR_ZP_MIN_LEN) return 0;
  uint32_t l = 0;
  while (l < cap && data[pos + l] == data[pos - d + l]) ++l;
  return l;
}

void dp_tile(const uint8_t* data, uint32_t n, const CandView& cv, const Params& p,
             const uint32_t* costs, uint32_t t, std::vector<U2>& main, std::vector<U2>& warm) {
  const uint32_t T0 = t * T;
  const uint32_t a = T0 >= W ? T0 - W : 0;
  const uint32_t b = std::min(n, T0 + T);
  const uint32_t D = b - a;
  uint32_t tab[VBR_ZP_TAB_SIZE];
  if (costs != nullptr) {
    std::memcpy(tab, costs + size_t(t / p.region_tiles) * VBR_ZP_TAB_SIZE, sizeof(tab));
  } else {
    for (uint32_t i = 0; i < VBR_ZP_NUM_CMD; ++i) tab[VBR_ZP_TAB_CMD + i] = vbr_zp_static_cmd_cost(i);
    for (uint32_t i = 0; i < VBR_ZP_NUM_DIST; ++i) {
      tab[VBR_ZP_TAB_DIST + i] = vbr_zp_static_dist_cost(i);
    }
    uint32_t h[256] = {};
    const uint32_t ws = T0 >= VBR_ZP_LIT_MARGIN ? T0 - VBR_ZP_LIT_MARGIN : 0;
    const uint32_t we = std::min(n, T0 + T + VBR_ZP_LIT_MARGIN);
    for (uint32_t i = ws; i < we; ++i) ++h[data[i]];
    for (uint32_t c = 0; c < 256; ++c) tab[VBR_ZP_TAB_LIT + c] = vbr_zp_static_lit_cost(we - ws, h[c]);
  }
  for (uint32_t& v : tab) v = std::min(v, 0xFFFFu);  // the GPU keeps 16 bits per entry
  std::vector<uint32_t> bcost(D + 1, VBR_ZP_INF), bkey(D + 1, VBR_ZP_INF), bdist(D + 1, 0);
  std::vector<uint32_t> info(D + 1, 0);
  // Distance ring per node: L = last distance, P = node whose ring continues it.
  std::vector<uint32_t> Ln(D + 1, 0), Pn(D + 1, VBR_ZP_PNONE);
  uint32_t pcost = 0, pins = 0;
  for (uint32_t j = 0; j <= D; ++j) {
    uint32_t cost, ins;
    if (j == 0) {
      cost = 0;
      ins = 0;
      info[0] = 0;
    } else {
      const uint32_t lit = pcost + tab[VBR_ZP_TAB_LIT + data[a + j - 1]];
      if (bcost[j] <= lit) {
        cost = bcost[j];
        ins = 0;
        const uint32_t len = (bkey[j] >> 4) & 0x1FFFu;
        const uint32_t src = j - len;
        const uint32_t dj = bdist[j];
        if ((dj & 0x80000000u) || dj == Ln[src]) {
          Ln[j] = Ln[src];
          Pn[j] = Pn[src];
        } else {
          Ln[j] = dj;
          Pn[j] = src;
        }
        info[j] = VBR_ZP_NODE | ((bkey[j] & 0xFu) << 16) | len;
      } else {
        cost = lit;
        ins = std::min(pins + 1, VBR_ZP_MAX_INS);
        Ln[j] = Ln[j - 1];
        Pn[j] = Pn[j - 1];
        info[j] = VBR_ZP_LIT_INFO;
      }
    }
    pcost = cost;
    pins = ins;
    Ring rg;
    rg.r[0] = Ln[j];
    for (uint32_t k = 1, pp = Pn[j]; k < 4 && pp != VBR_ZP_PNONE; ++k) {
      rg.r[k] = Ln[pp];
      pp = Pn[pp];
    }
    const uint32_t maxl = D - j;
    const uint32_t pos = a + j;
    // Short copies (2 / 3 bytes): the cheapest of the 32 short candidates (16 short codes of
    // the ring, explicit distances 1..16; ties: lowest index), one edge per length.
    for (uint32_t l = 2; l <= 3 && l <= maxl; ++l) {
      uint32_t best = VBR_ZP_INF, bd = 0;
      for (uint32_t idx = 0; idx < VBR_ZP_SHORT_CANDS; ++idx) {
        if (((p.short_mask >> idx) & 1u) == 0) continue;
        const uint32_t d = vbr_zp_short_cand_dist(idx, rg.r[0], rg.r[1], rg.r[2], rg.r[3]);
        if (d == 0 || d > pos || d > p.window) continue;
        bool m = true;
        for (uint32_t k = 0; k < l; ++k) m = m && data[pos + k] == data[pos - d + k];
        if (!m) continue;
        const ZpCopySyms sy =
            vbr_zp_copy_syms(ins, l, d, rg.r[0], rg.r[1], rg.r[2], rg.r[3], false);
        uint32_t ec = tab[VBR_ZP_TAB_CMD + sy.cmd] + vbr_zp_cmd_extra_cost(ins, l);
        if (sy.has_dist) ec += tab[VBR_ZP_TAB_DIST + sy.dsym] + VBR_ZP_ONE * sy.dnbits;
        if (ec < best) {
          best = ec;
          bd = d;
        }
      }
      if (best == VBR_ZP_INF) continue;
      const uint32_t sc = cost + best;
      const uint32_t key = vbr_zp_key(j, l, VBR_ZP_CAND_SHORT);
      if (sc < bcost[j + l] || (sc == bcost[j + l] && key < bkey[j + l])) {
        bcost[j + l] = sc;
        bkey[j + l] = key;
        bdist[j + l] = bd;
      }
    }
    if (maxl < VBR_ZP_MIN_LEN) continue;
    const CandList c = load_cands(cv, p, pos);
    auto relax = [&](uint32_t len, uint32_t cand) {
      uint32_t dist = 0;
      const uint32_t ec = cost + edge_cost(tab, c, len, cand, pos, ins, rg, p.window, dist);
      const uint32_t key = vbr_zp_key(j, len, std::min(cand, VBR_ZP_CAND_RING));
      uint32_t& bc = bcost[j + len];
      uint32_t& bk = bkey[j + len];
      if (ec < bc || (ec == bc && key < bk)) {
        bc = ec;
        bk = key;
        bdist[j + len] = dist;
      }
    };
    uint32_t prev = 3;
    for (uint32_t k = 0; k < 8; ++k) {
      const uint32_t L = std::min(c.len[k], maxl);
      if (L <= prev) continue;
      if (L > p.max_zopfli_len) {
        relax(L, k);
      } else {
        for (uint32_t l = prev + 1; l <= L; ++l) relax(l, k);
      }
      prev = L;
    }
    if (c.len[8] >= VBR_ZP_MIN_LEN && c.len[8] <= maxl) relax(c.len[8], VBR_ZP_CAND_DICT);
    if (rg.r[0] != 0) {
      uint32_t rprev = 3;
      for (uint32_t r = 0; r < VBR_ZP_RING_PROBES; ++r) {
        const uint32_t lr = ring_probe(data, pos, ring_dist(rg, r),
                                       std::min(maxl, p.max_zopfli_len), p.window);
        if (lr <= rprev) continue;
        for (uint32_t l = rprev + 1; l <= lr; ++l) relax(l, VBR_ZP_CAND_RING + r);
        rprev = lr;
      }
    }
  }
  // backtrack
  std::vector<U2> mark(D + 1);
  for (uint32_t j = D; j > 0;) {
    const uint32_t len = info[j] & 0xFFFFu;
    if (len == 0 || len > j) break;
    mark[j - len] = U2{info[j], vbr_zp_is_copy(info[j]) ? bdist[j] : 0};
    j -= len;
  }
  for (uint32_t i = 0; i < D; ++i) {
    const uint32_t pos = a + i;
    const U2 e = mark[i];
    if (pos >= T0) {
      main[pos] = e;
    } else {
      warm[size_t(t) * W + (pos - (T0 - W))] = e;
    }
  }
}

}  // namespace

void dp_tiles(const uint8_t* data, uint32_t n, const CandView& cv, const Params& p,
              const uint32_t* costs, uint32_t t0, uint32_t t1, std::vector<U2>& main,
              std::vector<U2>& warm) {
  std::atomic<uint32_t> next{t0};
  const uint32_t nth = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (uint32_t i = 0; i < nth; ++i) {
    pool.emplace_back([&] {
      for (uint32_t t = next.fetch_add(1); t < t1; t = next.fetch_add(1)) {
        dp_tile(data, n, cv, p, costs, t, main, warm);
      }
    });
  }
  for (auto& th : pool) th.join();
}

void finish(const uint8_t* data, uint32_t n, const Params& p, const std::vector<U2>& main,
            const std::vector<U2>& warm, bool collect_hist, Parse& out) {
  const uint32_t nt = (n + T - 1) / T;
  out.join.assign(nt, U4{});
  for (uint32_t t = 1; t < nt; ++t) {
    const uint32_t Tt = t * T, lo = Tt - W;
    U4 j{Tt, Tt, 0, 0};
    bool found = (main[Tt].x & VBR_ZP_NODE) != 0;
    for (uint32_t q = Tt; !found && q > lo;) {
      --q;
      if ((main[q].x & VBR_ZP_NODE) && (warm[size_t(t) * W + (q - lo)].x & VBR_ZP_NODE)) {
        j = U4{q, q, 0, 0};
        found = true;
      }
    }
    if (!found) {
      const uint32_t b = std::min(n, Tt + T);
      uint32_t y = b;
      for (uint32_t q = Tt + 1; q < b; ++q) {
        if (main[q].x & VBR_ZP_NODE) {
          y = q;
          break;
        }
      }
      U2 cross{};
      for (uint32_t q = Tt; q > lo;) {
        --q;
        if (warm[size_t(t) * W + (q - lo)].x & VBR_ZP_NODE) {
          cross = warm[size_t(t) * W + (q - lo)];
          break;
        }
      }
      j = U4{Tt, y, 0, 0};
      if (vbr_zp_is_copy(cross.x) && ((cross.x >> 16) & 0xFu) != VBR_ZP_CAND_DICT &&
          y - Tt >= VBR_ZP_MIN_LEN) {
        j.z = (cross.x & 0xFFFF0000u) | (y - Tt);
        j.w = cross.y;
      }
    }
    out.join[t] = j;
  }
  std::vector<U2> fin(size_t(n) + 1);
  for (uint32_t q = 0; q < n; ++q) {
    const uint32_t t = q / T;
    if (t + 1 < nt && q >= out.join[t + 1].x) {
      fin[q] = warm[size_t(t + 1) * W + (q - ((t + 1) * T - W))];
    } else if (t >= 1 && q < out.join[t].y) {
      const U4& j = out.join[t];
      if (j.z == 0) fin[q] = U2{VBR_ZP_LIT_INFO, 0};
      else if (q == t * T) fin[q] = U2{j.z, j.w};
    } else {
      fin[q] = main[q];
    }
  }
  const uint32_t nreg = (nt + p.region_tiles - 1) / p.region_tiles;
  if (collect_hist) out.hist.assign(size_t(nreg) * VBR_ZP_TAB_SIZE, 0);
  out.tokens.clear();
  out.lits.clear();
  uint32_t start = 0, lit_start = 0;
  for (uint32_t q = 0; q <= n; ++q) {
    const U2 e = fin[q];
    if (vbr_zp_is_mark(e.x, q, n)) {
      const bool copy = vbr_zp_is_copy(e.x);
      BrotliToken tk{};
      tk.out_offset = start;
      tk.lit_offset = lit_start;
      tk.lit_len = uint16_t(out.lits.size() - lit_start);
      tk.copy_len = uint16_t(copy ? (e.x & 0xFFFFu) : 0);
      tk.dist_or_dict = copy ? e.y : 0;
      out.tokens.push_back(tk);
      if (copy && collect_hist) {
        const uint32_t region = (q / T) / p.region_tiles;
        const bool dict = (e.y & 0x80000000u) != 0;
        const uint32_t lc = dict ? ((e.y >> 16) & 0x1Fu) : tk.copy_len;
        const uint32_t d = dict ? vbr_zp_dict_distance(e.y, q, p.window) : e.y;
        Ring rg;  // VBR_ZP_EMIT_LOOKBACK: earlier copy tokens, consecutive duplicates collapsed
        uint32_t nr = 0;
        for (size_t kk = out.tokens.size() - 1, g = 0; kk > 0 && g < VBR_ZP_EMIT_LOOKBACK && nr < 4;
             ++g) {
          --kk;
          const BrotliToken& pt = out.tokens[kk];
          if (pt.copy_len == 0 || (pt.dist_or_dict & 0x80000000u)) continue;
          if (nr > 0 && rg.r[nr - 1] == pt.dist_or_dict) continue;
          rg.r[nr++] = pt.dist_or_dict;
        }
        const ZpCopySyms sy = vbr_zp_copy_syms(std::min<uint32_t>(tk.lit_len, VBR_ZP_MAX_INS), lc,
                                               d, rg.r[0], rg.r[1], rg.r[2], rg.r[3], dict);
        ++out.hist[size_t(region) * VBR_ZP_TAB_SIZE + VBR_ZP_TAB_CMD + sy.cmd];
        if (sy.has_dist) ++out.hist[size_t(region) * VBR_ZP_TAB_SIZE + VBR_ZP_TAB_DIST + sy.dsym];
      }
      start = q + tk.copy_len;
      lit_start = uint32_t(out.lits.size());
    }
    if (q < n && vbr_zp_is_lit(e.x)) {
      out.lits.push_back(data[q]);
      if (collect_hist) {
        ++out.hist[size_t((q / T) / p.region_tiles) * VBR_ZP_TAB_SIZE + VBR_ZP_TAB_LIT + data[q]];
      }
    }
  }
}

std::vector<uint32_t> costs_from_hist(const std::vector<uint32_t>& hist) {
  std::vector<uint32_t> c(hist.size());
  for (size_t base = 0; base + VBR_ZP_TAB_SIZE <= hist.size(); base += VBR_ZP_TAB_SIZE) {
    auto seg = [](uint32_t i) { return i < VBR_ZP_TAB_CMD ? 0 : (i < VBR_ZP_TAB_DIST ? 1 : 2); };
    uint32_t sum[3] = {}, zero[3] = {};
    for (uint32_t i = 0; i < VBR_ZP_TAB_SIZE; ++i) {
      if (hist[base + i]) sum[seg(i)] += hist[base + i];
      else ++zero[seg(i)];
    }
    for (uint32_t i = 0; i < VBR_ZP_TAB_SIZE; ++i) {
      const int s = seg(i);
      const uint32_t missing = vbr_zp_missing_cost(s == 0 ? sum[s] : sum[s] + zero[s]);
      c[base + i] = vbr_zp_hist_cost(vbr_zp_log2_q16(sum[s]), hist[base + i], missing);
    }
  }
  return c;
}

// ---- greedy baseline ---------------------------------------------------------------------

namespace {

int32_t bscore(uint32_t len, uint32_t d) {
  return 1920 + 135 * int32_t(len) - 30 * int32_t(vbr_zp_log2floor(d));
}

Pick best_at(const CandView& cv, uint32_t K, uint32_t window, uint32_t n, uint32_t i) {
  Pick b;
  auto consider = [&](int32_t s, uint32_t len, uint32_t key) {
    if (s > b.score || (s == b.score && (len > b.len || (len == b.len && key < b.key)))) {
      b = Pick{s, len, key};
    }
  };
  for (uint32_t k = 0; k < K; ++k) {
    const MatchCandidate& mc = cv.cands[size_t(i - cv.base) * K + k];
    const uint32_t len = std::min<uint32_t>(mc.length_and_flags & 0xFFFFu, n - i);
    if ((mc.length_and_flags & 0x10000u) || len < 4) continue;
    consider(bscore(len, mc.distance_or_word), len, mc.distance_or_word);
  }
  if (cv.dcands != nullptr) {
    const MatchCandidate& mc = cv.dcands[i];
    const uint32_t len = mc.length_and_flags & 0xFFFFu;
    if ((mc.length_and_flags & 0x10000u) && len >= 4 && len <= n - i) {
      const uint32_t tok = vbr_zp_dict_token(mc.length_and_flags, mc.distance_or_word);
      consider(bscore(len, vbr_zp_dict_distance(tok, i, window)), len, tok);
    }
  }
  if (b.score <= 1920 + 100) b = Pick{};
  return b;
}

}  // namespace

void greedy_picks(const CandView& cv, uint32_t K, uint32_t window, uint32_t n, uint32_t begin,
                  uint32_t end, std::vector<Pick>& picks) {
  for (uint32_t i = begin; i < end; ++i) picks[i] = best_at(cv, K, window, n, i);
}

void greedy_parse(const uint8_t* data, uint32_t n, const std::vector<Pick>& picks,
                  std::vector<BrotliToken>& tokens, std::vector<uint8_t>& lits) {
  tokens.clear();
  lits.clear();
  uint32_t run_start = 0, lit_start = 0;
  uint32_t i = 0;
  while (i < n) {
    const Pick& cur = picks[i];
    const bool lazy = i + 1 < n && picks[i + 1].len != 0 && picks[i + 1].score > cur.score + 175;
    if (cur.len != 0 && !lazy) {
      tokens.push_back(BrotliToken{run_start, lit_start, uint16_t(i - run_start),
                                   uint16_t(cur.len), cur.key});
      i += cur.len;
      run_start = i;
      lit_start = uint32_t(lits.size());
    } else {
      lits.push_back(data[i]);
      ++i;
      if (i - run_start == 65535) {  // keep literal runs <= 65535
        tokens.push_back(BrotliToken{run_start, lit_start, 65535, 0, 0});
        run_start = i;
        lit_start = uint32_t(lits.size());
      }
    }
  }
  tokens.push_back(BrotliToken{run_start, lit_start, uint16_t(n - run_start), 0, 0});
}

// ---- expansion / estimate ------------------------------------------------------------------

bool expand(const std::vector<BrotliToken>& tokens, const std::vector<uint8_t>& lits,
            std::vector<uint8_t>& out, size_t* err_pos) {
  const BrotliDictionary* dict = BrotliGetDictionary();
  const BrotliTransforms* tr = BrotliGetTransforms();
  out.clear();
  for (size_t k = 0; k < tokens.size(); ++k) {
    const BrotliToken& t = tokens[k];
    *err_pos = k;
    if (t.out_offset != out.size()) return false;
    if (size_t(t.lit_offset) + t.lit_len > lits.size()) return false;
    out.insert(out.end(), lits.begin() + t.lit_offset, lits.begin() + t.lit_offset + t.lit_len);
    if (t.copy_len == 0) continue;
    if (t.dist_or_dict & 0x80000000u) {
      const uint32_t tid = (t.dist_or_dict >> 24) & 0x7Fu;
      const uint32_t wl = (t.dist_or_dict >> 16) & 0x1Fu;
      const uint32_t idx = t.dist_or_dict & 0xFFFFu;
      if (wl < 4 || wl > 24 || tid >= 121 || idx >= (1u << dict->size_bits_by_length[wl])) {
        return false;
      }
      uint8_t buf[64];
      const int len = BrotliTransformDictionaryWord(
          buf, &dict->data[dict->offsets_by_length[wl] + idx * wl], int(wl), tr, int(tid));
      if (len != int(t.copy_len)) return false;
      out.insert(out.end(), buf, buf + len);
    } else {
      const uint32_t d = t.dist_or_dict;
      if (d == 0 || d > out.size() || t.copy_len < 2) return false;
      for (uint32_t c = 0; c < t.copy_len; ++c) out.push_back(out[out.size() - d]);
    }
  }
  return true;
}

namespace {

double entropy(const uint32_t* h, size_t m) {
  double tot = 0, bits = 0;
  for (size_t i = 0; i < m; ++i) tot += h[i];
  for (size_t i = 0; i < m; ++i) {
    if (h[i]) bits += double(h[i]) * std::log2(tot / double(h[i]));
  }
  return bits;
}

}  // namespace

Estimate estimate_bits(const uint8_t* data, const std::vector<BrotliToken>& tokens,
                       const std::vector<uint8_t>& lits, const std::vector<CmdEncResult>& enc,
                       uint32_t block_bytes, const uint8_t* context_lut) {
  struct Block {
    std::vector<uint32_t> sym;  // cmd 704 | dist 1024
    std::vector<uint32_t> lit;  // [mode][ctx][byte] 4 x 64 x 256
  };
  std::unordered_map<uint32_t, Block> blocks;
  auto blk = [&](uint32_t pos) -> Block& {
    Block& b = blocks[pos / block_bytes];
    if (b.sym.empty()) {
      b.sym.assign(704 + 1024, 0);
      b.lit.assign(4 * 64 * 256, 0);
    }
    return b;
  };
  double extra = 0;
  for (size_t k = 0; k < tokens.size(); ++k) {
    const BrotliToken& t = tokens[k];
    for (uint32_t i = 0; i < t.lit_len; ++i) {
      const uint32_t pos = t.out_offset + i;
      const uint8_t p1 = pos >= 1 ? data[pos - 1] : 0, p2 = pos >= 2 ? data[pos - 2] : 0;
      Block& b = blk(pos);
      for (uint32_t m = 0; m < 4; ++m) {
        const uint32_t c = context_lut[m * 512 + p1] | context_lut[m * 512 + 256 + p2];
        ++b.lit[(m * 64 + c) * 256 + lits[t.lit_offset + i]];
      }
    }
    const CmdEncResult& r = enc[k];
    if (r.cmd & VBR_CE_F_SKIP) continue;
    Block& b = blk(t.out_offset + t.lit_len);
    ++b.sym[r.cmd & VBR_CE_CMD_MASK];
    extra += double((r.nbits & 0xFF) + ((r.nbits >> 8) & 0xFF));
    if (r.cmd & VBR_CE_F_HAS_DIST) {
      ++b.sym[704 + std::min<uint32_t>(r.dist_sym, 1023)];
      extra += double((r.nbits >> 16) & 0xFF);
    }
  }
  Estimate e{extra, extra};
  for (auto& [id, b] : blocks) {
    const double s = entropy(b.sym.data(), 704) + entropy(b.sym.data() + 704, 1024);
    std::vector<uint32_t> o0(256, 0);
    for (uint32_t c = 0; c < 64; ++c) {
      for (uint32_t x = 0; x < 256; ++x) o0[x] += b.lit[c * 256 + x];
    }
    const double l0 = entropy(o0.data(), 256);
    double best = l0;
    for (uint32_t m = 0; m < 4; ++m) {
      double lm = 0;
      for (uint32_t c = 0; c < 64; ++c) lm += entropy(&b.lit[(m * 64 + c) * 256], 256);
      best = std::min(best, lm);
    }
    e.order0 += s + l0;
    e.ctx += s + best;
  }
  return e;
}

}  // namespace vbr::zref
