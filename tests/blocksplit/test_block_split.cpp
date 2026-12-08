// GPU block splitting + histogram clustering vs. a sequential CPU reference of the same
// algorithm (same rounds, same tie-breaks, same fixed-point cost model). Exit 77 = no device.
//
// Usage: test_block_split [--size N] [--seed S] [--silesia-bytes B] [--no-big] [--no-big-ref]
//                         [--reps R] [--no-validation] [--only SUB1|SUB2|...]
//   --size           symbols of the throughput case (default 2^24)
//   --silesia-bytes  literal bytes taken from the start of each Silesia file (default 4 MiB)

#include "block_splitter.h"
#include "vbr_blocksplit_abi.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int64_t kOne = int64_t(1) << VBR_BS_FRAC_BITS;

// ============================== CPU reference ==============================================
struct Ref {
  const std::vector<uint32_t>& tab = vbr::block_split_log2_table();

  uint32_t L(uint32_t x) const {
    if (x < VBR_BS_LOG_TABLE_SIZE) return tab[x];
    const int e = int(std::bit_width(x)) - 1 - int(VBR_BS_LOG_TABLE_BITS - 1);
    return tab[x >> e] + (uint32_t(e) << VBR_BS_FRAC_BITS);
  }

  // Fixed-point port of libbrotli's BrotliPopulationCost.
  int64_t population_cost(const uint32_t* h, uint32_t A) const {
    uint64_t total = 0;
    for (uint32_t i = 0; i < A; ++i) total += h[i];
    if (total == 0) return 12 * kOne;
    int count = 0;
    uint32_t s[5] = {0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < A; ++i) {
      if (h[i] > 0) {
        s[count] = h[i];
        ++count;
        if (count > 4) break;
      }
    }
    if (count == 1) return 12 * kOne;
    if (count == 2) return (20 + int64_t(total)) * kOne;
    if (count == 3) {
      const uint32_t mx = std::max(s[0], std::max(s[1], s[2]));
      return (28 + 2 * int64_t(s[0] + s[1] + s[2]) - int64_t(mx)) * kOne;
    }
    if (count == 4) {
      uint32_t hs[4] = {s[0], s[1], s[2], s[3]};
      std::sort(hs, hs + 4, [](uint32_t a, uint32_t b) { return a > b; });
      const uint32_t h23 = hs[2] + hs[3];
      const uint32_t mx = std::max(h23, hs[0]);
      return (37 + 3 * int64_t(h23) + 2 * int64_t(hs[0] + hs[1]) - int64_t(mx)) * kOne;
    }
    int64_t bits = 0;
    uint32_t max_depth = 1;
    uint32_t dh[18] = {};
    const uint32_t ltot = L(uint32_t(total));
    for (uint32_t i = 0; i < A;) {
      if (h[i] > 0) {
        const uint32_t lp = ltot - L(h[i]);
        bits += int64_t(h[i]) * int64_t(lp);
        const uint32_t depth = std::min<uint32_t>(15, (lp + (1u << (VBR_BS_FRAC_BITS - 1))) >> VBR_BS_FRAC_BITS);
        max_depth = std::max(max_depth, depth);
        ++dh[depth];
        ++i;
      } else {
        uint32_t reps = 1;
        for (uint32_t k = i + 1; k < A && h[k] == 0; ++k) ++reps;
        i += reps;
        if (i == A) break;
        if (reps < 3) {
          dh[0] += reps;
        } else {
          reps -= 2;
          while (reps > 0) {
            ++dh[17];
            bits += 3 * kOne;
            reps >>= 3;
          }
        }
      }
    }
    bits += int64_t(18 + 2 * max_depth) * kOne;
    uint32_t dsum = 0;
    int64_t db = 0;
    for (uint32_t d : dh) {
      dsum += d;
      db -= int64_t(d) * int64_t(L(d));
    }
    db += int64_t(dsum) * int64_t(L(dsum));
    if (db < int64_t(dsum) * kOne) db = int64_t(dsum) * kOne;
    return bits + db;
  }
};

struct RefOut {
  std::vector<uint32_t> start, len, type, type_hist;
  uint32_t num_types = 0;
  int64_t total = 0, single = 0, types_bits = 0;
  bool fallback = false;
  uint32_t rounds = 0, blocks_after_merge = 0, levels = 0, clusters_before_final = 0;
};

RefOut reference_split(const std::vector<uint16_t>& sym, uint32_t A, int64_t cswitch) {
  Ref R;
  RefOut out;
  const uint32_t n = uint32_t(sym.size());
  if (n == 0) return out;
  const uint32_t m = (n + VBR_BS_MICRO - 1) / VBR_BS_MICRO;
  std::vector<uint32_t> hist(size_t(m) * A, 0);
  std::vector<int64_t> cost(m);
  for (uint32_t i = 0; i < n; ++i) {
    hist[size_t(i / VBR_BS_MICRO) * A + std::min<uint32_t>(sym[i], A - 1)]++;
  }
  for (uint32_t s = 0; s < m; ++s) cost[s] = R.population_cost(&hist[size_t(s) * A], A);
  std::vector<uint32_t> tmp(A);
  auto pair_cost = [&](uint32_t a, uint32_t b) {
    for (uint32_t i = 0; i < A; ++i) tmp[i] = hist[size_t(a) * A + i] + hist[size_t(b) * A + i];
    return R.population_cost(tmp.data(), A);
  };
  auto add_into = [&](uint32_t a, uint32_t b) {
    for (uint32_t i = 0; i < A; ++i) hist[size_t(a) * A + i] += hist[size_t(b) * A + i];
  };

  // ---- adjacent merge rounds ----
  std::vector<uint32_t> list(m);
  for (uint32_t s = 0; s < m; ++s) list[s] = s;
  for (;;) {
    const size_t k = list.size();
    if (k < 2) break;
    std::vector<int64_t> delta(k - 1), combo(k - 1);
    for (size_t p = 0; p + 1 < k; ++p) {
      combo[p] = pair_cost(list[p], list[p + 1]);
      delta[p] = combo[p] - cost[list[p]] - cost[list[p + 1]] - cswitch;
    }
    std::vector<char> sel(k - 1, 0);
    size_t nsel = 0;
    for (size_t p = 0; p + 1 < k; ++p) {
      // Strict local minimum of key (delta, p & 1, p) among the neighbouring pairs.
      auto key_less = [&](size_t a, size_t b) {
        if (delta[a] != delta[b]) return delta[a] < delta[b];
        if ((a & 1) != (b & 1)) return (a & 1) < (b & 1);
        return a < b;
      };
      const int64_t d = delta[p];
      bool ok = d < 0;
      if (ok && p > 0 && !key_less(p, p - 1)) ok = false;
      if (ok && p + 2 < k && !key_less(p, p + 1)) ok = false;
      sel[p] = ok;
      nsel += ok;
    }
    if (nsel == 0) break;
    std::vector<uint32_t> nl;
    nl.reserve(k - nsel);
    for (size_t j = 0; j < k; ++j) {
      if (j > 0 && sel[j - 1]) continue;
      nl.push_back(list[j]);
      if (j + 1 < k && sel[j]) {
        add_into(list[j], list[j + 1]);
        cost[list[j]] = combo[j];
      }
    }
    list.swap(nl);
    ++out.rounds;
  }
  const uint32_t k = uint32_t(list.size());
  out.blocks_after_merge = k;

  // ---- clustering ----
  std::vector<uint32_t> label(list), parent(m);
  for (uint32_t s = 0; s < m; ++s) parent[s] = s;
  std::vector<uint32_t> clist(list);
  auto level = [&](uint32_t S, uint32_t target) {
    const uint32_t c = uint32_t(clist.size());
    const uint32_t G = (c + S - 1) / S;
    std::vector<char> alive(c, 1);
    for (uint32_t g = 0; g < G; ++g) {
      const uint32_t base = g * S, sz = std::min(S, c - base);
      std::vector<int64_t> D(size_t(sz) * sz, 0);
      auto refresh = [&](uint32_t i, uint32_t j) {
        const uint32_t si = clist[base + i], sj = clist[base + j];
        const int64_t d = pair_cost(si, sj) - cost[si] - cost[sj];
        D[size_t(i) * sz + j] = D[size_t(j) * sz + i] = d;
      };
      for (uint32_t i = 0; i < sz; ++i)
        for (uint32_t j = i + 1; j < sz; ++j) refresh(i, j);
      uint32_t alive_count = sz;
      for (;;) {
        bool have = false;
        int64_t bd = 0;
        uint32_t bi = 0, bj = 0;
        for (uint32_t i = 0; i < sz; ++i) {
          if (!alive[base + i]) continue;
          for (uint32_t j = i + 1; j < sz; ++j) {
            if (!alive[base + j]) continue;
            const int64_t d = D[size_t(i) * sz + j];
            if (!have || d < bd) {  // scan order (i, j) ascending: ties keep the smaller key
              have = true;
              bd = d;
              bi = i;
              bj = j;
            }
          }
        }
        if (!have || (bd >= 0 && alive_count <= target)) break;
        const uint32_t si = clist[base + bi], sj = clist[base + bj];
        add_into(si, sj);
        cost[si] = bd + cost[si] + cost[sj];
        parent[sj] = si;
        alive[base + bj] = 0;
        --alive_count;
        for (uint32_t q = 0; q < sz; ++q) {
          if (q != bi && alive[base + q]) refresh(bi, q);
        }
      }
    }
    for (uint32_t& l : label) {
      while (parent[l] != l) l = parent[l];
    }
    std::vector<uint32_t> nc;
    for (uint32_t p = 0; p < c; ++p) {
      if (alive[p]) nc.push_back(clist[p]);
    }
    clist.swap(nc);
  };
  bool forced = false;
  while (clist.size() > VBR_BS_FINAL_MAX) {
    const size_t before = clist.size();
    level(VBR_BS_GROUP, forced ? VBR_BS_GROUP_FORCED_TARGET : VBR_BS_GROUP);
    ++out.levels;
    forced = clist.size() * 4 > before * 3;
  }
  out.clusters_before_final = uint32_t(clist.size());
  if (clist.size() >= 2) level(uint32_t(clist.size()), VBR_BS_MAX_TYPES);

  // ---- runs, types ----
  std::vector<uint32_t> run_label;
  for (uint32_t j = 0; j < k; ++j) {
    if (j == 0 || label[j] != label[j - 1]) {
      out.start.push_back(list[j] * VBR_BS_MICRO);
      run_label.push_back(label[j]);
    }
  }
  const uint32_t runs = uint32_t(out.start.size());
  std::vector<uint32_t> type_of(m, UINT32_MAX);
  std::vector<uint32_t> slot_by_type;
  for (uint32_t r = 0; r < runs; ++r) {
    if (type_of[run_label[r]] == UINT32_MAX) {
      type_of[run_label[r]] = uint32_t(slot_by_type.size());
      slot_by_type.push_back(run_label[r]);
    }
  }
  const uint32_t c = uint32_t(clist.size());
  if (slot_by_type.size() != c) {
    std::printf("reference: internal error, %zu used types vs %u clusters\n", slot_by_type.size(), c);
    std::exit(1);
  }
  std::vector<uint32_t> all(A, 0);
  for (uint32_t s : slot_by_type)
    for (uint32_t i = 0; i < A; ++i) all[i] += hist[size_t(s) * A + i];
  out.single = R.population_cost(all.data(), A);
  out.types_bits = 0;
  for (uint32_t s : clist) out.types_bits += cost[s];
  const int64_t total = out.types_bits + int64_t(runs - 1) * cswitch;
  out.fallback = total > out.single;
  if (out.fallback) {
    out.start = {0};
    out.len = {n};
    out.type = {0};
    out.num_types = 1;
    out.type_hist = all;
    out.total = out.single;
  } else {
    out.len.resize(runs);
    out.type.resize(runs);
    for (uint32_t r = 0; r < runs; ++r) {
      out.len[r] = (r + 1 < runs ? out.start[r + 1] : n) - out.start[r];
      out.type[r] = type_of[run_label[r]];
    }
    out.num_types = c;
    for (uint32_t s : slot_by_type)
      out.type_hist.insert(out.type_hist.end(), hist.begin() + size_t(s) * A, hist.begin() + size_t(s + 1) * A);
    out.total = total;
  }
  return out;
}

// DP splitter reference (BlockSplitOptions::dp_passes_pre > 0): the same sampling, cost tables,
// chunked DP + traceback, code merge and output as block_split_dp*.comp. Returns false when the
// stream is too short for the DP splitter (the micro-block splitter runs instead).
bool reference_dp_split(const std::vector<uint16_t>& symv, uint32_t A, int64_t cswitch, uint32_t pre,
                        uint32_t post, uint32_t max_codes, RefOut& out) {
  Ref R;
  const uint32_t n = uint32_t(symv.size());
  const uint32_t T = VBR_BS_DP_TMAX;
  const bool lit = A <= 256, cmd = A >= 704;
  const uint32_t per_code = lit ? 544u : cmd ? 530u : 544u;
  const uint32_t stride = lit ? 70u : 40u;
  const uint32_t nh = std::min(n / per_code + 1u, std::clamp<uint32_t>(max_codes, 2u, T));
  if (n == 0 || nh < 2 || n <= stride + 1) return false;
  post = std::max(post, 1u);
  std::vector<uint32_t> sym(n);
  for (uint32_t i = 0; i < n; ++i) sym[i] = std::min<uint32_t>(symv[i], A - 1);
  auto my_rand = [](uint32_t k) {
    uint32_t r = 7, b = 16807;
    while (k) {
      if (k & 1) r *= b;
      b *= b;
      k >>= 1;
    }
    return r;
  };
  std::vector<uint32_t> cur(size_t(T) * A, 0), nxt(size_t(T) * A, 0);
  uint64_t refine = 2ull * n / stride + 100;
  refine = ((refine + nh - 1) / nh) * nh;
  for (uint64_t q = 0; q < nh + refine; ++q) {
    uint32_t h, pos;
    if (q < nh) {
      h = uint32_t(q);
      pos = uint32_t(uint64_t(n) * q / nh);
      if (q) pos += my_rand(uint32_t(q)) % (n / nh);
      if (pos + stride >= n) pos = n - stride - 1;
    } else {
      const uint32_t it = uint32_t(q - nh);
      h = it % nh;
      pos = my_rand(it + 1) % (n - stride + 1);
    }
    for (uint32_t j = 0; j < stride; ++j) cur[size_t(h) * A + sym[pos + j]]++;
  }
  std::vector<uint8_t> labels(n);
  std::vector<int32_t> ins(size_t(A) * T);
  std::vector<uint32_t> sw(VBR_BS_DP_SPAN);
  std::vector<uint8_t> bid(VBR_BS_DP_SPAN);
  auto pop = [&](const std::vector<uint32_t>& h, uint32_t k) { return R.population_cost(&h[size_t(k) * A], A); };
  for (uint32_t pass = 0; pass < pre + post; ++pass) {
    if (pass == pre) {  // greedy code merge
      std::vector<int64_t> cost(T, 0), D(size_t(T) * T, 0);
      std::vector<char> alive(T, 0);
      std::vector<uint32_t> tmp(A);
      auto pair = [&](uint32_t a, uint32_t b) {
        for (uint32_t x = 0; x < A; ++x) tmp[x] = cur[size_t(a) * A + x] + cur[size_t(b) * A + x];
        return R.population_cost(tmp.data(), A);
      };
      for (uint32_t k = 0; k < T; ++k) {
        uint64_t t = 0;
        for (uint32_t x = 0; x < A; ++x) t += cur[size_t(k) * A + x];
        alive[k] = t != 0;
        if (alive[k]) cost[k] = pop(cur, k);
      }
      for (uint32_t i = 0; i < T; ++i)
        for (uint32_t j = i + 1; j < T; ++j)
          if (alive[i] && alive[j]) D[i * T + j] = pair(i, j) - cost[i] - cost[j];
      for (;;) {
        bool have = false;
        int64_t bd = 0;
        uint32_t bi = 0, bj = 0;
        for (uint32_t i = 0; i < T; ++i) {
          if (!alive[i]) continue;
          for (uint32_t j = i + 1; j < T; ++j) {
            if (!alive[j]) continue;
            if (!have || D[i * T + j] < bd) {
              have = true;
              bd = D[i * T + j];
              bi = i;
              bj = j;
            }
          }
        }
        if (!have || bd >= 0) break;
        for (uint32_t x = 0; x < A; ++x) {
          cur[size_t(bi) * A + x] += cur[size_t(bj) * A + x];
          cur[size_t(bj) * A + x] = 0;
        }
        cost[bi] = bd + cost[bi] + cost[bj];
        alive[bj] = 0;
        for (uint32_t q = 0; q < T; ++q)
          if (q != bi && alive[q]) D[std::min(bi, q) * T + std::max(bi, q)] = pair(bi, q) - cost[bi] - cost[q];
      }
    }
    for (uint32_t k = 0; k < T; ++k) {
      uint32_t total = 0;
      for (uint32_t x = 0; x < A; ++x) total += cur[size_t(k) * A + x];
      for (uint32_t x = 0; x < A; ++x) {
        const uint32_t c = cur[size_t(k) * A + x];
        ins[size_t(x) * T + k] = total == 0 ? VBR_BS_DP_INF
                                 : c == 0   ? int32_t(R.L(total)) + int32_t(2 * kOne)
                                            : int32_t(R.L(total)) - int32_t(R.L(c));
      }
    }
    std::fill(nxt.begin(), nxt.end(), 0);
    for (uint32_t c0 = 0; c0 < n; c0 += VBR_BS_DP_CHUNK) {
      const uint32_t c1 = std::min(n, c0 + VBR_BS_DP_CHUNK);
      const uint32_t s0 = c0 > VBR_BS_DP_WARM ? c0 - VBR_BS_DP_WARM : 0;
      const uint32_t e1 = std::min(n, c1 + VBR_BS_DP_WARM);
      const uint32_t len = e1 - s0, w0 = c0 - s0, w1 = c1 - s0;
      int32_t cost[VBR_BS_DP_TMAX] = {};
      for (uint32_t i = 0; i < len; ++i) {
        const uint32_t gi = s0 + i;
        int32_t mn = INT32_MAX;
        uint32_t am = 0;
        for (uint32_t k = 0; k < T; ++k) {
          cost[k] += ins[size_t(sym[gi]) * T + k];
          if (cost[k] < mn) {
            mn = cost[k];
            am = k;
          }
        }
        int32_t S = int32_t(cswitch);
        if (gi < 2000) S = int32_t(((uint32_t(cswitch) >> 8) * (50463u + (2294u * gi) / 1000u)) >> 8);
        uint32_t mask = 0;
        for (uint32_t k = 0; k < T; ++k) {
          cost[k] -= mn;
          if (cost[k] >= S) {
            cost[k] = S;
            mask |= 1u << k;
          }
        }
        sw[i] = mask;
        bid[i] = uint8_t(am);
      }
      uint32_t i = len - 1, c = bid[i];
      while (i > w0) {
        --i;
        if ((sw[i] >> c) & 1) c = bid[i];
        bid[i] = uint8_t(c);
      }
      for (uint32_t j = w0; j < w1; ++j) {
        labels[s0 + j] = bid[j];
        nxt[size_t(bid[j]) * A + sym[s0 + j]]++;
      }
    }
    cur.swap(nxt);
  }
  // output
  std::vector<uint32_t> run_start, run_code, first(T, UINT32_MAX);
  for (uint32_t i = 0; i < n; ++i) {
    if (i == 0 || labels[i] != labels[i - 1]) {
      if (first[labels[i]] == UINT32_MAX) first[labels[i]] = uint32_t(run_start.size());
      run_start.push_back(i);
      run_code.push_back(labels[i]);
    }
  }
  const uint32_t runs = uint32_t(run_start.size());
  std::vector<uint32_t> rank(T, 0), all(A, 0);
  uint32_t ntypes = 0;
  int64_t types_bits = 0;
  for (uint32_t k = 0; k < T; ++k) {
    for (uint32_t t = 0; t < T; ++t) rank[k] += first[t] < first[k] ? 1 : 0;
    for (uint32_t x = 0; x < A; ++x) all[x] += cur[size_t(k) * A + x];
    if (first[k] != UINT32_MAX) {
      ++ntypes;
      types_bits += pop(cur, k);
    }
  }
  out = RefOut{};
  out.single = R.population_cost(all.data(), A);
  out.types_bits = types_bits;
  const int64_t total = types_bits + int64_t(runs - 1) * cswitch;
  out.fallback = total > out.single;
  if (out.fallback) {
    out.start = {0};
    out.len = {n};
    out.type = {0};
    out.num_types = 1;
    out.type_hist = all;
    out.total = out.single;
  } else {
    out.num_types = ntypes;
    out.total = total;
    out.type_hist.assign(size_t(ntypes) * A, 0);
    for (uint32_t r = 0; r < runs; ++r) {
      out.start.push_back(run_start[r]);
      out.len.push_back((r + 1 < runs ? run_start[r + 1] : n) - run_start[r]);
      out.type.push_back(rank[run_code[r]]);
    }
    for (uint32_t k = 0; k < T; ++k)
      if (first[k] != UINT32_MAX)
        std::copy(cur.begin() + size_t(k) * A, cur.begin() + size_t(k + 1) * A, out.type_hist.begin() + size_t(rank[k]) * A);
  }
  return true;
}

// ============================== inputs ======================================================
struct Dist {
  std::vector<uint64_t> cdf;
  std::vector<uint16_t> sym;
};

Dist make_dist(std::mt19937_64& rng, uint32_t A) {
  Dist d;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  uint32_t support;
  const double r = u(rng);
  if (r < 0.3) support = 2 + uint32_t(rng() % std::min<uint32_t>(15, A - 1));
  else support = 2 + uint32_t(rng() % (A - 1));
  support = std::min(support, A);
  std::vector<uint16_t> perm(A);
  for (uint32_t i = 0; i < A; ++i) perm[i] = uint16_t(i);
  std::shuffle(perm.begin(), perm.end(), rng);
  const double expo = 1.0 + 4.0 * u(rng);
  uint64_t acc = 0;
  for (uint32_t i = 0; i < support; ++i) {
    acc += 1 + uint64_t(100000.0 * std::pow(u(rng), expo));
    d.cdf.push_back(acc);
    d.sym.push_back(perm[i]);
  }
  return d;
}

uint16_t sample(const Dist& d, std::mt19937_64& rng) {
  const uint64_t x = rng() % d.cdf.back();
  const size_t i = size_t(std::upper_bound(d.cdf.begin(), d.cdf.end(), x) - d.cdf.begin());
  return d.sym[i];
}

std::vector<uint16_t> synthetic(uint32_t n, uint32_t A, uint32_t num_dists, uint64_t seed,
                                uint32_t min_seg = 100, uint32_t max_seg = 100000) {
  std::mt19937_64 rng(seed);
  std::vector<Dist> dists;
  for (uint32_t i = 0; i < num_dists; ++i) dists.push_back(make_dist(rng, A));
  std::vector<uint16_t> out;
  out.reserve(n);
  const double lmin = std::log(double(min_seg)), lmax = std::log(double(max_seg));
  std::uniform_real_distribution<double> u(0.0, 1.0);
  while (out.size() < n) {
    const uint32_t len = uint32_t(std::exp(lmin + (lmax - lmin) * u(rng)));
    const Dist& d = dists[rng() % num_dists];
    for (uint32_t i = 0; i < len && out.size() < n; ++i) out.push_back(sample(d, rng));
  }
  return out;
}

std::vector<uint16_t> uniform(uint32_t n, uint32_t A, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = uint16_t(rng() % A);
  return v;
}

// ============================== checks ======================================================
struct Case {
  std::string name;
  std::vector<uint16_t> sym;
  uint32_t A;
};

int g_failures = 0;

bool selected_case(const std::string& name, const std::string& only) {
  if (only.empty()) return true;
  size_t start = 0;
  for (;;) {
    const size_t bar = only.find('|', start);
    const std::string part = only.substr(start, bar == std::string::npos ? std::string::npos : bar - start);
    if (!part.empty() && name.find(part) != std::string::npos) return true;
    if (bar == std::string::npos) return false;
    start = bar + 1;
  }
}

bool check_case(vbr::BlockSplitter& bs, const Case& tc, bool run_ref, bool quiet = false,
                vbr::BlockSplitResult* out = nullptr, const vbr::BlockSplitOptions* dpo = nullptr) {
  vbr::BlockSplitOptions opts;
  if (dpo) opts = *dpo;
  opts.alphabet_size = tc.A;
  const int64_t cswitch = vbr::default_switch_cost_q16(tc.A);
  const uint32_t n = uint32_t(tc.sym.size());
  vbr::BlockSplitResult g = bs.run(std::span<const uint16_t>(tc.sym), opts);
  std::vector<std::string> errs;
  auto err = [&](const std::string& s) {
    if (errs.size() < 8) errs.push_back(s);
  };

  // Structural checks.
  const size_t nb = g.block_start.size();
  if (g.block_len.size() != nb || g.block_type.size() != nb) err("output array sizes differ");
  if (n == 0) {
    if (nb != 0 || g.num_types != 0) err("n=0 must give no blocks");
  } else {
    uint64_t pos = 0;
    uint32_t next_new = 0;
    for (size_t i = 0; i < nb && i < g.block_len.size() && i < g.block_type.size(); ++i) {
      if (g.block_start[i] != pos) err("block " + std::to_string(i) + " does not start where the previous ended");
      if (g.block_len[i] == 0) err("empty block " + std::to_string(i));
      pos = uint64_t(g.block_start[i]) + g.block_len[i];
      if (g.block_type[i] > next_new) err("type ids not consecutive by first appearance");
      if (g.block_type[i] == next_new) ++next_new;
      if (i > 0 && g.block_type[i] == g.block_type[i - 1]) err("adjacent blocks share a type");
    }
    if (pos != n) err("blocks do not tile [0, n)");
    if (next_new != g.num_types) err("not every type is used");
    if (g.num_types == 0 || g.num_types > VBR_BS_MAX_TYPES) err("bad type count");
    if (g.total_bits_q16 > g.single_block_bits_q16) err("estimate worse than single block");
    // Type histograms must equal the symbol counts of their blocks.
    bool sane = pos == n && g.num_types <= VBR_BS_MAX_TYPES;
    for (size_t i = 0; i < nb && i < g.block_type.size(); ++i) sane = sane && g.block_type[i] < g.num_types;
    if (!sane) {
      err("block types / tiling out of range, histogram check skipped");
    } else if (g.type_hist.size() == size_t(g.num_types) * tc.A) {
      std::vector<uint32_t> h(size_t(g.num_types) * tc.A, 0);
      for (size_t i = 0; i < nb; ++i) {
        for (uint32_t p = g.block_start[i]; p < g.block_start[i] + g.block_len[i] && p < n; ++p) {
          h[size_t(g.block_type[i]) * tc.A + std::min<uint32_t>(tc.sym[p], tc.A - 1)]++;
        }
      }
      if (h != g.type_hist) err("type histograms do not match the symbols of their blocks");
    } else {
      err("type_hist size");
    }
  }

  // GPU == CPU reference.
  RefOut rdp;
  const bool dp_ran = dpo && dpo->dp_passes_pre > 0 &&
                      reference_dp_split(tc.sym, tc.A, cswitch, dpo->dp_passes_pre, dpo->dp_passes_post,
                                         dpo->dp_max_codes, rdp);
  if (run_ref) {
    const RefOut r = dp_ran ? rdp : reference_split(tc.sym, tc.A, cswitch);
    if (r.start != g.block_start) err("block starts differ from reference");
    if (r.len != g.block_len) err("block lengths differ from reference");
    if (r.type != g.block_type) err("block types differ from reference");
    if (r.num_types != g.num_types) err("type count differs from reference");
    if (r.type_hist != g.type_hist) err("type histograms differ from reference");
    auto vs = [](int64_t a, int64_t b) { return ": ref " + std::to_string(a) + " gpu " + std::to_string(b); };
    if (r.total != g.total_bits_q16) err("total bits differ from reference" + vs(r.total, g.total_bits_q16));
    if (n && r.single != g.single_block_bits_q16) {
      err("single-block bits differ from reference" + vs(r.single, g.single_block_bits_q16));
    }
    if (n && r.types_bits != g.types_bits_q16) err("types bits differ from reference" + vs(r.types_bits, g.types_bits_q16));
    if (r.fallback != g.fell_back_to_single) err("fallback differs from reference");
    if (n && !dp_ran && r.rounds != g.stats.merge_rounds) {
      err("merge rounds differ: ref " + std::to_string(r.rounds) + " gpu " + std::to_string(g.stats.merge_rounds));
    }
    if (n && !dp_ran && r.blocks_after_merge != g.stats.blocks_after_merge) {
      err("blocks after merge differ: ref " + std::to_string(r.blocks_after_merge) + " gpu " +
          std::to_string(g.stats.blocks_after_merge));
    }
    if (n && !dp_ran && (r.levels != g.stats.cluster_levels || r.clusters_before_final != g.stats.clusters_before_final)) {
      err("cluster levels differ");
    }
  }

  const double tb = double(g.total_bits_q16) / kOne, sb = double(g.single_block_bits_q16) / kOne;
  if (!quiet || !errs.empty()) {
    std::printf("%-34s n=%-9u A=%-3u rounds=%-3u merged=%-6u lvls=%u blocks=%-5zu types=%-3u "
                "bits=%.0f single=%.0f saved=%.2f%%%s gpu=%.2fms (%.1f/%.1f/%.1f) %s\n",
                (dp_ran ? "dp " + tc.name : tc.name).c_str(), n, tc.A, g.stats.merge_rounds, g.stats.blocks_after_merge,
                g.stats.cluster_levels, nb, g.num_types, tb, sb, sb > 0 ? 100.0 * (sb - tb) / sb : 0.0,
                g.fell_back_to_single ? " (fallback)" : "", g.stats.gpu_ms, g.stats.merge_ms,
                g.stats.cluster_ms, g.stats.final_ms,
                errs.empty() ? (run_ref ? "OK" : "OK(no-ref)") : "FAIL");
  }
  for (const auto& e : errs) std::printf("    ERROR: %s\n", e.c_str());
  if (!errs.empty()) ++g_failures;
  if (out) *out = std::move(g);
  return errs.empty();
}

std::vector<uint8_t> read_prefix(const std::filesystem::path& p, size_t max_bytes) {
  std::ifstream f(p, std::ios::binary);
  std::vector<uint8_t> v(max_bytes);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(max_bytes));
  v.resize(size_t(f.gcount()));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t big_size = 1u << 24;
  uint64_t seed = 12345;
  size_t silesia_bytes = size_t(4) << 20;
  bool big = true, big_ref = true, validation = true;
  std::string only;  // run only cases whose name contains one of these '|'-separated substrings
  int reps = 5;
  for (int i = 1; i < argc; ++i) {
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : "0"; };
    if (!std::strcmp(argv[i], "--size")) big_size = uint32_t(std::strtoull(next(), nullptr, 0));
    else if (!std::strcmp(argv[i], "--seed")) seed = std::strtoull(next(), nullptr, 0);
    else if (!std::strcmp(argv[i], "--silesia-bytes")) silesia_bytes = std::strtoull(next(), nullptr, 0);
    else if (!std::strcmp(argv[i], "--no-big")) big = false;
    else if (!std::strcmp(argv[i], "--no-big-ref")) big_ref = false;
    else if (!std::strcmp(argv[i], "--no-validation")) validation = false;
    else if (!std::strcmp(argv[i], "--only")) only = next();
    else if (!std::strcmp(argv[i], "--reps")) reps = std::max(1, std::atoi(next()));
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }

  std::unique_ptr<vbr::Context> ctx;
  try {
    vbr::ContextOptions copts;
    copts.enable_validation = validation;
    ctx = vbr::Context::create(copts);
  } catch (const std::exception& e) {
    std::printf("block_split SKIPPED: no usable Vulkan device: %s\n", e.what());
    return 77;
  }
  std::printf("device: %s (subgroup %u)\n", ctx->info().name.c_str(), ctx->info().subgroup_size);

  try {
    vbr::BlockSplitter bs(*ctx);

    // ---- edge cases ----
    std::vector<Case> cases;
    for (uint32_t n : {0u, 1u, 2u, 511u, 512u, 513u, 1024u, 1025u, 5000u}) {
      cases.push_back({"synthetic-3dist n=" + std::to_string(n), synthetic(n, 256, 3, seed + n), 256});
    }
    cases.push_back({"single-symbol A=256", std::vector<uint16_t>(100000, 65), 256});
    cases.push_back({"single-symbol A=704", std::vector<uint16_t>(100001, 700), 704});
    cases.push_back({"single-symbol n=513", std::vector<uint16_t>(513, 0), 256});
    cases.push_back({"two-symbol alternating", [] {
                       std::vector<uint16_t> v(70000);
                       for (size_t i = 0; i < v.size(); ++i) v[i] = uint16_t(i & 1);
                       return v;
                     }(), 256});
    cases.push_back({"tiny alphabet A=1", std::vector<uint16_t>(3000, 0), 1});
    cases.push_back({"out-of-range symbols clamp", uniform(20000, 704, seed + 7), 300});
    cases.push_back({"uniform A=256", uniform(1u << 20, 256, seed + 1), 256});
    cases.push_back({"uniform A=704", uniform(1u << 20, 704, seed + 2), 704});
    cases.push_back({"uniform A=520", uniform(1u << 19, 520, seed + 3), 520});
    // ---- synthetic segment structures ----
    struct Syn { uint32_t n, A, D, minseg, maxseg; };
    const Syn syn[] = {
        {1u << 20, 256, 2, 100, 100000},   {1u << 21, 704, 5, 100, 100000},
        {1u << 21, 520, 20, 100, 100000},  {1u << 22, 256, 300, 100, 100000},
        {1u << 22, 704, 300, 100, 100000}, {1u << 21, 256, 40, 100, 2000},
        {1u << 21, 256, 8, 20000, 100000}, {1u << 22, 520, 300, 100, 3000},
        {1u << 20, 256, 40, 20, 200}, {1u << 18, 256, 6, 4, 24},  // short blocks (DP: long block list readback)
    };
    for (const Syn& s : syn) {
      cases.push_back({"synthetic D=" + std::to_string(s.D) + " seg=" + std::to_string(s.minseg) + ".." +
                           std::to_string(s.maxseg),
                       synthetic(s.n, s.A, s.D, seed ^ (uint64_t(s.D) << 20) ^ s.A, s.minseg, s.maxseg), s.A});
    }
    for (const Case& tc : cases) {
      if (selected_case(tc.name, only)) check_case(bs, tc, true);
    }

    // ---- Silesia literal bytes ----
    const std::filesystem::path sdir = VBR_SILESIA_DIR;
    if (std::filesystem::is_directory(sdir)) {
      std::vector<std::filesystem::path> files;
      for (const auto& e : std::filesystem::directory_iterator(sdir)) {
        if (e.is_regular_file()) files.push_back(e.path());
      }
      std::sort(files.begin(), files.end());
      for (const auto& f : files) {
        if (!selected_case("silesia/" + f.filename().string(), only)) continue;
        const std::vector<uint8_t> bytes = read_prefix(f, silesia_bytes);
        Case tc{"silesia/" + f.filename().string(), std::vector<uint16_t>(bytes.begin(), bytes.end()), 256};
        check_case(bs, tc, true);
      }
    } else {
      std::printf("silesia: %s not found, skipped\n", sdir.c_str());
    }

    // ---- DP splitter (BlockSplitOptions::dp_passes_pre) vs its reference ----
    vbr::BlockSplitOptions dp_a, dp_b;
    dp_a.dp_passes_pre = 3;
    dp_a.dp_passes_post = 1;
    dp_b.dp_passes_pre = 5;
    dp_b.dp_passes_post = 2;
    dp_b.dp_max_codes = 12;
    std::vector<Case> dp_cases;
    for (const Case& tc : cases) {
      if (tc.sym.size() <= (size_t(1) << 21)) dp_cases.push_back(tc);
    }
    {
      const std::filesystem::path sd = VBR_SILESIA_DIR;
      for (const char* f : {"dickens", "samba", "x-ray"}) {
        const std::vector<uint8_t> bytes = read_prefix(sd / f, size_t(1) << 20);
        if (!bytes.empty()) dp_cases.push_back({std::string("silesia/") + f + " 1MiB", std::vector<uint16_t>(bytes.begin(), bytes.end()), 256});
      }
    }
    for (const Case& tc : dp_cases) {
      if (!selected_case("dp " + tc.name, only)) continue;
      check_case(bs, tc, true, false, nullptr, &dp_a);
      check_case(bs, tc, true, false, nullptr, &dp_b);
    }

    // ---- the same results with every other supported subgroup size ----
    {
      const uint32_t def = ctx->info().subgroup_size;
      for (uint32_t sg = std::max(4u, ctx->info().min_subgroup_size); sg <= ctx->info().max_subgroup_size && sg <= 128;
           sg *= 2) {
        vbr::BlockSplitter bs_sg(*ctx, sg);
        std::printf("-- required subgroup size %u --\n", sg);
        // (the DP pass pins its own subgroup size by default, so the default size is rerun too)
        for (const Case& tc : cases) {
          if (sg == def) break;
          if (!selected_case(tc.name, only)) continue;
          if (tc.sym.size() > (size_t(1) << 21) && tc.name.find("D=300") == std::string::npos) continue;
          check_case(bs_sg, tc, true);
        }
        for (const Case& tc : dp_cases) {
          if (selected_case("dp " + tc.name, only)) check_case(bs_sg, tc, true, false, nullptr, &dp_a);
        }
      }
    }

    // ---- throughput ----
    if (big && selected_case("big synthetic", only)) {
      Case tc{"big synthetic D=100", synthetic(big_size, 256, 100, seed + 99), 256};
      vbr::BlockSplitResult first;
      check_case(bs, tc, big_ref, false, &first);
      vbr::BlockSplitOptions opts;
      opts.alphabet_size = 256;
      vbr::Buffer sb = ctx->create_device_buffer(std::max<size_t>(tc.sym.size() * 2, 16));
      ctx->upload(sb, tc.sym.data(), tc.sym.size() * 2);
      double best = 1e30, sum = 0;
      bool same = true;
      for (int r = 0; r < reps; ++r) {
        vbr::BlockSplitResult g = bs.run(sb, uint32_t(tc.sym.size()), opts);
        best = std::min(best, g.stats.gpu_ms);
        sum += g.stats.gpu_ms;
        same = same && g.block_start == first.block_start && g.block_type == first.block_type &&
               g.total_bits_q16 == first.total_bits_q16;
      }
      ctx->destroy_buffer(sb);
      if (!same) {
        std::printf("    ERROR: repeated runs are not deterministic\n");
        ++g_failures;
      }
      std::printf("throughput: n=%zu A=256  best %.2f ms (%.1f Msym/s)  mean %.2f ms (%.1f Msym/s) over %d runs\n",
                  tc.sym.size(), best, double(tc.sym.size()) / best / 1e3, sum / reps,
                  double(tc.sym.size()) / (sum / reps) / 1e3, reps);
      // Command-code-sized alphabet at the same size.
      Case tc2{"big synthetic A=704 D=100", synthetic(big_size, 704, 100, seed + 98), 704};
      vbr::BlockSplitResult g2;
      check_case(bs, tc2, false, false, &g2);
      std::printf("throughput: n=%zu A=704  %.2f ms (%.1f Msym/s, single run, symbols already uploaded)\n", tc2.sym.size(),
                  g2.stats.gpu_ms, double(tc2.sym.size()) / g2.stats.gpu_ms / 1e3);
    }
  } catch (const std::exception& e) {
    std::printf("block_split FAILED: %s\n", e.what());
    return 1;
  }

  const uint32_t verr = ctx->validation_error_count();
  std::printf("validation errors: %u\n", verr);
  std::printf("failures: %d\n", g_failures);
  if (verr != 0 || g_failures != 0) return 1;
  std::printf("block_split OK\n");
  return 0;
}
