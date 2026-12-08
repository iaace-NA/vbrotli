#include "dict_hash.h"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace vbr {
namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("dict_hash: " + msg);
}

bool is_omit_last(uint32_t op) { return op >= 1u && op <= 9u; }
bool is_omit_first(uint32_t op) { return op >= 12u && op <= 20u; }
bool is_fold_op(uint32_t op) { return op == 0u || op == 10u || op == 11u; }

// Fills keys[m] (m = 1..len) with the node key of fold(p[0..m)).
void fold_keys(const uint8_t* p, uint32_t len, uint32_t* keys) {
  uint32_t h = VBR_DM_HASH_SEED, st = 0;
  for (uint32_t m = 1; m <= len; ++m) {
    h = vbr_dm_hash_step(h, vbr_dm_fold(p[m - 1], st));
    keys[m] = vbr_dm_hash_key(h, m);
  }
}

uint32_t pack_bytes(const uint8_t* p, uint32_t len, uint32_t word) {
  uint32_t v = 0;
  for (uint32_t k = 0; k < 4; ++k) {
    const uint32_t i = word * 4 + k;
    if (i < len) v |= uint32_t(p[i]) << (8 * k);
  }
  return v;
}

uint32_t affix_byte(const uint32_t* words, uint32_t k) { return (words[k >> 2] >> (8 * (k & 3))) & 0xFFu; }

}  // namespace

bool dict_candidate_better(const MatchCandidate& a, const MatchCandidate& b) {
  const uint32_t la = dict_cand_len(a), lb = dict_cand_len(b);
  if (la != lb) return la > lb;
  if (la == 0) return false;
  const uint32_t ta = dict_cand_transform(a), tb = dict_cand_transform(b);
  if (ta != tb) return ta < tb;
  const uint32_t wa = dict_cand_word_len(a), wb = dict_cand_word_len(b);
  if (wa != wb) return wa < wb;
  return dict_cand_word_idx(a) < dict_cand_word_idx(b);
}

DictHashTables build_dict_hash(const StaticTables& st) {
  DictHashTables ht;
  DictMatchMeta& M = ht.meta;
  require(st.transforms.size() == VBR_NUM_TRANSFORMS, "unexpected transform count");

  // --- prefixes, suffixes, per-(prefix, op) transform lists ------------------------------
  std::vector<std::string> prefixes;
  std::vector<uint32_t> tr_prefix(VBR_NUM_TRANSFORMS);
  uint32_t max_plen = 0, max_slen = 0;
  for (uint32_t t = 0; t < VBR_NUM_TRANSFORMS; ++t) {
    const TransformEntry& e = st.transforms[t];
    require(e.op <= 20, "unsupported transform op " + std::to_string(e.op));
    require(e.prefix_len <= VBR_DM_MAX_AFFIX && e.suffix_len <= VBR_DM_MAX_AFFIX,
            "affix longer than VBR_DM_MAX_AFFIX in transform " + std::to_string(t));
    const std::string p(reinterpret_cast<const char*>(st.affixes.data()) + e.prefix_off,
                        e.prefix_len);
    auto it = std::find(prefixes.begin(), prefixes.end(), p);
    if (it == prefixes.end()) {
      require(prefixes.size() < VBR_DM_MAX_PREFIXES, "too many distinct prefixes");
      prefixes.push_back(p);
      it = prefixes.end() - 1;
    }
    tr_prefix[t] = uint32_t(it - prefixes.begin());
    const uint8_t* s = st.affixes.data() + e.suffix_off;
    M.suffix_len[t] = e.suffix_len;
    M.suffix_bytes[t * 2 + 0] = pack_bytes(s, e.suffix_len, 0);
    M.suffix_bytes[t * 2 + 1] = pack_bytes(s, e.suffix_len, 1);
    max_plen = std::max<uint32_t>(max_plen, e.prefix_len);
    max_slen = std::max<uint32_t>(max_slen, e.suffix_len);
  }
  M.num_prefixes = uint32_t(prefixes.size());
  M.empty_prefix = 0xFFFFFFFFu;
  for (uint32_t j = 0; j < M.num_prefixes; ++j) {
    const auto* p = reinterpret_cast<const uint8_t*>(prefixes[j].data());
    const uint32_t len = uint32_t(prefixes[j].size());
    M.prefix_len[j] = len;
    if (len == 0) M.empty_prefix = j;
    M.prefix_bytes[j * 2 + 0] = pack_bytes(p, len, 0);
    M.prefix_bytes[j * 2 + 1] = pack_bytes(p, len, 1);
  }
  ht.max_affix_window = max_plen + VBR_DICT_MAX_LEN + max_slen;
  require(ht.max_affix_window <= VBR_DM_TILE_PAD, "affix window exceeds VBR_DM_TILE_PAD");

  // Suffix classes: one per distinct first byte of a non-empty suffix (class 0 = empty).
  uint32_t num_classes = 1;
  uint8_t byte_class[256] = {};
  for (uint32_t t = 0; t < VBR_NUM_TRANSFORMS; ++t) {
    if (M.suffix_len[t] == 0) continue;
    const uint32_t b = M.suffix_bytes[t * 2] & 0xFFu;
    if (byte_class[b] == 0) {
      require(num_classes < VBR_DM_SUFFIX_CLASSES, "too many suffix classes");
      byte_class[b] = uint8_t(num_classes++);
    }
  }
  for (uint32_t b = 0; b < 256; ++b) M.suffix_class[b >> 2] |= uint32_t(byte_class[b]) << (8 * (b & 3));
  auto class_of = [&](uint32_t t) {
    return M.suffix_len[t] == 0 ? 0u : uint32_t(byte_class[M.suffix_bytes[t * 2] & 0xFFu]);
  };

  // Transform lists, split by suffix class.
  std::vector<uint32_t> list;
  uint32_t num_lists = 0;
  auto make_list = [&](const std::vector<uint32_t>& tids) -> uint32_t {
    if (tids.empty()) return 0u;
    require(num_lists < VBR_DM_MAX_LISTS, "too many transform lists");
    const uint32_t id = num_lists++;
    uint32_t smax = 0;
    for (uint32_t c = 0; c < VBR_DM_SUFFIX_CLASSES; ++c) {
      const uint32_t start = uint32_t(list.size());
      for (uint32_t t : tids) {
        if (class_of(t) == c) list.push_back(t);
      }
      // Longest suffix first, then lowest transform id (tids arrive ascending).
      std::stable_sort(list.begin() + start, list.end(), [&](uint32_t x, uint32_t y) {
        return M.suffix_len[x] > M.suffix_len[y];
      });
      M.sub_range[id * VBR_DM_SUFFIX_CLASSES + c] =
          start | ((uint32_t(list.size()) - start) << 16);
    }
    for (uint32_t t : tids) smax = std::max(smax, M.suffix_len[t]);
    return (id + 1u) | (smax << 24);
  };
  for (uint32_t j = 0; j < M.num_prefixes; ++j) {
    for (uint32_t op = 0; op < VBR_DM_OP_STRIDE; ++op) {
      std::vector<uint32_t> tids;
      for (uint32_t t = 0; t < VBR_NUM_TRANSFORMS; ++t) {
        if (tr_prefix[t] == j && st.transforms[t].op == op) tids.push_back(t);
      }
      M.list_info[j * VBR_DM_OP_STRIDE + op] = make_list(tids);
    }
    // Transforms that empty a word of minimal length (omit n >= 4): the reference with the
    // smallest (word_len, word_idx) is (4, 0) and the output is prefix + suffix.
    std::vector<uint32_t> tids;
    for (uint32_t t = 0; t < VBR_NUM_TRANSFORMS; ++t) {
      const uint32_t op = st.transforms[t].op;
      const uint32_t cut = is_omit_last(op) ? op : is_omit_first(op) ? op - 11 : 0;
      if (tr_prefix[t] == j && cut >= VBR_DICT_MIN_LEN) tids.push_back(t);
    }
    M.empty_info[j] = make_list(tids);
  }
  require(list.size() <= 256, "transform lists overflow list_tid");
  std::copy(list.begin(), list.end(), M.list_tid);
  for (int l = 0; l < 32; ++l) M.len_offset[l] = st.lut.offsets_by_length[l];

  // --- ops present -----------------------------------------------------------------------
  bool fold_class = false;
  std::vector<uint32_t> omit_last, omit_first;  // cut counts
  for (const TransformEntry& e : st.transforms) {
    if (is_fold_op(e.op)) fold_class = true;
    if (is_omit_last(e.op) &&
        std::find(omit_last.begin(), omit_last.end(), e.op) == omit_last.end())
      omit_last.push_back(e.op);
    if (is_omit_first(e.op) &&
        std::find(omit_first.begin(), omit_first.end(), e.op - 11u) == omit_first.end())
      omit_first.push_back(e.op - 11u);
  }
  std::sort(omit_last.begin(), omit_last.end());
  std::sort(omit_first.begin(), omit_first.end());

  // --- nodes + terminals -----------------------------------------------------------------
  std::unordered_map<uint32_t, std::vector<uint32_t>> nodes;
  nodes.reserve(1u << 20);
  std::unordered_set<std::string> seen;  // (op, word_len, raw transformed bytes)
  auto first_time = [&](uint32_t op, uint32_t len, const uint8_t* p, uint32_t m) {
    std::string k;
    k.reserve(m + 2);
    k.push_back(char(op));
    k.push_back(char(len));
    k.append(reinterpret_cast<const char*>(p), m);
    return seen.insert(std::move(k)).second;
  };
  auto term = [](uint32_t op, uint32_t len, uint32_t idx) {
    return idx | (len << VBR_DM_TERM_LEN_SHIFT) | (op << VBR_DM_TERM_OP_SHIFT);
  };

  uint32_t keys[10][VBR_DICT_MAX_LEN + 1];
  for (uint32_t len = VBR_DICT_MIN_LEN; len <= VBR_DICT_MAX_LEN; ++len) {
    const uint32_t count = 1u << st.lut.size_bits_by_length[len];
    require(count <= VBR_DM_TERM_IDX_MASK + 1u, "word index does not fit the terminal");
    for (uint32_t idx = 0; idx < count; ++idx) {
      const uint8_t* w = st.dict.data() + st.lut.offsets_by_length[len] + size_t(idx) * len;
      // Prefix nodes from offset 0 and from every omit-first cut.
      fold_keys(w, len, keys[0]);
      for (uint32_t m = 1; m <= len; ++m) nodes.try_emplace(keys[0][m]);
      for (uint32_t k : omit_first) {
        if (k >= len) continue;
        fold_keys(w + k, len - k, keys[k]);
        for (uint32_t m = 1; m <= len - k; ++m) nodes.try_emplace(keys[k][m]);
      }
      if (fold_class && first_time(0, len, w, len)) {
        nodes[keys[0][len]].push_back(term(0, len, idx));
      }
      for (uint32_t n : omit_last) {
        if (n >= len) continue;
        const uint32_t m = len - n;
        if (first_time(n, len, w, m)) nodes[keys[0][m]].push_back(term(n, len, idx));
      }
      for (uint32_t k : omit_first) {
        if (k >= len) continue;
        const uint32_t m = len - k;
        if (first_time(k + 11, len, w + k, m))
          nodes[keys[k][m]].push_back(term(k + 11, len, idx));
      }
    }
  }

  // --- open-addressed table (deterministic: insert in ascending key order) ---------------
  std::vector<uint32_t> sorted_keys;
  sorted_keys.reserve(nodes.size());
  for (const auto& kv : nodes) sorted_keys.push_back(kv.first);
  std::sort(sorted_keys.begin(), sorted_keys.end());

  auto term_op = [](uint32_t tw) { return (tw >> VBR_DM_TERM_OP_SHIFT) & 31u; };
  // Transformed bytes of a terminal (the raw word for the fold class).
  auto content = [&](uint32_t tw) {
    const uint32_t op = term_op(tw);
    const uint32_t len = (tw >> VBR_DM_TERM_LEN_SHIFT) & 31u;
    const uint32_t idx = tw & VBR_DM_TERM_IDX_MASK;
    const char* w = reinterpret_cast<const char*>(st.dict.data()) +
                    st.lut.offsets_by_length[len] + size_t(idx) * len;
    if (op == 0u) return std::string(w, len);
    if (is_omit_last(op)) return std::string(w, len - op);
    return std::string(w + (op - 11u), len - (op - 11u));
  };
  // An omit op is "residual" if some transform with it has a prefix other than the empty one
  // or a non-empty suffix: such terminals cannot be folded into a PLAIN candidate.
  bool residual_op[32] = {};
  for (uint32_t tid = 0; tid < VBR_NUM_TRANSFORMS; ++tid) {
    if (tr_prefix[tid] != M.empty_prefix || M.suffix_len[tid] != 0)
      residual_op[st.transforms[tid].op] = true;
  }

  const uint32_t cap = std::max<uint32_t>(1024u, std::bit_ceil(uint32_t(nodes.size()) * 2u));
  ht.slots.assign(cap, DictHashSlot{0u, 0u});
  M.slot_mask = cap - 1u;
  M.max_probe = 0;
  for (uint32_t key : sorted_keys) {
    const std::vector<uint32_t>& raw = nodes[key];
    // Fold-class terminals first (ascending), then omit groups by exact transformed bytes.
    std::vector<uint32_t> t;
    std::vector<std::pair<std::string, uint32_t>> omit;
    for (uint32_t tw : raw) {
      if (term_op(tw) == 0u) t.push_back(tw);
      else omit.emplace_back(content(tw), tw);
    }
    std::sort(t.begin(), t.end());
    std::sort(omit.begin(), omit.end());
    for (size_t g = 0; g < omit.size();) {
      size_t e = g;
      while (e < omit.size() && omit[e].first == omit[g].first) ++e;
      std::vector<uint32_t> group;
      // PLAIN: best (tid, word_len, word_idx) over the group's empty-prefix, empty-suffix
      // transforms (all have output length m).
      uint32_t best_tid = 0xFFFFFFFFu, best_tw = 0;
      if (M.empty_prefix != 0xFFFFFFFFu) {
        for (size_t q = g; q < e; ++q) {
          const uint32_t tw = omit[q].second;
          for (uint32_t tid = 0; tid < VBR_NUM_TRANSFORMS; ++tid) {
            if (tr_prefix[tid] != M.empty_prefix || st.transforms[tid].op != term_op(tw) ||
                M.suffix_len[tid] != 0)
              continue;
            const uint32_t lw = (tw >> VBR_DM_TERM_LEN_SHIFT) & 31u, ib = tw & VBR_DM_TERM_IDX_MASK;
            const uint32_t lb = (best_tw >> VBR_DM_TERM_LEN_SHIFT) & 31u,
                           bb = best_tw & VBR_DM_TERM_IDX_MASK;
            if (tid < best_tid ||
                (tid == best_tid && (lw < lb || (lw == lb && ib < bb)))) {
              best_tid = tid;
              best_tw = tw;
            }
            break;  // lowest tid for this terminal's op
          }
        }
      }
      if (best_tid != 0xFFFFFFFFu) {
        group.push_back(best_tw | (best_tid << VBR_DM_TERM_TID_SHIFT) | VBR_DM_TERM_PLAIN);
      }
      for (size_t q = g; q < e; ++q) {
        if (residual_op[term_op(omit[q].second)]) group.push_back(omit[q].second);
      }
      for (size_t q = 1; q < group.size(); ++q) group[q] |= VBR_DM_TERM_SAME_CONTENT;
      t.insert(t.end(), group.begin(), group.end());
      g = e;
    }
    require(t.size() <= VBR_DM_INFO_COUNT_MASK, "too many terminals on one node");
    const uint32_t off = uint32_t(ht.terms.size() / 2);
    require(off < (1u << (32 - VBR_DM_INFO_OFF_SHIFT)), "terminal array too large");
    for (uint32_t tw : t) {
      std::string c = content(tw);
      ht.terms.push_back(tw);
      ht.terms.push_back(pack_bytes(reinterpret_cast<const uint8_t*>(c.data()),
                                    uint32_t(std::min<size_t>(c.size(), 4)), 0));
    }
    ht.max_terms_per_node = std::max<uint32_t>(ht.max_terms_per_node, uint32_t(t.size()));

    uint32_t slot = key & M.slot_mask, probe = 0;
    while (ht.slots[slot].key != 0u) {
      slot = (slot + 1u) & M.slot_mask;
      ++probe;
    }
    ht.slots[slot].key = key;
    ht.slots[slot].info = uint32_t(t.size()) | (off << VBR_DM_INFO_OFF_SHIFT);
    M.max_probe = std::max(M.max_probe, probe);
  }
  ht.num_nodes = uint32_t(nodes.size());
  ht.num_terms = uint32_t(ht.terms.size() / 2);
  if (ht.terms.empty()) ht.terms.assign(2, 0u);  // never upload an empty buffer
  return ht;
}

// --- CPU model of dict_match.comp ----------------------------------------------------------

MatchCandidate dict_match_cpu(const StaticTables& st, const DictHashTables& ht,
                              const uint8_t* data, size_t n, size_t i) {
  const DictMatchMeta& M = ht.meta;
  MatchCandidate best{0u, 0u};
  if (i >= n) return best;
  const uint32_t avail = uint32_t(std::min<size_t>(n - i, VBR_DM_TILE_PAD));
  const uint8_t* d = data + i;

  // Exhaustive: every transform of the list (all suffix classes), full suffix compare.
  auto try_list = [&](uint32_t info, uint32_t plen, uint32_t s, uint32_t m, uint32_t rem,
                      uint32_t wlen, uint32_t widx) {
    if ((info & 0xFFFFu) == 0) return;
    const uint32_t id = (info & 0xFFFFu) - 1u;
    for (uint32_t c = 0; c < VBR_DM_SUFFIX_CLASSES; ++c) {
      const uint32_t range = M.sub_range[id * VBR_DM_SUFFIX_CLASSES + c];
      const uint32_t start = range & 0xFFFFu, cnt = range >> 16;
      for (uint32_t q = 0; q < cnt; ++q) {
        const uint32_t tid = M.list_tid[start + q];
        const uint32_t slen = M.suffix_len[tid];
        if (m + slen > rem) continue;
        bool ok = true;
        for (uint32_t k = 0; k < slen && ok; ++k)
          ok = d[s + m + k] == affix_byte(&M.suffix_bytes[tid * 2], k);
        if (!ok) continue;
        const MatchCandidate cand = make_dict_candidate(plen + m + slen, tid, wlen, widx);
        if (dict_candidate_better(cand, best)) best = cand;
      }
    }
  };

  for (uint32_t j = 0; j < M.num_prefixes; ++j) {
    const uint32_t plen = M.prefix_len[j];
    if (plen > avail) continue;
    bool ok = true;
    for (uint32_t k = 0; k < plen && ok; ++k) ok = d[k] == affix_byte(&M.prefix_bytes[j * 2], k);
    if (!ok) continue;
    const uint32_t s = plen, rem = avail - plen;
    try_list(M.empty_info[j], plen, s, 0, rem, VBR_DICT_MIN_LEN, 0);

    uint32_t h = VBR_DM_HASH_SEED, fst = 0;
    const uint32_t mmax = std::min<uint32_t>(VBR_DICT_MAX_LEN, rem);
    for (uint32_t m = 1; m <= mmax; ++m) {
      h = vbr_dm_hash_step(h, vbr_dm_fold(d[s + m - 1], fst));
      const uint32_t key = vbr_dm_hash_key(h, m);
      uint32_t slot = key & M.slot_mask;
      bool found = false;
      uint32_t info = 0;
      for (uint32_t p = 0; p <= M.max_probe; ++p) {
        const DictHashSlot& sl = ht.slots[(slot + p) & M.slot_mask];
        if (sl.key == key) {
          found = true;
          info = sl.info;
          break;
        }
        if (sl.key == 0u) break;
      }
      if (!found) break;
      const uint32_t cnt = info & VBR_DM_INFO_COUNT_MASK, off = info >> VBR_DM_INFO_OFF_SHIFT;
      for (uint32_t t = 0; t < cnt; ++t) {
        const uint32_t tw = ht.terms[2 * (off + t)];
        const uint32_t op = (tw >> VBR_DM_TERM_OP_SHIFT) & 31u;
        const uint32_t wlen = (tw >> VBR_DM_TERM_LEN_SHIFT) & 31u;
        const uint32_t widx = tw & VBR_DM_TERM_IDX_MASK;
        const uint8_t* w = st.dict.data() + M.len_offset[wlen] + widx * wlen;
        if (op == 0u) {
          if (wlen != m) continue;
          bool eq_id = true, eq_uf = true, eq_ua = true;
          uint32_t r = 0, clr = 0, chars = 0;
          for (uint32_t q = 0; q < m; ++q) {
            const uint32_t c = w[q], x = d[s + q];
            uint32_t xa = 0;
            if (r == 0) {
              ++chars;
              if (c < 0xC0u) {
                xa = (c >= 0x61u && c <= 0x7Au) ? 32u : 0u;
              } else {
                r = c < 0xE0u ? 1u : 2u;
                clr = c < 0xE0u ? 32u : 5u;
              }
            } else if (--r == 0) {
              xa = clr;
            }
            const uint32_t xf = chars == 1 ? xa : 0u;
            eq_id = eq_id && c == x;
            eq_uf = eq_uf && (c ^ xf) == x;
            eq_ua = eq_ua && (c ^ xa) == x;
          }
          if (eq_id) try_list(M.list_info[j * VBR_DM_OP_STRIDE + 0], plen, s, m, rem, wlen, widx);
          if (eq_uf) try_list(M.list_info[j * VBR_DM_OP_STRIDE + 10], plen, s, m, rem, wlen, widx);
          if (eq_ua) try_list(M.list_info[j * VBR_DM_OP_STRIDE + 11], plen, s, m, rem, wlen, widx);
        } else {
          const uint32_t woff = is_omit_first(op) ? op - 11u : 0u;
          const uint32_t cut = is_omit_first(op) ? op - 11u : op;
          if (wlen != m + cut) continue;  // key collision with a different length
          bool eq = true;
          for (uint32_t q = 0; q < m && eq; ++q) eq = w[woff + q] == d[s + q];
          if (!eq) continue;
          if (tw & VBR_DM_TERM_PLAIN) {
            // Precomputed: empty prefix, empty suffix, output = the m transformed bytes.
            if (j != M.empty_prefix) continue;
            const uint32_t tid = (tw >> VBR_DM_TERM_TID_SHIFT) & 127u;
            const MatchCandidate c = make_dict_candidate(m, tid, wlen, widx);
            if (dict_candidate_better(c, best)) best = c;
          } else {
            try_list(M.list_info[j * VBR_DM_OP_STRIDE + op], plen, s, m, rem, wlen, widx);
          }
        }
      }
    }
  }
  return best;
}

}  // namespace vbr
