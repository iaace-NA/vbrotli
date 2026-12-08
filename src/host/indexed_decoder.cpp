// Implementation of vbr::IndexedDecoder (see indexed_decoder.h).
#include "indexed_decoder.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace vbr {
namespace {

using Clock = std::chrono::steady_clock;
double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
uint64_t align4(uint64_t v) { return (v + 3) / 4 * 4; }

struct Bits {  // LSB-first bit reader over the first bytes of a stream
  std::span<const uint8_t> d;
  uint64_t pos = 0;
  bool ok = true;
  uint32_t get(uint32_t n) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < n; ++i, ++pos) {
      if ((pos >> 3) >= d.size()) {
        ok = false;
        return 0;
      }
      v |= uint32_t((d[pos >> 3] >> (pos & 7)) & 1u) << i;
    }
    return v;
  }
};

uint32_t le32(const uint8_t* p) {
  return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

std::optional<ParsedIndex> reject(std::string* why, const char* reason) {
  if (why != nullptr) *why = reason;
  return std::nullopt;
}

}  // namespace

std::optional<ParsedIndex> parse_index(std::span<const uint8_t> br, std::string* why) {
  Bits r{br};
  // WBITS (RFC 7932 §9.1); the large-window escape is not a self-contained vbrotli stream.
  uint32_t lgwin = 16;
  if (r.get(1)) {
    const uint32_t a = r.get(3);
    if (a != 0) {
      lgwin = 17 + a;
    } else {
      const uint32_t m = r.get(3);
      if (m == 1) return reject(why, "large-window stream");
      lgwin = m == 0 ? 17 : 8 + m;
    }
  }
  // First meta-block: ISLAST = 0, MNIBBLES = 0 (code 3), reserved 0, MSKIPBYTES >= 1.
  if (r.get(1) != 0) return reject(why, "first meta-block is ISLAST");
  if (r.get(2) != 3) return reject(why, "first meta-block is not metadata");
  if (r.get(1) != 0) return reject(why, "reserved bit set");
  const uint32_t nbytes = r.get(2);
  if (nbytes == 0) return reject(why, "empty metadata block");
  const uint32_t len_m1 = r.get(8 * nbytes);
  if (!r.ok) return reject(why, "stream too short");
  if (nbytes > 1 && (len_m1 >> (8 * (nbytes - 1))) == 0) return reject(why, "exuberant MSKIPLEN");
  const uint32_t pad = uint32_t((8 - (r.pos & 7)) & 7);
  if (r.get(pad) != 0) return reject(why, "non-zero padding");
  const uint64_t len = uint64_t(len_m1) + 1;
  const uint64_t start = r.pos / 8;
  if (start + len > br.size() || len < sizeof(VbrIndexHeader)) return reject(why, "index past end");
  const uint8_t* p = br.data() + start;

  ParsedIndex idx;
  idx.header = {le32(p), le32(p + 4), le32(p + 8), le32(p + 12)};
  const VbrIndexHeader& h = idx.header;
  if (h.magic != VBR_INDEX_MAGIC) return reject(why, "no VBRI magic");
  if (h.version != VBR_INDEX_VERSION && h.version != VBR_INDEX_VERSION_1) {
    return reject(why, "unknown index version");
  }
  const bool v1 = h.version == VBR_INDEX_VERSION_1;
  const uint64_t per = sizeof(VbrIndexEntry) + (v1 ? 0 : sizeof(uint32_t));
  if (len != sizeof(VbrIndexHeader) + uint64_t(h.count) * per) return reject(why, "index length");
  if (h.lgwin != lgwin) return reject(why, "index lgwin != WBITS");
  idx.data_offset = static_cast<uint32_t>(start + len);

  idx.entries.resize(h.count);
  idx.prev.assign(h.count, 0);
  uint64_t comp = idx.data_offset;
  uint64_t unc = 0;
  for (uint32_t k = 0; k < h.count; ++k) {
    const uint8_t* e = p + 16 + 16 * size_t(k);
    VbrIndexEntry& en = idx.entries[k];
    en = {le32(e), le32(e + 4), le32(e + 8), le32(e + 12)};
    if (!v1) idx.prev[k] = le32(p + 16 + 16 * size_t(h.count) + 4 * size_t(k)) & 0xFFFFu;
    if (en.comp_offset != comp || en.comp_size == 0 || en.uncomp_offset != unc ||
        en.uncomp_len == 0) {
      return reject(why, "blocks not contiguous");
    }
    comp += en.comp_size;
    unc += en.uncomp_len;
    if (comp > br.size()) return reject(why, "block past the stream end");
    if (unc > UINT32_MAX) return reject(why, "decoded size > 4 GiB");
  }
  // The stream must end with exactly the final empty meta-block (ISLAST = 1, ISLASTEMPTY = 1,
  // zero padding) after the last block — anything else is decoded as a whole stream.
  if (comp + 1 != br.size() || br[comp] != 0x03) return reject(why, "unexpected stream tail");
  idx.total = unc;
  if (why != nullptr) why->clear();
  return idx;
}

IndexedDecoder::IndexedDecoder(Context& ctx, const DecodeTables& tables, std::string spirv,
                               uint32_t subgroup_size, uint32_t max_workers, uint32_t budget)
    : batch_(ctx, tables, std::move(spirv), subgroup_size, max_workers, budget) {}

std::vector<IndexedOutput> IndexedDecoder::decode(std::span<const IndexedInput> inputs,
                                                  const Options& opts, IndexedStats* stats) {
  const auto t_begin = Clock::now();
  const size_t n = inputs.size();
  std::vector<IndexedOutput> out(n);
  IndexedStats st;

  // --- per stream: index or whole-stream job; output region; packed input -----------------
  struct StreamPlan {
    std::optional<ParsedIndex> idx;
    uint64_t region_off = 0;  // output arena
    size_t first_job = 0;
    size_t job_count = 0;
  };
  std::vector<StreamPlan> plan(n);
  std::vector<RawJob> jobs;
  uint64_t in_total = 0;
  uint64_t arena = 0;
  for (size_t i = 0; i < n; ++i) {
    const std::span<const uint8_t> br = inputs[i].compressed;
    if (br.size() > UINT32_MAX) throw std::length_error("IndexedDecoder: stream > 4 GiB");
    StreamPlan& sp = plan[i];
    if (opts.use_index) {
      sp.idx = parse_index(br, &out[i].no_index_reason);
      if (sp.idx && sp.idx->total > inputs[i].out_capacity) {
        sp.idx.reset();
        out[i].no_index_reason = "decoded size > out_capacity";
      }
    } else {
      out[i].no_index_reason = "index disabled";
    }
    sp.region_off = arena;
    sp.first_job = jobs.size();
    if (sp.idx) {
      const uint32_t flags_base = VBR_DEC_JOB_BLOCK | (sp.idx->header.lgwin & VBR_DEC_JOB_WBITS_MASK);
      for (size_t k = 0; k < sp.idx->entries.size(); ++k) {
        const VbrIndexEntry& e = sp.idx->entries[k];
        RawJob j;
        j.in_off = in_total;
        j.in_size = e.comp_size;
        in_total += align4(e.comp_size) + 8;
        j.out_off = arena;
        j.out_start = e.uncomp_offset;
        j.out_capacity = e.uncomp_offset + e.uncomp_len;
        j.flags = flags_base | (sp.idx->prev[k] << VBR_DEC_JOB_PREV_SHIFT);
        jobs.push_back(j);
      }
      arena += align4(sp.idx->total);
      out[i].indexed = true;
      out[i].blocks = static_cast<uint32_t>(sp.idx->entries.size());
      ++st.indexed_streams;
    } else {
      RawJob j;
      j.in_off = in_total;
      j.in_size = static_cast<uint32_t>(br.size());
      in_total += align4(br.size()) + 8;
      j.out_off = arena;
      j.out_capacity = inputs[i].out_capacity;
      jobs.push_back(j);
      arena += align4(inputs[i].out_capacity);
      ++st.whole_streams;
    }
    sp.job_count = jobs.size() - sp.first_job;
  }
  std::vector<uint8_t> packed(in_total, 0);
  for (size_t i = 0; i < n; ++i) {
    const StreamPlan& sp = plan[i];
    const uint8_t* src = inputs[i].compressed.data();
    for (size_t k = 0; k < sp.job_count; ++k) {
      const RawJob& j = jobs[sp.first_job + k];
      const uint64_t from = sp.idx ? sp.idx->entries[k].comp_offset : 0;
      if (j.in_size != 0) std::memcpy(packed.data() + j.in_off, src + from, j.in_size);
    }
  }
  st.jobs = static_cast<uint32_t>(jobs.size());
  st.index_ms = ms_between(t_begin, Clock::now());

  // --- one batch for every block and whole stream --------------------------------------------
  std::vector<uint8_t> arena_bytes;
  const std::vector<DecodeResult> res =
      jobs.empty() ? std::vector<DecodeResult>{}
                   : batch_.decode_raw(packed, jobs, arena, arena_bytes, &st.batch);

  // --- aggregate ------------------------------------------------------------------------------
  std::vector<size_t> retry;
  for (size_t i = 0; i < n; ++i) {
    const StreamPlan& sp = plan[i];
    IndexedOutput& o = out[i];
    DecodeResult r{VBR_DEC_OK, 0, 0, 0};
    if (!sp.idx) {
      r = res[sp.first_job];
    } else {
      r.out_size = static_cast<uint32_t>(sp.idx->total);
      r.in_consumed = static_cast<uint32_t>(inputs[i].compressed.size());
      for (size_t k = 0; k < sp.job_count; ++k) {
        const DecodeResult& b = res[sp.first_job + k];
        if (b.status != VBR_DEC_OK) {
          const VbrIndexEntry& e = sp.idx->entries[k];
          r = DecodeResult{b.status, e.uncomp_offset + b.out_size, e.comp_offset + b.in_consumed,
                           b.detail};
          break;
        }
      }
      if (r.status != VBR_DEC_OK && opts.retry_failed) {
        retry.push_back(i);
        continue;
      }
    }
    o.result = r;
    if (r.out_size != 0) {
      o.bytes.assign(arena_bytes.begin() + sp.region_off,
                     arena_bytes.begin() + sp.region_off + r.out_size);
    }
  }

  // --- whole-stream retry of streams with a failed block ---------------------------------------
  if (!retry.empty()) {
    std::vector<BatchInput> rin;
    rin.reserve(retry.size());
    for (size_t i : retry) rin.push_back({inputs[i].compressed, inputs[i].out_capacity});
    std::vector<BatchOutput> ro = batch_.decode(rin, &st.retry);
    for (size_t k = 0; k < retry.size(); ++k) {
      IndexedOutput& o = out[retry[k]];
      o.result = ro[k].result;
      o.bytes = std::move(ro[k].bytes);
      o.retried = true;
    }
    st.retried_streams = static_cast<uint32_t>(retry.size());
  }
  st.total_ms = ms_between(t_begin, Clock::now());
  if (stats != nullptr) *stats = st;
  return out;
}

}  // namespace vbr
