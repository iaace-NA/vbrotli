#include "rfc7932_tables.h"

#include "common/dictionary.h"
#include "common/transform.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace vbr {
namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error("rfc7932_tables: " + msg);
}

// Number of distinct affix strings addressable through prefix_suffix_map (the
// size of brotli's kPrefixSuffixMap in transform.c; id 49 is the canonical
// empty string at the blob's implicit trailing zero).
constexpr uint32_t kNumAffixIds = 50;

// Largest offset representable in TransformEntry's 8-bit off fields.
constexpr uint32_t kMaxAffixOffset = 255;

}  // namespace

StaticTables build_static_tables() {
  StaticTables t;

  // --- Dictionary ---------------------------------------------------------------------------
  const BrotliDictionary* dict = BrotliGetDictionary();
  require(dict != nullptr, "BrotliGetDictionary() returned null");
  require(dict->data != nullptr, "dictionary data is null");
  require(dict->data_size == VBR_DICT_SIZE,
          "dictionary size " + std::to_string(dict->data_size) +
              " != " + std::to_string(VBR_DICT_SIZE));
  t.dict.assign(dict->data, dict->data + dict->data_size);

  for (int i = 0; i < 32; ++i) {
    t.lut.offsets_by_length[i] = dict->offsets_by_length[i];
    t.lut.size_bits_by_length[i] = dict->size_bits_by_length[i];
  }
  // Word buckets must tile the dictionary exactly:
  //   offsets[l+1] == offsets[l] + (size_bits[l] ? (l << size_bits[l]) : 0)
  for (int len = 0; len < 31; ++len) {
    const uint64_t off = t.lut.offsets_by_length[len];
    const uint64_t next = t.lut.offsets_by_length[len + 1];
    const uint32_t bits = t.lut.size_bits_by_length[len];
    require(off <= next, "offsets_by_length not monotonic at length " + std::to_string(len));
    const uint64_t span = bits != 0 ? (uint64_t(len) << bits) : 0u;
    require(next - off == span,
            "dictionary bucket " + std::to_string(len) + " does not span its words");
    if (len >= VBR_DICT_MIN_LEN && len <= VBR_DICT_MAX_LEN) {
      require(bits != 0, "no dictionary words for in-spec length " + std::to_string(len));
    } else {
      require(bits == 0, "dictionary words for out-of-spec length " + std::to_string(len));
    }
  }
  require(t.lut.offsets_by_length[31] == VBR_DICT_SIZE,
          "dictionary offsets do not end at data_size");

  // --- Transforms ----------------------------------------------------------------------------
  const BrotliTransforms* tr = BrotliGetTransforms();
  require(tr != nullptr, "BrotliGetTransforms() returned null");
  require(tr->prefix_suffix != nullptr && tr->prefix_suffix_map != nullptr,
          "transform affix tables are null");
  require(tr->num_transforms == VBR_NUM_TRANSFORMS,
          "num_transforms " + std::to_string(tr->num_transforms) + " != " +
              std::to_string(VBR_NUM_TRANSFORMS));

  const uint32_t ps_size = tr->prefix_suffix_size;
  require(ps_size >= 1, "empty prefix_suffix blob");

  // Map sanity: starts at 0, non-decreasing, in range.
  require(tr->prefix_suffix_map[0] == 0, "prefix_suffix_map[0] != 0");
  for (uint32_t i = 1; i < kNumAffixIds; ++i) {
    require(tr->prefix_suffix_map[i] >= tr->prefix_suffix_map[i - 1],
            "prefix_suffix_map not monotonic at " + std::to_string(i));
    require(tr->prefix_suffix_map[i] < ps_size,
            "prefix_suffix_map entry out of range at " + std::to_string(i));
  }

  // brotli's prefix_suffix blob is a sequence of length-prefixed strings
  // (first byte = length, followed by that many bytes). Build the GPU affix
  // buffer as the 50 distinct strings concatenated with the length bytes
  // stripped. TransformEntry uses 8-bit offsets; if the concatenated data ever
  // outgrows 256 bytes, widen prefix_off/suffix_off to uint16_t (the struct
  // stays 8 bytes: two 16-bit offsets + op + two lengths + 1 pad byte).
  std::vector<uint32_t> affix_off(kNumAffixIds, 0);
  for (uint32_t id = 0; id < kNumAffixIds; ++id) {
    const uint32_t o = tr->prefix_suffix_map[id];
    const uint32_t l = tr->prefix_suffix[o];  // length prefix
    require(o + l <= ps_size, "affix " + std::to_string(id) + " range exceeds blob");
    require(l <= kMaxAffixOffset, "affix " + std::to_string(id) + " longer than 8-bit length");
    affix_off[id] = static_cast<uint32_t>(t.affixes.size());
    for (uint32_t k = 0; k < l; ++k) {
      t.affixes.push_back(tr->prefix_suffix[o + 1 + k]);
    }
  }
  require(t.affixes.size() <= kMaxAffixOffset + 1,
          "concatenated affixes (" + std::to_string(t.affixes.size()) +
              " bytes) do not fit 8-bit offsets; widen prefix_off/suffix_off");

  auto affix_range = [&](uint32_t id, const char* what, uint32_t idx, uint32_t& off,
                         uint32_t& len) {
    require(id < kNumAffixIds,
            std::string("transform ") + std::to_string(idx) + ": " + what +
                " affix id " + std::to_string(id) + " out of range");
    off = affix_off[id];
    len = tr->prefix_suffix[tr->prefix_suffix_map[id]];
    require(off + len <= t.affixes.size(),
            std::string("transform ") + std::to_string(idx) + ": " + what +
                " affix range exceeds affix buffer");
  };

  t.transforms.resize(tr->num_transforms);
  for (uint32_t i = 0; i < tr->num_transforms; ++i) {
    const uint8_t pid = tr->transforms[i * 3 + 0];
    const uint8_t type = tr->transforms[i * 3 + 1];
    const uint8_t sid = tr->transforms[i * 3 + 2];
    require(type <= BROTLI_TRANSFORM_OMIT_FIRST_9,
            "SHIFT transform (type " + std::to_string(type) + ") present at index " +
                std::to_string(i));
    uint32_t poff = 0, plen = 0, soff = 0, slen = 0;
    affix_range(pid, "prefix", i, poff, plen);
    affix_range(sid, "suffix", i, soff, slen);
    TransformEntry& e = t.transforms[i];
    e.prefix_off = static_cast<uint8_t>(poff);
    e.prefix_len = static_cast<uint8_t>(plen);
    e.op = type;
    e.suffix_off = static_cast<uint8_t>(soff);
    e.suffix_len = static_cast<uint8_t>(slen);
    e.pad0 = 0;
    e.pad1 = 0;
    e.pad2 = 0;
  }

  return t;
}

}  // namespace vbr
