#include "dm_inputs.h"

#include "dm_reference.h"

#include "common/dictionary.h"

#include <string>

namespace vbr_test {
namespace {

const char* const kEnglish[] = {
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as", "was", "with", "be",
    "by", "on", "not", "he", "I", "this", "are", "or", "his", "from", "at", "which", "but",
    "have", "an", "had", "they", "you", "were", "their", "one", "all", "we", "can", "her",
    "has", "there", "been", "if", "more", "when", "will", "would", "who", "so", "no", "time",
    "people", "water", "government", "company", "information", "between", "through",
    "development", "important", "different", "following", "national", "children", "without",
    "another", "however", "something", "because", "although", "understanding", "remembered",
    "beautiful", "carefully", "walking", "talked", "quickly", "darkness", "Dickens", "London",
    "morning", "evening", "letter", "returned", "gentleman", "himself", "herself", "nothing",
    "everything", "anything", "possible", "certainly", "presently", "observed", "replied",
    "exclaimed", "question", "answer", "country", "history", "university", "international",
    "management", "environment", "experience", "relationship", "responsibility", "community",
    "technology", "performance", "particular", "according", "available", "including",
    "considered", "published", "described", "established", "originally", "approximately",
    "thoughtful", "careless", "kindness", "realize", "famous", "biggest", "lovely", "farmer"};

const char* const kMarkup[] = {
    "<div class=\"", "</div>", "<span id=\"", "</span>", "<a href=\"http://www.", ".com/",
    "index.html", "\">", "<script type=\"text/javascript\">", "</script>", "function(",
    "return ", "var ", "document.getElementById(\"", "window.location", ".prototype.",
    "{margin:0;padding:0}", "font-family:Arial,sans-serif;", "background-color:#fff;",
    "<meta name=\"description\" content=\"", "<link rel=\"stylesheet\" href=\"", "/>",
    "<input type=\"text\" name=\"", "value=\"", "onclick=\"", "<li>", "</li>", "<ul>",
    "</ul>", "<table>", "<tr><td>", "</td></tr>", "width=\"100%\"", "height:", "px;",
    "if (", ") {", "} else {", "}\n", "for (var i = 0; i < ", ".length; i++) {", "null",
    "true", "false", "this.", "new Array()", "JSON.stringify(", "addEventListener(\"click\",",
    "<!DOCTYPE html>", "<html lang=\"en\">", "<head>", "<title>", "</title>", "<body>",
    "<p>", "</p>", "<br/>", "&nbsp;", "&amp;", "Copyright", "Privacy Policy", "Home",
    "About Us", "Contact", "search", "Search", "submit", "jQuery(", "$(document).ready(",
    "text-align:center;", "display:none;", "position:absolute;", "@media screen and ("};

const char* const kUtf8[] = {
    "español", "información", "también", "después", "Ελληνικά", "русский", "Москва",
    "中文", "日本語", "한국어", "हिन्दी", "العربية", "Ärger", "Übersicht", "Straße", "naïve",
    "façade", "crème brûlée", "Ångström", "Œuvre", "ĳssel", "ǅemal", "Ⅻ", "ﬁnal", "€100"};

void append(Bytes& b, const std::string& s) { b.insert(b.end(), s.begin(), s.end()); }

template <size_t N>
const char* pick(const char* const (&a)[N], std::mt19937_64& rng) {
  return a[rng() % N];
}

void encode_utf8(Bytes& b, uint32_t cp) {
  if (cp < 0x80) {
    b.push_back(uint8_t(cp));
  } else if (cp < 0x800) {
    b.push_back(uint8_t(0xC0 | (cp >> 6)));
    b.push_back(uint8_t(0x80 | (cp & 63)));
  } else if (cp < 0x10000) {
    b.push_back(uint8_t(0xE0 | (cp >> 12)));
    b.push_back(uint8_t(0x80 | ((cp >> 6) & 63)));
    b.push_back(uint8_t(0x80 | (cp & 63)));
  } else {
    b.push_back(uint8_t(0xF0 | (cp >> 18)));
    b.push_back(uint8_t(0x80 | ((cp >> 12) & 63)));
    b.push_back(uint8_t(0x80 | ((cp >> 6) & 63)));
    b.push_back(uint8_t(0x80 | (cp & 63)));
  }
}

struct WordRef {
  uint32_t len, idx;
};

// Dictionary words containing a byte >= 0x80.
const std::vector<WordRef>& non_ascii_words() {
  static const std::vector<WordRef> words = [] {
    std::vector<WordRef> v;
    const BrotliDictionary* d = BrotliGetDictionary();
    for (uint32_t len = 4; len <= 24; ++len) {
      for (uint32_t idx = 0; idx < (1u << d->size_bits_by_length[len]); ++idx) {
        const uint8_t* w = d->data + d->offsets_by_length[len] + size_t(idx) * len;
        for (uint32_t k = 0; k < len; ++k) {
          if (w[k] >= 0x80) {
            v.push_back({len, idx});
            break;
          }
        }
      }
    }
    return v;
  }();
  return words;
}

WordRef random_word(std::mt19937_64& rng) {
  const BrotliDictionary* d = BrotliGetDictionary();
  const uint32_t len = 4 + uint32_t(rng() % 21);
  return {len, uint32_t(rng() % (1u << d->size_bits_by_length[len]))};
}

}  // namespace

Bytes gen_english(size_t n, std::mt19937_64& rng) {
  Bytes b;
  bool cap = true;
  while (b.size() < n) {
    std::string w = pick(kEnglish, rng);
    if (cap && w[0] >= 'a' && w[0] <= 'z') w[0] = char(w[0] - 32);
    if (rng() % 50 == 0) for (char& c : w) if (c >= 'a' && c <= 'z') c = char(c - 32);
    cap = false;
    append(b, w);
    const uint64_t r = rng() % 20;
    if (r == 0) { append(b, ". "); cap = true; }
    else if (r == 1) append(b, ", ");
    else if (r == 2) { append(b, ".\n"); cap = true; }
    else if (r == 3) append(b, "; ");
    else if (r == 4) append(b, "'s ");
    else if (r == 5) { append(b, "\"? "); cap = true; }
    else append(b, " ");
  }
  b.resize(n);
  return b;
}

Bytes gen_markup(size_t n, std::mt19937_64& rng) {
  Bytes b;
  while (b.size() < n) {
    append(b, pick(kMarkup, rng));
    const uint64_t r = rng() % 6;
    if (r == 0) append(b, pick(kEnglish, rng));
    else if (r == 1) append(b, "\n  ");
    else if (r == 2) append(b, " ");
  }
  b.resize(n);
  return b;
}

Bytes gen_utf8(size_t n, std::mt19937_64& rng) {
  Bytes b;
  const BrotliDictionary* d = BrotliGetDictionary();
  const auto& na = non_ascii_words();
  while (b.size() < n) {
    const uint64_t r = rng() % 8;
    if (r < 3) {
      const WordRef w = na[rng() % na.size()];
      const uint8_t* p = d->data + d->offsets_by_length[w.len] + size_t(w.idx) * w.len;
      b.insert(b.end(), p, p + w.len);
    } else if (r < 5) {
      append(b, pick(kUtf8, rng));
    } else if (r < 6) {
      append(b, pick(kEnglish, rng));
    } else {
      static const uint32_t kRanges[][2] = {{0xA0, 0x7FF}, {0x400, 0x4FF}, {0x900, 0x97F},
                                            {0x3040, 0x30FF}, {0x4E00, 0x9FFF},
                                            {0xAC00, 0xD7A3}, {0x1F300, 0x1F64F}};
      const auto& rg = kRanges[rng() % 7];
      const int cnt = 1 + int(rng() % 6);
      for (int k = 0; k < cnt; ++k) encode_utf8(b, rg[0] + uint32_t(rng() % (rg[1] - rg[0] + 1)));
    }
    b.push_back(rng() % 7 == 0 ? ',' : ' ');
  }
  b.resize(n);
  return b;
}

Bytes gen_random(size_t n, std::mt19937_64& rng) {
  Bytes b(n);
  for (auto& x : b) x = uint8_t(rng());
  return b;
}

Bytes gen_transformed(size_t n, std::mt19937_64& rng) {
  Bytes b;
  const auto& na = non_ascii_words();
  uint8_t buf[128];
  static const char* const kSep[] = {"", "", "", " ", "\n", "x", "Q", "\xc3", "\xe4\xb8", "."};
  while (b.size() < n) {
    const uint32_t tid = uint32_t(rng() % 121);
    WordRef w = random_word(rng);
    if (rng() % 3 == 0) w = na[rng() % na.size()];
    const int len = BruteDict::transform(buf, w.len, w.idx, tid);
    if (len > 0 && rng() % 12 == 0) buf[rng() % len] ^= uint8_t(1u << (rng() % 8));  // near miss
    b.insert(b.end(), buf, buf + std::max(len, 0));
    append(b, kSep[rng() % 10]);
  }
  b.resize(n);
  return b;
}

}  // namespace vbr_test
