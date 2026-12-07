// Implementation of the libbrotli differential oracle. See brotli_oracle.h.
#include "brotli_oracle.h"

#include <algorithm>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace vbr::oracle {
namespace {

struct EncoderDeleter {
  void operator()(BrotliEncoderState* s) const noexcept { BrotliEncoderDestroyInstance(s); }
};
struct DecoderDeleter {
  void operator()(BrotliDecoderState* s) const noexcept { BrotliDecoderDestroyInstance(s); }
};

constexpr size_t kChunk = 1u << 16;  // output buffer growth quantum

}  // namespace

std::vector<uint8_t> compress(std::span<const uint8_t> in, const EncodeParams& p) {
  if (p.quality < 0 || p.quality > 11) {
    throw std::runtime_error("brotli: quality out of range (0..11)");
  }
  if (p.lgwin < 10 || p.lgwin > 30) {
    throw std::runtime_error("brotli: lgwin out of range (10..30)");
  }
  if (p.mode < 0 || p.mode > 3) {
    throw std::runtime_error("brotli: mode out of range (0..3)");
  }

  std::unique_ptr<BrotliEncoderState, EncoderDeleter> enc(
      BrotliEncoderCreateInstance(nullptr, nullptr, nullptr));
  if (!enc) {
    throw std::runtime_error("brotli: BrotliEncoderCreateInstance failed");
  }

  auto set_param = [&enc](BrotliEncoderParameter param, uint32_t value) {
    if (!BrotliEncoderSetParameter(enc.get(), param, value)) {
      throw std::runtime_error("brotli: BrotliEncoderSetParameter failed");
    }
  };
  // Order matters: quality picks the defaults, large_window unlocks lgwin>24.
  set_param(BROTLI_PARAM_QUALITY, static_cast<uint32_t>(p.quality));
  set_param(BROTLI_PARAM_LARGE_WINDOW, p.large_window ? 1u : 0u);
  set_param(BROTLI_PARAM_LGWIN, static_cast<uint32_t>(p.lgwin));
  set_param(BROTLI_PARAM_MODE, static_cast<uint32_t>(p.mode));

  std::vector<uint8_t> out;
  out.reserve(std::max<size_t>(kChunk, in.size() / 2 + kChunk));

  size_t avail_in = in.size();
  const uint8_t* next_in = in.data();
  size_t written = 0;

  // Feed all input with PROCESS, then flush with FINISH. The loop runs until
  // the encoder reports the stream finished and fully drained, which also
  // covers the empty-input case (the final meta-block header still has to be
  // flushed). The output buffer grows on demand.
  for (;;) {
    if (written == out.size()) {
      out.resize(out.size() + std::max<size_t>(kChunk, out.size() / 2));
    }
    const size_t avail_in_before = avail_in;
    const size_t written_before = written;
    size_t avail_out = out.size() - written;
    uint8_t* next_out = out.data() + written;
    BrotliEncoderOperation op =
        avail_in > 0 ? BROTLI_OPERATION_PROCESS : BROTLI_OPERATION_FINISH;
    size_t total_out = 0;
    if (!BrotliEncoderCompressStream(enc.get(), op, &avail_in, &next_in, &avail_out,
                                     &next_out, &total_out)) {
      throw std::runtime_error("brotli: BrotliEncoderCompressStream failed");
    }
    written = out.size() - avail_out;
    if (avail_in == 0 && BrotliEncoderIsFinished(enc.get())) {
      break;
    }
    // Defensive: with spare output room available every call must consume
    // input or produce output; otherwise we would spin forever.
    if (avail_in == avail_in_before && written == written_before) {
      throw std::runtime_error("brotli: encoder made no progress");
    }
  }

  out.resize(written);
  return out;
}

std::optional<std::vector<uint8_t>> decompress(std::span<const uint8_t> in, size_t max_output) {
  std::unique_ptr<BrotliDecoderState, DecoderDeleter> dec(
      BrotliDecoderCreateInstance(nullptr, nullptr, nullptr));
  if (!dec) {
    return std::nullopt;
  }

  std::vector<uint8_t> out;
  size_t written = 0;
  size_t avail_in = in.size();
  const uint8_t* next_in = in.data();
  // Whether the previous decoder call asked for more output. The cap counts
  // as exceeded only in that case: a full buffer at the cap may still be able
  // to finish the stream without emitting more bytes.
  bool last_needs_more_output = false;

  for (;;) {
    if (written == out.size()) {
      if (written >= max_output) {
        if (last_needs_more_output) {
          // The decoder asked for more output and we are capped: reject.
          return std::nullopt;
        }
        // The buffer is full and at the cap, but the decoder did not ask for
        // more output (e.g. first call, or it still has to consume input to
        // finish the stream). Fall through and call it with avail_out = 0
        // (next_out pointing at the end of the buffer) so it can consume
        // input and report SUCCESS; if it then asks for more output, the next
        // iteration rejects. The zero-space call cannot spin: every result
        // either ends the loop or leads to the rejection above.
      } else {
        out.resize(std::min(max_output, written + std::max<size_t>(kChunk, written)));
      }
    }
    size_t avail_out = out.size() - written;
    uint8_t* next_out = out.data() + written;

    BrotliDecoderResult r = BrotliDecoderDecompressStream(dec.get(), &avail_in, &next_in,
                                                          &avail_out, &next_out, nullptr);
    written = out.size() - avail_out;
    last_needs_more_output = (r == BROTLI_DECODER_RESULT_NEEDS_MORE_OUTPUT);

    if (r == BROTLI_DECODER_RESULT_SUCCESS) {
      // Anything left unconsumed is trailing garbage after the stream end.
      if (avail_in != 0) {
        return std::nullopt;
      }
      out.resize(written);
      return out;
    }
    if (r == BROTLI_DECODER_RESULT_NEEDS_MORE_OUTPUT) {
      // The decoder must have drained the output buffer; the next iteration
      // grows it, or rejects if the cap is reached. If it did not, we would
      // loop forever — bail out instead.
      if (avail_out != 0) {
        return std::nullopt;
      }
      continue;
    }
    // BROTLI_DECODER_RESULT_NEEDS_MORE_INPUT at end of data (truncated) or
    // BROTLI_DECODER_RESULT_ERROR (corrupt): either way, reject.
    return std::nullopt;
  }
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    throw std::runtime_error("cannot open file: " + path);
  }
  const std::streamoff end = f.tellg();
  if (end < 0) {
    throw std::runtime_error("cannot determine size of file: " + path);
  }
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(end));
  if (!buf.empty() &&
      !f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
    throw std::runtime_error("cannot read file: " + path);
  }
  return buf;
}

}  // namespace vbr::oracle
