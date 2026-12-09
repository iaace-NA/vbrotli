// vbrotli command-line tool: GPU decompression (Milestone 1 batch decoder) and GPU compression
// (quality 9 / 10 / 11 compressor, vbr::Compressor).
//
//   vbrotli -d [-o OUTDIR | -c] [--subgroup N] [--verify] [--stats] [-f]
//            [--max-ratio R] [--max-out BYTES] FILE.br ...
//   vbrotli -z [-q N | -9 | -10 | -11] [--self-contained] [--lgwin N] [--block BYTES]
//            [-o OUTDIR | -c] [--verify] [--stats] [-f] FILE ...
//                                    quality 9 (default; lazy parse), 10 / 11 (optimal parse,
//                                    11 = two cost-model passes); the quality is printed
//                                    -> FILE.br (next to FILE, or in OUTDIR; -c: stdout, one
//                                       file). --verify decodes every result with libbrotli.
//   vbrotli --selftest DIR           -> hidden: compress every regular file of DIR with libbrotli
//                                       at random quality into a temp dir, decode through the GPU
//                                       batch decoder and compare. Exit 77 when no Vulkan device.
//
// All .br files are decoded in ONE GPU batch (vbr::BatchDecoder). Brotli does not store the
// decompressed size, so the initial output capacity is min(max_ratio * compressed_size, max_out);
// streams reporting OUTPUT_OVERFLOW are retried (only those) with 4x capacity, up to max_out.
// Exit 0 when every stream decoded OK (and matched libbrotli with --verify), 1 otherwise.
//
// Environment:
//   VBR_SHADER_DIR      directory of the compiled *.spv shaders (default: <exe dir>/shaders,
//                       <exe dir>/../share/vbrotli/shaders, then the build tree; embedded copies
//                       last when built with -DVBR_EMBED_SHADERS=ON)
//   VBR_PIPELINE_CACHE  Vulkan pipeline cache file (default $XDG_CACHE_HOME/vbrotli/pipelines.bin,
//                       else ~/.cache/vbrotli/pipelines.bin; "0" or empty = no cache). Saves the
//                       driver's shader compilation (~0.7 s) on later runs when the driver has no
//                       disk cache of its own.
//   VBR_VALIDATION=1    enable VK_LAYER_KHRONOS_validation (off by default in the CLI)

#include "batch_decoder.h"
#include "brotli_oracle.h"
#include "compressor.h"
#include "gpu_tables.h"
#include "rfc7932_consts.h"
#include "rfc7932_tables.h"
#include "vk_context.h"

#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#ifndef RENAME_NOREPLACE
#define RENAME_NOREPLACE (1 << 0)
#endif

namespace {

// Process umask, read once at startup (umask(0)/umask(old)); used to set output permissions.
mode_t g_umask_value = 0;

enum class Mode { kDecompress, kCompress, kSelftest };

struct Options {
  Mode mode = Mode::kDecompress;
  std::string outdir;          // -o OUTDIR (empty = next to the input)
  bool to_stdout = false;      // -c (single file only)
  bool force = false;          // -f (overwrite existing outputs)
  bool verify = false;         // --verify (compare against libbrotli)
  bool stats = false;          // --stats (per-file sizes / status / GPU time / GB/s)
  uint32_t subgroup = 0;       // --subgroup N (0 = device default)
  double max_ratio = 64.0;     // --max-ratio R
  uint64_t max_out = 1ull << 30;  // --max-out BYTES (default 1 GiB)
  std::string selftest_dir;    // --selftest DIR
  int quality = 9;             // -q N (compression)
  uint32_t lgwin = 22;         // --lgwin N (compression)
  uint32_t block = vbr::Compressor::Options{}.block_size;  // --block BYTES (meta-block size)
  bool self_contained = false; // --self-contained (compression)
  std::vector<std::string> files;
};

void usage() {
  std::fprintf(stderr,
               "usage: vbrotli -d [-o OUTDIR | -c] [--subgroup N] [--verify] [--stats] [-f]\n"
               "                 [--max-ratio R] [--max-out BYTES] FILE.br ...\n"
               "       vbrotli -z [-q N | -9 | -10 | -11] [--self-contained] [--lgwin N]\n"
               "                 [--block BYTES]\n"
               "                 [-o OUTDIR | -c] [--verify] [--stats] [-f] FILE ...\n"
               "       vbrotli --selftest DIR\n");
}

const char* status_name(uint32_t st) {
  switch (st) {
    case VBR_DEC_OK: return "OK";
    case VBR_DEC_ERR_FORMAT: return "FORMAT";
    case VBR_DEC_ERR_TRUNCATED: return "TRUNCATED";
    case VBR_DEC_ERR_OUTPUT_OVERFLOW: return "OUTPUT_OVERFLOW";
    case VBR_DEC_ERR_SCRATCH: return "SCRATCH";
    case VBR_DEC_ERR_TRAILING_DATA: return "TRAILING_DATA";
    case VBR_DEC_ERR_NOT_RUN: return "NOT_RUN";
    default: return "?";
  }
}

// Output file name: input minus a trailing ".br" (or ".out" appended if absent).
std::string out_name(const std::string& path) {
  std::string base = fs::path(path).filename().string();
  if (base.size() > 3 && base.compare(base.size() - 3, 3, ".br") == 0) {
    base.erase(base.size() - 3);
  } else {
    base += ".out";
  }
  return base;
}

// ---- device tables (same setup as tests/decode/test_gpu_decode.cpp) --------------------------------

struct Tables {
  vbr::GpuStaticTables gst{};
  vbr::Buffer lut_buf{};
  vbr::DecodeTables t{};
};

Tables make_tables(vbr::Context& ctx) {
  Tables tb;
  const vbr::StaticTables st = vbr::build_static_tables();
  tb.gst = vbr::upload_static_tables(ctx, st);
  const vbr::PrefixCodeLUT lut = vbr::build_prefix_code_lut();
  tb.lut_buf = ctx.create_device_buffer(sizeof(lut));
  ctx.upload(tb.lut_buf, &lut, sizeof(lut));
  tb.t.dict_addr = tb.gst.dict.address;
  tb.t.dict_lut_addr = tb.gst.lut.address;
  tb.t.transforms_addr = tb.gst.transforms.address;
  tb.t.affixes_addr = tb.gst.affixes.address;
  tb.t.prefix_lut_addr = tb.lut_buf.address;
  return tb;
}

void destroy_tables(vbr::Context& ctx, Tables& tb) {
  ctx.destroy_buffer(tb.lut_buf);
  vbr::destroy(ctx, tb.gst);
}

// ---- core decode ------------------------------------------------------------------------------------

struct FileItem {
  std::string path;             // input .br path
  std::vector<uint8_t> in;      // compressed bytes
  uint32_t cap = 0;             // current out_capacity (grows on OUTPUT_OVERFLOW)
  vbr::BatchOutput out;         // latest GPU result
  double est_gpu_ms = 0.0;      // --stats: gpu_ms share attributed to this stream
};

// Decodes `items` (all in one batch per round) and retries OUTPUT_OVERFLOW streams with 4x
// capacity (capped by max_out / UINT32_MAX) in further batches.
void decode_rounds(vbr::BatchDecoder& dec, std::vector<FileItem>& items, uint64_t max_out) {
  std::vector<size_t> active(items.size());
  for (size_t i = 0; i < items.size(); ++i) active[i] = i;
  for (int round = 0; !active.empty(); ++round) {
    if (round > 16) break;  // safety: capacity growth is geometric, unreachable in practice
    std::vector<vbr::BatchInput> inputs(active.size());
    for (size_t k = 0; k < active.size(); ++k) {
      const FileItem& it = items[active[k]];
      inputs[k] = {it.in, it.cap};
    }
    vbr::BatchStats st;
    std::vector<vbr::BatchOutput> outs = dec.decode(inputs, &st);
    std::vector<size_t> next;
    for (size_t k = 0; k < active.size(); ++k) {
      const size_t i = active[k];
      items[i].out = std::move(outs[k]);
      if (st.in_bytes > 0) {
        items[i].est_gpu_ms += st.gpu_ms * static_cast<double>(items[i].in.size()) /
                               static_cast<double>(st.in_bytes);
      }
      if (items[i].out.result.status == VBR_DEC_ERR_OUTPUT_OVERFLOW) {
        const uint64_t ncap =
            std::min<uint64_t>(std::min<uint64_t>(uint64_t(items[i].cap) * 4, max_out), UINT32_MAX);
        if (ncap > items[i].cap) {
          items[i].cap = static_cast<uint32_t>(ncap);
          next.push_back(i);
        }
      }
    }
    active.swap(next);
  }
}

// Reads every input file; returns false (with a printed error) on any problem.
bool load_files(std::vector<FileItem>& items, const Options& opts, double max_ratio) {
  for (const std::string& p : opts.files) {
    FileItem it;
    it.path = p;
    try {
      it.in = vbr::oracle::read_file(p);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "error: cannot read %s: %s\n", p.c_str(), e.what());
      return false;
    }
    if (it.in.size() > UINT32_MAX) {
      std::fprintf(stderr, "error: %s: compressed file larger than 4 GiB is not supported\n",
                   p.c_str());
      return false;
    }
    const uint64_t r = static_cast<uint64_t>(max_ratio * static_cast<double>(it.in.size()));
    it.cap = static_cast<uint32_t>(std::min<uint64_t>(std::min<uint64_t>(r, opts.max_out),
                                                      UINT32_MAX));
    it.cap = std::max<uint32_t>(it.cap, 1024u);  // floor so tiny files still decode/report
    if (it.cap > opts.max_out) it.cap = static_cast<uint32_t>(opts.max_out);
    items.push_back(std::move(it));
  }
  return true;
}

// Checks output targets (overwrite refusal, name collisions) before any GPU work.
bool check_targets(std::vector<fs::path>& targets, const Options& opts) {
  if (opts.to_stdout) return true;
  std::vector<std::string> seen;
  for (size_t i = 0; i < targets.size(); ++i) {
    const std::string s = targets[i].string();
    if (std::find(seen.begin(), seen.end(), s) != seen.end()) {
      std::fprintf(stderr, "error: two inputs map to the same output file: %s\n", s.c_str());
      return false;
    }
    seen.push_back(s);
    std::error_code ec;
    if (fs::exists(targets[i], ec) && !opts.force) {
      std::fprintf(stderr, "error: %s already exists (use -f to overwrite)\n", s.c_str());
      return false;
    }
  }
  return true;
}

// Writes `data` (n bytes) to `target` atomically, never through a symlink:
//   - creates a temp file in the SAME directory as target with mkstemp (O_CREAT|O_EXCL: never
//     follows or reuses an existing path) and writes all bytes (handling short writes / EINTR);
//   - chmods it to 0666 & ~umask and closes it;
//   - with force: rename(tmp, target), which replaces a symlink AT target itself;
//   - without force: publishes without replacing anything (renameat2 RENAME_NOREPLACE, falling
//     back to link()+unlink() on kernels/glibc without it), so an existing file or a raced
//     symlink at target is never overwritten or written through.
// On any failure the temp file is unlinked and false is returned with a message in *err.
bool write_output_atomically(const std::string& target, const uint8_t* data, size_t n, bool force,
                             std::string* err) {
  const fs::path p(target);
  std::string tmpl = (p.parent_path() / ("." + p.filename().string() + ".XXXXXX")).string();
  std::vector<char> tbuf(tmpl.begin(), tmpl.end());
  tbuf.push_back('\0');
  const int fd = ::mkstemp(tbuf.data());
  if (fd < 0) {
    *err = strerror(errno);
    return false;
  }
  const std::string tmp = tbuf.data();

  bool ok = true;
  size_t off = 0;
  while (off < n) {
    const ssize_t w = ::write(fd, data + off, n - off);
    if (w < 0) {
      if (errno == EINTR) continue;
      *err = strerror(errno);
      ok = false;
      break;
    }
    off += static_cast<size_t>(w);
  }
  bool fd_closed = false;
  if (ok) {
    if (::fchmod(fd, static_cast<mode_t>(0666 & ~g_umask_value)) != 0) {
      *err = strerror(errno);
      ok = false;
    } else if (::close(fd) != 0) {
      *err = strerror(errno);
      ok = false;
    }
    fd_closed = true;
  }
  if (!ok) {
    if (!fd_closed) ::close(fd);
    ::unlink(tmp.c_str());
    return false;
  }

  if (force) {
    // rename() replaces the directory entry itself; a symlink at target is never followed.
    if (::rename(tmp.c_str(), target.c_str()) != 0) {
      *err = strerror(errno);
      ::unlink(tmp.c_str());
      return false;
    }
    return true;
  }

#ifdef SYS_renameat2
  if (::syscall(SYS_renameat2, AT_FDCWD, tmp.c_str(), AT_FDCWD, target.c_str(), RENAME_NOREPLACE) ==
      0) {
    return true;
  }
  if (errno == EEXIST) {
    *err = "already exists (use -f to overwrite)";
    ::unlink(tmp.c_str());
    return false;
  }
  if (errno != EINVAL && errno != ENOSYS) {
    *err = strerror(errno);
    ::unlink(tmp.c_str());
    return false;
  }
#endif
  // Fallback (no renameat2 / no RENAME_NOREPLACE): link() fails with EEXIST if target exists
  // (including a symlink planted by a race); then remove the temp file.
  if (::link(tmp.c_str(), target.c_str()) != 0) {
    if (errno == EEXIST) {
      *err = "already exists (use -f to overwrite)";
    } else {
      *err = strerror(errno);
    }
    ::unlink(tmp.c_str());
    return false;
  }
  if (::unlink(tmp.c_str()) != 0) {
    *err = strerror(errno);
    return false;
  }
  return true;
}

int run_decompress(vbr::Context& ctx, const Tables& tb, Options& opts) {
  if (opts.files.empty()) {
    std::fprintf(stderr, "error: no input files\n");
    usage();
    return 2;
  }
  if (opts.to_stdout && opts.files.size() != 1) {
    std::fprintf(stderr, "error: -c writes to stdout and supports exactly one file\n");
    return 2;
  }
  if (opts.to_stdout && !opts.outdir.empty()) {
    std::fprintf(stderr, "error: -c and -o are mutually exclusive\n");
    return 2;
  }
  const vbr::DeviceInfo& info = ctx.info();
  if (opts.subgroup != 0 && (opts.subgroup < info.min_subgroup_size ||
                             opts.subgroup > info.max_subgroup_size)) {
    std::fprintf(stderr, "error: --subgroup %u not supported (device supports %u..%u)\n",
                 opts.subgroup, info.min_subgroup_size, info.max_subgroup_size);
    return 2;
  }

  std::vector<FileItem> items;
  if (!load_files(items, opts, opts.max_ratio)) return 1;

  // Resolve output targets and check overwrite / collisions up front.
  std::vector<fs::path> targets(items.size());
  if (!opts.to_stdout) {
    if (!opts.outdir.empty()) {
      std::error_code ec;
      fs::create_directories(opts.outdir, ec);
      if (ec) {
        std::fprintf(stderr, "error: cannot create output directory %s: %s\n", opts.outdir.c_str(),
                     ec.message().c_str());
        return 1;
      }
    }
    for (size_t i = 0; i < items.size(); ++i) {
      const std::string name = out_name(items[i].path);
      targets[i] = opts.outdir.empty() ? fs::path(items[i].path).parent_path() / name
                                       : fs::path(opts.outdir) / name;
    }
    if (!check_targets(targets, opts)) return 1;
  }

  const std::string spv = vbr::shader_path("parse_subgroup.spv");
  vbr::BatchDecoder dec(ctx, tb.t, spv, opts.subgroup);

  decode_rounds(dec, items, opts.max_out);

  // Verdicts, oracle verification, output writing.
  int failures = 0;
  uint64_t total_in = 0, total_out = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    FileItem& it = items[i];
    const vbr::DecodeResult& r = it.out.result;
    total_in += it.in.size();
    total_out += it.out.bytes.size();
    if (r.status != VBR_DEC_OK) {
      ++failures;
      std::fprintf(stderr, "error: %s: %s (out %u of capacity %u, in_consumed %u, detail %u)\n",
                   it.path.c_str(), status_name(r.status), r.out_size, it.cap, r.in_consumed,
                   r.detail);
      continue;
    }
    if (opts.verify) {
      const auto o = vbr::oracle::decompress(it.in);
      if (!o || *o != it.out.bytes) {
        ++failures;
        std::fprintf(stderr, "error: %s: GPU output differs from the libbrotli oracle\n",
                     it.path.c_str());
        continue;
      }
    }
    if (opts.stats) {
      const double mbs = it.est_gpu_ms > 0 ? static_cast<double>(it.out.bytes.size()) /
                                                 (it.est_gpu_ms * 1e3)
                                           : 0.0;
      // With -c, stdout carries the decompressed bytes: diagnostics go to stderr.
      std::fprintf(opts.to_stdout ? stderr : stdout,
                   "  %-24s %10zu -> %10zu  %-6s  gpu %8.3f ms  %8.2f MB/s\n",
                   fs::path(it.path).filename().string().c_str(), it.in.size(), it.out.bytes.size(),
                   status_name(r.status), it.est_gpu_ms, mbs);
    }
    if (opts.to_stdout) {
      if (!it.out.bytes.empty()) {
        std::fwrite(it.out.bytes.data(), 1, it.out.bytes.size(), stdout);
      }
      std::fflush(stdout);
    } else {
      std::string err;
      if (!write_output_atomically(targets[i].string(), it.out.bytes.data(), it.out.bytes.size(),
                                   opts.force, &err)) {
        ++failures;
        std::fprintf(stderr, "error: cannot write %s: %s\n", targets[i].c_str(), err.c_str());
      }
    }
  }

  if (opts.stats) {
    std::fprintf(opts.to_stdout ? stderr : stdout, "  %zu file(s), %.2f MiB in -> %.2f MiB out\n",
                 items.size(), static_cast<double>(total_in) / 1048576.0,
                 static_cast<double>(total_out) / 1048576.0);
  }
  if (failures != 0) {
    std::fprintf(stderr, "error: %d of %zu file(s) failed\n", failures, items.size());
    return 1;
  }
  return 0;
}

// ---- compression -------------------------------------------------------------------------------------

int run_compress(vbr::Context& ctx, const Options& opts) {
  if (opts.files.empty()) {
    std::fprintf(stderr, "error: no input files\n");
    usage();
    return 2;
  }
  if (opts.to_stdout && opts.files.size() != 1) {
    std::fprintf(stderr, "error: -c writes to stdout and supports exactly one file\n");
    return 2;
  }
  if (opts.to_stdout && !opts.outdir.empty()) {
    std::fprintf(stderr, "error: -c and -o are mutually exclusive\n");
    return 2;
  }
  std::vector<fs::path> targets(opts.files.size());
  if (!opts.to_stdout) {
    if (!opts.outdir.empty()) {
      std::error_code ec;
      fs::create_directories(opts.outdir, ec);
      if (ec) {
        std::fprintf(stderr, "error: cannot create output directory %s: %s\n", opts.outdir.c_str(),
                     ec.message().c_str());
        return 1;
      }
    }
    for (size_t i = 0; i < opts.files.size(); ++i) {
      const std::string name = fs::path(opts.files[i]).filename().string() + ".br";
      targets[i] = opts.outdir.empty() ? fs::path(opts.files[i]).parent_path() / name
                                       : fs::path(opts.outdir) / name;
    }
    if (!check_targets(targets, opts)) return 1;
  }

  vbr::Compressor comp(ctx);
  vbr::Compressor::Options co;
  co.quality = opts.quality;
  co.lgwin = opts.lgwin;
  co.block_size = opts.block;
  co.self_contained = opts.self_contained;
  FILE* diag = opts.to_stdout ? stderr : stdout;
  std::fprintf(diag, "vbrotli: compressing %zu file(s) at quality %d (lgwin %u%s)\n",
               opts.files.size(), opts.quality, opts.lgwin,
               opts.self_contained ? ", self-contained" : "");

  int failures = 0;
  uint64_t total_in = 0, total_out = 0;
  double total_ms = 0.0;
  for (size_t i = 0; i < opts.files.size(); ++i) {
    const std::string& path = opts.files[i];
    std::vector<uint8_t> in;
    try {
      in = vbr::oracle::read_file(path);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "error: cannot read %s: %s\n", path.c_str(), e.what());
      ++failures;
      continue;
    }
    vbr::Compressor::Stats st;
    std::vector<uint8_t> br;
    try {
      br = comp.compress(in, co, &st);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "error: %s: %s\n", path.c_str(), e.what());
      ++failures;
      continue;
    }
    if (opts.verify) {
      const auto d = vbr::oracle::decompress(br);
      if (!d || *d != in) {
        std::fprintf(stderr, "error: %s: libbrotli does not decode the result back to the input\n",
                     path.c_str());
        ++failures;
        continue;
      }
    }
    total_in += in.size();
    total_out += br.size();
    total_ms += st.total_ms;
    if (opts.stats) {
      std::fprintf(diag, "  %-24s %10zu -> %10zu  %6.2f%%  %8.1f ms  %8.1f MB/s  blocks %u (%u raw)%s\n",
                   fs::path(path).filename().string().c_str(), in.size(), br.size(),
                   in.empty() ? 0.0 : 100.0 * double(br.size()) / double(in.size()), st.total_ms,
                   st.total_ms > 0 ? double(in.size()) / 1e3 / st.total_ms : 0.0, st.blocks,
                   st.uncompressed_blocks, opts.verify ? "  verified" : "");
    }
    if (opts.to_stdout) {
      if (!br.empty()) std::fwrite(br.data(), 1, br.size(), stdout);
      std::fflush(stdout);
    } else {
      std::string err;
      if (!write_output_atomically(targets[i].string(), br.data(), br.size(), opts.force, &err)) {
        ++failures;
        std::fprintf(stderr, "error: cannot write %s: %s\n", targets[i].c_str(), err.c_str());
      }
    }
  }
  if (opts.stats) {
    std::fprintf(diag, "  %zu file(s), %.2f MiB -> %.2f MiB, %.1f MB/s\n", opts.files.size(),
                 double(total_in) / 1048576.0, double(total_out) / 1048576.0,
                 total_ms > 0 ? double(total_in) / 1e3 / total_ms : 0.0);
  }
  if (failures != 0) {
    std::fprintf(stderr, "error: %d of %zu file(s) failed\n", failures, opts.files.size());
    return 1;
  }
  return 0;
}

// ---- hidden --selftest -------------------------------------------------------------------------------

// Compresses every regular file of DIR with libbrotli at a random quality into a temp dir,
// decodes the results through the GPU batch decoder and compares against the originals.
int run_selftest(vbr::Context& ctx, const Tables& tb, const std::string& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) {
    std::fprintf(stderr, "error: selftest directory not found: %s\n", dir.c_str());
    return 1;
  }
  std::vector<fs::path> srcs;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.is_regular_file()) srcs.push_back(e.path());
  }
  std::sort(srcs.begin(), srcs.end());
  if (srcs.empty()) {
    std::fprintf(stderr, "error: no files in %s\n", dir.c_str());
    return 1;
  }

  // Temp dir for the compressed files.
  std::string tmpl = (fs::temp_directory_path() / "vbrotli_selftest_XXXXXX").string();
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const char* tmp = ::mkdtemp(buf.data());
  if (tmp == nullptr) {
    std::fprintf(stderr, "error: cannot create a temp directory under %s\n",
                 fs::temp_directory_path().c_str());
    return 1;
  }
  const fs::path tmpdir = fs::path(tmp);
  struct Cleanup {
    fs::path p;
    ~Cleanup() { std::error_code e; fs::remove_all(p, e); }
  } cleanup{tmpdir};

  std::mt19937_64 rng(std::random_device{}());
  std::uniform_int_distribution<int> qd(0, 11);

  std::vector<FileItem> items;
  std::vector<std::vector<uint8_t>> originals;
  for (const fs::path& src : srcs) {
    FileItem it;
    it.path = src.string();
    it.in = vbr::oracle::read_file(src.string());
    vbr::oracle::EncodeParams p;
    p.quality = qd(rng);
    std::vector<uint8_t> comp = vbr::oracle::compress(it.in, p);
    if (comp.size() > UINT32_MAX) {
      std::fprintf(stderr, "error: selftest %s: compressed size exceeds 4 GiB\n",
                   src.filename().string().c_str());
      return 1;
    }
    originals.push_back(it.in);
    it.in = std::move(comp);
    const uint64_t r = static_cast<uint64_t>(64.0 * static_cast<double>(it.in.size()));
    it.cap = static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(r, 4096u), UINT32_MAX));
    items.push_back(std::move(it));
    std::printf("  compressed %s (q%d): %zu -> %zu bytes\n", src.filename().string().c_str(),
                p.quality, originals.back().size(), items.back().in.size());
  }

  const std::string spv = vbr::shader_path("parse_subgroup.spv");
  vbr::BatchDecoder dec(ctx, tb.t, spv, 0);
  decode_rounds(dec, items, 1ull << 32);

  int failures = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    const FileItem& it = items[i];
    const vbr::DecodeResult& r = it.out.result;
    const bool ok = r.status == VBR_DEC_OK && it.out.bytes == originals[i];
    if (!ok) {
      ++failures;
      std::fprintf(stderr, "error: selftest %s: %s (out %u, capacity %u)%s\n",
                   fs::path(it.path).filename().string().c_str(), status_name(r.status), r.out_size,
                   it.cap, r.status == VBR_DEC_OK ? ", output differs from the original" : "");
    }
  }
  std::printf("selftest: %zu file(s), %d failure(s)\n", items.size(), failures);
  return failures == 0 ? 0 : 1;
}

}  // namespace

// Context options of the CLI: no validation layer unless VBR_VALIDATION=1; an on-disk pipeline
// cache (VBR_PIPELINE_CACHE, default $XDG_CACHE_HOME/vbrotli/pipelines.bin).
static vbr::ContextOptions cli_context_options() {
  vbr::ContextOptions co;
  const char* val = std::getenv("VBR_VALIDATION");
  co.enable_validation = val != nullptr && std::strcmp(val, "1") == 0;
  if (const char* pc = std::getenv("VBR_PIPELINE_CACHE"); pc != nullptr) {
    if (std::strcmp(pc, "0") != 0) co.pipeline_cache_path = pc;  // "" also disables
  } else if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg != nullptr && *xdg == '/') {
    co.pipeline_cache_path = std::string(xdg) + "/vbrotli/pipelines.bin";
  } else if (const char* home = std::getenv("HOME"); home != nullptr && *home == '/') {
    co.pipeline_cache_path = std::string(home) + "/.cache/vbrotli/pipelines.bin";
  }
  return co;
}

int main(int argc, char** argv) {
  // Read the process umask once (and restore it) so output files get 0666 & ~umask.
  {
    const mode_t old = ::umask(0);
    ::umask(old);
    g_umask_value = old;
  }
  Options opts;
  std::vector<std::string> positional;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-d") {
      opts.mode = Mode::kDecompress;
    } else if (a == "-z") {
      opts.mode = Mode::kCompress;
    } else if (a == "-o" && i + 1 < argc) {
      opts.outdir = argv[++i];
    } else if (a == "-c") {
      opts.to_stdout = true;
    } else if (a == "-f") {
      opts.force = true;
    } else if (a == "--verify") {
      opts.verify = true;
    } else if (a == "--stats") {
      opts.stats = true;
    } else if (a == "--subgroup" && i + 1 < argc) {
      opts.subgroup = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--max-ratio" && i + 1 < argc) {
      opts.max_ratio = std::strtod(argv[++i], nullptr);
    } else if (a == "--max-out" && i + 1 < argc) {
      opts.max_out = std::strtoull(argv[++i], nullptr, 10);
    } else if (a == "-q" && i + 1 < argc) {
      opts.quality = std::atoi(argv[++i]);
    } else if (a == "-9" || a == "-10" || a == "-11") {
      opts.quality = std::atoi(a.c_str() + 1);
    } else if (a == "--lgwin" && i + 1 < argc) {
      opts.lgwin = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--block" && i + 1 < argc) {
      opts.block = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (a == "--self-contained") {
      opts.self_contained = true;
    } else if (a == "--selftest" && i + 1 < argc) {
      opts.mode = Mode::kSelftest;
      opts.selftest_dir = argv[++i];
    } else if (!a.empty() && a[0] == '-') {
      std::fprintf(stderr, "error: unknown argument: %s\n", a.c_str());
      usage();
      return 2;
    } else {
      positional.push_back(a);
    }
  }
  opts.files = std::move(positional);

  if (opts.mode == Mode::kCompress && (opts.quality < 9 || opts.quality > 11)) {
    std::fprintf(stderr, "error: -q %d: supported qualities are 9, 10 and 11\n", opts.quality);
    return 2;
  }

  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create(cli_context_options());
  } catch (const std::exception& e) {
    if (opts.mode == Mode::kSelftest) {
      std::printf("cli_selftest SKIPPED: no usable Vulkan device: %s\n", e.what());
      return 77;
    }
    std::fprintf(stderr, "error: no usable Vulkan device: %s\n", e.what());
    return 1;
  }

  int status = 1;
  try {
    Tables tb = make_tables(*ctx);
    if (opts.mode == Mode::kSelftest) {
      status = run_selftest(*ctx, tb, opts.selftest_dir);
    } else if (opts.mode == Mode::kCompress) {
      status = run_compress(*ctx, opts);
    } else {
      status = run_decompress(*ctx, tb, opts);
    }
    destroy_tables(*ctx, tb);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    status = 1;
  }

  const uint32_t verr = ctx->validation_error_count();
  // With -c, stdout carries the decompressed bytes: diagnostics go to stderr.
  std::fprintf(opts.to_stdout ? stderr : stdout, "validation errors: %u\n", verr);
  if (verr != 0) {
    std::fprintf(stderr, "error: %u validation error(s) reported\n", verr);
    status = 1;
  }
  if (status == 0 && opts.mode == Mode::kSelftest) std::printf("cli_selftest: PASS\n");
  return status;
}