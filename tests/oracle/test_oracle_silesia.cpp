// Silesia corpus differential round-trip through the libbrotli oracle.
//
// CLI: test_oracle_silesia [--dir D] [--levels 0,1,5,9,10,11] [--lgwin N]
//                          [--threads N] [--quick]
//
// Exit code: 0 = all round-trips match, 1 = mismatch/failure, 77 = corpus
// not available (skipped).
#include "brotli_oracle.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef VBR_SILESIA_DIR
#define VBR_SILESIA_DIR ""
#endif

namespace fs = std::filesystem;

namespace {

struct Options {
  std::string dir;                        // --dir (highest priority)
  std::vector<int> levels = {0, 1, 5, 9, 10, 11};
  int lgwin = 24;
  unsigned threads = 0;  // 0 = std::thread::hardware_concurrency()
  bool quick = false;
};

bool parse_int(const std::string& s, int& out) {
  if (s.empty()) return false;
  char* end = nullptr;
  const long v = std::strtol(s.c_str(), &end, 10);
  if (end == nullptr || *end != '\0' || v < -1000000 || v > 1000000) return false;
  out = static_cast<int>(v);
  return true;
}

void usage(const char* prog) {
  std::fprintf(stderr,
               "usage: %s [--dir D] [--levels 0,1,5,9,10,11] [--lgwin N] "
               "[--threads N] [--quick]\n",
               prog);
}

bool parse_args(int argc, char** argv, Options& opt, std::string& err) {
  for (int i = 1; i < argc; ++i) {
    const std::string a(argv[i]);
    if (a == "--dir") {
      if (++i >= argc) { err = "--dir requires a value"; return false; }
      opt.dir = argv[i];
    } else if (a == "--levels") {
      if (++i >= argc) { err = "--levels requires a value"; return false; }
      std::vector<int> parsed;
      const std::string list(argv[i]);
      size_t start = 0;
      while (start <= list.size()) {
        const size_t comma = list.find(',', start);
        const std::string item =
            list.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) {
          int v = 0;
          if (!parse_int(item, v)) { err = "bad --levels entry: " + item; return false; }
          if (v < 0 || v > 11) { err = "--levels entry out of range 0..11: " + item; return false; }
          parsed.push_back(v);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
      }
      if (parsed.empty()) { err = "--levels list is empty"; return false; }
      opt.levels = parsed;
    } else if (a == "--lgwin") {
      if (++i >= argc) { err = "--lgwin requires a value"; return false; }
      int v = 0;
      if (!parse_int(argv[i], v) || v < 10 || v > 30) { err = "--lgwin out of range 10..30"; return false; }
      opt.lgwin = v;
    } else if (a == "--threads") {
      if (++i >= argc) { err = "--threads requires a value"; return false; }
      int v = 0;
      if (!parse_int(argv[i], v) || v < 1) { err = "--threads must be >= 1"; return false; }
      opt.threads = static_cast<unsigned>(v);
    } else if (a == "--quick") {
      opt.quick = true;
    } else {
      err = "unknown argument: " + a;
      return false;
    }
  }
  if (opt.quick) opt.levels = {1, 9};
  return true;
}

// --dir overrides the VBR_SILESIA_DIR env var, which overrides the
// compile-time default.
std::string resolve_dir(const Options& opt) {
  if (!opt.dir.empty()) return opt.dir;
  const char* env = std::getenv("VBR_SILESIA_DIR");
  if (env != nullptr && *env != '\0') return env;
  return VBR_SILESIA_DIR;
}

struct Job {
  fs::path path;
  std::string name;
  int level = 0;
  size_t orig_size = 0;
  // Filled in by the worker (single writer per job).
  size_t comp_size = 0;
  double compress_sec = 0.0;
  double decompress_sec = 0.0;
  bool ok = false;
  std::string error;
};

void run_job(Job& job, int lgwin) {
  using clock = std::chrono::steady_clock;
  try {
    const std::vector<uint8_t> data = vbr::oracle::read_file(job.path.string());
    if (data.size() != job.orig_size) {
      job.error = "file size changed during the run";
      return;
    }
    const auto t0 = clock::now();
    const std::vector<uint8_t> comp = vbr::oracle::compress(data, {job.level, lgwin, 0, false});
    const auto t1 = clock::now();
    const auto dec = vbr::oracle::decompress(comp);
    const auto t2 = clock::now();
    job.compress_sec = std::chrono::duration<double>(t1 - t0).count();
    job.decompress_sec = std::chrono::duration<double>(t2 - t1).count();
    if (!dec || *dec != data) {
      job.error = dec ? "content mismatch" : "decompress failed";
      return;
    }
    job.comp_size = comp.size();
    job.ok = true;
  } catch (const std::exception& e) {
    job.error = e.what();
  }
}

// Minimal thread pool: all tasks are submitted up front, the destructor joins.
class ThreadPool {
 public:
  explicit ThreadPool(size_t n) {
    if (n == 0) n = 1;
    workers_.reserve(n);
    for (size_t i = 0; i < n; ++i) workers_.emplace_back([this] { worker_loop(); });
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  ~ThreadPool() {
    {
      std::unique_lock<std::mutex> lock(mtx_);
      stop_ = true;
    }
    cv_.notify_all();
    for (std::thread& w : workers_) w.join();
  }
  void submit(std::function<void()> fn) {
    {
      std::unique_lock<std::mutex> lock(mtx_);
      tasks_.push_back(std::move(fn));
    }
    cv_.notify_one();
  }

 private:
  void worker_loop() {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
        if (stop_ && tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task();
    }
  }
  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> tasks_;
  std::mutex mtx_;
  std::condition_variable cv_;
  bool stop_ = false;
};

std::mutex g_log_mtx;
std::atomic<size_t> g_done{0};

void report_progress(size_t total_jobs, const Job& job) {
  const size_t n = g_done.fetch_add(1) + 1;
  std::lock_guard<std::mutex> lock(g_log_mtx);
  std::fprintf(stderr, "[%3zu/%3zu] %-16s level=%2d %s\n", n, total_jobs, job.name.c_str(),
               job.level, job.ok ? "ok" : (job.error.empty() ? "FAIL" : job.error.c_str()));
}

double mb_per_sec(size_t bytes, double sec) {
  return sec > 0.0 ? static_cast<double>(bytes) / sec / 1e6 : 0.0;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  std::string err;
  if (!parse_args(argc, argv, opt, err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    usage(argv[0]);
    return 1;
  }

  const std::string dir = resolve_dir(opt);
  if (dir.empty()) {
    std::fprintf(stderr, "SKIP: no silesia directory configured "
                         "(VBR_SILESIA_DIR unset and no compiled-in default)\n");
    return 77;
  }

  std::error_code ec;
  if (!fs::is_directory(dir, ec) || ec) {
    std::fprintf(stderr, "SKIP: silesia corpus directory not found: %s\n", dir.c_str());
    return 77;
  }

  std::vector<fs::path> files;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (ec) break;
    if (entry.is_regular_file()) files.push_back(entry.path());
  }
  if (files.empty()) {
    std::fprintf(stderr, "SKIP: no regular files in silesia directory: %s\n", dir.c_str());
    return 77;
  }
  std::sort(files.begin(), files.end(),
            [](const fs::path& a, const fs::path& b) { return a.string() < b.string(); });

  std::vector<Job> jobs;
  jobs.reserve(files.size() * opt.levels.size());
  for (const fs::path& f : files) {
    std::error_code fec;
    const uintmax_t sz = fs::file_size(f, fec);
    size_t orig_size = fec ? 0 : static_cast<size_t>(sz);
    for (int level : opt.levels) {
      Job j;
      j.path = f;
      j.name = f.filename().string();
      j.level = level;
      j.orig_size = orig_size;
      jobs.push_back(std::move(j));
    }
  }

  // Schedule the long pole first: biggest file, then highest level.
  std::stable_sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) {
    if (a.orig_size != b.orig_size) return a.orig_size > b.orig_size;
    return a.level > b.level;
  });

  unsigned hw = std::thread::hardware_concurrency();
  size_t nthreads = opt.threads != 0 ? opt.threads : (hw != 0 ? hw : 1u);
  nthreads = std::min(nthreads, jobs.size());

  std::printf("silesia oracle: dir=%s files=%zu levels=%zu lgwin=%d threads=%zu\n",
              dir.c_str(), files.size(), opt.levels.size(), opt.lgwin, nthreads);

  g_done.store(0);
  {
    ThreadPool pool(nthreads);
    for (size_t i = 0; i < jobs.size(); ++i) {
      pool.submit([&jobs, i, &opt, n = jobs.size()]() {
        run_job(jobs[i], opt.lgwin);
        report_progress(n, jobs[i]);
      });
    }
  }  // pool destructor joins all workers

  // Results table, sorted by file then level.
  std::vector<const Job*> sorted;
  sorted.reserve(jobs.size());
  for (const Job& j : jobs) sorted.push_back(&j);
  std::sort(sorted.begin(), sorted.end(), [](const Job* a, const Job* b) {
    if (a->name != b->name) return a->name < b->name;
    return a->level < b->level;
  });

  std::printf("\n%-16s %5s %12s %12s %8s %10s %10s\n", "file", "level", "original",
              "compressed", "ratio%", "comp MB/s", "dec MB/s");
  for (const Job* j : sorted) {
    const double ratio = j->orig_size != 0 ? 100.0 * static_cast<double>(j->comp_size) /
                                                     static_cast<double>(j->orig_size)
                                           : 0.0;
    const char* suffix = j->ok ? ""
                               : (j->error.empty() ? "  FAIL" : ("  FAIL: " + j->error).c_str());
    std::printf("%-16s %5d %12zu %12zu %8.2f %10.2f %10.2f%s\n", j->name.c_str(), j->level,
                j->orig_size, j->comp_size, ratio, mb_per_sec(j->orig_size, j->compress_sec),
                mb_per_sec(j->orig_size, j->decompress_sec), suffix);
  }

  // Per-level totals over all files. Per-thread MB/s = total original bytes /
  // sum of job seconds.
  std::printf("\n== per-level totals ==\n");
  for (int level : opt.levels) {
    size_t sum_orig = 0;
    size_t sum_comp = 0;
    size_t nfiles = 0;
    double sum_csec = 0.0;
    double sum_dsec = 0.0;
    for (const Job& j : jobs) {
      if (j.level != level) continue;
      ++nfiles;
      sum_orig += j.orig_size;
      sum_comp += j.comp_size;
      sum_csec += j.compress_sec;
      sum_dsec += j.decompress_sec;
    }
    const double ratio = sum_orig != 0 ? 100.0 * static_cast<double>(sum_comp) /
                                                   static_cast<double>(sum_orig)
                                       : 0.0;
    std::printf("level %2d: files=%3zu orig=%zu comp=%zu ratio=%.2f%% "
                "MB/s=%.2f (compress secs=%.2f decompress secs=%.2f)\n",
                level, nfiles, sum_orig, sum_comp, ratio, mb_per_sec(sum_orig, sum_csec),
                sum_csec, sum_dsec);
  }

  int failures = 0;
  for (const Job& j : jobs) {
    if (!j.ok) {
      std::printf("MISMATCH %s %d\n", j.name.c_str(), j.level);
      ++failures;
    }
  }
  if (failures != 0) {
    std::printf("FAIL: %d/%zu jobs failed\n", failures, jobs.size());
    return 1;
  }
  std::printf("PASS: %zu/%zu jobs round-tripped\n", jobs.size(), jobs.size());
  return 0;
}
