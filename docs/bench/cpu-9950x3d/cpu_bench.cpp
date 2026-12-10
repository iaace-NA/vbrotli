// cpu_bench: libbrotli CPU baseline on the exact vbrotli pre-m7-baseline inputs (exported with a manifest).
// Per quality and corpus: 1-thread compress + decompress per file (decode verified byte-identical), then for each N
// in --threads a parallel compress run and a parallel decompress run over the corpus (streams handed out big-first
// via an atomic index, like tests/bench/bench_compress.cpp). json-batch = the listed match-v4/v5 subset: 1T numbers
// are sums of its members' per-file times, N-thread numbers are real parallel runs over exactly the subset.
// Outputs: <prefix>_files.tsv, <prefix>_summary.tsv, <prefix>_cpu_cache.txt (bench_compress --cpu-cache format,
// 1T keys sha256:q:lgwin[:text]). MB/s = 10^6 uncompressed bytes per second, wall clock.
// --corpora a,b,c: summary rows only for the listed corpora (json-batch members of the others still get their 1T pass).
#include <brotli/decode.h>
#include <brotli/encode.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct File {
  std::string corpus, name, sha, mode;
  std::vector<uint8_t> data;
  long long local_bytes[3] = {-1, -1, -1};
};
struct Rec {  // per (file, quality)
  size_t comp = 0;
  double c_ms = 0, d_ms = 0;
  std::vector<uint8_t> br;
};

std::vector<uint8_t> compress(const std::vector<uint8_t>& in, int q, int lgwin, BrotliEncoderMode mode) {
  size_t cap = BrotliEncoderMaxCompressedSize(in.size());
  if (cap == 0) cap = in.size() + (in.size() >> 2) + 1024;
  std::vector<uint8_t> out(cap);
  size_t sz = cap;
  if (!BrotliEncoderCompress(q, lgwin, mode, in.size(), in.data(), &sz, out.data()))
    throw std::runtime_error("BrotliEncoderCompress failed");
  out.resize(sz);
  return out;
}
bool decompress(const std::vector<uint8_t>& br, std::vector<uint8_t>& out) {
  size_t sz = out.size();
  return BrotliDecoderDecompress(br.size(), br.data(), &sz, out.data()) == BROTLI_DECODER_RESULT_SUCCESS &&
         sz == out.size();
}
std::vector<int> ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) v.push_back(std::stoi(t));
  return v;
}
// Parallel run over idx (big first); fn(i) does the work for item i. Returns wall ms.
template <class F>
double parallel(const std::vector<size_t>& idx, const std::vector<File>& files, int n, F fn) {
  std::vector<size_t> order = idx;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return files[a].data.size() > files[b].data.size(); });
  std::atomic<size_t> next{0};
  std::atomic<bool> err{false};
  const auto t0 = Clock::now();
  std::vector<std::thread> th;
  for (int k = 0; k < n; ++k)
    th.emplace_back([&] {
      for (size_t i; (i = next.fetch_add(1)) < order.size();) {
        try {
          fn(order[i]);
        } catch (...) {
          err = true;
        }
      }
    });
  for (auto& t : th) t.join();
  const double ms = ms_since(t0);
  if (err) throw std::runtime_error("parallel run failed");
  return ms;
}
// Same as parallel() but with N forked worker processes (separate address spaces: no shared mm / TLB shootdowns
// between workers). Items are handed out through an atomic counter in shared memory. Returns wall ms.
template <class F>
double parallel_procs(const std::vector<size_t>& idx, const std::vector<File>& files, int n, F fn) {
  std::vector<size_t> order = idx;
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return files[a].data.size() > files[b].data.size(); });
  auto* shared = static_cast<std::atomic<size_t>*>(
      mmap(nullptr, 2 * sizeof(std::atomic<size_t>), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  new (&shared[0]) std::atomic<size_t>(0);
  new (&shared[1]) std::atomic<size_t>(0);  // error count
  std::fflush(nullptr);
  const auto t0 = Clock::now();
  std::vector<pid_t> kids;
  for (int k = 0; k < n; ++k) {
    const pid_t pid = fork();
    if (pid == 0) {
      for (size_t i; (i = shared[0].fetch_add(1)) < order.size();) {
        try { fn(order[i]); } catch (...) { shared[1].fetch_add(1); }
      }
      _exit(0);
    }
    kids.push_back(pid);
  }
  for (pid_t p : kids) { int st = 0; waitpid(p, &st, 0); if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) shared[1].fetch_add(1); }
  const double ms = ms_since(t0);
  const size_t errs = shared[1].load();
  munmap(shared, 2 * sizeof(std::atomic<size_t>));
  if (errs) throw std::runtime_error("process-parallel run failed");
  return ms;
}
}  // namespace

int main(int argc, char** argv) {
  std::string manifest, data_dir, prefix = "cpu_bench", jb_list, corpora_only;
  std::vector<int> qs = {9, 10, 11}, threads = {8, 16, 32};
  int lgwin = 22;
  bool procs = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i], v = argv[i + 1];
    if (a == "--manifest") manifest = v;
    else if (a == "--data") data_dir = v;
    else if (a == "--out-prefix") prefix = v;
    else if (a == "--json-batch") jb_list = v;
    else if (a == "--corpora") corpora_only = "," + v + ",";
    else if (a == "--q") qs = ints(v);
    else if (a == "--threads") threads = ints(v);
    else if (a == "--lgwin") lgwin = std::stoi(v);
    else if (a == "--procs") procs = v == "1";
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  // ---- load
  std::vector<File> files;
  {
    std::ifstream m(manifest);
    std::string line;
    std::getline(m, line);  // header
    while (std::getline(m, line)) {
      std::vector<std::string> c;
      std::stringstream ss(line);
      std::string t;
      while (std::getline(ss, t, '\t')) c.push_back(t);
      if (c.size() < 9) continue;
      File f;
      f.corpus = c[0]; f.name = c[1]; f.sha = c[4]; f.mode = c[5];
      for (int k = 0; k < 3; ++k) f.local_bytes[k] = c[6 + k].empty() ? -1 : std::stoll(c[6 + k]);
      std::ifstream in(data_dir + "/" + c[2], std::ios::binary);
      f.data.assign(std::istreambuf_iterator<char>(in), {});
      if (f.data.size() != std::stoull(c[3])) { std::fprintf(stderr, "size mismatch %s\n", c[2].c_str()); return 1; }
      files.push_back(std::move(f));
    }
  }
  std::set<std::string> jb;
  if (!jb_list.empty()) {
    std::ifstream j(jb_list);
    for (std::string l; std::getline(j, l);) if (!l.empty()) jb.insert(l);
  }
  std::vector<std::string> corpora;
  std::map<std::string, std::vector<size_t>> by;
  for (size_t i = 0; i < files.size(); ++i) {
    if (!by.count(files[i].corpus)) corpora.push_back(files[i].corpus);
    by[files[i].corpus].push_back(i);
  }
  std::vector<size_t> jb_idx;
  for (size_t i = 0; i < files.size(); ++i)
    if ((files[i].corpus == "match-v4" || files[i].corpus == "match-v5") && jb.count(files[i].name)) jb_idx.push_back(i);
  std::fprintf(stderr, "loaded %zu files; json-batch %zu members (listed %zu)\n", files.size(), jb_idx.size(), jb.size());

  std::FILE* ff = std::fopen((prefix + "_files.tsv").c_str(), "w");
  std::FILE* fs = std::fopen((prefix + "_summary.tsv").c_str(), "w");
  std::fprintf(ff, "corpus\tname\tquality\tmode\tlgwin\tinput_bytes\tcomp_bytes\tcomp_ms_1t\tdecomp_ms_1t\tlocal_comp_bytes\tsize_match\tinput_sha256\n");
  std::fprintf(fs, "corpus\tquality\tmode\tthreads\tfiles\tinput_bytes\tcomp_bytes\tcomp_wall_ms\tcomp_MBps\tdecomp_wall_ms\tdecomp_MBps\tnote\n");
  std::vector<std::string> cache;
  long long size_mismatch = 0, verify_fail = 0;

  for (int q : qs) {
    std::vector<Rec> rec(files.size());
    auto mode_of = [&](size_t i) { return files[i].mode == "text" ? BROTLI_MODE_TEXT : BROTLI_MODE_GENERIC; };
    auto run_set = [&](const std::string& name, const std::vector<size_t>& idx, bool do_1t, bool summary = true) {
      uint64_t in_b = 0, c_b = 0;
      double c1 = 0, d1 = 0;
      for (size_t i : idx) {
        if (do_1t) {
          const File& f = files[i];
          auto t0 = Clock::now();
          rec[i].br = compress(f.data, q, lgwin, mode_of(i));
          rec[i].c_ms = ms_since(t0);
          rec[i].comp = rec[i].br.size();
          std::vector<uint8_t> out(f.data.size());
          t0 = Clock::now();
          const bool ok = decompress(rec[i].br, out);
          rec[i].d_ms = ms_since(t0);
          if (!ok || out != f.data) ++verify_fail;
          const long long lb = (q >= 9 && q <= 11) ? f.local_bytes[q - 9] : -1;
          const bool same = lb < 0 || (long long)rec[i].comp == lb;
          if (!same) ++size_mismatch;
          std::fprintf(ff, "%s\t%s\t%d\t%s\t%d\t%zu\t%zu\t%.4f\t%.4f\t%lld\t%s\t%s\n", f.corpus.c_str(), f.name.c_str(), q,
                       f.mode.c_str(), lgwin, f.data.size(), rec[i].comp, rec[i].c_ms, rec[i].d_ms, lb, same ? "yes" : "NO",
                       f.sha.c_str());
          char line[160];
          std::snprintf(line, sizeof line, "%s:%d:%d%s %zu %.4f", f.sha.c_str(), q, lgwin,
                        f.mode == "text" ? ":text" : "", rec[i].comp, rec[i].c_ms);
          cache.push_back(line);
        }
        in_b += files[i].data.size();
        c_b += rec[i].comp;
        c1 += rec[i].c_ms;
        d1 += rec[i].d_ms;
      }
      if (!summary) return;  // 1T only (json-batch members of a corpus left out by --corpora)
      const char* md = files[idx[0]].mode.c_str();
      auto row = [&](int n, double cms, double dms, const char* note) {
        std::fprintf(fs, "%s\t%d\t%s\t%d\t%zu\t%llu\t%llu\t%.3f\t%.3f\t%.3f\t%.3f\t%s\n", name.c_str(), q, md, n, idx.size(),
                     (unsigned long long)in_b, (unsigned long long)c_b, cms, in_b / (cms * 1e3), dms, in_b / (dms * 1e3), note);
        std::fflush(fs);
      };
      row(1, c1, d1, "sum of per-file 1T times");
      std::fprintf(stderr, "[q%d %s] %zu files %.1f MB: 1T comp %.2f MB/s, decomp %.1f MB/s\n", q, name.c_str(), idx.size(),
                   in_b / 1e6, in_b / (c1 * 1e3), in_b / (d1 * 1e3));
      auto cfn = [&](size_t i) { (void)compress(files[i].data, q, lgwin, mode_of(i)); };
      auto dfn = [&](size_t i) {
        std::vector<uint8_t> out(files[i].data.size());
        if (!decompress(rec[i].br, out)) throw std::runtime_error("decode");
      };
      for (int n : threads) {
        double cms = parallel(idx, files, n, cfn), dms = parallel(idx, files, n, dfn);
        row(n, cms, dms, "threads (one process, like bench_compress)");
        std::fprintf(stderr, "[q%d %s] %dT comp %.2f MB/s, decomp %.1f MB/s\n", q, name.c_str(), n, in_b / (cms * 1e3),
                     in_b / (dms * 1e3));
        if (!procs) continue;
        cms = parallel_procs(idx, files, n, cfn);
        dms = parallel_procs(idx, files, n, dfn);
        row(n, cms, dms, "processes (one per worker)");
        std::fprintf(stderr, "[q%d %s] %dP comp %.2f MB/s, decomp %.1f MB/s\n", q, name.c_str(), n, in_b / (cms * 1e3),
                     in_b / (dms * 1e3));
      }
    };
    for (const auto& c : corpora) {
      if (corpora_only.empty() || corpora_only.find("," + c + ",") != std::string::npos) { run_set(c, by[c], true); continue; }
      std::vector<size_t> sub;  // --corpora leaves c out: only its json-batch members, 1T, no summary rows
      for (size_t i : by[c]) if (jb.count(files[i].name)) sub.push_back(i);
      if (!sub.empty()) run_set(c, sub, true, false);
    }
    if (!jb_idx.empty()) run_set("json-batch", jb_idx, false);
    std::fflush(ff);
  }
  std::fclose(ff);
  std::fclose(fs);
  std::ofstream cf(prefix + "_cpu_cache.txt");
  cf << "# bench_compress libbrotli cache: key size ms (key = sha256:q:lgwin or mt:<sha256 of file hashes>:q:lgwin:threads)\n";
  for (const auto& l : cache) cf << l << "\n";
  std::fprintf(stderr, "done: compressed-size mismatches vs local %lld, decode verify failures %lld\n", size_mismatch, verify_fail);
  return (verify_fail == 0) ? 0 : 1;
}
