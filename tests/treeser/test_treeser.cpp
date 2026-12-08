// GPU test for tree_serialize.comp (RFC 7932 §3.4/§3.5 prefix-code serializer).
//
//  1. CPU self-check: libbrotli's bits for every case parse back (independent reader) to the same
//     code lengths.
//  2. GPU, one job per case (capacity VBR_TREESER_MAX_ENTRIES): entries packed LSB-first are
//     byte-identical to libbrotli (BrotliStoreHuffmanTree / simple-code path) for the same lengths,
//     num_bits matches, flags match, the GPU bits decode back to the same lengths. Plus overflow
//     jobs (nothing written, required size reported) and invalid jobs (ERROR).
//  3. Tight packing (out_capacity = exact entry count, back to back) + BitPackerGpu over the whole
//     entry array == libbrotli writing all codes into one stream.
//  4. Chain: huffman_build.comp depths buffer consumed in place by the serializer == libbrotli on
//     the same depths.
//  5. Throughput benchmark (GPU timestamps).
//
// Usage: test_treeser [--count N] [--seed S] [--bench N] [--chain N]   Exit 77 = no Vulkan device.

#include "entropy_gpu.h"
#include "treeser_gpu.h"
#include "treeser_ref.h"
#include "vbr_entropy_abi.h"
#include "vbr_treeser_abi.h"
#include "vk_context.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using treeser::BitWriter;
using treeser::TreeCase;
using vbr::BitpackEntry;
using vbr::TreeSerJob;
using vbr::TreeSerResult;

uint32_t used_symbols(const std::vector<uint8_t>& l) {
  uint32_t n = 0;
  for (uint8_t d : l) n += d != 0;
  return n;
}

int g_failures = 0;
void fail(const std::string& msg) {
  if (g_failures < 20) std::printf("FAIL: %s\n", msg.c_str());
  ++g_failures;
}

std::string describe(const TreeCase& c, size_t i) {
  return "case " + std::to_string(i) + " (" + c.kind + ", A=" + std::to_string(c.lengths.size()) +
         ", used=" + std::to_string(used_symbols(c.lengths)) + ")";
}

// Device buffers for one serializer run.
struct Run {
  vbr::Context& ctx;
  vbr::Buffer lengths, jobs, entries, results;
  std::vector<TreeSerJob> jobv;
  std::vector<BitpackEntry> entries_out;
  std::vector<TreeSerResult> results_out;
  uint64_t entry_count = 0;
  explicit Run(vbr::Context& c) : ctx(c) {}
  ~Run() {
    ctx.destroy_buffer(lengths);
    ctx.destroy_buffer(jobs);
    ctx.destroy_buffer(entries);
    ctx.destroy_buffer(results);
  }
  void setup(const std::vector<uint8_t>& lens, std::vector<TreeSerJob> jv, uint64_t num_entries) {
    jobv = std::move(jv);
    entry_count = num_entries;
    lengths = ctx.create_device_buffer(std::max<size_t>(4, (lens.size() + 3) & ~size_t(3)));
    jobs = ctx.create_device_buffer(std::max<size_t>(1, jobv.size()) * sizeof(TreeSerJob));
    entries = ctx.create_device_buffer(std::max<uint64_t>(1, num_entries) * sizeof(BitpackEntry));
    results = ctx.create_device_buffer(std::max<size_t>(1, jobv.size()) * sizeof(TreeSerResult));
    if (!lens.empty()) ctx.upload(lengths, lens.data(), lens.size());
    ctx.upload(jobs, jobv.data(), jobv.size() * sizeof(TreeSerJob));
    ctx.fill_zero(entries);  // untouched slots stay {0, 0}: the bit packer writes nothing for them
    ctx.fill_zero(results);
  }
  vbr::TreeSerializerGpu::Args args(VkDeviceAddress lengths_addr = 0) const {
    vbr::TreeSerializerGpu::Args a;
    a.lengths = lengths_addr ? lengths_addr : lengths.address;
    a.jobs = jobs.address;
    a.entries = entries.address;
    a.results = results.address;
    a.num_jobs = uint32_t(jobv.size());
    return a;
  }
  void download() {
    entries_out.resize(size_t(entry_count));
    results_out.resize(jobv.size());
    ctx.download(entries, entries_out.data(), entries_out.size() * sizeof(BitpackEntry));
    ctx.download(results, results_out.data(), results_out.size() * sizeof(TreeSerResult));
  }
};

// Checks one GPU-serialized code against libbrotli and the reader.
bool check_code(const std::vector<uint8_t>& lengths, uint32_t abits, uint32_t single,
                const BitpackEntry* e, const TreeSerResult& r, const std::string& what) {
  BitWriter oracle;
  treeser::libbrotli_store_tree(lengths, abits, single, &oracle);
  const uint32_t want_flags = used_symbols(lengths) >= 5 ? VBR_TREESER_FLAG_COMPLEX : 0u;
  if (r.flags != want_flags) {
    fail(what + ": flags " + std::to_string(r.flags) + " want " + std::to_string(want_flags));
    return false;
  }
  if (r.num_entries > VBR_TREESER_MAX_ENTRIES(uint32_t(lengths.size()))) {
    fail(what + ": num_entries above VBR_TREESER_MAX_ENTRIES");
    return false;
  }
  BitWriter gpu;
  treeser::pack_entries(e, r.num_entries, &gpu);
  if (r.num_bits != oracle.bit_pos || gpu.bit_pos != oracle.bit_pos) {
    fail(what + ": bits gpu " + std::to_string(gpu.bit_pos) + " (num_bits " +
         std::to_string(r.num_bits) + ") libbrotli " + std::to_string(oracle.bit_pos));
    return false;
  }
  if (gpu.bytes != oracle.bytes) {
    size_t k = 0;
    while (k < gpu.bytes.size() && gpu.bytes[k] == oracle.bytes[k]) ++k;
    fail(what + ": bytes differ from libbrotli at byte " + std::to_string(k));
    return false;
  }
  treeser::ParsedCode parsed;
  std::string err;
  if (!treeser::read_prefix_code(gpu.bytes, 0, gpu.bit_pos, uint32_t(lengths.size()), abits,
                                 &parsed, &err) ||
      !treeser::parsed_matches(lengths, single, parsed, &err)) {
    fail(what + ": decode check: " + err);
    return false;
  }
  if (parsed.bits_consumed != gpu.bit_pos) {
    fail(what + ": reader consumed " + std::to_string(parsed.bits_consumed) + " of " +
         std::to_string(gpu.bit_pos) + " bits");
    return false;
  }
  return true;
}

// ---- 1. CPU self-check ----------------------------------------------------------------------------
void cpu_self_check(const std::vector<TreeCase>& cases) {
  size_t ok = 0, complex = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    const TreeCase& c = cases[i];
    BitWriter w;
    treeser::libbrotli_store_tree(c.lengths, c.alphabet_bits, c.single_symbol, &w);
    treeser::ParsedCode p;
    std::string err;
    if (!treeser::read_prefix_code(w.bytes, 0, w.bit_pos, uint32_t(c.lengths.size()),
                                   c.alphabet_bits, &p, &err) ||
        !treeser::parsed_matches(c.lengths, c.single_symbol, p, &err) ||
        p.bits_consumed != w.bit_pos) {
      fail(describe(c, i) + ": libbrotli bits do not read back: " + err);
      continue;
    }
    ++ok;
    complex += !p.simple;
  }
  std::printf("cpu self-check: %zu/%zu libbrotli serializations read back to the same lengths "
              "(%zu complex, %zu simple)\n", ok, cases.size(), complex, cases.size() - complex);
}

// ---- 2. one job per case + overflow / error jobs ---------------------------------------------------
void gpu_cases(vbr::Context& ctx, vbr::TreeSerializerGpu& ser, const std::vector<TreeCase>& cases,
               std::vector<uint32_t>* entry_counts) {
  std::vector<uint8_t> lens;
  std::vector<TreeSerJob> jobs;
  uint64_t out = 0;
  auto add_job = [&](const std::vector<uint8_t>& l, uint32_t a, uint32_t abits, uint32_t single,
                     uint32_t cap) {
    TreeSerJob j{};
    j.lengths_offset = uint32_t(lens.size());
    j.alphabet_size = a;
    j.alphabet_bits = abits;
    j.single_symbol = single;
    j.out_offset = uint32_t(out);
    j.out_capacity = cap;
    lens.insert(lens.end(), l.begin(), l.end());
    jobs.push_back(j);
    out += cap;
  };
  for (const TreeCase& c : cases) {
    const uint32_t a = uint32_t(c.lengths.size());
    add_job(c.lengths, a, c.alphabet_bits, c.single_symbol, VBR_TREESER_MAX_ENTRIES(a));
  }
  // Overflow jobs: a complex code with room for 5 entries, a 4-symbol simple code with room for 6.
  size_t cx = 0, s4 = 0;
  while (cx < cases.size() && used_symbols(cases[cx].lengths) < 5) ++cx;
  while (s4 < cases.size() && used_symbols(cases[s4].lengths) != 4) ++s4;
  if (cx == cases.size() || s4 == cases.size()) {
    fail("test suite lacks a complex or a 4-symbol case");
    return;
  }
  const size_t first_special = jobs.size();
  add_job(cases[cx].lengths, uint32_t(cases[cx].lengths.size()), cases[cx].alphabet_bits, 0, 5);
  add_job(cases[s4].lengths, uint32_t(cases[s4].lengths.size()), cases[s4].alphabet_bits, 0, 6);
  // Invalid jobs: a length of 16, A = 0, A = 705, alphabet_bits = 16, no used symbol and
  // single_symbol == A.
  std::vector<uint8_t> bad(256, 8);
  bad[100] = 16;
  add_job(bad, 256, 8, 0, 300);
  add_job({}, 0, 8, 0, 300);
  add_job(std::vector<uint8_t>(705, 9), 705, 10, 0, 800);
  add_job(std::vector<uint8_t>(256, 8), 256, 16, 0, 300);
  add_job(std::vector<uint8_t>(64, 0), 64, 6, 64, 300);

  Run run(ctx);
  run.setup(lens, jobs, out);
  ser.run(run.args());
  run.download();

  size_t ok = 0, complex = 0;
  entry_counts->assign(cases.size(), 0);
  uint64_t total_entries = 0, total_bits = 0;
  for (size_t i = 0; i < cases.size(); ++i) {
    const TreeSerJob& j = run.jobv[i];
    const TreeSerResult& r = run.results_out[i];
    (*entry_counts)[i] = r.num_entries;
    if (check_code(cases[i].lengths, cases[i].alphabet_bits, cases[i].single_symbol,
                   &run.entries_out[j.out_offset], r, describe(cases[i], i))) {
      ++ok;
      complex += (r.flags & VBR_TREESER_FLAG_COMPLEX) != 0;
      total_entries += r.num_entries;
      total_bits += r.num_bits;
    }
  }
  std::printf("gpu vs libbrotli: %zu/%zu codes bit-identical and decode back (%zu complex, "
              "%zu simple; %llu entries, %llu bits)\n",
              ok, cases.size(), complex, ok - complex, (unsigned long long)total_entries,
              (unsigned long long)total_bits);

  // Specials.
  auto region_zero = [&](size_t ji) {
    const TreeSerJob& j = run.jobv[ji];
    for (uint32_t k = 0; k < j.out_capacity; ++k) {
      const BitpackEntry& e = run.entries_out[j.out_offset + k];
      if (e.bits != 0 || e.nbits != 0) return false;
    }
    return true;
  };
  const TreeSerResult& o1 = run.results_out[first_special];
  const TreeSerResult& o2 = run.results_out[first_special + 1];
  const TreeSerResult& ref1 = run.results_out[cx];
  const TreeSerResult& ref2 = run.results_out[s4];
  const bool ov_ok = o1.flags == (VBR_TREESER_FLAG_COMPLEX | VBR_TREESER_FLAG_OVERFLOW) &&
                     o1.num_entries == ref1.num_entries && o1.num_bits == ref1.num_bits &&
                     region_zero(first_special) && o2.flags == VBR_TREESER_FLAG_OVERFLOW &&
                     o2.num_entries == 7 && o2.num_bits == ref2.num_bits &&
                     region_zero(first_special + 1);
  if (!ov_ok) fail("overflow jobs: wrong result or entries written");
  bool err_ok = true;
  for (size_t k = first_special + 2; k < run.jobv.size(); ++k) {
    const TreeSerResult& r = run.results_out[k];
    if (r.flags != VBR_TREESER_FLAG_ERROR || r.num_entries != 0 || r.num_bits != 0 || !region_zero(k))
      err_ok = false;
  }
  if (!err_ok) fail("invalid jobs: expected ERROR and no entries");
  std::printf("overflow jobs (2): %s; invalid jobs (%zu): %s\n", ov_ok ? "ok" : "FAILED",
              run.jobv.size() - first_special - 2, err_ok ? "ok" : "FAILED");
}

// ---- 3. tight packing + BitPackerGpu --------------------------------------------------------------
void gpu_tight_bitpack(vbr::Context& ctx, vbr::TreeSerializerGpu& ser, vbr::BitPackerGpu& packer,
                       const std::vector<TreeCase>& cases, const std::vector<uint32_t>& counts) {
  std::vector<uint8_t> lens;
  std::vector<TreeSerJob> jobs;
  uint64_t out = 0;
  BitWriter oracle;
  // Start at a non-zero bit offset, as inside a meta-block header.
  const uint64_t initial_bits = 13;
  oracle.put(13, 0x1ABC);
  for (size_t i = 0; i < cases.size(); ++i) {
    const TreeCase& c = cases[i];
    TreeSerJob j{};
    j.lengths_offset = uint32_t(lens.size());
    j.alphabet_size = uint32_t(c.lengths.size());
    j.alphabet_bits = c.alphabet_bits;
    j.single_symbol = c.single_symbol;
    j.out_offset = uint32_t(out);
    j.out_capacity = counts[i];  // exact
    lens.insert(lens.end(), c.lengths.begin(), c.lengths.end());
    jobs.push_back(j);
    out += counts[i];
    treeser::libbrotli_store_tree(c.lengths, c.alphabet_bits, c.single_symbol, &oracle);
  }
  Run run(ctx);
  run.setup(lens, jobs, out);
  const uint64_t words = vbr::BitPackerGpu::words_for_bits(oracle.bit_pos) + 2;
  vbr::Buffer scratch = ctx.create_device_buffer(vbr::BitPackerGpu::scratch_bytes(uint32_t(out)));
  vbr::Buffer packed = ctx.create_device_buffer(words * 4);
  vbr::Buffer status = ctx.create_device_buffer(sizeof(vbr::BitpackStatus));
  std::vector<uint32_t> init(words, 0);
  init[0] = 0x1ABC;  // the 13 bits already in the stream
  ctx.upload(packed, init.data(), words * 4);
  vbr::BitPackerGpu::Args pa;
  pa.entries = run.entries.address;
  pa.num_entries = uint32_t(out);
  pa.scratch = scratch.address;
  pa.out = packed.address;
  pa.out_capacity_words = words;
  pa.initial_bit_offset = initial_bits;
  pa.status = status.address;
  ctx.submit_and_wait([&](VkCommandBuffer cmd) {
    ser.record(cmd, run.args());
    vbr::Context::cmd_barrier(cmd);
    packer.record(cmd, pa);
    vbr::Context::cmd_barrier(cmd);
  });
  run.download();
  std::vector<uint32_t> got(words);
  vbr::BitpackStatus st{};
  ctx.download(packed, got.data(), words * 4);
  ctx.download(status, &st, sizeof(st));
  ctx.destroy_buffer(scratch);
  ctx.destroy_buffer(packed);
  ctx.destroy_buffer(status);

  bool flags_ok = true;
  for (size_t i = 0; i < cases.size(); ++i)
    if (run.results_out[i].flags & (VBR_TREESER_FLAG_OVERFLOW | VBR_TREESER_FLAG_ERROR) ||
        run.results_out[i].num_entries != counts[i])
      flags_ok = false;
  std::vector<uint8_t> got_bytes(size_t((oracle.bit_pos + 7) / 8));
  std::memcpy(got_bytes.data(), got.data(), got_bytes.size());
  const bool ok = flags_ok && st.overflow == 0 && st.total_bits == oracle.bit_pos &&
                  got_bytes == oracle.bytes;
  if (!ok) fail("tight packing + BitPackerGpu != libbrotli stream");
  std::printf("tight entries (%llu) + BitPackerGpu: %llu bits, %s libbrotli writing all %zu codes "
              "into one stream\n", (unsigned long long)out, (unsigned long long)st.total_bits,
              ok ? "identical to" : "DIFFERENT from", cases.size());
}

// ---- 4. huffman_build.comp -> serializer chain ----------------------------------------------------
void gpu_chain(vbr::Context& ctx, vbr::TreeSerializerGpu& ser, uint32_t n, uint64_t seed) {
  std::mt19937_64 rng(seed ^ 0x5eed);
  const uint32_t kSizes[] = {256, 704, 64, 26, 258, 18};
  std::vector<uint32_t> counts;
  std::vector<vbr::HuffmanJob> hjobs;
  std::vector<TreeSerJob> tjobs;
  uint64_t out = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t a = kSizes[rng() % std::size(kSizes)];
    const uint32_t kind = i % 8;
    const uint32_t used = kind == 0 ? 0 : kind == 1 ? 1 : kind == 2 ? 2 + uint32_t(rng() % 3)
                                                                      : a;
    vbr::HuffmanJob hj{uint32_t(counts.size()), a, 15, uint32_t(counts.size())};
    std::vector<uint32_t> c(a, 0);
    if (used == a) {
      const double s = double(rng() % 300) / 100.0;
      for (uint32_t k = 0; k < a; ++k)
        c[k] = (rng() % 3 == 0) ? 0 : 1 + uint32_t(5e5 / std::pow(double(k + 1), s));
    } else {
      for (uint32_t k = 0; k < used; ++k) c[rng() % a] = 1 + uint32_t(rng() % 1000);
    }
    counts.insert(counts.end(), c.begin(), c.end());
    hjobs.push_back(hj);
    TreeSerJob tj{};
    tj.lengths_offset = hj.out_offset;  // the depths buffer is indexed like the counts
    tj.alphabet_size = a;
    tj.alphabet_bits = vbr::treeser_alphabet_bits(a);
    tj.out_offset = uint32_t(out);
    tj.out_capacity = VBR_TREESER_MAX_ENTRIES(a);
    tjobs.push_back(tj);
    out += tj.out_capacity;
  }
  const size_t ns = counts.size();
  vbr::Buffer cbuf = ctx.create_device_buffer(ns * 4);
  vbr::Buffer hjbuf = ctx.create_device_buffer(hjobs.size() * sizeof(vbr::HuffmanJob));
  vbr::Buffer depths = ctx.create_device_buffer((ns + 3) & ~size_t(3));
  vbr::Buffer codes = ctx.create_device_buffer((ns * 2 + 3) & ~size_t(3));
  vbr::Buffer hres = ctx.create_device_buffer(hjobs.size() * sizeof(vbr::HuffmanResult));
  ctx.upload(cbuf, counts.data(), ns * 4);
  ctx.upload(hjbuf, hjobs.data(), hjobs.size() * sizeof(vbr::HuffmanJob));
  vbr::HuffmanBuilderGpu builder(ctx);
  vbr::HuffmanBuilderGpu::Args ha;
  ha.counts = cbuf.address;
  ha.jobs = hjbuf.address;
  ha.depths = depths.address;
  ha.codes = codes.address;
  ha.results = hres.address;
  ha.num_jobs = uint32_t(hjobs.size());
  builder.run(ha);
  std::vector<vbr::HuffmanResult> hr(hjobs.size());
  ctx.download(hres, hr.data(), hr.size() * sizeof(vbr::HuffmanResult));
  for (size_t i = 0; i < tjobs.size(); ++i) tjobs[i].single_symbol = hr[i].single_symbol;

  Run run(ctx);
  run.setup({}, tjobs, out);
  ser.run(run.args(depths.address));  // lengths = huffman_build's depths buffer, in place
  run.download();
  std::vector<uint8_t> dl(ns);
  ctx.download(depths, dl.data(), ns);
  size_t ok = 0;
  std::map<std::string, size_t> kinds;
  for (size_t i = 0; i < tjobs.size(); ++i) {
    const TreeSerJob& j = tjobs[i];
    std::vector<uint8_t> l(dl.begin() + j.lengths_offset, dl.begin() + j.lengths_offset + j.alphabet_size);
    if (hr[i].flags & VBR_HUFF_FLAG_ERROR) {
      fail("chain: huffman_build error");
      continue;
    }
    if (check_code(l, j.alphabet_bits, j.single_symbol, &run.entries_out[j.out_offset],
                   run.results_out[i], "chain job " + std::to_string(i))) {
      ++ok;
      const uint32_t u = used_symbols(l);
      ++kinds[u == 0 ? "single(depth 0)" : u <= 4 ? "simple" : "complex"];
    }
  }
  for (vbr::Buffer* b : {&cbuf, &hjbuf, &depths, &codes, &hres}) ctx.destroy_buffer(*b);
  std::printf("chain huffman_build -> tree_serialize: %zu/%zu codes == libbrotli on the GPU depths (",
              ok, tjobs.size());
  for (auto& [k, v] : kinds) std::printf("%s %zu; ", k.c_str(), v);
  std::printf(")\n");
}

// ---- 5. benchmark -----------------------------------------------------------------------------------
void bench(vbr::Context& ctx, vbr::TreeSerializerGpu& ser, uint32_t n, uint64_t seed) {
  std::mt19937_64 rng(seed ^ 0xbe4c);
  std::vector<uint8_t> lens;
  std::vector<TreeSerJob> jobs;
  uint64_t out = 0;
  std::vector<std::vector<uint8_t>> pool;
  for (uint32_t a : {256u, 704u, 64u}) {
    for (int k = 0; k < 8; ++k) {
      std::vector<uint32_t> c(a);
      const double s = 0.3 + 0.3 * k;
      for (uint32_t i = 0; i < a; ++i) c[i] = (rng() % 4 == 0) ? 0 : 1 + uint32_t(1e5 / std::pow(i + 1.0, s));
      pool.push_back(treeser::libbrotli_depths(c));
    }
  }
  for (uint32_t i = 0; i < n; ++i) {
    const auto& l = pool[rng() % pool.size()];
    TreeSerJob j{};
    j.lengths_offset = uint32_t(lens.size());
    j.alphabet_size = uint32_t(l.size());
    j.alphabet_bits = vbr::treeser_alphabet_bits(j.alphabet_size);
    j.out_offset = uint32_t(out);
    j.out_capacity = VBR_TREESER_MAX_ENTRIES(j.alphabet_size);
    lens.insert(lens.end(), l.begin(), l.end());
    jobs.push_back(j);
    out += j.out_capacity;
  }
  Run run(ctx);
  run.setup(lens, jobs, out);
  VkQueryPoolCreateInfo qi{};
  qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = 2;
  VkQueryPool qp = VK_NULL_HANDLE;
  if (vkCreateQueryPool(ctx.device(), &qi, nullptr, &qp) != VK_SUCCESS) {
    std::printf("bench: no timestamp query pool, skipped\n");
    return;
  }
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
  double best_ms = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    ctx.submit_and_wait([&](VkCommandBuffer cmd) {
      vkCmdResetQueryPool(cmd, qp, 0, 2);
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
      ser.record(cmd, run.args());
      vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 1);
    });
    uint64_t ts[2] = {0, 0};
    vkGetQueryPoolResults(ctx.device(), qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    best_ms = std::min(best_ms, double(ts[1] - ts[0]) * props.limits.timestampPeriod * 1e-6);
  }
  vkDestroyQueryPool(ctx.device(), qp, nullptr);
  std::printf("bench: %u codes (A = 64/256/704 mixed) in %.3f ms GPU = %.2f M codes/s\n", n, best_ms,
              n / best_ms * 1e-3);
}

}  // namespace

int main(int argc, char** argv) {
  uint32_t count = 3000, bench_n = 65536, chain_n = 512;
  uint64_t seed = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--count") && i + 1 < argc) count = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench_n = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else if (!std::strcmp(argv[i], "--chain") && i + 1 < argc) chain_n = uint32_t(std::strtoul(argv[++i], nullptr, 10));
    else {
      std::printf("usage: %s [--count N] [--seed S] [--bench N] [--chain N]\n", argv[0]);
      return 1;
    }
  }
  std::unique_ptr<vbr::Context> ctx;
  try {
    ctx = vbr::Context::create();
  } catch (const std::exception& e) {
    std::printf("SKIP: no Vulkan device: %s\n", e.what());
    return 77;
  }
  try {
    std::printf("device: %s (subgroup %u)\n", ctx->info().name.c_str(), ctx->info().subgroup_size);
    const std::vector<TreeCase> cases = treeser::make_cases(count, seed);
    cpu_self_check(cases);
    vbr::TreeSerializerGpu ser(*ctx);
    std::vector<uint32_t> entry_counts;
    gpu_cases(*ctx, ser, cases, &entry_counts);
    if (g_failures == 0) {
      vbr::BitPackerGpu packer(*ctx);
      gpu_tight_bitpack(*ctx, ser, packer, cases, entry_counts);
    }
    if (chain_n) gpu_chain(*ctx, ser, chain_n, seed);
    if (bench_n) bench(*ctx, ser, bench_n, seed);
    const uint32_t verr = ctx->validation_error_count();
    std::printf("validation errors: %u (validation layer %s)\n", verr,
                ctx->validation_enabled() ? "on" : "OFF");
    if (verr) ++g_failures;
  } catch (const std::exception& e) {
    std::printf("FAIL: exception: %s\n", e.what());
    return 1;
  }
  std::printf("%s (%d failures)\n", g_failures ? "FAILED" : "PASSED", g_failures);
  return g_failures ? 1 : 0;
}
