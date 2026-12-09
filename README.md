# vbrotli

**RFC 7932–compliant Brotli compression and decompression on Vulkan 1.3 Compute.**

`vbrotli` implements high-quality Brotli compression (quality 9, 10, and 11) and full Brotli decompression end-to-end on the GPU using portable Vulkan 1.3 compute shaders—without vendor-locked APIs like CUDA or CPU hot-path fallbacks. Every compressed `.br` stream is strictly standard RFC 7932 and decodes byte-identically under Google `libbrotli` and web browsers.

On a mid-range **AMD Radeon RX 9060 XT**, `vbrotli` compresses large JSON, web, and Silesia batches at **~40–65 MB/s (q10)** and **~16–27 MB/s (q11)**—beating a **16-thread AMD Ryzen 7 9800X3D** across all three corpora at q10 and q11 while keeping the host CPU ~99% free (~97% pure GPU work).

> **Status:** Active development (Milestone 7 batch & kernel optimization checkpoint complete; cross-vendor NVIDIA/Intel hardening and long-run fuzzing ahead). All 2,691 golden streams are verified byte-identical against Google `libbrotli` with bit-exact identical output across discrete GPU, integrated GPU, and Mesa `lavapipe`.

---

## Key Features

- **Strict RFC 7932 compliance** — Differential-tested against Google `libbrotli` (`v1.2.1`) as a built-in oracle. Zero custom format extensions that break browsers or standard decoders.
- **Cross-device bit-exact determinism** — Exact integer cost and parameter math ensures discrete GPUs, integrated GPUs, and CPU `lavapipe` produce identical `.br` bytes for every stream.
- **Full-GPU batch compression (q9 / q10 / q11)** —
  - Stage-major wave batching (`vbr::Compressor::compress_batch`) with size-sorted waves, queued timeline-semaphore submissions, single packed wave uploads/readbacks, per-stream window sizing (`effective_lgwin`), and live free-VRAM batch sizing via `VK_EXT_memory_budget`.
  - Radix-sorted 4-byte match finding (`match_find.comp`), 12-byte hash long-match index (`zp_lmatch.comp`), and 122 KiB RFC static dictionary + all 121 transforms (`dict_match.comp`).
  - **Dual optimal-parse DP engine (q10 / q11)** with automatic tile-count selection: low-latency workgroup-per-tile DP (`zopfli_dp.comp` / `zopfli_dp_i64.comp`) for single files and small jobs, and zero-barrier 8-lane-per-tile DP (`zopfli_dp_tt.comp`) for high-throughput batches.
  - Symbol-granularity GPU DP block splitting, literal context clustering, RLE histogram smoothing, canonical length-limited Huffman coding, tree serialization, and parallel prefix-sum bit-packing.
- **Full-GPU decompression (Tier 1 & Tier 2)** —
  - *Tier 1:* Subgroup-per-stream batch decoder, plus optional RFC 7932 §11.2/§11.3 self-contained metadata indexing (`--self-contained`) for parallel multi-block decoding of single large files.
  - *Tier 2:* Decoupled bitstream parser + parallel LZ77 / static-dictionary materializer (7–9 GB/s copy pass).
  - *Note:* Both GPU decompression tiers are fully verified and working, though CPU `libbrotli` (~585–1,980 MB/s per core; up to 20+ GB/s multi-threaded on JSON) remains much faster for standard decompression because Huffman bitstream parsing is sequential. Active optimization is focused on q10/q11 batch compression.
- **Modern descriptor-less Vulkan 1.3 architecture** — Uses 64-bit `bufferDeviceAddress` (`GL_EXT_buffer_reference`) pointers in push constants, `volk`, VMA, timeline semaphores, and portable subgroup ops (`≤ 32 KiB` workgroup shared memory). Runs on discrete GPUs, modern iGPUs (e.g., AMD Radeon 8060S), and Mesa `lavapipe`.

---

## Architecture

### Compression Pipeline (`vbr::Compressor`)

```text
Input Batch (size-sorted waves, packed into DEVICE_LOCAL memory)
  │
  ├──► 1. Match Finding       4-byte key radix sort + R-neighbor Pareto scan (match_find.comp)
  │                           + 12-byte hash long-match index (zp_lmatch.comp)
  ├──► 2. Static Dictionary   Open-addressed GPU hash table + 121 RFC transforms (dict_match.comp)
  │
  ├──► 3. Parsing             q9:     Parallel lazy parser (q9_*.comp)
  │                           q10/11: Auto-selected tiled Zopfli DP with 4-entry distance ring:
  │                                   • Small jobs: workgroup-per-tile (zopfli_dp[_i64].comp)
  │                                   • Large batches: zero-barrier 8-lane/tile (zopfli_dp_tt.comp)
  │
  ├──► 4. Entropy Modeling    Command encoding, NPOSTFIX/NDIRECT & context-mode selection,
  │                           GPU DP symbol-level block splitting & literal context clustering
  │
  └──► 5. Coding & Bitpack    RLE histogram smoothing, parallel canonical Huffman build,
                              tree serialization, prefix-sum bit-packing & stream concat (.br)
```

### Decompression Pipeline (`vbr::BatchDecoder` / `vbr::Tier2Decoder`)

- **Pass 1 (Bitstream → Token Stream):** Decodes `WBITS`, meta-block headers, simple/complex prefix codes, context maps, block switches, and distance ring state into flat `BrotliToken[]` + `LiteralBuf` arrays.
- **Pass 2 (Parallel LZ77 Materialization):** Exclusive prefix sum over token lengths (`out_offset`), parallel literal and static-dictionary scatters, subgroup-broadcast RLE expansion (`dist < copy_len`), and parallel pointer-jumping resolution for chained backward copies.

---

## Benchmarks

End-to-end wall-clock batch compression (`compress_batch`, including upload + GPU + readback) on **AMD Radeon RX 9060 XT** (RADV GFX1200, default 2 MiB meta-blocks, automatic wave sizing) vs. **AMD Ryzen 7 9800X3D** (`libbrotli v1.2.1`, 1 / 16 threads). Throughput is in **uncompressed MB/s** (`10^6` B/s); every compressed stream verified byte-identical under `libbrotli`.

| Corpus | Quality | GPU % of `libbrotli` size | CPU 1T (MB/s) | CPU 16T (MB/s) | **GPU Batch (MB/s)** | GPU vs. 16T | Peak VRAM |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| **Silesia** (211.9 MB, 12 files) | q9 | **98.19%** | 23.9 | 70.7 | **69.9** | 0.99× | 9.6 GiB* |
| **Silesia** (211.9 MB, 12 files) | q10 | 100.44% | 2.43 | 6.84 | **40.5** | **5.92×** | 5.9 GiB |
| **Silesia** (211.9 MB, 12 files) | q11 | 101.48% | 1.10 | 3.39 | **20.2** | **5.96×** | 6.0 GiB |
| **Web** (38.8 MB, 145 CSS/HTML/JS) | q9 | **98.08%** | 43.9 | 234.3 | **39.2** | 0.17× | 2.7 GiB |
| **Web** (38.8 MB, 145 CSS/HTML/JS) | q10 | **99.73%** | 4.45 | 24.9 | **29.6** | **1.19×** | 6.2 GiB |
| **Web** (38.8 MB, 145 CSS/HTML/JS) | q11 | 100.64% | 1.60 | 10.4 | **16.1** | **1.55×** | 6.5 GiB |
| **JSON batch (150–800 KiB)** (851 MB, 3,774 files) | q10 | **97.74%** | 4.66 | 49.9 | **64.6** | **1.29×** | 3.1 GiB |
| **JSON batch (150–800 KiB)** (851 MB, 3,774 files) | q11 | 100.67% | 1.41 | 14.1 | **26.8** | **1.90×** | 3.3 GiB |
| **JSON batch (~1 MiB avg)** (1,009 MB, 1,000 files) | q10 | **99.04%** | 6.0 | 59.8 | **63.6** | **1.06×** | 3.6 GiB |
| **JSON batch (~1 MiB avg)** (1,009 MB, 1,000 files) | q11 | 101.55% | — | 16.0 | **21.4** | **1.34×** | 3.8 GiB |

*\*On 8 GiB cards, `VK_EXT_memory_budget` automatically scales the wave size down to fit available VRAM with identical compressed output. Max single GPU submission across all corpora: ≤ 98 ms. On an integrated **AMD Radeon 8060S** (40 CU Strix Halo iGPU), the ~1 MiB JSON batch runs at ~53 MB/s (q10) and ~17 MB/s (q11).*

*See [docs/bench/](docs/bench/) for full per-file reports, stage breakdowns, and Milestone 7 progression.*

---

## Requirements

- **OS:** Linux (primary development target; standard C++20/Vulkan 1.3 host code)
- **Compiler:** C++20–capable compiler (GCC 12+ or Clang 15+)
- **Build tools:** CMake ≥ 3.24, `glslc` (from `shaderc` / Vulkan SDK)
- **Vulkan:** Vulkan 1.3 headers and a Vulkan 1.3 compute driver supporting:
  - `bufferDeviceAddress`, `timelineSemaphore`, `subgroupSizeControl`
  - `shaderInt64`, `shaderInt16`, `shaderInt8`
  - `subgroupArithmetic`, `subgroupBallot`, `subgroupShuffle` (optional: `shaderSharedInt64Atomics`, `VK_EXT_memory_budget`)
- **Fetched automatically by CMake (`FetchContent`):**
  - Google `brotli` (`v1.2.1`) — reference encoder/decoder oracle & static dictionary tables
  - `volk` (`vulkan-sdk-1.4.341.0`) — dynamic Vulkan meta-loader
  - `VulkanMemoryAllocator` (`v3.3.0`) — GPU memory allocator

---

## Building & Testing

```bash
# Configure and build (compiles all GLSL 4.60 shaders to SPIR-V with glslc -O automatically)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run the test suite (tests exit 77 / skip cleanly if no Vulkan device is present)
ctest --test-dir build --output-on-failure
```

*Build notes:* Use `-DCMAKE_BUILD_TYPE=Release` (`-O3 -DNDEBUG`) for production binaries, or `-DCMAKE_BUILD_TYPE=RelWithDebInfo` (`-O2 -g -DNDEBUG`, the CMake default) when debugging/profiling. All compute shaders are compiled with `glslc -O` in every build type, so GPU throughput is virtually identical between `Release` and `RelWithDebInfo`. For production or benchmarking speed, disable Vulkan validation layers (`VBR_NO_VALIDATION=1` or `ContextOptions::enable_validation = false`).

### Fetching the Silesia Corpus (optional)

```bash
./scripts/fetch_silesia.sh
```

### CPU-Only Verification via Mesa Lavapipe

You can validate shaders and run tests deterministically without touching a hardware GPU by pointing Vulkan at `lavapipe`:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json \
  ctest --test-dir build --output-on-failure
```

### Runtime Environment Variables

| Variable | Description |
| :--- | :--- |
| `VBR_MAX_VRAM_MB` | Cap live GPU allocations (MiB) enforced by `vbr::Context` before calling VMA (`0` or unset = unlimited; combines via `min` with `VK_EXT_memory_budget`). |
| `VBR_NO_MEMORY_BUDGET` | Set to `1` to ignore `VK_EXT_memory_budget` and size batches against total device heap size instead of live free VRAM. |
| `VBR_QUEUE_DEPTH` | Max queued in-flight compute submissions (default `2`; `0` = unlimited). |
| `VBR_DEVICE_INDEX` | Select a specific Vulkan physical device index (default `-1` auto-picks discrete > integrated > CPU). |
| `VBR_NO_VALIDATION` | Set to `1` to disable `VK_LAYER_KHRONOS_validation` (recommended for benchmarking). |
| `VBR_SHADER_DIR` | Override the directory where compiled `.spv` shaders are loaded from. |

---

## CLI Usage

The `vbrotli` binary (built at `build/tools/vbrotli`) supports both GPU compression and GPU batch decompression:

```bash
# Compress files at quality 10 and verify every output against libbrotli
./build/tools/vbrotli -z -10 --verify --stats input1.json input2.json

# Compress at quality 11 into an output directory with self-contained indexed meta-blocks
./build/tools/vbrotli -z -11 --self-contained -o out/ large_file.txt

# Batch-decompress multiple .br files in a single GPU dispatch and verify against libbrotli
./build/tools/vbrotli -d --verify --stats -o restored/ *.br

# Run the built-in differential self-test over a directory
./build/tools/vbrotli --selftest path/to/files/
```

**Common flags:**
- Compression (`-z`): `-q N` / `-9` / `-10` / `-11`, `--lgwin N` (10–24, default 22; auto-clamped per stream), `--block BYTES` (default 2 MiB), `--self-contained`, `-o OUTDIR`, `-c` (stdout), `-f` (overwrite), `--verify`, `--stats`.
- Decompression (`-d`): `--subgroup N`, `--max-ratio R` (default 64), `--max-out BYTES` (default 1 GiB), `-o OUTDIR`, `-c`, `-f`, `--verify`, `--stats`.

---

## C++ API Example

For high throughput, feed multiple inputs to `compress_batch()` (which sorts by size, packs wave uploads, and selects the fastest DP kernel automatically). Single-file compression uses `compress()`.

```cpp
#include "compressor.h"
#include "vk_context.h"

#include <cstdint>
#include <span>
#include <vector>

int main() {
  vbr::ContextOptions ctx_opts;
  ctx_opts.enable_validation = false;
  auto ctx = vbr::Context::create(ctx_opts);

  vbr::Compressor compressor(*ctx);
  vbr::Compressor::Options opts;
  opts.quality = 10;  // 9, 10, or 11; 2 MiB blocks & auto wave sizing by default

  std::vector<std::vector<uint8_t>> files = /* your batch of inputs */;
  std::vector<std::span<const uint8_t>> views;
  for (const auto& f : files) views.emplace_back(f);

  vbr::Compressor::BatchStats stats{};
  std::vector<std::vector<uint8_t>> compressed =
      compressor.compress_batch(views, opts, &stats);
  // Every element of `compressed` is a standard RFC 7932 Brotli stream,
  // returned in input order and bit-identical to single-stream compress().
}
```

---

## Repository Layout

```text
.
├── src/
│   ├── host/        # Vulkan 1.3 context, VMA/staging ring, Compressor, Batch/Tier-2 decoders
│   ├── common/      # Shared C++20 / GLSL 4.60 std430 ABI headers & RFC 7932 tables
│   ├── shaders/     # GLSL 4.60 compute shaders (common/, compress/, decompress/)
│   └── refdec/      # CPU reference decoder for differential validation
├── tools/           # `vbrotli` CLI utility
├── tests/           # Unit, differential oracle, golden-hash, and benchmark harnesses
├── scripts/         # Corpus fetchers & resource-capped test runner
├── docs/bench/      # Saved benchmark and profiling reports
└── PLAN.md          # Detailed architecture specification and milestone log
```

---

## Roadmap

| Milestone | Scope | Status |
| :--- | :--- | :--- |
| **M0** | Vulkan 1.3 harness, VMA, staging ring, `libbrotli` oracle & static dict verification | Complete |
| **M1** | Tier-1 batch GPU decompressor (`parse_subgroup.comp`) | Complete |
| **M2** | Tier-2 decoupled parallel LZ77 materializer (7–9 GB/s copy pass) | Complete (decompression frozen) |
| **M3** | GPU match finder, q9 lazy compressor, parallel bit-packing & `--self-contained` index | Complete |
| **M4** | GPU static dictionary matcher & q10/q11 tiled Zopfli optimal-parse DP | Complete |
| **M5** | GPU block splitting, literal context clustering, `NPOSTFIX`/`NDIRECT`, RLE histogram opt | Complete |
| **M6** | Experimental Tier-3 speculative intra-block decompressor | Parked (`exp/m6-speculative`) |
| **M7** | Batch waves, DP/match-find speedups, symbol-level DP block splitter, cross-device determinism, `VK_EXT_memory_budget` | **Core checkpoint complete** *(remaining: optional long-match skip parity in `f9`, NVIDIA/Intel validation & adversarial fuzzing)* |

---

## AI-Assisted Development Disclosure

The majority of the C++ host code, GLSL compute shaders, and test harnesses in this repository were written with AI coding agents under human architectural direction, review, and benchmarking.

Because GPU compute shaders and binary codec formats are unforgiving of subtle bugs, correctness is enforced mechanically rather than by inspection alone:
- **Differential oracle:** Every compression and decompression milestone is gated on byte-identical round-trip verification against Google `libbrotli` across the official Brotli test vectors, Silesia, web bundles, and large JSON batches.
- **Validation & deterministic testing:** Shaders are verified on Mesa `lavapipe` / iGPU with Vulkan validation layers enabled before hardware dGPU runs, alongside optional ASan/UBSan builds (`-DVBR_ASAN=ON`) and locked SHA-256 golden baselines (`tests/golden/`).

Still, if you plan to evaluate or deploy `vbrotli` in production, review critical host/shader paths carefully and consider enabling `--verify` until cross-vendor hardening and long-run adversarial fuzzing are complete.

---

## License

All rights reserved — license TBD prior to any public open-source release.
