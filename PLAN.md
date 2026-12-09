# RFC 7932 Brotli GPU Codec (Vulkan 1.3+) — Implementation Plan

## 0. Stack Decision (fixed)
- **Host:** C++20, CMake ≥ 3.24, `volk` (loader, `VK_NO_PROTOTYPES`), VMA (`VulkanMemoryAllocator`).
- **Shaders:** GLSL 4.60 compiled with `glslc --target-env=vulkan1.3` to SPIR-V at build time.
- **Buffer binding model:** no descriptor sets. Every pipeline takes buffers as 64-bit
  `bufferDeviceAddress` pointers in push constants (`GL_EXT_buffer_reference`).
- **Oracle:** Google `libbrotli` built from source via CMake `FetchContent` (static), which also exposes the
  internal `BrotliGetTransforms()` / `BrotliTransformDictionaryWord()` used by the Milestone 0 gate.
- **Pinned deps:** brotli `v1.2.1`, VMA `v3.3.0`, volk `vulkan-sdk-1.4.341.0` (matches system Vulkan headers 1.4.341).
- **Tests:** plain executables registered with CTest (no external test framework). Exit code 77 = skipped.
- **Corpus:** Silesia unpacked into `tests/vectors/silesia/` (gitignored, fetched by `scripts/fetch_silesia.sh`).

## 1. Scope & Hard Constraints
- **Format:** Strictly compliant RFC 7932 Brotli (`.br`). Every compressed output must decode byte-identically under Google `libbrotli`; every arbitrary `libbrotli` output (levels 0–11, max window 24, metadata blocks, uncompressed blocks, RLE overlaps) must decode byte-identically on GPU.
- **Target Quality Levels:** Compression levels 9, 10, and 11, plus full RFC 7932 decompression.
- **GPU-First Mandate:** Both compression and decompression execute end-to-end on Vulkan Compute (no CPU hot-path fallback).
- **Vulkan Baseline:** Vulkan 1.3, `VK_KHR_shader_non_semantic_info` (debug), `shaderInt64`, `shaderInt16`, `shaderInt8`, `subgroupArithmetic`, `subgroupBallot`, `subgroupShuffle`, `bufferDeviceAddress`, timeline semaphores, VMA.
- **Oracle & CI Gate:** Link Google `libbrotli` (reference encoder + decoder) in the test harness. No milestone is complete until all differential tests and fuzz vectors pass 0 diffs.

## 2. Repository Structure
```
/src
  /host         # Vulkan context, queue/ring-buffer manager, pipeline cache, CLI/API
  /common       # Shared C++ & shader header structs (std430), RFC 7932 tables
  /shaders
    /common     # bitreader.glsl, huffman.glsl, static_dict.glsl, prefix_sum.glsl
    /compress   # match_find.comp, dict_match.comp, zopfli_dp.comp,
                # block_split.comp, huffman_build.comp, bitpack.comp
    /decompress # parse_subgroup.comp, parse_speculative.comp,
                # token_scan.comp, lz77_materialize.comp
/tests
  /vectors      # Official Brotli edge-case suite + Silesia + web bundles
  /fuzz         # Differential fuzzer (libbrotli <-> Vulkan codec)
```

## 3. Shared Device State & Data Contracts (std430)
Upload once at device init into read-only `DEVICE_LOCAL` buffers:
- `StaticDictBuf`: Raw 122,784-byte RFC 7932 dictionary + length offset LUT.
- `TransformLUT`: 121 entries `{ uint8 prefix_off, prefix_len, op, suffix_off, suffix_len }`.
- `PrefixCodeLUT`: RFC 7932 insert/copy length base & extra-bit tables, context lookup tables (LUT0/LUT1/LUT2).

Core intermediate buffer structs:
```c
// Compressor Stage 2/3 -> Stage 4 (packed 64-bit, K=8 candidates/byte max)
struct MatchCandidate {
    uint32_t length_and_flags; // bits 0..15: len, bit 16: is_dict, bits 17..23: transform_id
    uint32_t distance_or_word; // backward dist OR static dict word_id
};

// Shared Command Token (Compressor Stage 4->6, Decompressor Pass 1->2)
struct BrotliToken {
    uint32_t out_offset;       // populated by parallel exclusive prefix sum
    uint32_t lit_offset;       // offset into flat LiteralBuf
    uint16_t lit_len;
    uint16_t copy_len;
    uint32_t dist_or_dict;     // backward dist, or (1<<31) | (transform<<24) | word_id
};

// Two-Level Canonical Huffman Entry (8-bit root = 256 entries, 1 KB per tree)
struct HuffEntry {
    uint32_t packed; // bits 0..15: symbol or subtable_off, bits 16..19: bits, bit 20: is_subtable
};
```

## 4. Architecture: Full-GPU RFC 7932 Decompression
Split decompression into a 3-tier dispatch sharing a unified Parallel LZ77 Materializer.

### Pass 1: Bitstream -> Flat Token Stream (`BrotliToken[]` + `LiteralBuf`)
- **Tier 1 (Batch & Indexed Self-Contained Streams):** 1 Vulkan subgroup (32/64 lanes) per independent stream or meta-block.
  - Sort batch inputs by compressed size before dispatch to minimize tail latency.
  - Cooperative 32-bit aligned loads into a 256-byte per-subgroup shared-memory ring buffer.
  - Lane 0 maintains a 64-bit bit-accumulator, decodes meta-block headers, context maps, block switches, and emits `BrotliToken`s into shared memory; all lanes cooperatively build 2-level Huffman root/subtables and copy literal runs.
  - Optional RFC 7932 §11.2/§11.3 acceleration: if a leading RFC 7932 Metadata Block (`MNIBBLES = 0`) contains our magic index `(comp_off, uncomp_off)` for byte-aligned, self-contained meta-blocks, dispatch all meta-blocks of a single large file concurrently via Tier 1.
- **Tier 2 (Single Arbitrary Stream — Decoupled GPU Pipeline):**
  - If no metadata index is present, run Pass 1 on 1 subgroup (emitting only tokens + literals—avoiding slow scattered LZ77 reads during bit-parsing), then immediately launch Pass 2 across all GPU Compute Units.
- **Tier 3 (Experimental Speculative Intra-Block Bitstream Sync):**
  - For large single-block-type or simple-context meta-blocks (detectable from the meta-block header), split compressed bytes into 8 KB chunks.
  - Dispatch speculative subgroups starting at each chunk boundary across candidate bit offsets (`0..7`) + dominant context state, verifying state convergence against the preceding chunk's exact end bit-offset and distance ring buffer.
  - Accept converged chunks directly into the token stream; re-parse only failed seams serially via Tier 2.

### Pass 2: Massively Parallel LZ77 + Dictionary Materialization (All Tiers)
Once `BrotliToken[]` exists, output expansion is parallel even for a single arbitrary stream:
1. **Offset Scan:** Run GPU decoupled look-back exclusive prefix sum over `(token.lit_len + token.copy_len)` to compute exact `out_offset` for every token.
2. **Zero-Dependency Writes (1 workgroup per token batch):**
   - Scatter all literal runs (`LiteralBuf -> OutBuf`) in parallel.
   - Expand all static-dictionary + transform tokens (`StaticDictBuf -> OutBuf`) in parallel.
3. **Parallel LZ77 Dependency Resolution:** classify each backward copy:
   - *Independent:* source range `[out_offset - dist, out_offset - dist + copy_len)` already contains finalized literals/dict bytes -> resolve in Pass 2a.
   - *Overlapping RLE (`dist < copy_len`):* tile the repeating `dist`-byte period across lanes via `subgroupBroadcast` once the seed `dist` bytes are ready.
   - *Chained (`source` overlaps an earlier copy):* resolve via parallel pointer jumping (redirect each unresolved source byte index `p` to `src_map[p]` in O(log D) passes) or wavefront tile propagation over 4 KB output tiles until all unresolved flags clear.

## 5. Architecture: Full-GPU Compression (Quality 9, 10, 11)
Partition input into meta-blocks (256 KB–1 MB, preserving cross-block references up to 16 MiB unless `--self-contained` is enabled for §11.3 indexing).

1. **Stage 1 — GPU Match Finding (`match_find.comp`):**
   - Implement GPU Radix-Sorted 4-byte/8-byte Bucket Index first (fast, low VRAM), then upgrade q10–11 to GPU Prefix-Doubling Suffix Array + LCP.
   - 1 thread/byte scans up to `R` neighbors (`R=16` q9, `R=64` q11) using 64-bit XOR + `findLSB`.
   - Store top-`K` Pareto-optimal `(len, dist)` pairs (`K=4` q9, `K=8` q10–11) into `MatchCandidate[]`.
2. **Stage 2 — Exhaustive Static Dictionary & Transforms (`dict_match.comp`):**
   - Pre-upload a GPU open-addressed hash table of case-folded base words (lengths 4–24) + transform compatibility bitmasks.
   - 1 thread/byte probes lengths 4..24, validates prefix/suffix/case transforms, and inserts the best dictionary candidate into `MatchCandidate[]`.
3. **Stage 3 — Parse Selection (`zopfli_dp.comp`):**
   - q9: Parallel per-byte match scoring + lazy lookahead pass (`take i` unless `score(i+1) > score(i) + delta`).
   - q10–11 (Zopfli Optimal DP):
     - Batch mode: 1 subgroup per file/meta-block runs exact shortest-path DP with full 4-entry distance ring-buffer state tracking (1 pass q10, 2 passes q11 using Pass-1 symbol histograms for Shannon bit-cost `-log2(p)`).
     - Single-file mode: Partition meta-block into 4 KB tiles with 256-byte warmup prefix; run 2-pass DP per tile in shared memory (`local_size_x = 256`), then stitch seams crossing 4 KB boundaries.
   - Output flat `BrotliToken[]` + `LiteralBuf`.
4. **Stage 4 — Block Splitting & Context Clustering (`block_split.comp`):**
   - Divide tokens/literals into 512-symbol micro-blocks; compute 256-bin histograms in workgroup shared memory.
   - Parallel reduction evaluates merge cost Δ = H(A ∪ B) − H(A) − H(B) − C_switch for adjacent blocks; iteratively merge negative-delta pairs down to ≤ 256 block types and cluster context modes (LSB6/MSB6/UTF8/Signed).
5. **Stage 5 — GPU Canonical Huffman & Parallel Bit-Packing (`huffman_build.comp`, `bitpack.comp`):**
   - Compute length-limited canonical Huffman codes (max 15 bits) per block tree in parallel (1 workgroup per tree using package-merge / Kraft-bounded bit-length assignment).
   - Map every symbol/token to `(code_bits, bit_len)` in parallel.
   - Run GPU exclusive prefix sum on `bit_len` to obtain exact global bit offsets for every symbol.
   - Scatter packed bitfields into `uint32_t OutBitStream[]` via `atomicOr` (each symbol touches at most two adjacent 32-bit words).

## 6. Agent Execution Milestones & Verification Gates
Execute strictly in order. Do not advance until the current milestone's Gate passes.

### Milestone 0: Vulkan Harness, VMA & Differential Oracle
- **Tasks:** Bootstrap CMake project, Vulkan 1.3 headless compute runner, shader build pipeline (`glslc` -> SPIR-V), VMA allocator, 3-slot staging ring buffer, and `libbrotli` C++ test wrapper. Upload `StaticDictBuf` and `TransformLUT`.
- **Gate:** Automated test runner compresses/decompresses Silesia corpus via `libbrotli` and verifies GPU dictionary transform lookup matches `BrotliTransformDictionaryWord` across all 121 transforms x sample words.

### Milestone 1: RFC 7932 Tier-1 Batch Decompressor (`parse_subgroup.comp`)
- **Tasks:** Implement complete RFC 7932 bitstream parser in a single subgroup shader: `WBITS`, all meta-block types, complex/simple prefix code decoding (including consecutive vs. alternating repeat codes `16`/`17`), 2-level Huffman tables, context maps, block switches, distance ring buffer, and inline LZ77/dict writeout.
- **Gate:** 100% pass on official `libbrotli` test vector suite + 1,000 random files compressed at `brotli -0` through `-11` dispatched in a single GPU batch. Zero Vulkan validation layer errors.

### Milestone 2: Decoupled Pass-2 Parallel LZ77 Materializer (`token_scan.comp`, `lz77_materialize.comp`)
- **Tasks:** Refactor `parse_subgroup.comp` to emit `BrotliToken[]` + `LiteralBuf`. Implement GPU exclusive prefix sum for `out_offset`, parallel literal/dictionary scatter, overlapping RLE broadcast expansion, and parallel pointer-jumping LZ77 resolution.
- **Gate:** Byte-identical output vs. Milestone 1 across all test vectors, including adversarial deep-chained copies (chain depth > 1,000) and `dist = 1..15` overlapping RLE copies. Benchmark single-stream Pass 2 bandwidth (> 100 GB/s effective target on discrete GPU).
- **Status (2026-12-07): COMPLETE as-is, closed permanently.** Correctness gate passed. Measured Pass 2 bandwidth is 7–9 GB/s on the RX 9060 XT; the > 100 GB/s target is waived by decision. No further Pass 1 / Pass 2 decode optimization.

### Milestone 3: GPU Match Finder + Quality 9 Compressor (End-to-End GPU Bit-Pack)
- **Tasks:** Implement `match_find.comp` (radix-sorted 4-byte bucket matcher), q9 lazy parser, basic single-block-type `huffman_build.comp`, and parallel prefix-sum `bitpack.comp`. Add optional `--self-contained` RFC 7932 §11.2/§11.3 metadata-index emitter.
- **Gate:** Compress Silesia & web corpus on GPU -> decode with BOTH `libbrotli` AND Milestone 2 Vulkan decompressor. Verify byte-identical round-trip and confirm `--self-contained` files decode across parallel subgroups in Tier 1.
- **Status (2026-12-07): gate CLOSED.** GPU q9/q10/q11 output decodes byte-identically with libbrotli AND the Tier-2 GPU decoder on Silesia, web, and the full match-v4/v5 corpora (q9: all 5653 pairs; q9-q11: 500 + 240 sampled pairs); `--self-contained` blocks decode in isolation and via Tier 1 (test_compress, test_tier1).

### Milestone 4: GPU Static Dictionary Matcher + Quality 10–11 Zopfli DP
- **Tasks:** Implement `dict_match.comp` and `zopfli_dp.comp` (both exact per-block batch mode and 4 KB overlapping-tile single-file mode). Upgrade `match_find.comp` to Suffix Array + LCP for q10–11.
- **Gate:** Compression ratio on Enwik8 / JS-HTML-CSS corpus lands within ≤ 0.5% of `brotli -10` and `brotli -11`, with 100% `libbrotli` decode compliance.
- **Status (2026-12-07, commit 7b78760, tag `pre-m7-baseline`):** q10 gate MET (Silesia 99.66 %, web 98.89 %, match-v4 96.05 %, match-v5 95.66 % of libbrotli -10); q11 gate NOT met (Silesia 101.87 %, web 100.87 %, match 101.9-102.6 % of -11). Suffix array not used (12-byte hash long matches instead).

### Milestone 5: GPU Block Splitting & Context Clustering (`block_split.comp`)
- **Tasks:** Implement shared-memory micro-block histograms, parallel adjacent entropy merge-cost reduction, and context-mode clustering. Wire multi-tree block-switch headers into `bitpack.comp`.
- **Gate:** Compression ratio matches or beats `brotli -11` within ≤ 0.25% across Silesia; profile confirms zero CPU stalls between meta-blocks.
- **Status (2026-12-07):** block splitting, literal context clustering, NPOSTFIX/NDIRECT, RLE histogram optimisation done; q9 96.93 % of -9 on Silesia. Gate NOT met (-11 within 0.25 %: 101.87 %), and the per-meta-block host round trips (~85 per 150-800 KiB stream) violate "zero CPU stalls" — addressed by M7.

### Milestone 6: Speculative Intra-Block GPU Decompressor (`parse_speculative.comp`)
- **Tasks:** Implement Tier-3 speculative 8 KB chunked bitstream decoder for arbitrary unindexed single `.br` files (testing bit offsets `0..7` + convergence verification + seam fallback into Tier-2).
- **Gate:** Differential fuzzing on 10,000 arbitrary `brotli -0..-11` files proves 0 mismatches; telemetry logs speculative convergence hit rate and speedup over Tier-2 single-subgroup parse.
- **Status (2026-12-07): PARKED.** Partial work is preserved on branch `exp/m6-speculative`; the gate was not run. Decompression is frozen at M1 + M2 (+ Tier-1 indexed blocks).

### Priority (2026-12-07): compression only
The primary goal is GPU-accelerated RFC 7932 compression at q9/q10/q11 matching `libbrotli` ratios at high throughput. Order: finish M5 -> wire M4 (q10/q11 optimal parser + static dictionary matcher) into `vbrotli -z -9/-10/-11` -> close the M3 gate -> full Silesia + web-corpus benchmark table (size % vs `libbrotli` per file, end-to-end MB/s, per-stage GPU timing, 100% `libbrotli` decode) -> report and pause. A compression-focused M7 is planned from those numbers.

### Production workload profile & Milestone 7 directives (2026-12-07, supersedes the original M7 scope)
- **Workload:** batches of hundreds to thousands of JSON files, each 150–800 KiB uncompressed (representative corpus: the match-v4 / match-v5 packed `{s,t}` streams, read-only). **Metric:** total batch throughput (uncompressed MB/s) at q9, q10 and q11 while matching `libbrotli` ratios. **Not priorities:** single-file latency, single large-file (> 10 MiB) sequential speed; add no complexity (intra-file DP tiling / seam-stitching, multi-meta-block streaming) that costs batched 150–800 KiB throughput or ratio.
- **M7 targets (compression only; decompression frozen):**
  1. Batch-first, GPU-resident pipeline with zero CPU↔GPU stalls: `vkCmdDispatchIndirect` with `(0,0,0)` convergence writes, worst-case scratch pre-allocated and reused, single-workgroup cluster-merge / Huffman / header passes; W files per wave in one submission (one file per workgroup/subgroup across all CUs). Portable barriers (COMPUTE_SHADER -> DRAW_INDIRECT / INDIRECT_COMMAND_READ) and `coherent` where needed.
  2. Memory/transfer: each wave's inputs packed into one contiguous DEVICE_LOCAL buffer; 2-slot ping-pong so upload of wave N+1 and readback of wave N-1 overlap compute on wave N (or pre-stage the whole batch when it fits); W sized automatically from peak per-file scratch within the active VRAM budget (4 GiB dev cap, full VRAM in production).
  3. Size-sorted wave scheduling (similar sizes per wave).
  4. 150–800 KiB single-meta-block specialization: lgwin sized to the file (<= 1 MiB window), one meta-block per file, scratch sized to the wave's max file.
  5. Regression lock: the pre-M7 committed q9/q10/q11 output (tag `pre-m7-baseline`) stays bit-exact through the stall-removal and batching refactor (golden hashes), unless a ratio change is separately approved.
  6. Benchmark: JSON batch throughput test (150–800 KiB match streams) — wall-clock batch MB/s vs `libbrotli -9/-10/-11` at 8 and 16 threads, with transfer vs compute vs sync-overhead breakdown.

### Milestone 7 decisions (2026-12-07, user-approved after the pre-m7-baseline benchmark)
- **Scope:** q10 and q11 GPU-only batch throughput on `json-batch` (150–800 KiB JSON). q9 dropped as a GPU target. Decompression frozen.
- **Phases:** Phase 0 spike (W = 1, 4, 8, 16, max-in-4GiB wave sweep: ms/MB for optimal-parse DP, match-find, longer-match; per-stream VRAM breakdown; report and pause) -> Phase A (zero CPU stalls + multi-stream waves, bit-exact vs `tests/golden/pre-m7-baseline.tsv`) -> Phase B (kernel speed + ratio tuning, single-meta-block / lgwin <= 20 specialization; at q11 first diagnose why the DP costs ~2.5x q10 for little gain).
- **q10 ratio budget:** may give up its ~4.2 % advantage for speed; hard gate <= 101.0 % of libbrotli -10 KiB/pair on json-batch and <= 101.0 % on Silesia / web.
- **Phase C (CPU+GPU tandem) deferred:** host CPU must stay free; GPU-only throughput (~1 % CPU) is the goal. If ever added: opt-in work-stealing queue, default `cpu_workers = 0`.
- GPU safety rules and display setup unchanged.

### Milestone 7 after Phase 0 (2026-12-07, user-approved): Phase A-lite, then Phase B
Phase 0 (commit e30e0c1): stage-major W-stream waves gain only 1.18x (q10) / 1.27x (q11), saturating at W = 4-8; the full GPU-resident rewrite (indirect dispatch / single-WG glue) is DEFERRED.
- **Phase A-lite (bit-exact vs all 2,691 lines of tests/golden/pre-m7-baseline.tsv incl. Silesia; lavapipe first, then GPU):**
  1. Pre-allocate and reuse buffers across calls (no regrowth); alias/share scratch between stages (MatchFinder + long-match sort buffers shared, dead `cands` reused for ce_out/ce_scratch, one shared Q9Parser for calibration) -> per-stream VRAM toward ~86 MiB.
  2. Size-sorted waves (default W = 8, auto-scaled from the VRAM / CU budget) with packed wave upload/readback (2-slot ping-pong if straightforward).
  3. Stage-major batching INCLUDES M5: BlockSplitter + m5_hist / m5_rleopt / Huffman / tree-ser / bitpack run across all W streams in the same submission(s) — no per-stream serial block-split/cluster or histograms.
  3b. All batching and sizing is dynamic from each wave's actual max_n: no hardcoded 800 KiB / 1 MiB ceilings; W steps down automatically for > 1 MiB streams (to W = 1); multi-meta-block streams (n > block_size) are routed through a defined path and stay bit-exact; lgwin is plumbed per stream.
  4. Benchmark harness pre-sizes buffers before timing; report full 546-stream json-batch end-to-end MB/s and per-stage ms/MB (incl. block-split + cluster and histograms); confirm the match-find 22.6 vs 12.1 ms/MB discrepancy disappears. Pause before Phase B.
- **Phase B security fixes (audit, medium; user-requested 2026-12-07; explicit exception to the decode freeze for #1):**
  1. Decoder work budget does not charge `inverse_move_to_front` (src/shaders/decompress/dec_metablock.glsl:152); a crafted context map (up to 16,384 entries x <= 255 shifts, ~4M scratch steps in one lane) can run far past the per-dispatch limit and risk a GPU reset. Charge it to `g_budget` AND bound a single dispatch (resumable loop or subgroup-parallel shift), with an adversarial test that measures the worst case.
  2. CLI writes outputs with fopen("wb"), following symlinks (tools/vbrotli_cli.cpp:310 decode, :429 compress): write to a temp file in the target directory (mkstemp, O_EXCL), then rename over the target; without -f use a no-replace rename (renameat2 RENAME_NOREPLACE or link+unlink) so an existing target or a raced symlink is never written through; keep normal permissions (0666 & ~umask).
- **Phase B guidance:** q11 diagnostic first — ablation on a json-batch subset: (a) share of q11's 2.45x DP cost from max_zopfli_len = 325 overflowing NCACHE = 3 (192 edges/node) into the recomputation fallback vs the second pass; (b) source of the +0.49 KiB/pair gap to libbrotli -11 (2 KiB tile seams / ring resets, R/K match depth, context-free literal costs, trivial distance context map). q10 speed attack within <= 101.0 % of libbrotli -10 (json-batch, Silesia, web), calibrate_costs stays on: long_matches off or cut kLongR/kSkip; match_find R sweep (64..128) and K = 4; zopfli_dp: short_mask = 0, lower max_zopfli_len (32-64), pruned ring probes, 64-bit atomicMin on (cost,key) if portable, smaller workgroups / lower LDS for occupancy; window header sized per stream: effective_lgwin = clamp(ceil_log2(n + 16), 10, opts.lgwin).

### Phase B go-ahead (2026-12-07, after Phase A-lite: json-batch q10 14.9 MB/s, q11 8.33 MB/s, bit-exact)
Order: (1) the two audit fixes, verified and committed before any performance edit; (2) q11 ablation — zopfli_dp 77.2 ms/MB (max_zopfli_len = 325 overflowing NCACHE = 3 into the recomputation fallback, 1 vs 2 passes, 2 KiB tile seams, context-free literal costs, trivial distance context map) AND match-find R = 2048 vs 512 on json-batch (26.3 vs 14.9 ms/MB); (3) q10 speed attack within <= 101.0 % of libbrotli -10 on json-batch, Silesia and web (calibrate_costs stays on): longer-match off at q10 or gated on stream size if only large inputs need it; match-find density-sized candidate splits (~3.4 ms/MB), R 64..128, K = 4, early exits; zopfli_dp short_mask = 0, max_zopfli_len 32-64, pruned ring probes, 64-bit atomicMin on packed (cost,key) collapsing phases A+B if portable (AMD/NVIDIA/Intel/lavapipe), smaller workgroups / LDS for occupancy; dict_match skipped when a long match exists or off at q10 if worthwhile; (4) dynamic sizing, effective_lgwin = clamp(ceil_log2(n + 16), 10, opts.lgwin), batch-mode per-stream time-split and memory tables. Pause after the Phase B report (json-batch, Silesia, web ratio + throughput tables).

### Verification rule for GPU runs (2026-12-08, user decision)
Every exact configuration (binary + SPIR-V + options) passes lavapipe with the Vulkan validation layer (`bench_compress --validation`, 0 validation errors, libbrotli decode-verified) before it runs on the real GPU. Gates run a fixed representative lavapipe subset — all 12 Silesia files truncated to 2.5 MB (multi-meta-block), 31 fixed web files (every 5th of the sorted web corpus + the 2 largest), match-v4 sample 35 + match-v5 sample 15, q9-q11 — and the full 2,691-stream bit-exact golden check runs only on the GPU. Lavapipe runs may be offloaded to remote CPU hosts with the same Mesa lavapipe build; identical already-passed runs (same binary, shaders, options, inputs) need not be repeated. A gate runs as one job per quality (q9, q10, q11) distributed across the hosts; files are never split up.

### Golden baseline m7-phase-b (2026-12-08, user-approved)
`tests/golden/m7-phase-b.tsv` is the current bit-exact reference (2,691 streams). M5 phase A (NPOSTFIX/NDIRECT and literal context mode choice) and the q10/q11 calibrated cost tables (`zp_calcosts.comp`) now use exact integer log2 instead of float log2 / division, so lavapipe and the RX 9060 XT produce identical bytes on every stream; this changed 6 streams vs `pre-m7-baseline.tsv` (net -25 bytes), which stays unchanged as the historical pre-M7 reference. Measured cost of the integer log2: +0.18 ms/MB on json-batch.

### Phase B defaults (2026-12-08, from the json-batch / Silesia / web sweep; gate q10 <= 101.0 % of libbrotli -10 on all three)
- q10: DP block splitter (`block_refine`), short_mask 0, match_r 64, match_k 4, max_zopfli_len 64, long matches only for streams >= 2 MiB (`long_match_min_bytes`, per stream) with long_match_r 256. Sweep result (GPU, before the golden regeneration): json-batch 98.41 % of libbrotli -10 at 37.2 MB/s (was 94.74 % at 22.7 MB/s with block_refine alone, 95.81 % at 22.6 MB/s before), Silesia 100.48 %, web 99.79 %. Considered and not chosen: match_r 32 (38.7 MB/s; Silesia 100.78 %, web 100.16 %: too close to the gate).
- q11: DP block splitter, match_r 512, max_zopfli_len 150 (match_k, long-match settings unchanged). json-batch 100.95 % of libbrotli -11 at 14.9 MB/s (was 102.28 % at 12.7 MB/s), Silesia 101.55 %, web 100.77 %.
- All streams: effective_lgwin = clamp(ceil_log2(n + 16), 10, lgwin) per stream (only WBITS changes).
- q9 unchanged except the effective window. `Options::short_mask`, `block_refine` and `long_match_min_bytes` are std::optional (unset = these quality defaults); the other tuning fields use 0 = quality default.

### Phase B closed (2026-12-08, user decision)
Closed with the D1 (q10) / Q_a (q11) defaults; q10 match_r 32 skipped. Report: docs/bench/m7-phase-b.md. Current golden: tests/golden/m7-phase-b-defaults.tsv.

### Phase C go-ahead (2026-12-08): C.0 baseline, then C.1 offline feasibility, pause before C.2
- New production corpus `tests/vectors/match-v5-new/*.json.br` (gitignored): 1,000 live match-v5 streams, already packed + Brotli-compressed ({"s","t"} on decompress); mean 985 KiB, p95 1,661 KiB, max 2,497 KiB (41.7 % > 1 MiB), 15 regions, 4 game modes, patches 16.13-16.23.
- C.0: Phase B defaults on match-v5-new, q10 / q11, GPU vs libbrotli 1T/8T/16T; note multi-block wave overhead.
- C.1 (offline, default encoder untouched): one micro-MLP architecture (20 -> 24 -> 16 -> 6, ReLU, vec4-friendly, ~1k params) with two weight profiles: `json-all` (v4 + v5 + match-v5-new) and `json-v5-recent` (match-v5-new only). Splits by whole match; match-v5-new chronological by patch: 16.13-16.19 train, 16.20 val, 16.21-16.23 held-out test. Features: match geometry only (log2 lengths / distances of the top-4 candidates, dict length, 2-byte lookahead at i+1, i+2, length gain vs i+1) + ~6 coarse character classes; never raw bytes / strings. Loss: bit-regret weighted vs Phase B zopfli_dp optimal paths. Evaluate real .br size (KiB/pair, % of libbrotli) on held-out test for Mode 1 (pruned DP at q10 / q11: literal-only pruning + top-1 / top-2 candidates; optionally a pre-averaged cost table for 1-pass q11) and Mode 2 (MLP scores into the q9 parser, no zopfli_dp; q10 moonshot within <= 101.0 %). Generalization: train-vs-test gap < 0.2 %, username-scramble test, schema-shift transfer (old v4/v5 -> new; early -> late patches), p95 / worst-file tail.
- Pause after the C.0 + C.1 report (Pareto: projected MB/s vs held-out KiB/pair and % of libbrotli, Mode 1 vs Mode 2, both profiles) before C.2 (`Compressor::Options::advisor`, default none; GLSL shader).
- README.md stays untracked until M7 wraps up.

### Phase C results and decision (2026-12-08, user decision): C.2 skipped; Phase D = DP kernel speed
- C.0 (RX 9060 XT, all 1,000 match-v5-new streams): q10 45.05 vs 45.41 KiB/pair = 99.19 % of libbrotli at 37.0 MB/s (libbrotli 1T/8T/16T 6.0 / 46.0 / 59.8); q11 42.69 vs 41.99 = 101.67 % at 13.9 MB/s (1.66 / 12.8 / 16.0). Zopfli DP = 62-65 % of GPU time. Two-meta-block streams (1-2 MiB) cost +2.7 % (q10) / +6.6 % (q11) ms/MB (candidates, q11 long matches, ~19 more round trips per wave); q10 ratio is weakest at 1-2 MiB (99.6-100.0 %; long matches start at 2 MiB). Production .br sizes == libbrotli q10 text (1000/1000).
- C.1 (docs/bench/m7-phase-c1.md; tooling preserved on branch `exp/m7-phase-c1-study`, report only on milestone-2): neither mode pays. Mode 1 top-2 keeps the ratio but projects below the default MB/s; literal-only pruning breaks the p95 / worst-file tail; Mode 2 is 127-131 % of libbrotli. Oracle mask upper bound: 45.2 MB/s q10 / 19.2 MB/s q11. Root cause: zopfli_dp is bound by its per-4-node-chunk barriers, not by edges. **C.2 (advisor + MLP shader) is skipped.**
- Phase D (next): profile zopfli_dp (VBR_ZP_PROF), then evaluate two tracks, pause with the profile + prototype comparison before any default change:
  - Track 1 (bit-exact, zopfli_dp / zopfli_dp_i64): specialize short_mask == 0 (q10 default) to fuse X1 + X2 and drop Barrier 1; remove Phase C + Barrier 4 and s_dist (8.7 KiB LDS) by resolving the winning edge's distance from (src, key) once per resolved node; try subgroup-local ring probes (subgroupOr / subgroupMin, one subgroup per chunk node) to drop Barrier 2; goal ~1 barrier per 4-byte chunk at q10.
  - Track 2 (prototype): zero-barrier, zero-atomic DP with one thread (or a small subgroup) per tile, relying on cross-tile parallelism (a wave of 8 match-v5-new streams = ~4,000 2 KiB tiles) and L1/L2/L3 instead of LDS; if it wins, test larger q11 tiles (8-16 KiB) for the q11 seam gap.
  - Afterwards: on live match-v5-new, check block_size = 2 MiB (40 % of live files are 1-2 MiB) and close q11's 101.67 % gap.
- Keep the remote lavapipe pool (igpu-host, cpu-9950x3d, ~/vbrotli-lvp) for the DP shader gates.

### Phase D results and decision (2026-12-08, user decision): f9 default now, Track 2 selector next
- D.0 profile (docs/bench/m7-phase-d-track1.md, subgroup cycle clock): barrier waits are 25 % (q10) / 31 % (q11) of the DP and mostly load imbalance (node 2 prefetches candidates, nodes 2-3 run the short copies); the rest is per-chunk work every subgroup repeats (edge-segment scan ~20 %, phase X 24 %, ring probes ~15 %; the relaxation itself ~10 %). Fewer barriers alone (NODIST, SGPROBE, the 1-barrier q10 kernel) are slower.
- Track 1 adopted: `Compressor::Options::zopfli_dp_fast` defaults to auto = f9 (NOSHORT + UNI: wave-uniform shared reads via subgroupBroadcastFirst; f8 when short_mask != 0, i.e. q11) on the default DP geometry / NCACHE without counters or zopfli_litctx and with subgroup sizes 8..128, else the Phase B kernel; explicit values (0 = Phase B kernel) still apply. Bit-exact (golden 0 differences). match-v5-new: q10 36.9 -> 41.3 MB/s, q11 13.8 -> 14.4 MB/s. zopfli_dp{,_i64}_f8 / _f9 are installed / embedded production shaders.
- Track 2 (docs/bench/m7-phase-d-track2.md, branch `worktree-agent-a988afaa1cd2adb10`): `zopfli_dp_tt`, one tile per 8 lanes of a wave32, no barriers / atomics, bit-exact. Throughput path: match-v5-new waves of 8 (~4,096 tiles in flight) q10 56.5 / q11 18.9 MB/s; json-batch waves of 32 63.6 / 25.9 MB/s; latency-bound below ~2,000-4,000 tiles (a single 116 KiB stream 12x slower than zopfli_dp).
- Next (user decision): merge Track 2 with an automatic selector: compress_batch's auto wave size W targets ~4,096 tiles in flight (clamped by the VRAM budget, tt scratch counted in reserve / the VRAM cap), so ~1 MiB streams pick W ~ 8 and ~350 KiB streams W ~ 24-32; below the tile threshold (small batches, single files) the f9 zopfli_dp. Lavapipe gate + full GPU golden (0 differences) before the merge.
- Then on match-v5-new: block_size = 2 MiB, and 4 / 8 KiB q11 tiles at ~4,000 tiles in flight (W ~ 16 / 32) for q11's 101.67 % gap.
- After the selector is merged and verified bit-exact (a clean checkpoint): green light for non-bit-exact, ratio-neutral speedups (e.g. libbrotli-style long-match interior skipping in zopfli_dp_tt, dropping tie-break key bookkeeping for occupancy, block_size 2 MiB, 4-8 KiB q11 tiles) provided libbrotli decode stays byte-identical and the ratio stays within the gates; output-changing defaults wait for the user. Pause after the selector + live-data follow-up report.

### Phase D Track 2 merged (2026-12-09): automatic DP kernel selector, auto wave size (bit-exact checkpoint 782c91f)
- Default: per DP submission zopfli_dp_tt (8 lanes per tile, docs/bench/m7-phase-d-track2.md) when it holds >= 1,792 (q10) / 2,304 (q11) tiles (measured crossover vs f9: RX 9060 XT ~1,070 / ~1,310, igpu-host's Radeon 8060S ~1,610 / ~2,060; the larger + ~10 %), else the f9 zopfli_dp. compress_batch's wave size defaults to automatic (Options::wave_size 0): size-sorted streams up to ~4,096 DP tiles per meta-block round, at most 64 streams, tt scratch counted in the device budget (a round that does not fit runs f9). zopfli_dp_tt_l8 is an installed / embedded production shader.
- dGPU, all bit-exact (golden 0 differences): match-v5-new q10 41.3 -> 60.1 MB/s, q11 14.4 -> 20.1 MB/s (W 24 max, peak 3.4-3.6 GiB vs ~2.0); json-batch q10 38.8 -> 64.3, q11 15.9 -> 26.6 (W 53). A single 116 KiB stream stays on f9 (unchanged latency). Caveats: batches of small streams use 1.7-3x the device memory (auto W counts tiles, not bytes); Compressor::reserve with wave 0 sizes for the auto W (single-stream callers should pass wave = 1).
- Stage B (iGPU, opt-in, output changes): block_size 2 MiB q10 99.19 -> 99.04 % of libbrotli, q11 101.67 -> 101.55 %, +4 % MB/s; q11 8 KiB tiles 100.71 % on match-v5-new at ~4,000 tiles in flight (16.0 MB/s, 11 GiB peak, 434-483 ms submissions), 4 KiB 101.03 %.
- Next (user green light after this checkpoint): stage C, non-bit-exact ratio-neutral speedups, opt-in only, libbrotli decode byte-identical, ratio within the gates; output-changing defaults wait for the user.

### Phase D stage C and new defaults (2026-12-09, user decision): block_size 2 MiB, q9 R 128 / K 8, VK_EXT_memory_budget
- Stage C (docs/bench/m7-phase-d-stage-c.md, merged opt-in): light long-match interior skipping in zopfli_dp_tt (`zopfli_tt_skip` L + `zopfli_tt_skip_mode` 1) is ratio-neutral at L = 192 (match-v5-new +0.02 / +0.03 points, json-batch / Silesia / web within 0.02); with block_size 2 MiB the best combination (dGPU match-v5-new 64.8 / 23.4 MB/s vs 59.8 / 20.1, Silesia 41.2 / 22.4 vs 29.8 / 14.5, peak 6.5 GiB, max submission 94 ms). Rejected: full (libbrotli-style) skip (never ratio-neutral), dropping the tie-break key (no occupancy / speed gain at 96 VGPRs), 8 KiB q11 tiles (320-480 ms submissions); 4 KiB q11 tiles stay opt-in (-0.64 points at q11 but 217 ms submissions on the dGPU, -4 % MB/s). Auto W caps multi-meta-block waves at 8 streams beyond 64 MiB of input.
- New defaults (output-changing; golden regenerated once as tests/golden/m7-phase-d-defaults.tsv):
  - `Options::block_size` 1 MiB -> 2 MiB (all qualities; CLI `--block` default follows). Ratio better on every corpus (match-v5-new q10 99.19 -> 99.06 %, q11 101.67 -> 101.55 %), Silesia peak 10.1 -> 6.0 GiB.
  - q9 match finder R 512 -> 128, K 8 (match-v5-new 56.4 -> 93.7 MB/s at 104.98 -> 109.54 % of libbrotli -9; Silesia 98.24 %, web 98.10 %); fixes the q9-slower-than-q10 inversion. No further q9 shader work.
  - Batch sizing uses VK_EXT_memory_budget when available: budget = min(heap size or VBR_MAX_VRAM_MB, in use + the DEVICE_LOCAL heaps' heapBudget - heapUsage), queried live (`Context::memory_available_bytes`); falls back to the heap size without the extension or with VBR_NO_MEMORY_BUDGET=1. Output-neutral.
  - Light skip L = 192 stays opt-in (`--copt zopfli_tt_skip=192 --copt zopfli_tt_skip_mode=1`): only zopfli_dp_tt skips, f9 rounds do not, so with skip on a stream's bytes depend on its batch (6-8 json-batch streams differ between batch and single runs; all decode correctly).
- Verified checkpoint (2026-12-09): iGPU gate m2def PASS (q9 / q10 / q11, validation 0 errors, no amdgpu lines); dGPU RX 9060 XT (one session): new golden 2,691 streams (changed vs m7-phase-b: q9 880, q10 23, q11 23); f9-only with VK_EXT_memory_budget off reproduces it (0 differences); old golden with --block-size 1048576 (q10 / q11, 1,794 streams) and --block-size 1048576 --match-r 512 (q9, 897) 0 differences, so nothing else changed. Final defaults (% of libbrotli, MB/s): match-v5-new q9 109.50 % / 99.7, q10 99.04 % / 62.5, q11 101.55 % / 21.3; json-batch q9 104.44 / 86.5, q10 97.74 / 63.8, q11 100.67 / 26.6; Silesia q9 98.19 / 69.9, q10 100.44 / 40.5, q11 101.48 / 20.2; web q9 98.08 / 39.2, q10 99.73 / 29.6, q11 100.64 / 16.1. Max submission 97 ms; peak q10 / q11 <= 6.5 GiB; q9 Silesia 9.6 GiB (q9 keeps W = 8 large-file waves; on smaller cards the budget lowers W, output unchanged).
- **Follow-up (Fix A, deferred by the user):** implement the same light interior skip (L = 192) in the f9 zopfli_dp (`zopfli_dp.glsl`, all f9 variants) so f9 and zopfli_dp_tt produce bit-identical output with skip on; then the skip can become a batch-independent default (expected +3 % q10 / +10 % q11 MB/s on match-v5-new over block_size 2 MiB alone). Estimate ~1.5-2 days shader work + ~0.5 day gates / golden. Alternative (not chosen): run zopfli_dp_tt for every round when skip is on (slower below the tt crossover).

### Fewer CPU <-> GPU round trips, Tier 1: queued submissions (2026-12-09, user request; bit-exact)
- `Context::submit_queued` / `wait_queued` / `poll_queued`: a command buffer per submission on the timeline semaphore, no host wait; each one starts with a full barrier against earlier queue work and is bracketed by GPU timestamps (its GPU time goes to a callback when it retires). The Compressor queues every submission and syncs only right before a readback: the index heavy counts (sorted candidate ranges), the analysis info after the tail, each block-split / cluster step, the context totals, the phase-C tree-serializer results / finished-stream summaries, the output download. Command buffers keep their < 100 ms chunking. `Options::profile` keeps one query segment per submission (several in flight); `max_submit_ms` / `gpu_ms` are now per-command-buffer GPU timestamps (464d6a4: wall clock per blocking submission incl. recording + wait). BatchStats::queue_waits / Wave::round_trips added; bench waves table has "of which queue waits / wave".
- Queue depth 2 (`kQueueDepth`, `VBR_QUEUE_DEPTH` overrides, 0 = unlimited; `VBR_SUBMIT_SYNC=1` = wait after every submission): deeper queues ran the GPU kernels slower on igpu-host's Radeon 8060S (match-v5-new q11: depth 2 17.2 MB/s, 4 17.0, 16 16.2, unlimited 15.7, blocking 16.9; same ~2.7 GHz clocks, lower GPU power, so stalls rather than throttling; the slower stages were exactly the queued ones). With depth 2 the next command buffer is always queued, so the GPU does not idle; the host still blocks before queueing a third (counted as queue waits).
- igpu-host iGPU (gate t1d PASS q9 / q10 / q11, validation 0 errors, no amdgpu lines; test_compress --quick q9 / q10 / q11 PASS with validation; golden m7-phase-d-defaults 2,691 streams 0 differences), 464d6a4 -> Tier 1, two alternating rounds: match-v5-new q10 50.1-50.9 -> 52.5-52.7 MB/s, q11 16.8 -> 17.2; json-batch q10 54.9-55.0 -> 56.0-56.8, q11 22.1-22.2 -> 22.4. Host waits / wave (match-v5-new q10) 35.9 -> 33.8, of which readback syncs 12.3 and queue waits 21.5; other/host 1.61-1.85 -> 0.92-0.97 ms/MB (q11 3.0 -> 0.95, json-batch q10 2.2 -> 1.6-1.8). dGPU RX 9060 XT (one session, d36a6ca): golden 2,691 streams 0 differences, no amdgpu lines; speed-neutral, host time down: match-v5-new q10 62.8-63.1 -> 63.1-63.2 MB/s, q11 21.3-21.4 -> 21.4; json-batch q10 63.6-64.2 -> 64.2-64.6, q11 26.6 -> 26.7-26.8; other/host match-v5-new q10 0.59-0.60 -> 0.47-0.51 ms/MB, q11 0.68-0.74 -> 0.49-0.51, json-batch q10 0.98-1.09 -> 0.80-0.93, q11 1.10-1.20 -> 0.85-0.87; max submission 97.0-97.5 ms (464d6a4, wall) vs 97.2-97.4 ms (GPU timestamps). Queue depth 0 / 4 / 2 within noise on the dGPU (depth unlimited: max submission 99.9 ms), so depth 2 stays.
- **Next (Tier 2):** BlockSplitter::cluster's ~5-6 host-polled convergence steps per wave toward one submission (iteration batch sized so typical waves converge in one indirect-dispatch submit; follow-up submit only if a job has not converged; COMPUTE_SHADER -> DRAW_INDIRECT / INDIRECT_COMMAND_READ barriers kept).

### Fewer CPU <-> GPU round trips, Tier 2: one-step histogram clustering (2026-12-09; bit-exact)
- Measured first (trace on igpu-host, Tier 1): every context-map cluster job was a single-group final level (c = 6..144 histograms on match-v5-new, mean 97; <= 111 on json-batch; no multi-group level), taking start (1) + level chunks 32 / 64 / 128 (2-3) + compact (1) + final (1) = 4-6 steps; the groups need c - (final clusters) + 1 greedy steps (mean c - 12).
- BlockSplitJob (src/host/block_splitter.cpp): a level records its whole bound of greedy steps at once (a group of S clusters is done within S selects: each merges or ends the group), capped at 512 per submission for a single group (only c in 513..1024 takes a follow-up step, which records the rest of the bound; then non-convergence throws). Selects after convergence stay GPU-side no-ops (cselect exits on gstate.done; the single-group cpairs ROW dispatch is indirect from BsState::cpairs_args, zeroed by cselect when done; every indirect read follows a COMPUTE -> DRAW_INDIRECT / INDIRECT_COMMAND_READ barrier, cs_barrier or the replay's full barrier). The level's compaction (labels resolve + ccompact) and, after the final level, stage 4 (block_split_final; FINAL_TYPES takes c = VBR_BS_NONE -> BsState::num_clusters) are recorded in the same submission, speculatively: the host uses them only if the readback shows every group done (it checks num_clusters == sum of alive counts), else the next step re-runs them; they write nothing the level reads (FINAL_TYPES clamps its slot reads so a non-converged run stays in range). Cluster mode (BlockSplitter::cluster / start_cluster) records its start in the first stage-3 step (nothing to read back). Split mode keeps its start / merge-round steps and gains the fused compaction + final (q9 micro-block splitter).
- Result: <= 1024 histograms (all measured waves) cluster in ONE submission + host round trip; cluster submission <= 9 ms on igpu-host's iGPU (24 streams; start ~3 ms + ~100-144 selects); max submission unchanged.
- igpu-host iGPU (gate t2cg PASS q9 / q10 / q11, validation 0 errors, no amdgpu lines; test_compress --quick q9 / q10 / q11 PASS, validation 0; test_block_split OK; golden m7-phase-d-defaults 2,691 streams 0 differences), 464d6a4 (1 round) -> Tier 1 -> Tier 1 + Tier 2 (2 alternating rounds): match-v5-new q10 50.8 -> 52.4-52.7 -> 52.9 MB/s, q11 16.9 -> 17.2 -> 17.2-17.3; json-batch q10 54.8 -> 55.9-56.6 -> 56.0-56.1, q11 22.2 -> 22.4 -> 22.4. Cluster steps / wave 6.1 -> 6.1 -> 1.0 (match-v5-new q10; q11 5.9 -> 1.0; json-batch 5.0 -> 1.0); host waits / wave 35.9 -> 33.8 -> 28.8 (queue waits 21.5 unchanged); other/host 1.62 -> 0.96-0.98 -> 0.89-0.92 ms/MB (json-batch q10 2.21 -> 1.66-1.79 -> 1.70-1.73). Throughput gain is small on the iGPU (the Tier 1 queue already hid most of the GPU idle of those round trips). q9 json-batch (1 round each, Tier 1 -> Tier 2; the micro-block splitter uses the fused compaction + final too): 87.3 -> 94.2 MB/s, split steps / wave 4.6 -> 2.6, cluster 5.0 -> 1.0, host waits 18.7 -> 12.7, other/host 1.30 -> 0.96 ms/MB.
- dGPU RX 9060 XT (one session, merged f8226e0): golden 2,691 streams 0 differences, no amdgpu lines. 464d6a4 -> Tier 1 -> Tier 1 + Tier 2 (two alternating rounds): match-v5-new q10 62.9 / 62.9 -> 63.3 / 63.1 -> 63.6 / 63.6 MB/s, q11 21.4 / 21.3 -> 21.4 / 21.4 -> 21.4 / 21.4; json-batch q10 63.9 / 64.0 -> 64.7 / 64.4 -> 64.3 / 64.6, q11 26.6 / 26.6 -> 26.8 / 26.8 -> 26.8 / 26.8; json-batch q9 (one round) 86.3 -> 87.2 -> 93.5. Host waits / wave (match-v5-new q10) 35.9 -> 33.8 -> 28.8 (readback syncs 35.9 -> 12.3 -> 7.3; queue waits 21.5), json-batch q9 20.7 -> 18.7 -> 12.7; other/host match-v5-new q10 0.57-0.66 -> 0.48-0.53 -> 0.43-0.48 ms/MB, q11 0.72-0.76 -> 0.50-0.55 -> 0.45-0.46, json-batch q9 1.30 -> 1.20 -> 0.94. Block-split + cluster GPU time unchanged (match-v5-new q10 2.01 -> 1.94 ms/MB). Max submission 96.9-98.2 ms at q11 (one Tier 1 round 117.5 ms, not repeated in its second round; GPU timestamps include other contexts' work on the desktop GPU), cluster submissions far below. Untested path: single-group final levels of 513-1024 clusters (follow-up submit); none occurred in the corpora.

### Phase C heads-up (record only; NOT part of Phase B)
After Phase B locks the general-purpose encoder (defaults stay 100 % workload-agnostic for Silesia, web and arbitrary inputs), explore an opt-in workload-specialized advisor: `Compressor::Options::advisor` (default `none`), CLI/bench `--advisor packed-json` / weights blob. Idea: one tiny baked-weight micro-MLP (~300-500 weights, plain portable GLSL, no cooperative_matrix; inputs = match geometry + coarse character classes only, so it cannot overfit to strings/usernames) for candidate scoring / DP edge pruning, plus small pre-learned context-aware cost tables (aim: remove q11's second DP pass). Validate offline in Python on held-out matches (real .br KiB/pair, username-scramble test, v4 -> v5 transfer test) after Phase B's candidate/DP layout is final, before any shader code. Phase B must keep the candidate-scoring and DP-cost interfaces clean enough to plug this in.

### Milestone 7: Cross-Vendor Hardening & Adversarial Fuzzing
- **Tasks:** Tune `subgroupSize` paths (32 NVIDIA vs. 64 AMD), clamp all GPU buffer writes against malformed bitstreams (out-of-bounds distance, truncated streams, over-subscribed Huffman trees), and run 24h differential fuzzing (`libbrotli` <-> Vulkan).
- **Gate:** Zero GPU device lost (`VK_ERROR_DEVICE_LOST`) or OOB validation errors on mutated/corrupted inputs; final throughput (MB/s) and ratio (%) benchmark report against CPU `brotli -9/-10/-11`.
