# Milestone 7 Phase D, Track 1: zopfli_dp profile (D.0) and barrier-reduced bit-exact kernels (2026-12-08)

Scope (PLAN.md "Phase C results and decision", Track 1): profile the production DP kernel
(`src/shaders/compress/zopfli_dp.glsl`, `zopfli_dp_i64` on the RX 9060 XT) in the production configurations, then
evaluate removing barriers from it, bit-exact. Every new kernel is **opt-in** (`Compressor::Options::zopfli_dp_fast`,
default 0); the production SPIR-V is byte-identical to HEAD 970f4c2 (all 140 previously built .spv compared) and no
default changed.

**Summary.**

- **D.0: the DP is not barrier-bound.** With a low-overhead cycle clock (+3.5 % DP time) the production kernel spends
  ~13,100 (q10) / ~17,800 (q11) shader cycles per 4-node chunk per subgroup. Barrier waits are 25 % (q10) / 31 % (q11)
  of that, and they are mostly **load imbalance** between the four chunk nodes (the straggler changes per phase:
  node 2 in X1 because it also runs the candidate prefetch, nodes 2 / 3 in X2 and the short copies, node 3 in the
  edge scan), not barrier latency. 70-75 % is per-subgroup work that every subgroup repeats: the serial phase X
  (24 %), ring probes (14-15 %), the edge-segment scan (17-23 %) and the relaxation itself (phase A, 10 %).
  Removing barriers does not convert their waits into throughput: four workgroups share each SIMD, so a
  waiting subgroup's slot is used by other workgroups anyway.
- **Track 1 candidates as specified:** only candidate 1 (short_mask == 0 specialization, fused X1 + X2, no barrier 1)
  pays: q10 DP **16.88 -> 15.23 ms/MB** (-9.8 %), end-to-end 36.9 -> 39.3 MB/s. Candidate 2 (no s_dist / phase C /
  barrier 4) and candidate 3 (subgroup-local ring probes, no barrier 2) are bit-exact but **slower** (+8..13 % and
  +4..8 % DP time): the work they add to every subgroup (distance derivation with global loads and ring walks;
  redundant per-subgroup probes, 16 shuffles, 96 VGPRs) costs more than the barrier and phase C they remove, and
  the higher occupancy of the 24 KiB variants (5 instead of 4 workgroups per WGP) does not help. The 1-barrier
  q10 kernel (all three) is 8 % slower than production.
- **Added candidate (fast bit 8, UNI):** the profile says the cost is wave-uniform work done on 64 VALU lanes, so
  `-DVBR_ZP_UNI` reads every wave-uniform shared value through `subgroupBroadcastFirst` (phase X, the ring walk,
  the candidate / probe segment tables of the scan). The compiler then runs those chains on the SALU (VALU
  instructions 3,481 -> 2,789, RADV's inverse-throughput estimate 23,103 -> 13,083 for the q10 kernel). Bit-exact,
  no barrier change, and it helps q11 too. **f9 = NOSHORT + UNI: q10 DP 14.00 ms/MB (-17 %), 41.3 MB/s (+12 %);
  q11 (UNI alone) 44.12 ms/MB (-6 %), 14.37 MB/s (+4 %)**; json-batch q10 14.16 ms/MB / 38.7 MB/s, q11 43.24 /
  15.9 MB/s. Option A lavapipe gate PASS; GPU golden 0 differences (2,691 streams).
- **Recommendation:** make `zopfli_dp_fast = 9` (NOSHORT when short_mask == 0, plus UNI; q11 automatically runs the
  UNI kernel with short copies) the default after review; drop NODIST and SGPROBE (keep them opt-in or delete).

## Setup

- RX 9060 XT (gfx1200, RADV, wave64 compute: subgroup 64), `scripts/res_run.sh --gpu`, no other GPU load during the
  timing runs (global GPU lock); after every GPU run `journalctl -k | grep amdgpu`: no faults / resets / timeouts.
- Corpora: **match-v5-new** (1,000 production streams, 1008.9 MB; `bench_compress --prod-dir ... --no-silesia
  --no-web --no-match --no-batch --quality 10,11 --batch 8 --threads 0 --no-tier2 --no-sync-stats --profile`) and
  **json-batch** (`--no-silesia --no-web --only json-batch`, 3,774 streams, 851.1 MB). DP ms/MB = the "zopfli dp"
  GPU-timestamp stage / input MB; end-to-end MB/s = wall clock of `compress_batch` (bench "[raw ...]" line).
  Same-day reference = the unmodified kernel in the same session (three runs: 16.85 / 16.86 / 16.88 ms/MB q10,
  46.89 / 46.87 / 46.96 q11 on match-v5-new; C.0 had 16.84 / 46.65).
- Every configuration (binary + SPIR-V + options) first passed lavapipe **with validation** on the remote pool
  (igpu-host / cpu-9950x3d, `rlvp.sh`): test_zopfli CPU-reference checks of every variant and flavour, bench_compress
  `--validation` on a fixed sample (3 match-v5-new streams incl. a 2.5 MB two-block stream, 2 + 2 match-v4 / v5
  pairs, q10 + q11), and the Option A gate for the proposed kernels. GPU runs use the frozen snapshot
  `build-d/snap-d0c` that was pushed as the validated bundle `d0c` (runs before that used the validated `d0b` build;
  same SPIR-V for every kernel measured there).

## D.0: profile of the production kernel

Tooling (all diagnostic, off by default): `ZopfliVariant::prof` / `Options::zopfli_prof` (bench `--copt
zopfli_prof=1|2`, test_zopfli `--prof` / `--profc`) compiles zopfli_dp with `-DVBR_ZP_PROF`: every subgroup sums the
clock deltas of 15 phase slots over all its tiles into a buffer (`ZopfliParser::read_prof`; bench prints a
"[zpprof corpus qN]" line). The device clock is enabled only with `VBR_SHADER_CLOCK=1` (set automatically by those
flags; `VK_KHR_shader_clock`). Slots: setup, X1 (+ short copies of nodes 0 / 1 + candidate prefetch, which in
production runs in X1 on node 2's lanes), barrier 1 wait, X2 + ring walk, ring probes, short copies of nodes 2 / 3,
barrier 2 wait, store resolved + edge scan ("scan"; the old "ecount"), phase A ("Aown"), barrier 3 wait ("Await"),
phase C, barrier 4 wait, backtrack + output.

- `zopfli_prof=1` (device **realtime** clock, `clockRealtimeEXT`, 100 MHz) is unusable for this kernel: each read
  costs ~0.7 µs and serializes the subgroup, the DP becomes 3.3x slower (56.4 ms/MB q10). Discarded.
- `zopfli_prof=2` (**subgroup cycle clock**, `clockARB`) costs +3.5 % DP time (17.45 vs 16.88 ms/MB q10, 48.0 vs 47.0
  q11): this is the profile below. Units: shader cycles per 4-node chunk per subgroup (8 subgroups of 64 lanes per
  workgroup = 2 per chunk node), mean over the node's subgroups; share = of the subgroup's total DP time.

### match-v5-new (production defaults: q10 match_k 4, match_r 64, max_zopfli_len 64, short_mask 0, 1 pass; q11 match_r 512, max_zopfli_len 150, short_mask all, 2 passes)

| slot | q10 cycles/chunk node 0 / 1 / 2 / 3 | q10 share | q11 cycles/chunk node 0 / 1 / 2 / 3 | q11 share |
|---|---|---:|---|---:|
| setup (per tile, amortized) | 11 / 11 / 11 / 11 | 0.1 % | 13 / 13 / 13 / 13 | 0.1 % |
| X1 (nodes 0, 1; node 2: + candidate prefetch) | 1516 / 1551 / 2009 / 1430 | 12.5 % | 2383 / 2466 / 2175 / 1441 | 11.9 % |
| **barrier 1 wait** (~zopfli_dp.glsl X1 -> X2) | 1206 / 1170 / 726 / 1272 | **8.4 %** | 1188 / 1116 / 1392 / 2109 | **8.2 %** |
| X2 + ring walk | 1242 / 1266 / 1746 / 1843 | 11.7 % | 1514 / 1538 / 2037 / 2144 | 10.2 % |
| ring probes | 1845 / 1943 / 1944 / 1991 | 14.8 % | 2375 / 2508 / 2521 / 2574 | 14.0 % |
| short copies nodes 2, 3 | 78 / 71 / 234 / 235 | 1.2 % | 78 / 71 / 1117 / 1144 | 3.4 % |
| **barrier 2 wait** (after the probes) | 1387 / 1273 / 614 / 494 | **7.2 %** | 3574 / 3414 / 1869 / 1691 | **14.8 %** |
| store resolved + edge scan | 2815 / 2911 / 3075 / 3198 | 23.0 % | 2850 / 2947 / 3119 / 3255 | 17.1 % |
| phase A (relaxation, 64-bit atomicMin) | 1259 / 1258 / 1291 / 1332 | 9.8 % | 1712 / 1856 / 1919 / 1989 | 10.5 % |
| **barrier 3 wait** (after phase A) | 1290 / 1195 / 996 / 837 | **8.3 %** | 1568 / 1327 / 1090 / 888 | **6.8 %** |
| phase C (winner's distance) | 265 / 268 / 273 / 276 | 2.1 % | 316 / 334 / 343 / 347 | 1.9 % |
| **barrier 4 wait** (after phase C) | 102 / 100 / 98 / 98 | **0.8 %** | 178 / 160 / 155 / 154 | **0.9 %** |
| backtrack + output (per tile) | 41 | 0.3 % | 40 | 0.2 % |
| total per subgroup | 13,057 cycles/chunk | | 17,788 cycles/chunk | |
| bench DP (unprofiled) | **16.88 ms/MB** | | **46.96 ms/MB** (2 passes) | |

json-batch (q10 12,902 / q11 17,274 cycles per chunk) has the same shares within 0.5 points (barriers 1-4:
8.4 / 7.6 / 8.4 / 0.8 % at q10, 8.4 / 15.4 / 7.1 / 0.8 % at q11; scan 22.9 / 17.3 %; probes 14.6 / 13.9 %).

Reading:
- Barrier waits total 24.7 % (q10) / 30.7 % (q11). Barrier 4 is negligible (phase C finds its winner fast); barriers
  1-3 are 7-15 % each and their pattern is imbalance: at barrier 1 node 2 waits least (it runs the 36-thread
  candidate prefetch in X1), at barrier 2 nodes 0 / 1 wait for nodes 2 / 3 (X2 + ring walk run longer for the later
  nodes; at q11 the short copies of nodes 2 / 3 add ~1,100 cycles), at barrier 3 nodes 0 / 1 wait for node 3 (most
  edges).
- Barrier 2 at q11 (14.8 %) is the largest single wait: the nodes 2 / 3 short copies (`short_eval`, 64 lanes,
  two 4-byte loads each, shared or global memory) are on the critical path.
- The relaxation (phase A) is only ~10 %; the per-chunk fixed work (X, ring walk, probes, segment scan: 60 %+) is
  what an edge-pruning advisor cannot remove (consistent with C.1: pruning edges barely moved the DP).
- Occupancy (RADV gfx1200 shader stats, compiled on the RADV null winsys, no GPU access): production zopfli_dp_i64
  60 VGPRs, 31,924 B declared shared memory = 32,768 B allocated, so **4 workgroups per WGP** (128 KiB LDS) = 8
  wave64 per SIMD32 out of 16 possible by VGPRs: LDS-limited. 8,750 instructions (VALU 4,174, SALU 1,700).

## Track 1 variants

`ZopfliVariant::fast` / `Options::zopfli_dp_fast` (bench `--copt zopfli_dp_fast=N`, test_zopfli `--fast N`) is a mask;
each kernel is a separate SPIR-V `zopfli_dp[_i64]_f<N>` (tests/zopfli/CMakeLists.txt, built for N = 1..9):

- **1 NOSHORT** (candidate 1): compiled without short copies; X1 + X2 fused (all 4 nodes in one pass), no barrier 1,
  no s_sb / s_rg. Only valid for short_mask == 0, so `record_dp` uses it only then and falls back to the same mask
  without bit 1 (q11 = short_mask all runs the f<N - 1> kernel; f1 alone = the production kernel at q11).
- **2 NODIST** (candidate 2): no s_dist (8.7 KiB), no phase C, no barrier 4. The key becomes an order-isomorphic
  (tag 10 bits | len 12 | cand 4 | sub 6) with sub = ring probe r / short candidate idx, so the winner of a node
  identifies its distance: candidate slot k -> the candidate's distance (global load), dictionary -> marker, ring /
  short -> entry of ring(src) (walk of P). The backtrack derives the output distance from the resolved (L, P):
  copy src -> j has distance L(j) if P(j) == src, else L(src) (short code 0); dictionary -> dcands token. Path marks
  use the free bit 15 of the info word.
- **4 SGPROBE** (candidate 3): ring probes computed by every subgroup of the node (npl = S/16 lanes per probe, or
  16/S probes per lane for S = 8; cluster min with shuffleXor; 16 shuffles gather the lengths into 8 packed
  registers), short copies of nodes 2 / 3 likewise (subgroupMin), so no barrier 2. The resolved chunk is then
  stored one chunk later (barrier 2 also protected that), chunk c - 1 is read from registers.
- **8 UNI** (added, see the profile): wave-uniform shared reads through `subgroupBroadcastFirst` (scalar registers).
- Every kernel exists in both flavours (zopfli_dp_i64 = production on the RX 9060 XT; zopfli_dp portable, which keeps
  its phase B + barrier). The prof kernels exist for every N (`_f<N>_prof`, `_f<N>_profc`).

### Results (DP stage ms/MB, end-to-end MB/s; same-day reference = f0)

Barriers per chunk = zopfli_dp_i64 at q10 (short_mask 0) / q11 (short_mask all); the portable flavour has one more
(phase B). LDS = allocated shared memory; WG/WGP = workgroups per WGP (128 KiB LDS; VGPRs allow 16 wave64 per SIMD
in every variant).

| fast | variant | barriers / chunk q10 / q11 | LDS B | VGPRs | WG / WGP | v5-new q10 DP | v5-new q11 DP | jb q10 DP | jb q11 DP | v5-new MB/s q10 / q11 | jb MB/s q10 / q11 | bit-exact (CPU ref, lavapipe) | gate / golden |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| 0 | production | 4 / 4 | 32,768 | 60 | 4 | 16.88 | 46.96 | 17.14 | 45.79 | 36.91 / 13.80 | 34.62 / 15.26 | yes | golden 0 diff (off) |
| 1 | NOSHORT | **3** / 4 | 32,768 | 60 | 4 | **15.23** | 46.95 | **15.47** | 45.89 | **39.30** / 13.80 | **36.77** / 15.23 | yes | gate PASS, golden 0 diff |
| 2 | NODIST | 3 / 3 | 24,576 | 60 | 5 | 19.07 | 50.37 | 19.34 | 49.71 | 34.16 / 13.18 | 32.22 / 14.39 | yes | gate PASS |
| 3 | NOSHORT+NODIST | 2 / 3 | 24,576 | 60 | 5 | 17.35 | 50.35 | 17.57 | 49.64 | 36.29 / 13.19 | 34.16 / 14.41 | yes | gate PASS |
| 4 | SGPROBE | 3 / 3 | 31,744 | 96 | 4 | 18.18 | 51.64 | - | - | 35.22 / 12.97 | - | yes | - |
| 5 | NOSHORT+SGPROBE | 2 / 3 | 31,744 | 72 / 96 | 4 | 15.99 | 51.58 | - | - | 38.18 / 12.98 | - | yes | - |
| 6 | NODIST+SGPROBE | 2 / 2 | 24,576 | 96 | 5 | 20.32 | 54.74 | 20.60 | 53.29 | 32.79 / 12.47 | 30.92 / 13.68 | yes | - |
| 7 | all three | **1** / 2 | 24,576 | 60 / 96 | 5 | 18.23 | 54.73 | 18.35 | 53.28 | 35.16 / 12.47 | 33.24 / 13.69 | yes | gate PASS |
| 8 | UNI | 4 / 4 | 32,768 | 96 | 4 | 15.63 | **44.17** | 15.75 | **43.28** | 38.66 / **14.35** | 36.51 / **15.85** | yes | - |
| 9 | **NOSHORT+UNI** | 3 / 4 | 32,768 | 96 | 4 | **14.00** | **44.12** | **14.16** | **43.24** | **41.28 / 14.37** | **38.73 / 15.86** | yes | gate PASS, golden 0 diff |

(f2-f6 match-v5-new rows: build `d0b`, same SPIR-V and same day as reference runs 16.86 / 46.87; f4 / f5 were not
run on json-batch after their match-v5-new result.) Output sizes are identical in every row (q10 99.19 % / q11
101.67 % of libbrotli on match-v5-new, json-batch 97.74 / 100.67 %).

Cycle profile after the change (match-v5-new, cycles per chunk per subgroup): f1 q10 11,797 (barrier 1 gone; the
fused X costs 1,965-2,869, barrier 2 wait rises to 13.4 % because node 2 still carries the prefetch); f9 q10
11,027 (X2 + ring walk 1,243 -> 486-522, scan 2,815-3,198 -> 2,104-2,217); f9 q11 16,914 (scan 2,428-2,565, ring
walk 1,416-2,069).

Why candidates 2 and 3 lose:
- NODIST removes 3 % (phase C + barrier 4) but adds, per chunk and in every subgroup, up to four dependent
  distance derivations at the start of X (global candidate load and / or a P-chain walk in shared memory) on the
  serial path; 25 % fewer LDS bytes give 5 instead of 4 workgroups per WGP, which does not help an issue-bound SIMD.
- SGPROBE removes barrier 2 (7 % q10, 15 % q11 of waiting) but every subgroup now runs all 16 probes itself (4 lanes
  per probe instead of 8, so twice the loop iterations), 16 shuffles, the nodes 2 / 3 short copies twice, and the
  extra registers (96 VGPRs); the waiting it removes is imbalance that reappears at barrier 3.

## Verification

- CPU reference (test_zopfli, every stage GPU == CPU: tile paths, seams, tokens, literals, histograms, cost tables),
  lavapipe with validation, remote pool: synthetic inputs (random / zeros / text / mixed, 0 B - 1 MiB, q10 + q11) +
  6 match-v5-new streams (0.6-2.5 MB, 7.4 MB) in the production DP configuration (`--K 4 --maxz10 64 --smask10 0
  --maxz11 150`; q11 short_mask all): **f0..f9, both flavours (i64 / portable), and the profiled kernels: all PASS,
  0 validation errors** (lavapipe subgroup 8 exercises the S < 16 paths of SGPROBE).
- bench_compress `--validation` (lavapipe, sample above, q10 + q11, decode-verified): f0..f9 and the profiled
  kernels: 0 validation errors, identical sizes.
- Option A lavapipe gate (`rlvp/lvp_gate.sh`, Silesia 2.5 MB x 12 + web30 + match-v4 35 / v5 15, q9 / q10 / q11):
  f1, f9 (bundle d0c) and f2, f3, f7 (d0b): **PASS** (0 validation errors, 0 verification failures).
- GPU golden (`bench_compress --golden-check tests/golden/m7-phase-b-defaults.tsv --quality 9,10,11 --match-sample-v4
  500 --match-sample-v5 240 --no-batch`, 2,691 streams, snapshot d0c): knob off **0 differences**, `zopfli_dp_fast=1`
  **0 differences**, `zopfli_dp_fast=9` **0 differences**. No amdgpu faults / resets in `journalctl -k` during any
  GPU run of this phase.

## Recommendations

1. Make **`zopfli_dp_fast = 9`** the default (q10: NOSHORT + UNI; q11: UNI, chosen automatically by short_mask):
   q10 match-v5-new 36.9 -> 41.3 MB/s, q11 13.8 -> 14.4 MB/s, json-batch 34.6 -> 38.7 / 15.3 -> 15.9 MB/s,
   bit-exact. Needs the user's approval (Phase D pause).
2. Do not adopt NODIST or SGPROBE; the "1 barrier per chunk" goal is reachable (f7) but slower. Keep them opt-in for
   Track 2 comparisons or delete them later.
3. Next bit-exact steps the profile points at (not done here): move the 36-thread candidate prefetch off node 2's
   critical X path (it makes node 2 the barrier straggler: X1 2,009 vs ~1,500 cycles), shorten the per-lane edge
   scan (still ~20 % after UNI; a per-subgroup segment prefix table would replace 25 per-lane iterations), and the
   ring probes (15 %: two global loads per lane when the ring distance points before the tile domain).
4. Since the DP is bound by work every subgroup repeats per chunk, Track 2's one-thread-per-tile direction removes
   exactly that redundancy; compare it against f9, not f0.

## Risks

- UNI relies on a subgroup lying inside one chunk node's 128 lanes (subgroup size 8..128 and consecutive
  invocation-to-subgroup mapping for a 1-D workgroup, true for RADV and lavapipe; the parser refuses subgroup sizes
  outside 8..128). A driver that mapped invocations otherwise would break bit-exactness (the golden check would
  show it).
- NOSHORT is selected by short_mask == 0 in `record_dp`; any caller passing short_mask != 0 automatically gets the
  short-copy kernel.
- The profile variant needs `VK_KHR_shader_clock`; the realtime clock perturbs timing 3.3x (use `zopfli_prof=2`).

## Code (commits on this branch, defaults unchanged)

- `src/shaders/compress/zopfli_dp.glsl`: production `main` unchanged in SPIR-V (only `-DVBR_ZP_PROF` points moved);
  a second `main` for the fast variants (`#ifdef ZP_FAST`); prof_write.
- `tests/zopfli/zopfli_parser.{h,cpp}`: `ZopfliVariant::fast` / `prof`, `ZopfliFast`, `dp_short` pipeline,
  `reset_prof` / `read_prof`; `tests/zopfli/CMakeLists.txt`: the f1..f9, `_prof`, `_profc` SPIR-V.
- `src/host/compressor.{h,cpp}`: `Options::zopfli_dp_fast`, `zopfli_prof`, `BatchStats::zp_prof`.
- `src/host/vk_context.{h,cpp}`: `VK_KHR_shader_clock` only with `VBR_SHADER_CLOCK=1` (`DeviceInfo::shader_*_clock`).
- `tests/bench/bench_compress.cpp`: `--copt zopfli_dp_fast / zopfli_prof`, "[zpprof]" line.
- `tests/zopfli/test_zopfli.cpp`: `--K --maxz10 --maxz11 --smask10 --smask11 --fast --no-int64 --prof --profc`,
  `--dir` accepts a comma-separated list of files / directories.
