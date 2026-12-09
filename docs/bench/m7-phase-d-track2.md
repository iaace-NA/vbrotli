# Milestone 7 Phase D, track 2: tile-per-subgroup Zopfli DP prototype (2026-12-08)

## Stage 2: zopfli_dp_tt behind an automatic selector (the new bit-exact default)

**Result: the automatic selector is the new bit-exact default.** `compress_batch` now sizes each wave
by DP tiles (~4,096 tiles in flight: W = 8 for 1 MiB streams, ~23 for 350 KiB, up to 64) and runs each
meta-block round's DP on `zopfli_dp_tt` (8 lanes) when a submission has enough tiles (>= 1,792 at q10,
>= 2,304 at q11), else on Track 1's f9 `zopfli_dp`. On the RX 9060 XT (final dGPU session, same build,
vs the milestone-2 default = f9 with `--batch 8`): **match-v5-new q10 41.3 -> 60.1 MB/s (DP 14.01 ->
6.54 ms/MB, -53 %), q11 14.4 -> 20.1 MB/s (DP 44.17 -> 23.95 ms/MB, -46 %)**; json-batch q10 38.8 ->
64.3 MB/s, q11 15.9 -> 26.6 MB/s. Identical bytes: GPU golden 2,691 / 2,691 identical with defaults
and with tt forced off. A single 116 KiB stream stays on f9 at the same latency (DP 2.0 / 6.8 ms). On
igpu-host's Radeon 8060S (iGPU, all tuning) the gains are smaller but positive (match-v5-new q10 39.0 ->
49.5 MB/s, q11 13.6 -> 16.2 MB/s), and its higher crossover set the thresholds. Cost: 1.7-3x the peak
device memory for batches (larger waves + 287 MB of tt scratch). Stage B (opt-in): block_size 2 MiB
gives -0.15 / -0.12 points of libbrotli % for +4 % MB/s; 8 KiB q11 tiles at ~4,000 tiles in flight give
100.71 % of libbrotli (vs 101.67 %) at 98 % of the default q11 speed on match-v5-new, but 11 GiB peak.

### Selector design (`src/host/compressor.cpp`, `Compressor::Impl::dp_plan`)

- **Per DP round** (one meta-block index of all streams of a wave; q10 / q11; every pass of the round
  uses the same plan): `zopfli_dp_tt` with 8 lanes per tile (`zopfli_dp_tt_l8.spv`) when the mean
  tiles per tt submission reach **1,792 (q10) / 2,304 (q11)** (`kTtMinTilesQ10 / Q11`), else the f9
  `zopfli_dp` with its usual chunking (512 tiles per submission, <= 128 per stream). tt submissions hold
  at most `kTtTilesPerSubmit` = 4,096 tiles over all streams: the per-stream chunk is the largest one
  whose submission stays within 4,096 tiles, evened out over the submissions it needs (8 streams of a
  1 MiB meta-block: one submission of 4,096 tiles per pass).
- **Eligibility of the automatic path:** `Options::zopfli_tt` = `kZopfliTtAuto` (the default), the
  default DP geometry / NCACHE, no `zopfli_counters` / `zopfli_prof` / `zopfli_litctx`, no explicit
  `zopfli_dp_fast` (Track 1 ablations keep their kernel), and a device whose 32-thread workgroup runs
  in subgroups of 8..32 lanes (`ZopfliParser::tt_subgroup_ok`: wave32 via requiredSubgroupSize on
  RDNA, lavapipe 8). Otherwise f9 only.
- **Auto wave size** (`Options::wave_size` = 0, the default; bench: no `--batch`, or `--batch auto` /
  `0`): when tt is selectable, `compress_batch` fills each wave with size-sorted streams while their
  DP tiles per round (`ceil(min(n, block_size) / 2048)`) stay within `kTtTilesInFlight` = 4,096, at
  most `kMaxAutoWave` = 64 streams, at least one; single- and multi-meta-block streams still form
  separate waves; then the device memory budget clamps W as before. Result: 1 MiB streams W = 8,
  350 KiB W = 23, 170 KiB W = 24-35 (the match-v4 sample in the gate: one wave of 35 at 2,956
  tiles), small files up to 64. Without tt (q9, zopfli_tt = 0, an ineligible configuration) W
  stays 8. `--batch N` / `wave_size = N` is still an explicit W.
- **Device memory:** the tt node scratch (~70 KiB per tile in flight: 287 MB for 4,096 tiles) counts in
  `pick_wave` like slot memory (per slot: the scratch of one stream's round tiles; the existing grow-only
  `tt_scr` buffer is counted as held, not as fixed), so `Compressor::reserve` and the VBR_MAX_VRAM_MB /
  device budget clamp W with it. `reserve` also pre-creates the tt pipeline and scratch for a round of
  W streams of `max_n`. At run time `dp_plan` grows the scratch only if it fits the budget (in-use +
  growth + headroom); if not, that round runs f9 instead of failing (a forced tt still allocates).
- **Knobs (ablation):** `zopfli_tt` 0 = never (f9 only, W 8 = the milestone-2 default), 1 / 4 / 8 =
  always tt with that many lanes (any compiled geometry; auto W); `zopfli_tt_wave` = tiles per tt
  submission (default 4,096); `zopfli_tt_min_tiles` = threshold override; `wave_size` = explicit W
  (auto W off). Bench: `--copt zopfli_tt=0|1|4|8|0xFFFFFFFF`, `--copt zopfli_tt_wave=N`,
  `--copt zopfli_tt_min_tiles=N`, `--batch N`.
- **Visibility:** `BatchStats::dp_submissions / dp_tt_submissions / dp_tiles / dp_tt_tiles` and per wave
  `Wave::dp_tiles` (largest round) / `dp_tt` (its kernel); bench prints them on the `[raw ...]` line
  (`waves= max_W= peak_MiB= dp_sub= dp_tt_sub= dp_tiles= dp_tt_tiles=`) and, with `--wave-log`, one
  stderr line per wave with its W, round tiles, kernel and files.
- `zopfli_dp_tt_l8.spv` (default geometry) is a production shader (`vbr_add_shader_variant ... REGISTER`:
  installed and in `VBR_EMBED_SHADERS`); the 1 / 4 lane and big-tile variants stay diagnostic.

### Crossover measurement (threshold)

100 match-v5-new streams (every 10th file, 100.99 MB, 49,359 tiles per DP pass), tt forced (8 lanes)
vs f9 forced (`zopfli_tt=0`) with waves of W streams (same build per device, same session; DP = the
`zopfli dp` GPU timestamps; a 1 MiB stream = 512 tiles, so W = 8 is the 4,096-tile cap):

| W | tiles per tt submission (mean) | RX 9060 XT tt q10 / q11 ms | RX 9060 XT f9 q10 / q11 ms | 8060S tt q10 / q11 ms | 8060S f9 q10 / q11 ms |
|---:|---:|---:|---:|---:|---:|
| 2 | 658 | 2,177.6 / 8,041.1 | 1,482.0 / 4,719.5 | 2,450.2 / 9,240.2 | 1,472.2 / 4,416.5 |
| 3 | 987 | 1,507.8 / 5,545.9 | | 1,867.3 / 6,598.7 | |
| 4 | 1,266 | 1,225.6 / 4,469.0 | 1,435.7 / 4,527.7 | 1,477.0 / 5,244.4 | 1,320.8 / 4,012.2 |
| 5 | 1,645 | 1,001.7 / 3,647.3 | | 1,314.0 / 4,595.3 | |
| 6 | 1,828 | 929.2 / 3,356.0 | | 1,227.3 / 4,275.1 | |
| 8 | 2,468 | **782.0 / 2,827.0** | 1,440.9 / 4,502.0 | **1,052.0 / 3,594.5** | 1,322.5 / 4,004.8 |
| 10 | 2,146 | | | 1,130.2 / 3,983.9 | |
| 12 | 2,468 | | | 1,052.3 / 3,652.7 | 1,356.2 / 4,090.8 |

A tt submission costs one tile chain's latency plus a throughput term, f9 a flat cost per tile:

| device | tt per submission q10 | tt per submission and pass q11 | f9 per tile q10 / q11 | crossover q10 / q11 |
|---|---|---|---|---:|
| RX 9060 XT (gfx1200, 32 CUs, GDDR6 320 GB/s) | 25 ms + 0.0056 ms/tile | 47 ms + 0.0095 ms/tile | 0.0292 / 0.0456 ms | **~1,070 / ~1,310** |
| Radeon 8060S (igpu-host iGPU, 40 CUs, LPDDR5X) | 25.5 ms + 0.0110 ms/tile | 51 ms + 0.0156 ms/tile | 0.0268 / 0.0406 ms | **~1,610 / ~2,060** |

The iGPU has more CUs but needs MORE tiles: its tt throughput term is ~2x the dGPU's (the 70 KiB of
node / ring scratch per tile goes through memory; bandwidth-bound, not CU-bound), while f9 (shared
memory, barrier-bound) is even slightly faster there. So the threshold does not scale with the CU
count; the defaults take the larger crossover + ~10 %: **1,792 tiles at q10, 2,304 at q11** (on the
dGPU this leaves rounds of ~1,100-2,300 tiles on f9 where tt would win by up to ~25 %; on the iGPU no
round picks the slower kernel). 4,096 vs 6,000 tiles (W = 8 vs 12 with the 4,096 cap: same submissions)
is flat on the iGPU: more tiles per submission is not tried here.
End-to-end at W = 8 on this subset: dGPU q10 1,827 vs 2,485 ms, q11 5,490 vs 7,138 ms; iGPU q10
2,242 vs 2,582 ms, q11 7,033 vs 7,472 ms (tt / f9).

### Gates

The user retired lavapipe as the gate on 2026-12-09: the final gate is igpu-host's iGPU (`igpu_gate.sh`: the
same fixed subset as `lvp_gate.sh`, `--validation`, decode-verified, q9 -> q10 -> q11, fails on any
amdgpu kernel line).

- **iGPU gate on the final binary + SPIR-V** (bundle ttA3 = `build-snapA3`, built from the committed
  tree): defaults (`--batch 0`) PASS, tt forced on (`--copt zopfli_tt=8`) PASS, tt forced off
  (`--copt zopfli_tt=0`) PASS; 0 validation errors, 0 verification failures, 0 amdgpu lines in all nine
  jobs. (The same code with the first thresholds, 1,280 / 1,536, bundle ttA2, also passed the iGPU gate
  and, before the rule change, the lavapipe gate with defaults / on / off; one lavapipe Q9 job died
  with SIGSEGV on igpu-host before any output and passed on rerun, the same sporadic rc 139 as the
  milestone-2 lavapipe gate m2b_gate_Q10.)
- **Both selector branches in the default gate** (`--wave-log`; Silesia files are 2,500,000 bytes =
  rounds of 512 / 512 / 197 tiles):
  - q10: tt8 for Silesia wave 0 rounds 1-2 (8 streams, 4,096 tiles) and wave 1 rounds 1-2 (sao,
    webster, x-ray, xml: 2,048), web wave 0 (29 files of 9 KB .. 908 KB, 2,164), the match-v4 sample
    (one wave of 35, 2,956), match-v5 wave 0 (14 streams, 3,906); f9 for both Silesia third rounds
    (1,576 / 788 tiles), web wave 1 (the two 2.5 MB multi-block files, 1,024 per round) and match-v5
    wave 1 (one 864 KB stream, 422 tiles).
  - q11 (threshold 2,304): tt8 for Silesia wave 0 rounds 1-2, match-v4 (2,956), match-v5 wave 0
    (3,906); f9 for Silesia wave 1 (2,048), web wave 0 (2,164) and the rest as at q10.
  - Forced on: tt8 in every round; forced off: f9 only, W = 8.
- GPU golden (`tests/golden/m7-phase-b-defaults.tsv`, 2,691 streams, q9-q11): RX 9060 XT, the single end-of-work dGPU session,
  bundle ttA3: **defaults (no `--batch`, auto W) 0 differences; `zopfli_tt=0` 0 differences**; all 2,691
  decode-verified; no amdgpu kernel lines. (Earlier dGPU runs of the same code with the first thresholds,
  before the 2026-12-09 rule change: defaults with auto W 0, defaults with `--batch 8` 0.)

### Stage A results (bit-exact): new default vs the milestone-2 default

"new default" = no `--batch` flag (auto W, automatic kernel); "milestone-2 f9" = the same build with
`--batch 8 --copt zopfli_tt=0` (W = 8, f9 only = c4f7dc5's behaviour). Same bytes in every row (99.19 /
101.67 % of libbrotli on match-v5-new, 97.74 / 100.67 % on json-batch), 0 verification failures.
DP = `zopfli dp` GPU timestamps (--profile) per MB; MB/s = bench wall clock incl. upload / readback;
peak = the bench's device-memory high-water mark of the run (reserve + warm-up + batch).

**igpu-host iGPU (Radeon 8060S), bundle ttA3:**

| corpus | quality | config | W (max) | waves | DP ms/MB | MB/s | tt submissions / all | tiles on tt | peak MiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| match-v5-new (1,000, 1,008.9 MB) | 10 | milestone-2 f9 | 8 | 128 | 13.05 | 39.0 | 0 / 1,058 | 0 % | 1,980 |
| | 10 | **new default** | 24 | 112 | **8.54** | **49.5** | 121 / 221 | 93.6 % | 3,425 |
| | 11 | milestone-2 f9 | 8 | 128 | 39.49 | 13.6 | 0 / 2,116 | 0 % | 2,060 |
| | 11 | **new default** | 24 | 112 | **28.80** | **16.2** | 228 / 490 | 90.6 % | 3,599 |
| json-batch (3,774, 851.1 MB) | 10 | milestone-2 f9 | 8 | 473 | 12.84 | 39.5 | 0 / 1,054 | 0 % | 1,108 |
| | 10 | **new default** | 53 | 105 | **7.55** | **54.9** | 105 / 105 | 100 % | 3,189 |
| | 11 | milestone-2 f9 | 8 | 473 | 38.27 | 16.2 | 0 / 2,108 | 0 % | 1,170 |
| | 11 | **new default** | 53 | 105 | **23.84** | **22.1** | 206 / 224 | 99.0 % | 3,393 |
| match-v4 (5,413, 953.4 MB) | 10 | milestone-2 f9 / new | 8 / 64 | 678 / 121 | 12.75 / **7.60** | 38.4 / **53.2** | | | 770 / 2,793 |
| | 11 | milestone-2 f9 / new | 8 / 64 | 678 / 121 | 38.08 / **23.66** | 16.2 / **22.8** | | | 801 / 2,959 |
| match-v5 (240, 154.5 MB) | 10 | milestone-2 f9 / new | 8 / 23 | 31 / 21 | 13.20 / **8.29** | 41.8 / **54.9** | | | 1,427 / 2,653 |
| | 11 | milestone-2 f9 / new | 8 / 23 | 31 / 21 | 39.80 / **27.60** | 14.5 / **18.0** | | | 1,637 / 2,944 |
| NA1_5593019725 (116 KiB, alone; 3 runs) | 10 | milestone-2 f9 / new | 1 | 1 | 1.9 / 1.9 ms | wall 8.4 / 8.5 ms | 0 | 0 % | |
| | 11 | milestone-2 f9 / new | 1 | 1 | 6.3 / 6.3 ms | wall 13.9 / 14.1 ms | 0 | 0 % | |

The remaining f9 work on match-v5-new is mostly the second meta-block round of 1-2 MiB streams
(multi-block waves of 8: round 1 = 4,096 tiles on tt, round 2 = the 8 remainders, often < 2,304 tiles).

**RX 9060 XT (dGPU), the single end-of-work session, bundle ttA3:**

| corpus | quality | config | W (max) | DP ms/MB | MB/s | tt submissions / all | tiles on tt | peak MiB | max submission ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| match-v5-new | 10 | milestone-2 f9 | 8 | 14.01 | 41.3 | 0 / 1,058 | 0 % | 1,980 | 21 |
| | 10 | **new default** | 24 | **6.54** | **60.1** | 121 / 221 | 93.6 % | 3,425 | 50 |
| | 11 | milestone-2 f9 | 8 | 44.17 | 14.4 | 0 / 2,116 | 0 % | 2,060 | 29 |
| | 11 | **new default** | 24 | **23.95** | **20.1** | 228 / 490 | 90.6 % | 3,599 | 95 |
| json-batch | 10 | milestone-2 f9 | 8 | 14.14 | 38.8 | 0 / 1,054 | 0 % | 1,108 | 16 |
| | 10 | **new default** | 53 | **6.02** | **64.3** | 105 / 105 | 100 % | 3,189 | 59 |
| | 11 | milestone-2 f9 | 8 | 43.24 | 15.9 | 0 / 2,108 | 0 % | 1,170 | 24 |
| | 11 | **new default** | 53 | **19.72** | **26.6** | 206 / 224 | 99.0 % | 3,393 | 98 |
| NA1_5593019725 (116 KiB alone; 3 runs, means) | 10 | milestone-2 f9 / new | 1 | 2.0 / 2.1 ms | wall 9.1 / 9.7 ms | 0 | 0 % | 512 / 1,580 | 2 |
| | 11 | milestone-2 f9 / new | 1 | 6.8 / 6.8 ms | wall 15.0 / 14.9 ms | 0 | 0 % | 521 / 1,651 | 3.5 |

(The 116 KiB stream's DP and wall clock are the f9 ones in both configurations. The higher peak of the
new default there is the bench's `Compressor::reserve(max_n)`, which now sizes the auto W of a 116 KiB
stream, 64 slots, and a tt scratch for them; `compress()` without `reserve` allocates one slot.)
Same-run per-corpus DP ms/MB (milestone-2 f9 -> new): match-v4 q10 14.21 -> 6.09, q11 43.02 -> 19.75;
match-v5 q10 14.20 -> 6.18, q11 44.81 -> 22.21.

### Stage B (opt-in, output changes; defaults unchanged): igpu-host iGPU (Radeon 8060S), bundle ttA3

Every configuration passed the iGPU gate first (igB3_blk2m / igB3_T4k / igB3_T8k: q9-q11, 0 validation
errors, 0 verification failures, 0 amdgpu lines; max submission in the gate 172 ms at 4 KiB, 299 ms at 8
KiB tiles). Auto W throughout (no `--batch`); KiB/pair = real .br bytes per match.json.br pair (KiB =
1024 B); every stream decoded by libbrotli byte-identical to its input (bench "libbrotli-decode ok" on
all streams, 0 verification failures). Golden = differences vs `m7-phase-b-defaults.tsv` (2,691
streams; 897 at q11 only; every stream of those golden runs libbrotli-decoded byte-identical too:
2,691 / 897 / 897, 0 amdgpu lines).

| corpus | config | quality | KiB/pair (libbrotli) | % of libbrotli | MB/s | DP ms/MB | W (max) | peak MiB | max submission ms | golden differences |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| match-v5-new | default (1 MiB blocks, 2 KiB tiles) | 10 | 45.05 (45.41) | 99.19 | 49.5 | 8.54 | 24 | 3,425 | 69 | 0 |
| | **block_size 2 MiB** | 10 | **44.98** | **99.04** | **51.3** | **8.29** | 24 | 3,654 | 71 | 69 / 2,691 (q9-q11; the > 1 MiB streams) |
| | default | 11 | 42.69 (41.99) | 101.67 | 16.2 | 28.80 | 24 | 3,599 | 123 | 0 |
| | **block_size 2 MiB** | 11 | **42.64** | **101.55** | **16.8** | **28.31** | 24 | 3,880 | 124 | (above) |
| | 4 KiB tiles (tt8, W 128) | 11 | 42.42 | 101.03 | 15.3 | 33.80 | 39 | 6,334 | 244 | 808 / 897 (q11) |
| | **8 KiB tiles** (tt8, W 128) | 11 | **42.29** | **100.71** | **16.0** | 32.91 | 62 | 11,145 | 434 | 811 / 897 (q11) |
| json-batch | default | 11 | 16.29 (16.19) | 100.67 | 22.1 | 23.84 | 53 | 3,393 | 112 | 0 |
| | 4 KiB tiles | 11 | 16.25 | 100.39 | 21.4 | 25.92 | 64 | 5,216 | 229 | (above) |
| | 8 KiB tiles | 11 | 16.22 | 100.24 | 16.6 | 39.76 | 64 | 7,042 | 457 | (above) |

- **block_size 2 MiB** is a small free win on live data: -0.07 / -0.05 KiB per pair (99.19 -> 99.04 % at
  q10, 101.67 -> 101.55 % at q11) and +4 % MB/s (fewer, larger meta-blocks: 132 waves of up to 24, the
  1-2 MiB streams now single-block; tiles per round up to 1,024 per stream, auto W ~4). Ratio-wise it is
  the cheapest of the three.
- **8 KiB q11 tiles at ~4,000 tiles in flight** fix the stage 1 slowdown: match-v5-new q11 at 16.0 MB/s
  (stage 1, waves of 8 = ~1,000 tiles: 7.45 MB/s on the dGPU) for **100.71 %** of libbrotli, i.e. -0.40
  KiB per pair (-0.94 %) for -2 % MB/s vs the default q11 on this device. Costs: auto W reaches 62
  streams (128 tiles per 1 MiB meta-block), peak device memory 11.1 GiB (W x the slot footprint of the
  bigger-tile workspace + 4,096 x ~280 KiB tt scratch), submissions up to 434 ms (q11, 4,096 tiles of 8
  KiB). On json-batch (220 KiB mean = 28 tiles per stream) kMaxAutoWave = 64 caps it at ~1,800 tiles
  in flight: 16.6 MB/s (-25 %) for 100.24 %.
- **4 KiB tiles** sit in between in ratio (101.03 % / 100.39 %) and are slower than both on
  match-v5-new (15.3 MB/s, 33.8 ms/MB DP); not attractive.
- Candidate next step (needs the user's decision, changes output): q11 with 8 KiB tiles and a VRAM-aware
  cap (or block_size 2 MiB first, which is nearly free); for small streams kMaxAutoWave would have to
  grow (memory) to keep 8 KiB tiles fast.

### Stage 2 risks

- **Device memory of auto W:** waves are sized by DP tiles, not bytes, so waves of small streams get
  large (json-batch W up to 53, small web files 64): peak device memory on json-batch 3.2-3.4 GiB vs 1.1
  GiB at W = 8, match-v5-new 3.4-3.6 vs 2.0 GiB (iGPU runs above; the web golden subset 6.5 GiB vs 2.0
  GiB at q9's W = 8 on the dGPU, because a wave's slots are all sized for its largest stream). The budget
  logic (`pick_wave`, now including the tt scratch) still clamps W under VBR_MAX_VRAM_MB / the device
  heap, and a tt round that does not fit falls back to f9, but a host with a small VRAM cap gets smaller
  waves and so less tt. `kMaxAutoWave` (64) and `kTtTilesInFlight` (4,096) are the knobs.
- **`Compressor::reserve(max_n)` with `wave` = 0** now sizes the auto W of `max_n`-byte streams (up to
  64 slots for small streams) plus a tt scratch for them, e.g. 1.6 GiB instead of 0.5 GiB for a 116 KiB
  `max_n`; callers that reserve for a single stream should pass `wave` = 1 (the CLI does not call it).
- **Thresholds are device-dependent:** measured on two RDNA devices only (gfx1200 dGPU, Strix Halo iGPU);
  a device with a much lower memory bandwidth per CU would want a higher one (`zopfli_tt_min_tiles`
  overrides; a wrong threshold costs speed, never bytes).
- **Latency:** unchanged for single files and small batches (they stay below the threshold: 116 KiB
  alone = f9, same ms); a batch that just reaches the threshold pays one tile chain (~25 ms q10 /
  ~50 ms q11 per pass) per submission.
- **Submissions:** at most 4,096 tiles per tt submission: max 123 ms (q11, iGPU) with 2 KiB tiles;
  stage B's 8 KiB tiles reach 434-483 ms (q11) on the iGPU. Every GPU run used
  VBR_ABORT_SUBMIT_MS=1500; no amdgpu kernel lines on either GPU.
- **Lavapipe flake:** one SIGSEGV (rc 139) of a lavapipe Q9 job before any output, not reproduced
  (also seen once on a milestone-2 gate); the iGPU gates and all GPU runs were clean.
- Multi-meta-block streams: the second round of 1-2 MiB streams often stays below the threshold
  (~6-9 % of match-v5-new tiles still on f9); grouping by mean tiles per round, or block_size 2 MiB
  (stage B), would move them to tt.

### Reproduce (stage 2)

```
# iGPU gate (igpu-host, one slot) on the exact bundle, then the dGPU once
igpu_gate.sh BUNDLE TAG --batch 0 --wave-log                      # defaults
igpu_gate.sh BUNDLE TAG --batch 0 --wave-log --copt zopfli_tt=8   # forced on
igpu_gate.sh BUNDLE TAG --batch 0 --wave-log --copt zopfli_tt=0   # forced off
bench_compress --quality 9,10,11 --web-dir WEB --match-sample-v4 500 --match-sample-v5 240 --threads 0 \\
  --no-tier2 --no-sync-stats --no-batch --golden-check tests/golden/m7-phase-b-defaults.tsv [--copt zopfli_tt=0]
bench_compress --prod-dir match-v5-new --no-silesia --no-web --no-match --no-batch --quality 10,11 --threads 0 \\
  --no-tier2 --no-sync-stats --profile --cpu-cache CACHE                    # new default (auto W)
  ... --batch 8 --copt zopfli_tt=0                                          # milestone-2 f9 reference
# stage B: --block-size 2097152 | --quality 11 --copt zopfli_tt=8 --copt zopfli_tile=4096|8192 --copt zopfli_warm=128
```

## Stage 1: the prototype (opt-in, before the selector)

(Stage 1's recommendation below, a tiles-in-flight selector plus larger waves, is what stage 2 implements.)

Question (PLAN.md "Phase C results and decision", Phase D track 2): can a zero-barrier, zero-atomic DP
that runs ONE tile per thread (or per small group of 4 / 8 lanes) and relies on cross-tile parallelism
plus L1 / L2 / L3 instead of shared memory beat `zopfli_dp` (one 512-thread workgroup per tile, 4-5
barriers per 4-node chunk)? Prototype only: opt-in diagnostic variant (`Options::zopfli_tt`, default 0),
defaults and the production kernel selection unchanged.

**Answer: yes, by a wide margin, as a throughput kernel; no for latency.** With 8 lanes per tile and
whole waves of tiles in one submission (`zopfli_tt=8, zopfli_tt_wave=4096`), the bit-exact
`zopfli_dp_tt` cuts the DP stage on the live production corpus match-v5-new from 16.78 to **7.40 ms/MB
at q10 (-56 %)** and from 46.84 to **27.13 ms/MB at q11 (-42 %)**; end-to-end **37.1 -> 56.5 MB/s
(q10)** and **13.8 -> 18.9 MB/s (q11)**, identical bytes (99.19 % / 101.67 % of libbrotli; GPU golden
2,691 / 2,691 identical, knob on and off). It needs ~4,000 tiles in flight: on json-batch (3,774
streams of mean 220 KiB; 8-stream waves = ~800 tiles) q10 gains only 12 % and q11 is 16 % SLOWER; with
32-stream waves json-batch becomes **63.6 MB/s at q10 (6.16 ms/MB DP, -63 %) and 25.9 MB/s at q11
(20.76 ms/MB, -53 %)** vs 38.1 / 16.1 MB/s for zopfli_dp at the same wave size. A single small stream
is 4-15x slower (116 KiB: 28.7 / 112 ms DP vs 2.3 / 7.3 ms): a tile's serial chain is long. Larger q11
tiles (impossible in zopfli_dp's 32 KiB of shared memory) do close most of the q11 gap (16 KiB:
100.54 %, 8 KiB: 100.71 %, 4 KiB: 101.03 % vs 101.67 % of libbrotli on match-v5-new) but cost 1.3-4.3x
the DP time with 8-stream waves, so not at today's speed.

## Results (RX 9060 XT, RADV; same session, same build; default = zopfli_dp_i64)

DP = the `zopfli dp` stage of `--profile` (GPU timestamps) per MB of input; end-to-end = bench wall
clock (upload + GPU + readback, waves of 8 unless noted). `w` = `zopfli_tt_wave` (DP tiles per
submission over the wave; 0 = zopfli_dp's 512 / wave, 128 / stream). Every row: identical bytes to the
default (bit-exact), 0 verification failures.

### match-v5-new (1,000 live streams, 1,008.9 MB, mean 985 KiB)

| variant | lanes/tile | w | DP q10 ms/MB | DP q11 ms/MB | e2e q10 MB/s | e2e q11 MB/s | max submission ms (q10 / q11) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **zopfli_dp (default)** | 512 threads | - | **16.78** | **46.84** | **37.1** | **13.8** | 21 / 29 |
| tt v2 | 8 | 2048 | 14.11 | 50.58 | 41.0 | 13.1 | 57 / 103 |
| tt v2 | 8 | 4096 | 13.16 | 45.79 | 42.7 | 14.0 | 105 / 178 |
| tt v3 | 8 | 4096 | 9.09 | 31.82 | 51.7 | 17.4 | 65 / 117 |
| tt v3 | 4 | 4096 | 9.76 | 38.50 | 50.0 | 15.6 | 59 / 119 |
| tt v3 | 1 | 0 | 181.9 | (stopped) | 5.2 | - | 226 / - |
| **tt v4** | **8** | **4096** | **7.40** | **27.13** | **56.5** | **18.9** | 51 / 95 |
| tt v4 | 8 | 8192 | 7.41 | 27.15 | 56.5 | 18.9 | 51 / 96 |
| tt v4 | 4 | 4096 | 9.76 | 38.47 | 50.0 | 15.6 | 59 / 118 |

(w8192 = w4096 here: a wave of 8 one-MiB meta-blocks has at most 4,096 tiles.)

### json-batch (default match corpora: match-v4 5,413 + match-v5 240 streams; json-batch = the 3,774 of 150-800 KiB packed, 851.1 MB)

| variant | wave | DP q10 ms/MB | DP q11 ms/MB | e2e q10 MB/s | e2e q11 MB/s | % of libbrotli q10 / q11 |
|---|---:|---:|---:|---:|---:|---:|
| zopfli_dp (default) | 8 | 17.12 | 45.83 | 34.6 | 15.2 | 97.74 / 100.67 |
| tt v4, 8 lanes, w4096 | 8 | 15.07 | 53.33 | 37.7 | 13.7 | 97.74 / 100.67 |
| zopfli_dp | 32 | 16.75 | 44.50 | 38.1 | 16.1 | 97.74 / 100.67 |
| **tt v4, 8 lanes, w8192** | **32** | **6.16** | **20.76** | **63.6** | **25.9** | 97.74 / 100.67 |

Per corpus of the same runs (DP ms/MB q10 / q11): match-v4 (172 KiB mean): default 17.22 / 45.72, tt
waves of 8 18.75 / 66.53 (slower), default waves of 32 16.76 / 44.48, tt waves of 32 **6.61 / 22.64**;
match-v5 (629 KiB mean): default 17.03 / 47.45, tt waves of 8 **7.51 / 27.20**, tt waves of 32 6.33 /
22.38. Device memory per stream (bench "workload sizing", json-batch q10 mean / max): default 27.8 /
89.9 MiB, tt w4096 55.3 / 124.6 MiB, tt w8192 in waves of 32 40.7 / 104.5 MiB (match-v5-new: 81.4 ->
95.6 MiB mean).

### Small inputs: one stream alone (fewer tiles than lanes); 3 runs each, means

| stream | tiles | variant | DP q10 ms | DP q11 ms | wall q10 ms | wall q11 ms |
|---|---:|---|---:|---:|---:|---:|
| NA1_5593019725 (116 KiB) | 58 | zopfli_dp | 2.3 | 7.3 | 9.4 | 15.3 |
| | | tt 8 lanes | 28.7 | 112.0 | 35.9 | 120.4 |
| | | tt 4 lanes | 47.4 | 207.9 | 54.7 | 216.4 |
| | | tt 1 lane | 215.9 | 859.8 | 223.3 | 868.4 |
| TW2_461973779 (281 KiB) | 141 | zopfli_dp | 6.5 | 18.8 | 14.5 | 30.7 |
| | | tt 8 lanes | 30.2 | 116.7 | 38.6 | 129.2 |
| | | tt 4 lanes | 48.4 | 195.1 | 57.0 | 207.6 |
| | | tt 1 lane | 356.3 | 1314.0 | 364.9 | 1326.2 |

The tt DP time of a lone stream is one tile chain's latency (~29 ms at q10, ~115 ms at q11 with 8
lanes), whatever its size up to ~4,000 tiles: 2.4x more data costs +5 %. zopfli_dp spreads each tile
over 512 threads and scales with the data.

### Larger q11 tiles (tt 8 lanes, W = 128 warm-up, 8-stream waves; changes output)

| tile | KiB/pair match-v5-new (libbrotli 41.99) | % of libbrotli | DP q11 ms/MB | e2e q11 MB/s | max submission ms |
|---:|---:|---:|---:|---:|---:|
| 2 KiB (default geometry) | 42.69 | 101.67 | 27.13 (zopfli_dp 46.84) | 18.9 | 95 |
| 4 KiB | 42.42 | 101.03 | 63.07 | 11.3 | 119 |
| 8 KiB | 42.29 | 100.71 | 108.94 | 7.45 | 216 |
| 16 KiB | 42.22 | 100.54 | 202.59 | 4.38 | 485 |

(4 / 16 KiB rows: v3 kernel; 8 KiB: v3 and v4 measured equal, 108.7 / 108.9 ms/MB: with 128 tiles per
1 MiB meta-block a wave has only ~1,000 tiles in flight, so these runs are latency-bound, not
occupancy-bound.) 8 KiB tiles on json-batch (v4, q11): **16.22 KiB/pair = 100.24 %** of
libbrotli (default 16.29 = 100.67 %), DP 163.2 ms/MB, 5.47 MB/s. GPU golden (q11 only, 897 streams,
8 KiB tiles): 811 differ (output changes by design), all 897 decode-verified; Silesia 101.53 % (default
101.55 %), web 100.66 % (100.77 %), match-v4 sample 100.25 % (100.63 %), match-v5 100.29 % (101.26 %).


## Design (`src/shaders/compress/zopfli_dp_tt.comp`)

- **Same problem, same answer.** Tile geometry (T = 2048, W = 128 warm-up), edge set (backward
  candidates with `max_zopfli_len`, dictionary, 16 ring probes, short copies under `short_mask`), cost
  tables (pass-1 static with the per-tile literal window histogram, calibrated / pass-2 region tables,
  16-bit clamp), absolute / frame positions (`abs_base`, `back_base`), output layout (`main` / `warm`)
  are those of `zopfli_dp.glsl`. Seam / final / emit / litcopy kernels are reused unchanged.
- **Plain forward DP per tile** (the CPU reference's loop): for node j = 0..D: resolve j (literal vs
  best copy-in), then relax its out-edges. No barriers and no atomics in the DP (the workgroup only
  synchronizes while it builds its cost tables).
- **Lanes per tile L = 1, 4, 8** (`zopfli_dp_tt_l<L>`), 32 / L tiles per 32-thread workgroup (one wave32
  on RDNA via `requiredSubgroupSize`). With L > 1 node j and every edge target t are OWNED by lane
  `t % L`: only the owner reads / writes the node's record, everything other lanes need goes through
  `subgroupShuffle` / `subgroupClusteredMin`, so there is no cross-lane memory traffic and no memory
  barrier. Out-edges are split by target owner, the 16 ring probes and 32 short-copy candidates by index.
- **State in global scratch** (`ZopfliParser::tt_scratch_bytes`, 70 KiB per 2 KiB tile, 287 MB for a
  4,096-tile submission): per node `A = (copy-in cost, key, copy-in distance, final edge info)` and
  `B = distance ring r0..r3` (uvec4 each), interleaved `[node][tile]` per workgroup so lanes at the same
  node coalesce; plus a 1 KiB pass-1 literal table per tile. The full ring per node replaces
  zopfli_dp's (L, P) pointer chain: one load instead of up to three dependent ones. Command / distance
  costs (16 bits) in 1.5 KiB of shared memory for the workgroup's first cost region (tiles of a second
  region read the region table from memory).
- **Tie-break equivalence.** The key is `len << 4 | cand`. For a FIXED target node, zopfli_dp's
  `vbr_zp_key = (0x7FFF - (src >> 2)) << 17 | len << 4 | cand` with `src = target - len` has a source
  tag that is non-decreasing in len, so both keys order the in-edges of a node identically; (cost, key)
  minima, the chosen paths and the stored distances are therefore identical.
- **Pipelining.** Every edge has >= 2 bytes, so node j + 1 is final once node j - 1 has relaxed: A[j + 1]
  and the ring of its copy-in source are loaded while node j works; relaxations load 4 targets before
  storing any; the ring probes issue their first-word loads before any extension loop. Candidate
  prefetch for node j + 1 exists behind `-DTT_CPF=1` (off: it costs the occupancy step of v4).
- **Host**: `vbr::ZopfliVariant::tt` (zopfli_parser.h; `ZopfliDpArgs::tt_scratch`), compressor knobs
  `Options::zopfli_tt` (lanes; 0 = off, the default) and `Options::zopfli_tt_wave` (DP tiles per
  submission over a wave; 0 = the zopfli_dp chunking of 512 per wave / 128 per stream); the
  compressor's grow-only scratch buffer is allocated on first use only; bench
  `--copt zopfli_tt=L --copt zopfli_tt_wave=N`; `test_zopfli --tt L`. Big-tile geometries
  `_t4096_w128`, `_t8192_w128`, `_t16384_w128` are compiled for the tt kernel only (zopfli_dp cannot
  hold them in 32 KiB of shared memory), with their seam / final / emit / litcopy / zp_tokhist.

## Bit-exactness

- `test_zopfli --tt L` (L = 1, 4, 8; remote lavapipe, validation on): every synthetic case (random /
  zeros / text / mixed, 0 B .. 1 MiB, q10 and q11 incl. pass-2 cost tables and region_tiles = 1) and
  all 12 Silesia files (1 MiB caps) match the CPU reference in every stage (tile paths, joins,
  histograms, cost tables, tokens, literals): PASS for v1 .. v4. (test_zopfli runs short_mask = all,
  K = 8, max_zopfli_len 150 / 325, static pass-1 tables.)
- Production path (calibrated tables, K = 4, short_mask 0 at q10, multi-meta-block frames with
  `abs_base` / `back_base`, dictionary): GPU golden check `tests/golden/m7-phase-b-defaults.tsv` with
  `zopfli_tt=8, zopfli_tt_wave=4096` (v4): **2,691 streams compared, 0 differences**; knob off: 0
  differences. Every tt run on match-v5-new / json-batch also reproduced the reference bytes exactly.
- Option A gates (remote lavapipe, q9 / q10 / q11, validation on, decode-verified) passed for every
  configuration run on the GPU: v2 tt1 (default chunking), tt4 / tt8 with 2048 / 4096 / 8192 tiles per
  submission; v3 tt1, tt4 w4096, tt8 w4096, big tiles 4 / 8 / 16 KiB; v4 tt1, tt4 w4096, tt8 w4096 /
  w8192, tt8 w8192 with 32-stream waves, the default kernel with 32-stream waves, big tile 8 KiB.

## Why it is faster on big streams, and not on small ones

- **zopfli_dp** runs one tile per 512-thread workgroup (31 KiB of shared memory: 4 tiles per WGP, 64
  tiles in flight on the 16 WGPs) and walks the 2,177 nodes in 4-node chunks with 4 (i64) barriers
  each: ~2,200 workgroup barriers per tile, with most of the 512 lanes idle in the serial resolve /
  probe phases (C.1 found it barrier-bound, not edge-bound). Its cost per tile is roughly fixed and it
  scales linearly with data, so it is the better kernel for latency and for small batches.
- **zopfli_dp_tt** removes the barriers but serializes a tile's 2,177 nodes into one subgroup of L
  lanes, so a tile now takes ~29 ms (q10) / ~115 ms (q11) at L = 8 (the small-stream table) instead of
  ~2.3 / ~7.3 ms in a 512-thread workgroup (116 KiB stream: 58 tiles, all in flight at once). It wins only by running thousands of tiles at once: v4 at
  L = 8 fits 16 waves per SIMD (96 VGPRs, 2 KiB LDS per 32-thread workgroup) x 64 SIMDs = 1,024 waves
  = **4,096 tiles in flight**, exactly one 8-stream wave of 1 MiB meta-blocks in one submission
  (`zopfli_tt_wave=4096`). Throughput then = issue rate: the redundant serial part (resolve, 16 probe
  shuffles, segment setup) is shared by the 8 lanes of a tile; edge relaxations are split 8 ways.
- **Occupancy was the whole story.** Same submission size, same algorithm: 5 -> 11 -> 16 waves per
  SIMD (v2 -> v3 -> v4) took the q10 DP from 13.16 to 9.09 to 7.40 ms/MB, while software pipelining
  of the node chain (v2 vs v1) changed nothing measurable; at 1,024 tiles per submission (test_zopfli
  4 MiB, Silesia, max_zopfli_len 150) v1 .. v3 measured the same (18.8-20.1 ms/MB at L = 8 vs 16.5 for
  zopfli_dp), and a wave of
  8 small match-v4 streams (~800 tiles, < 1 wave per SIMD at L = 8) runs the tt kernel latency-bound:
  slower than zopfli_dp (q11 66.5 vs 45.7 ms/MB). Waves of 32 streams fix it (6.6 / 22.6 ms/MB).
- **Lanes per tile:** L = 1 has 8x fewer threads (one 32-tile wave per 32 tiles: 4,096 tiles = 128
  waves = 2 per SIMD) and 8x longer chains: 11x slower than zopfli_dp on match-v5-new. L = 4 is
  between (DP +32 % vs L = 8 at q10, +42 % at q11). L = 16 / 32 (not built) would shorten the chain
  further for small inputs at the cost of more redundant serial work per tile.
- **Memory:** 70 KiB of node records per 2 KiB tile (A + B uvec4 per node, interleaved [node][tile])
  = 287 MB scratch for a 4,096-tile submission, far beyond the 32 MiB L3; the live window per tile is
  the next <= 64 (q10) / 150 (q11) records it relaxes plus ring lookups (~2-5 KiB), i.e. ~10-20 MB for
  4,096 tiles: L2 / L3 resident in practice. Every node is written once (A.w + B = 20 B) and read
  ~once, each relaxation reads 8 B and writes 12 B when it improves; the A records of the 4 tiles of a
  wave at the same node are 64 contiguous bytes. Device memory per stream rises by ~14-28 MiB mean
  (scratch of 512 tiles per stream in w4096 waves of 8).
- **Big tiles** are slow in this kernel for the same reason: a 16 KiB tile is an 8x longer serial
  chain and a wave of 8 meta-blocks has 8x fewer tiles (~500), so the GPU is latency-bound (q11 DP
  202.6 ms/MB). Their ratio gain is real (the seams cost ~1.1 points at q11: 16 KiB tiles reach
  100.54 % of libbrotli), so a faster big-tile DP (e.g. 32 lanes per tile, or waves of 32+ streams)
  would be the way to close q11's gap.

## Versions (all committed, same algorithm and output)

| version | change | shader stats tt8 (RADV gfx1200) | match-v5-new DP q10 / q11 ms/MB (tt8 w4096) |
|---|---|---|---:|
| v1 | first bit-exact version | (not measured) | (test_zopfli only) |
| v2 | node j + 1 prefetch, batched relaxation loads | 256 VGPRs, 7 KiB LDS, 48 KiB code, 5 waves/SIMD | 13.16 / 45.79 |
| v3 | one non-unrolled segment loop, 3 KiB LDS | 120 VGPRs, 3 KiB LDS, 32 KiB code, 11 waves/SIMD | 9.09 / 31.82 |
| v4 | 1.5 KiB LDS, candidates loaded per node (no register double buffer) | 96 VGPRs, 2 KiB LDS, 31 KiB code, 16 waves/SIMD | **7.40 / 27.13** |

(tt1: 144 / 144 / 120 VGPRs, 143 / 44 / 43 KiB code; zopfli_dp_i64 for comparison: 60 VGPRs, 32 KiB LDS,
44 KiB code.) Pipelining (v2) bought nothing measurable; occupancy (v3, v4) bought everything.

## Recommendation

- **Track 2 is worth productizing as a THROUGHPUT path, not as a zopfli_dp replacement.** On the
  production shape (waves of large streams) tt v4 with 8 lanes per tile is the fastest DP measured in
  this project: match-v5-new q10 **56.5 MB/s** (+52 %), q11 **18.9 MB/s** (+37 %), bit-exact. With
  32-stream waves json-batch reaches 63.6 / 25.9 MB/s (+67 % / +61 % over zopfli_dp at the same wave
  size). Proposal for the user (defaults unchanged until approved):
  1. selection by tiles in flight: use zopfli_dp_tt (8 lanes) when a DP submission has >= ~2,000-4,000
     tiles, zopfli_dp otherwise (single streams, small waves, latency-sensitive calls). A single
     116-281 KiB stream is 4-15x slower in tt, so `compress()` of one small input must stay on
     zopfli_dp;
  2. pair it with larger waves for small streams (wave_size 32 for streams < ~512 KiB: zopfli_dp's DP
     gains 2 % from it, the tt DP 2.4x), within the device memory budget (tt scratch:
     70 KiB per tile in flight, ~290 MB at 4,096 tiles);
  3. keep `zopfli_tt_wave` <= 4,096 tiles per submission (max submission 95 ms at q11; 2 KiB tiles).
- Next steps if approved: Option A gate of the exact default candidate, the full golden on the GPU
  (already 0 differences for tt8 w4096), an automatic selector (`Options::zopfli_tt` = auto), L = 16
  for medium waves, and then revisit q11 with 8-16 KiB tiles at large wave sizes (ratio 100.5-100.7 %
  of libbrotli measured; currently 2.3-4.3x the DP time of zopfli_dp).
- Track 1 (barrier stripping of zopfli_dp) remains relevant for latency and small batches; the two are
  complementary.

## Risks

- **Latency / small inputs:** one tile is a ~29 ms (q10) / ~115 ms (q11) serial chain at 8 lanes (1
  lane: ~0.2 / ~0.9 s). A wrongly chosen tt path makes small calls 4-15x slower; a huge-tile or 1-lane
  configuration pushes single submissions toward the amdgpu timeout (measured max: 485 ms for 16 KiB
  tiles at q11 with 256 tiles per submission; 1-lane at q11 ~650 ms per submission). Every GPU run
  here used `VBR_ABORT_SUBMIT_MS=1500`; no submission came near 2 s and `journalctl -k` showed no
  amdgpu faults or resets.
- **Memory:** 70 KiB scratch per tile in flight (287 MB per 4,096-tile submission, grow-only
  compressor buffer `tt_scr`, allocated only when the knob is on); not yet included in
  `Compressor::reserve` / the VBR_MAX_VRAM_MB wave sizing.
- **Portability:** needs `subgroupShuffle` / `subgroupClusteredMin`, subgroups >= the lane count and
  (for performance) wave32 via `requiredSubgroupSize`; performance depends on driver register
  allocation (ACO chose 120 -> 96 VGPRs only once shared memory stopped limiting occupancy). Lanes of a
  tile exchange data only by shuffles (each lane reads / writes only its own node records), so no
  memory-model assumptions; lavapipe (subgroup 8) passes with validation.
- **Cost regions:** a workgroup keeps one cost region's command / distance table in shared memory;
  tiles of a second region (or region_tiles < tiles per workgroup) read the 16-bit-clamped table from
  memory: exact (test_zopfli region_tiles = 1 passes), slower.
- **Process note:** at one point a rebuild of build-tt replaced the SPIR-V under queued GPU jobs; the
  jobs were stopped (the only one that had started had created its tt pipeline from the gated v2
  shaders before the rebuild, by its log timestamps) and from then on every GPU run used a frozen
  snapshot (`bench-out/snap-v3`, `snap-v4`: binaries + SPIR-V, `VBR_SHADER_DIR`) of exactly the gated
  bundle. No amdgpu faults at any time.

## Reproduce

```
# lavapipe (remote pool) first, then the GPU; outputs kept out of the repository
test_zopfli --tt 8 --dir SILESIA --silesia-cap 1048576 --bench 4
bench_compress --prod-dir tests/vectors/match-v5-new --no-silesia --no-web --no-match --no-batch \
  --quality 10,11 --batch 8 --threads 0 --no-tier2 --no-sync-stats --profile --cpu-cache CACHE \
  --copt zopfli_tt=8 --copt zopfli_tt_wave=4096
bench_compress --batch 8 --quality 9,10,11 --web-dir tests/vectors/web --match-sample-v4 500 \
  --match-sample-v5 240 --threads 0 --no-tier2 --no-sync-stats --no-batch \
  --golden-check tests/golden/m7-phase-b-defaults.tsv --copt zopfli_tt=8 --copt zopfli_tt_wave=4096
```
