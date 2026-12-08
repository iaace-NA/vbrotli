# Milestone 7 Phase C.1: offline micro-MLP advisor feasibility study (2026-12-08)

> **Code location:** the study tooling named below (`Compressor::DiagHook`, `diag_q9_parse`, `diag_dp_mask`, the
> `zopfli_dp_adv` shader variant, `tests/bench/bench_advisor`, `tests/bench/advisor_weights/`) lives only on branch
> `exp/m7-phase-c1-study` (commits f60ae7c, 2460698). `milestone-2` carries this report only (decision 2026-12-08:
> C.2 skipped).

Question (PLAN.md "Phase C go-ahead"): can a tiny per-position MLP "advisor" (match geometry + coarse
character classes only) either **(Mode 1)** prune the q10 / q11 Zopfli DP or **(Mode 2)** drive the fast q9
lazy parser to near-q10 ratio, on the production JSON workload (match-v5-new)? Offline study: the default
encoder is unchanged (every new knob defaults off; GPU golden check below). No MLP shader (that is C.2).

**Answer: no, not with this design.** Details, numbers and the reasons below.

- **Mode 1 (pruned DP)** does not pay. Keeping only the top-1 / top-2 scored candidates is nearly free in ratio
  (top-2: +0.03..0.05 points) but buys **nothing**: it removes 25-60 % of the candidate edges, yet the DP time does
  not move (-1..-3 % vs the same kernel), because zopfli_dp is bound by its per-4-node-chunk barriers, not by
  edges. Literal-only pruning at the chosen threshold masks 32-37 % of the positions for +1.05..1.36 points at q10
  (100.22-100.53 % of libbrotli, inside the 101.0 % gate, but p95 +1.2..1.4 and worst file +1.2..1.6 points) and
  cuts the DP by only 7-8 % (q11: 12 %). After the estimated MLP inference cost (1.5 ms/MB) the projected q10
  throughput is **below** the Phase B default (36.6-36.9 vs 37.0 MB/s); q11 gains ~6 % (14.7-14.9 vs 13.9 MB/s) for
  +0.6 points (102.3 %).
- **Even a perfect advisor would gain little in today's DP kernel**: the oracle mask (every position except the
  copy starts of the DP's own path, i.e. 92 % of positions, gets no copy edges) costs +0.12 points but only cuts
  the DP by 28 % at q10 / 41 % at q11: at most **47 MB/s (q10) / 20 MB/s (q11)**, before any MLP cost. And an MLP
  cannot get near the oracle: only 4.7 % of positions are on the optimal path, and whether a position is one
  depends on where the previous token ended, which local geometry does not show.
- **Mode 2 (MLP-driven q9 parser, no DP)** is fast but far off the ratio: **130-131 %** of libbrotli q10
  (json-old blob 127 %) at a projected ~91 MB/s; the q9 parser with its own picks is at 137 % (~106 MB/s).
  The gap is structural: a 6-way head that picks a candidate at full length cannot express the DP's two main
  tools (repeat-distance / ring copies at non-candidate distances, and truncated lengths). On Val a PERFECT
  6-way head would still lose 0.82 bits per DP-path position (~+10 % size); the trained MLP loses 1.34.
  The <= 101.0 % target is out of reach by ~30 points.
- Generalization is fine where it matters (train/test gaps <= 0.03 points, username scramble neutral, the old
  v4/v5-only blob transfers to match-v5-new as well as the new ones); the tails are the weak spot.
- Recommendation: do **not** start C.2 as specified (advisor + MLP shader). The only lever with real headroom is
  the DP kernel itself: a variant that skips whole chunks / runs of no-copy nodes (literal chains need no
  barriers) would turn the oracle's 92 % prunable positions into time. That is a DP restructuring question (and
  the pruning signal would have to be cheaper and more exact than an MLP, e.g. derived from the q9 parse or a
  previous pass), not an advisor question.

## Setup

- Corpus: match-v5-new (1,000 production `{"s","t"}` streams, `tests/vectors/match-v5-new`), split by whole match
  and chronologically by patch: Train 16.13-16.19 (574 streams, 590 MB), Val 16.20 (97, 100 MB), held-out
  **Test 16.21-16.23 (329 streams, 319 MB)**. Old corpora for `json-all`: match-v4 / match-v5 pairs packed like
  bench_compress, split 80/10/10 by md5(match id) (v4 Train sampled to 1,200 streams + all 189 v5 Train).
- libbrotli reference: q10 = the production `.json.br` size (identical to libbrotli q10 text lgwin 22), q11 =
  libbrotli 1.2.1 q11 text lgwin 22 computed per stream.
- Hardware: RX 9060 XT (RADV); every configuration first ran on lavapipe with `--validation` (0 errors, decode
  verified); GPU runs through `scripts/res_run.sh --gpu`; no amdgpu faults in `journalctl -k`.

## What was built (all diagnostic, default off)

- `Compressor::Options::diag_hook` (`Compressor::DiagHook`): per meta-block the host sees, and may replace, the
  parser inputs: candidates + dictionary candidates right before the parser consumes them (q10 / q11: after the
  cost calibration), the cost tables before every DP pass, the DP path marks after every pass, and the q9
  parser's per-position picks (synchronous transfers between submissions; offline only).
- `Options::diag_dp_mask`: the q10 / q11 DP runs the new shader variant `zopfli_dp_adv` / `zopfli_dp_i64_adv`
  (`-DVBR_ZP_ADVMASK`, tests/zopfli/CMakeLists.txt) with a per-position uint32 mask: bit 0 = the node relaxes
  **no copy edges at all** (no candidates, dictionary, ring probes or short copies). The production SPIR-V is
  byte-identical to HEAD (all 280 .spv compared).
- `Options::diag_q9_parse`: q10 / q11 run the q9 lazy parser (m3_score + Q9Parser over the q10 candidates, picks
  replaceable by the hook) as the FINAL parse: no calibration, no DP, q10 back end (DP block splitter etc.).
- `tests/bench/bench_advisor` (`dump | train | proxy | measure | scramble-check`), `advisor_model.h` (features,
  MLP, blob format), `advisor_dp.h` (the tile DP on the CPU, instrumented).
- Weight blobs (4,136-4,142 bytes each: 1,006 float32 + header + tag) in `tests/bench/advisor_weights/`:
  `json-v5-recent_*` (match-v5-new Train), `json-all_*` (match-v5-new Train + v4 + v5 Train), and
  `json-old-v4v5_*` (v4 + v5 Train only, for the schema-shift test); `m1_q10`, `m1_q11` (Mode 1 targets), `m2_q10`.

### Trace dumper and labels

For a deterministic 1/8 of the DP tiles of every meta-block, the dumper re-runs the tile DP on the CPU with the
GPU's exact candidates and final-pass cost tables (q10: calibrated tables; q11: pass-2 tables). The port is
exact: on lavapipe 1,460 tiles (q10 / q11, single- and multi-block streams) had path marks identical to the
GPU DP (`--verify`). Then a backward pass over the same edge set with the forward states (ins, distance ring)
frozen gives every node's cost-to-go g(j); per sampled position (every 8th, excluding the warm-up and the last
64 bytes of the tile) and class c the best total via c, `v_c = min_edge(cost(edge) + g(target))`, and the
regret `r_c = v_c - min(g, v)` in bits. Classes: literal, c1..c4 (every length 4..L of that candidate, as if it
were the only one kept; ring / short copies at its distance count for it), dictionary, other (ring probes / short
copies at other distances, slots outside the top-4). 8.9 M (q10) / 9.0 M (q11) Train samples from match-v5-new,
5.0 M from the old corpora; 3.4 GB of dumps on disk (deleted after the study).

Only **4.7 %** of match-v5-new positions lie on the DP's optimal path (v4: 9.1 %): the parse is a few long copies.

### Features (20) and network

Match geometry and coarse classes only (`advisor_model.h`): log2 length and log2 distance of the top-4 candidates
(the 4 longest valid ones, c1 = longest; clipped to the block), log2 dictionary length, log2 best length at
p+1 and p+2, length gain vs p+1, byte class at p (quote/escape, JSON delimiter, digit, letter/UTF-8),
delimiter-or-quote at p-1 and p+1, continuation (the longest candidate at p-1 has the distance of a candidate at
p), log2 distance to the last delimiter. Never byte values or string identities. MLP 20 -> 24 -> 16 -> 6 ReLU
(1,006 parameters, 960 MACs per position), outputs = scores of {literal, c1..c4, dictionary}; absent classes are
masked out of the softmax.

### Training

Loss = expected regret under the masked softmax (bits) + 0.1 x cross-entropy to the lowest-regret class; Adam,
cosine schedule, 8 epochs, early stopping on Val loss (match-v5-new 16.20; json-old: v4/v5 Val).
- Mode 2 target (`m2`): the cost-to-go regrets of every position (a greedy parser may visit any position).
- Mode 1 target (`m1`): pruning a node that is NOT on the optimal path is free (the path keeps its cost), so off-path
  positions get literal = 0 / copies = 0.05 bits (no cross-entropy), on-path positions their regrets.
Thresholds were chosen on Val with the regret proxy (`bench_advisor proxy`) and two Val GPU sweeps.

## Offline Pareto table (held-out Test: 329 match-v5-new streams, patches 16.21-16.23, 319 MB)

Real RFC 7932 streams from the GPU (every one decoded by libbrotli = input). % of libbrotli: q10 rows vs
libbrotli q10, q11 rows vs libbrotli q11; KiB per match.json.br pair; p50 / p95 / worst = per-file % of
libbrotli. `recent` = json-v5-recent blob, `all` = json-all, `old` = json-old-v4v5 (schema-shift test). Mode 1
thresholds (chosen on Val): literal-only where p(literal) >= 0.9995 (q10) / 0.999 (q11); the DP warm-up windows
are never masked (see "Why"). "slots" = valid candidate slots per position before / after the mask.

| q | row | profile | projected MB/s (measured kernel) | projected MB/s (mask overhead removed) | GPU KiB/pair | libbrotli KiB/pair | % of libbrotli | p50 | p95 | worst | DP ms/MB | notes |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | **Phase B default (reference)** | - | 37.0 | 37.0 | 44.05 | 44.42 | 99.17 | 99.14 | 100.21 | 102.46 | 17.36 | C.0 measured |
| 10 | oracle literal-only mask (upper bound, no MLP cost) | - | 45.2 | 47.3 | 44.10 | 44.42 | 99.29 | 99.17 | 100.75 | 103.94 | 12.46 | 92.3 % masked |
| 10 | Mode 1 top-1 | recent | 33.5 | 35.3 | 44.13 | 44.42 | 99.35 | 99.29 | 100.45 | 102.61 | 18.65 | slots 2.27 -> 0.92 |
| 10 | Mode 1 top-2 | recent | 33.1 | 34.9 | 44.06 | 44.42 | 99.20 | 99.16 | 100.29 | 102.48 | 18.96 | slots 2.27 -> 1.69 |
| 10 | Mode 1 top-1 + literal-only | recent | 34.5 | 36.3 | 44.77 | 44.42 | 100.80 | 100.75 | 102.02 | 104.27 | 17.79 | 31.7 % lit-only, slots -> 0.61 |
| 10 | Mode 1 top-2 + literal-only | recent | 34.2 | 36.0 | 44.65 | 44.42 | 100.53 | 100.49 | 101.64 | 104.10 | 18.00 | 31.7 % lit-only, slots -> 1.10 |
| 10 | Mode 1 top-1 | all | 33.8 | 35.6 | 44.13 | 44.42 | 99.35 | 99.30 | 100.47 | 102.67 | 18.35 | slots 2.27 -> 0.92 |
| 10 | Mode 1 top-2 | all | 33.5 | 35.3 | 44.07 | 44.42 | 99.22 | 99.15 | 100.31 | 102.38 | 18.63 | slots 2.27 -> 1.69 |
| 10 | Mode 1 top-1 + literal-only | all | 35.1 | 36.9 | 44.63 | 44.42 | 100.49 | 100.42 | 101.64 | 104.39 | 17.26 | 36.0 % lit-only, slots -> 0.56 |
| 10 | Mode 1 top-2 + literal-only | all | 34.8 | 36.6 | 44.52 | 44.42 | 100.22 | 100.18 | 101.42 | 103.65 | 17.49 | 36.0 % lit-only, slots -> 1.01 |
| 10 | Mode 2 (MLP picks -> q9 parser, no DP) | recent | 91.4 | 91.4 | 58.30 | 44.42 | 131.25 | 131.59 | 133.90 | 134.96 | - | |
| 10 | Mode 2 (MLP picks -> q9 parser, no DP) | all | 91.4 | 91.4 | 57.94 | 44.42 | 130.45 | 130.78 | 133.16 | 134.25 | - | |
| 10 | Mode 2 (MLP picks -> q9 parser, no DP) | old | 91.4 | 91.4 | 56.55 | 44.42 | 127.32 | 127.61 | 129.91 | 130.83 | - | |
| 10 | Mode 2 baseline: q9 parser, own picks (no MLP) | - | 106.4 | 106.4 | 60.93 | 44.42 | 137.17 | 137.37 | 140.18 | 141.75 | - | |
| 11 | **Phase B default (reference)** | - | 13.9 | 13.9 | 41.77 | 41.10 | 101.65 | 101.56 | 102.38 | 102.79 | 48.64 | C.0 measured |
| 11 | oracle literal-only mask (upper bound, no MLP cost) | - | 19.2 | 19.8 | 41.83 | 41.10 | 101.77 | 101.58 | 102.81 | 104.26 | 28.91 | 92.4 % masked |
| 11 | Mode 1 top-1 | recent | 13.3 | 13.8 | 41.85 | 41.10 | 101.84 | 101.75 | 102.60 | 104.67 | 50.53 | slots 2.77 -> 0.92 |
| 11 | Mode 1 top-2 | recent | 13.1 | 13.7 | 41.78 | 41.10 | 101.66 | 101.58 | 102.35 | 103.69 | 51.56 | slots 2.77 -> 1.74 |
| 11 | Mode 1 top-1 + literal-only | recent | 14.1 | 14.7 | 42.11 | 41.10 | 102.47 | 102.34 | 103.18 | 104.46 | 45.90 | 35.7 % lit-only, slots -> 0.57 |
| 11 | Mode 1 top-2 + literal-only | recent | 14.1 | 14.7 | 42.03 | 41.10 | 102.28 | 102.18 | 102.95 | 104.64 | 46.21 | 35.7 % lit-only, slots -> 1.05 |
| 11 | Mode 1 top-1 | all | 13.3 | 13.9 | 41.84 | 41.10 | 101.80 | 101.74 | 102.55 | 103.72 | 50.18 | slots 2.77 -> 0.92 |
| 11 | Mode 1 top-2 | all | 13.1 | 13.7 | 41.79 | 41.10 | 101.67 | 101.57 | 102.40 | 104.46 | 51.36 | slots 2.77 -> 1.74 |
| 11 | Mode 1 top-1 + literal-only | all | 14.3 | 14.9 | 42.10 | 41.10 | 102.44 | 102.36 | 103.15 | 104.77 | 45.22 | 37.1 % lit-only, slots -> 0.55 |
| 11 | Mode 1 top-2 + literal-only | all | 14.1 | 14.7 | 42.03 | 41.10 | 102.27 | 102.18 | 102.97 | 104.68 | 45.96 | 37.1 % lit-only, slots -> 1.03 |

**All MB/s are PROJECTIONS**, not end-to-end measurements of an implemented advisor:
- reference = C.0's measured end-to-end wall clock (37.0 / 13.9 MB/s; all 1,000 streams, Phase B defaults);
- Mode 1 / oracle: C.0 minus the default DP stage time plus the masked DP stage time, both GPU timestamps
  (`--profile`) on this Test set. "measured kernel" uses the diagnostic `zopfli_dp_adv` as it is: its per-node
  mask read alone costs +8.7 % (q10, 18.87 ms/MB) / +6.6 % (q11, 51.86 ms/MB) DP time at an all-zero mask with
  identical bytes. "mask overhead removed" scales the default DP time by (masked / all-zero mask) of the same
  variant. "DP ms/MB" is the measured variant time;
- Mode 2: C.0 minus the calibration q9 parse + DP + finish stage times, plus the measured score + q9 parse
  times, plus the block-split / cluster change of the hook-free q9 run (hook runs inflate those stages);
- **MLP inference estimate 1.54 ms/MB**, added to every Mode 1 / Mode 2 row (not to the oracle): 960 MACs = 1,920
  FLOP per position at an assumed 10 % of the RX 9060 XT's ~25.6 TFLOP/s FP32 peak (0.75 ms/MB), plus the feature
  gather (candidates at p-1 .. p+2) estimated as 4x the measured m3_score kernel (0.197 ms/MB);
- the diagnostic host round trips are excluded: the decisions were computed in an untimed first run, the timed
  run only uploads them.

The Val (16.20) sweeps agreed (q10 default 99.29 %; top-2 + literal-only json-v5-recent 100.60 %).

## Generalization tests

| test | criterion | result | pass |
|---|---|---|---|
| (a) train vs test | advisor delta vs the default on Train (16.13-16.19, 574) vs Test (16.21-16.23, 329), gap < 0.2 pt | top-2 + literal-only: q10 recent +1.33 / +1.36 (gap 0.03), all +1.03 / +1.05 (0.02), old +1.06 / +1.09 (0.03); q11 recent +0.65 / +0.63 (0.02), all +0.64 / +0.63 (0.01); raw train-vs-test gaps 0.02-0.05. Mode 2 all +30.9 / +31.3 (0.37) | **PASS** (Mode 1); Mode 2 FAIL (moot at 130 %) |
| (b) username scramble | userId / displayName / accountId / gameName / tagLine values on Test replaced by random strings of the same length and class (consistent per stream, ~3.4 KB per stream); the advisor's % of libbrotli may move no more than the default's (+-0.1 pt) | libbrotli size +0.031 %, default +0.011 pt; q10 top-2 + lit-only recent -0.012 pt, all -0.005 pt; Mode 2 all -0.011 pt | **PASS** |
| (c) schema shift | v4 / v5-only blob vs match-v5-new blobs on Test (not worse by > 0.2 pt); early -> late patches | q10 top-2 + lit-only: old 100.26 %, recent 100.53 %, all 100.22 % (the fixed threshold is not equally strict per blob: old masks 27 %, recent 32 %, all 36 % of positions; per masked % old and recent are alike, all is best). Mode 2: old 127.3 %, recent 131.2 %, all 130.5 %. Per patch flat (below), train -> test gaps <= 0.03 pt | **PASS** (no degradation under either shift) |
| (d) tails | p95 / worst per-file % of libbrotli vs the default (q10 100.21 / 102.46, q11 102.38 / 102.79) | top-2: p95 +0.0..+0.1, worst -0.1..+1.7; top-2 + literal-only: q10 p95 101.42-101.64 (+1.2..1.4), worst 103.65-104.10 (+1.2..1.6); q11 p95 +0.6, worst +1.9; Mode 2 p95 130-134 % | **FAIL** for literal-only (the mean stays inside 101.0 %, the tail does not) |

Per patch, % of libbrotli on Test:

| run | 16.21 | 16.22 | 16.23 |
|---|---:|---:|---:|
| q10 default | 99.15 | 99.33 | 99.09 |
| q10 top-2 + lit-only, recent | 100.50 | 100.75 | 100.41 |
| q10 top-2 + lit-only, all | 100.20 | 100.43 | 100.10 |
| q10 top-2 + lit-only, old | 100.23 | 100.42 | 100.18 |
| q10 Mode 2, all | 130.74 | 130.31 | 130.33 |
| q11 default | 101.62 | 101.70 | 101.63 |
| q11 top-2 + lit-only, recent | 102.26 | 102.35 | 102.25 |
| q11 top-2 + lit-only, all | 102.25 | 102.33 | 102.25 |

## Why (diagnostics)

- Path density: 4.7 % of match-v5-new positions are nodes of the DP's optimal path (q10 and q11; v4 9.1 %).
  Off-path pruning is free, so the oracle loses almost nothing; the advisor has to find the on-path copy
  starts. The Val regret proxy (`bench_advisor proxy`) shows the price: at ~0.004 bits / position (~1 % size)
  only ~20 % of positions can be made literal-only, 32-36 % at ~0.007.
- DP cost structure: per 4-node chunk zopfli_dp pays 5 barriers (4 with 64-bit atomics) whatever the edge count;
  edges only add lane work. Hence top-k (25-60 % fewer candidate edges) is flat, and literal-only helps only via
  the skipped ring-probe / short-copy / edge work of masked nodes; even the 92 % oracle mask keeps 72 % (q10) /
  59 % (q11) of the DP time.
- Mode 2 regret decomposition on Val (cost-to-go regrets, bits per DP-path position): best possible 6-way choice
  0.82, trained MLP 1.34. The "other" class (ring copy at a non-candidate distance, short copy) is strictly best at
  14 % of path positions and 37 % of all positions; full-length picks cannot reproduce the DP's truncations.
- A masked tile root strands the DP: tile t's DP is rooted at T*t - 128, usually inside a long copy of the final
  path; with that position masked it must emit literals up to the next unmasked node (the oracle without this
  rule lost 20 %). Masks therefore never touch the 128-byte warm-up windows (6 % of positions).
- q10's candidate set (K = 4 nearest Pareto) hurts a greedy parser: the q9 parse over it is at 137 %; K = 8 helped
  little (134 % on the lavapipe subset).

## Verification

- CPU tile DP (advisor_dp.h) == GPU zopfli_dp path marks on 1,460 / 1,460 compared tiles (lavapipe, q10 / q11,
  single- and multi-block streams).
- Lavapipe with `--validation` before every GPU configuration (dump q10 / q11, base, q9, oracle, Mode 1 at both
  qualities with top-1 / top-2 / literal-only, Mode 2, scramble): 0 validation errors, all decode-verified; the
  all-zero mask through `zopfli_dp_adv` gives streams byte-identical to the default.
- Option A gate (remote lavapipe, fixed subset, one job per quality, bundle `c1gate`): q9 / q10 / q11 PASS,
  0 validation errors.
- **GPU golden check with all new knobs off: `tests/golden/m7-phase-b-defaults.tsv`, 2,691 streams compared,
  0 differences.** Production SPIR-V byte-identical to HEAD (280 files).
- GPU: no amdgpu faults in `journalctl -k` (one display-driver workqueue "hogged CPU" warning, unrelated).
- Fix found on the way (diagnostic path only): with `diag_q9_parse` the compressor read the (stale) zopfli scan
  status instead of the q9 parser's; it now checks the parser that ran.

## Reproduce

```
bench_advisor dump    --list LIST --quality 10 --out F.bin [--verify]
bench_advisor train   --train A.bin,B.bin --val V.bin --target m1 --offpath-eps 0.05 --epochs 8 --max-samples 9000000 --out W.bin
bench_advisor proxy   --val V.bin --blob W.bin
bench_advisor measure --list LIST --quality 10 --mode m1 --blob W.bin --topk 2 --theta 0.9995 --chunk 16 --profile --lib-cache C.tsv --csv out.csv
```
Lists: tab-separated `NAME br PATH.json.br` or `NAME pair MATCH.json TIMELINE.json`. Mode 2: `--mode m2 --blob
tests/bench/advisor_weights/json-all_m2_q10.bin`; oracle bound: `--mode oracle`; scramble: `--scramble 7`.
Mode 2 blobs were trained with the default loss (m2 target); Mode 1 blobs with `--target m1 --offpath-eps 0.05`.
