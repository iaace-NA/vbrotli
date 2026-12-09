# Milestone 7 Phase D, stage C: non-bit-exact, ratio-neutral DP speedups (2026-12-09)

Checkpoint: milestone-2 2f8d256 (782c91f = Track 2 merged: `zopfli_dp_tt` behind the automatic selector, auto
W, f9 below the threshold; bit-exact). Every candidate below is OPT-IN (an `Options` / `--copt` knob, default
off); no default changed. The production SPIR-V (`zopfli_dp_tt_l8*.spv`, `zopfli_dp*`) is byte-identical to
the checkpoint's (checked after every build).

@@SUMMARY@@

## Method

- All sweeps on igpu-host's iGPU (Radeon 8060S, RADV, one slot), each configuration after its own iGPU gate
  (`igpu_gate.sh`: fixed subset, `--validation`, q9 -> q10 -> q11, decode-verified, no amdgpu lines): 17 gates,
  all PASS (list at the end). The dGPU (RX 9060 XT) once, at the end (final numbers + golden).
- Per configuration three bench runs, same bundle and session as the baseline: match-v5-new (1,000 live
  streams), the default match corpora + json-batch (match-v4 5,413, match-v5 240, json-batch 3,774 of them
  re-run as one batch) and Silesia + web (12 + 145 files), q10 and q11 (q11 only for the tile candidates).
- % of libbrotli = sum of GPU .br bytes / sum of libbrotli bytes over the corpus (from the bench CSV, 3
  decimals; libbrotli results cached per file / quality). "base" = the current default in the same session.
  Ratio-neutral (brief) = at most +0.05 percentage points vs base on match-v5-new / json-batch (q10, q11),
  Silesia / web q10 <= 101.0 %, Silesia / web q11 at most +0.05 points.
- Every stream of every run was decoded by libbrotli byte-identical to its input ("decode bad" = 0
  everywhere). MB/s = bench wall clock (upload + GPU + readback) per corpus; peak = the bench's device-memory
  high-water mark (reserve + warm-up + batch) per corpus run; max sub = the longest single GPU submission.
- User targets for a clean default candidate: peak device memory < 8 GiB (8 GB / 12 GB GPUs run it without
  falling back to f9) and max submission <~100-200 ms.

## Decision table (igpu-host iGPU)

@@TABLE@@

@@BUDGET@@

## Candidate 1: long-match interior skipping in zopfli_dp_tt (`zopfli_tt_skip`, `zopfli_tt_skip_mode`)

`zopfli_dp_tt_l8_sk*.spv` (`-DTT_SKIP`, ZopfliVariant::skip / skip_mode, push constant `skip_len`, `skip_mode`).
After a fully evaluated node j whose longest backward candidate or ring-probe match has length L >= `skip`,
nodes j + 1 .. j + L - 1 are "interior": they are resolved as usual (cost, distance ring, path info; reachable
by the literal path and by every edge into them) but relax fewer out-edges:

- mode 0 (full, libbrotli's ZopfliComputeShortestPath skip): no out-edges at all;
- mode 1 (light): only ONE edge per backward candidate (its full length, as for matches above
  max_zopfli_len); no ring probes, short copies, dictionary or per-length segments.

@@SKIP@@

Findings:
- Full skipping is far from ratio-neutral on this data: JSON has long matches almost everywhere, and the
  interior positions of one long match often start other long matches (other distances) that the optimal
  parse uses. libbrotli only skips above max_zopfli_len = 150 / 325; even at L = 512 we lose +0.26 / +0.08
  points on match-v5-new for +0.6 / +4 % MB/s.
- Light skipping keeps the long transitions: **L = 256 is ratio-neutral** (match-v5-new / json-batch within
  0.005 points) and speeds the q11 DP up by 12 % on match-v5-new (28.73 -> 25.14 ms/MB, 16.3 -> 17.3 MB/s),
  q10 by 6 % (DP) / +0.6 % (MB/s); json-batch q11 +1 %. Below 256 it costs ratio (128: +0.18 / +0.40).
- Bytes then depend on the kernel selection: rounds that run f9 (below the tt threshold) do not skip, so
  the same stream compressed alone or in another batch can give different (valid) bytes. The bench's
  json-batch re-run flags exactly this ("output differs from the match run", 68 streams, decode OK); a
  default would need the same rule in zopfli_dp (f9) or tt for every round.
- Register use / occupancy unchanged (96 VGPRs, 16 waves per SIMD).

## Candidate 2: dropping the tie-break key (`zopfli_tt_nokey`)

`zopfli_dp_tt_l8_nk*.spv` (`-DTT_NOKEY`): relaxations compare the cost only and read 4 instead of 8 bytes of
the target record (the key still carries len / cand for the resolve). RADV shader stats (null device,
gfx1200): **96 VGPRs, 16 waves per SIMD before and after** (5,533 -> 5,482 instructions): the kernel is
VGPR-bound at 96 and the key costs no registers that would raise occupancy (17 waves would need <= 88). Ratio
neutral (+-0.01 points on match-v5-new / json-batch, web q10 +0.06), DP -1 %: not worth a default.

## Candidate 3: block_size 2 MiB (`Options::block_size` / `--block-size 2097152`)

@@BLK@@

## Candidate 4: q11 tiles of 4 / 8 KiB (`zopfli_tt=8 zopfli_tile=4096|8192 zopfli_warm=128`)

@@TILES@@

## Gates, golden, round trip

@@GATES@@

## dGPU (single end-of-work session, RX 9060 XT)

@@DGPU@@

## Recommendation

@@RECO@@

## Risks

@@RISKS@@

## Reproduce

```
# iGPU (igpu-host): gate, then the three runs per configuration
igpu_gate.sh BUNDLE TAG --batch 0 --wave-log [config]
bench_compress --prod-dir @DATA@/match-v5-new --no-silesia --no-web --no-match --no-batch --quality 10,11 \
  --threads 0 --no-tier2 --no-sync-stats --profile --cpu-cache CACHE --csv rows.csv [config]
bench_compress --no-silesia --no-web ... (match corpora + json-batch)    bench_compress --no-match --no-batch --web-dir WEB ...
# configs: --block-size 2097152 | --copt zopfli_tt_skip=256 --copt zopfli_tt_skip_mode=1 | --copt zopfli_tt_nokey=1
#          --quality 11 --copt zopfli_tt=8 --copt zopfli_tile=4096 --copt zopfli_warm=128 [--copt zopfli_tt_wave=2048]
#          8 GiB budget: VBR_MAX_VRAM_MB=8192
# shader stats (no GPU): VK_DRIVER_FILES=radeon_icd.json RADV_FORCE_FAMILY=gfx1200 RADV_DEBUG=shaderstats,nocache \
#   test_zopfli --tt 8 [--tt-skip L] --no-check --bench 0 --silesia-cap 4096   (TT_NOKEY=1 for the _nk variant)
```
