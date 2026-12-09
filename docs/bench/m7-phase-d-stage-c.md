# Milestone 7 Phase D, stage C: non-bit-exact, ratio-neutral DP speedups (2026-12-09)

Checkpoint: milestone-2 2f8d256 (782c91f = Track 2 merged: `zopfli_dp_tt` behind the automatic selector, auto
W, f9 below the threshold; bit-exact). Every candidate below is OPT-IN (an `Options` / `--copt` knob, default
off); no default changed. The production SPIR-V (`zopfli_dp_tt_l8*.spv`, `zopfli_dp*`) is byte-identical to
the checkpoint's (checked after every build).

**Result.** Two output-changing candidates are ratio-neutral or better and faster, and their combination meets
both user targets (peak device memory < 8 GiB, max submission <= 200 ms):

- **block_size 2 MiB** (`--block-size 2097152`): ratio better or equal everywhere (match-v5-new -0.15 / -0.12
  points), Silesia +36 % / +39 % MB/s on the dGPU, Silesia peak 10.1 -> 6.0 GiB. 69 golden differences.
- **light long-match interior skipping, L = 192** (`zopfli_tt_skip=192 zopfli_tt_skip_mode=1`): within
  +0.03 points everywhere, dGPU match-v5-new q11 +8 % (20.1 -> 21.7 MB/s). 787 golden differences. **Open
  issue: output depends on the batch composition** (see Candidate 1); fix one of two ways before it can be a
  default.
- **Both** (dGPU): match-v5-new 64.8 / 23.4 MB/s (default 59.8 / 20.1: +8 % / +16 %), Silesia 41.2 / 22.4
  (29.8 / 14.5: +38 % / +54 %), every ratio better or equal (json-batch q11 +0.01), peak 6.5 GiB, max
  submission 94 ms (iGPU 102 ms). 837 golden differences.

Not recommended: full (libbrotli-style) skipping (never ratio-neutral), dropping the tie-break key (no
occupancy gain: 96 VGPRs either way), 8 KiB q11 tiles (320-480 ms submissions, slower). 4 KiB q11 tiles gain
ratio (-0.64 points on match-v5-new) but miss the submission target (217 ms dGPU, 246 ms iGPU) at -4 % MB/s:
keep opt-in.

Without any output change, an 8 GiB device-memory budget already brings the default's Silesia peak from
10.1 to 7.2 GiB at no dGPU cost (it only lays the grow-only buffers out exactly; W and tt unchanged).

Code (all opt-in, defaults and production SPIR-V unchanged; golden 0 differences with defaults and with tt off
on the dGPU and the iGPU): d2e4411 (tt variants + knobs), 72b68d8 / 7c5d4fc (auto W: multi-meta-block waves
capped at 8 streams once they hold 64 MiB of input, which keeps 4 / 8 KiB tile configs from putting all 12
Silesia files into one 20-40 GiB wave; the default never reached that case).

## Method

- All sweeps on igpu-host's iGPU (Radeon 8060S, RADV, one slot), each configuration after its own iGPU gate
  (`igpu_gate.sh`: fixed subset, `--validation`, q9 -> q10 -> q11, decode-verified, no amdgpu lines; list
  under "Gates, golden, round trip"). The dGPU (RX 9060 XT) once, at the end (final numbers + golden).
- Per configuration three bench runs in the same iGPU series as the baseline: match-v5-new (1,000 live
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

Ratios (% of libbrotli; in brackets the difference to "base" in percentage points) are device-independent:
the dGPU session reproduced every iGPU ratio below to the third decimal. MB/s and submission times here are
the iGPU's (see the dGPU table for the final numbers). "ratio gate" = the brief's ratio-neutral rule.
"meets targets" uses the peak over all four corpora (Silesia sets it) and the longest submission of any run;
"-" = not run (q11-only configs: the tile candidates only change q11). "(0, 0)" peak = Silesia / web not run.
Rows of different bundles (ttC1 .. ttC4) share the same kernels; the bundles differ only in the auto-W host
code, which changes nothing for the default, the skip / nokey / blk2m rows or the T4 match rows (checked).

| config | % m5n q10 | % jb q10 | % sil q10 | % web q10 | % m5n q11 | % jb q11 | % sil q11 | % web q11 | MB/s m5n q10/q11 | MB/s jb q10/q11 | MB/s sil q10/q11 | peak MiB m5n/jb (sil, web) | max sub ms | decode bad | ratio gate | meets targets (<8 GiB, <=200 ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 99.19 | 97.74 | 100.48 | 99.79 | 101.67 | 100.67 | 101.55 | 100.77 | 50.5/16.3 | 55.1/22.3 | 22.5/12.0 | 3599/3393 (10301, 6761) | 123 | 0 | pass | no (10.1 GiB, 123 ms) |
| base, 8 GiB | 99.19 (+0.00) | 97.74 (+0.00) | 100.48 (+0.00) | 99.79 (+0.00) | 101.67 (+0.00) | 100.67 (+0.00) | 101.55 (+0.00) | 100.77 (+0.00) | 49.1/16.2 | 54.7/22.3 | 21.2/11.6 | 3599/3393 (7402, 6761) | 123 | 0 | pass | yes (7.2 GiB, 123 ms) |
| nokey | 99.19 (+0.00) | 97.74 (+0.00) | 100.47 (-0.01) | 99.85 (+0.06) | 101.66 (-0.01) | 100.68 (+0.00) | 101.52 (-0.03) | 100.75 (-0.01) | 49.8/16.4 | 55.1/22.4 | 22.4/12.0 | 3598/3393 (10302, 6764) | 120 | 0 | pass | no (10.1 GiB, 120 ms) |
| full skip 256 | 99.67 (+0.48) | 97.78 (+0.04) | - | - | 101.85 (+0.18) | 100.70 (+0.03) | - | - | 52.9/17.6 | 54.8/22.6 | -/- | 3598/3393 (0, 0) | 105 | 0 | FAIL | yes (3.5 GiB, 105 ms) |
| full skip 512 | 99.45 (+0.26) | - | - | - | 101.75 (+0.08) | - | - | - | 50.8/16.9 | -/- | -/- | 3598/0 (0, 0) | 111 | 0 | FAIL | yes (3.5 GiB, 111 ms) |
| light skip 64 | 100.35 (+1.16) | 98.34 (+0.60) | 100.52 (+0.04) | 99.84 (+0.05) | 103.08 (+1.41) | 101.18 (+0.51) | 101.55 (+0.00) | 100.78 (+0.01) | 57.4/21.2 | 63.0/30.4 | 23.1/12.4 | 3598/3393 (10301, 6763) | 91 | 0 | FAIL | no (10.1 GiB, 91 ms) |
| light skip 128 | 99.37 (+0.18) | - | - | - | 102.07 (+0.40) | - | - | - | 53.7/19.6 | -/- | -/- | 3599/0 (0, 0) | 71 | 0 | FAIL | yes (3.5 GiB, 71 ms) |
| light skip 192 | 99.21 (+0.02) | 97.74 (+0.00) | 100.48 (+0.00) | 99.80 (+0.01) | 101.70 (+0.03) | 100.68 (+0.01) | 101.55 (-0.00) | 100.75 (-0.02) | 50.8/17.7 | 55.4/23.3 | 22.7/12.2 | 3598/3393 (10301, 6761) | 101 | 0 | pass | no (10.1 GiB, 101 ms) |
| light skip 256 | 99.19 (-0.00) | 97.74 (+0.00) | 100.48 (-0.00) | 99.79 (+0.00) | 101.67 (-0.00) | 100.67 (+0.00) | 101.55 (-0.00) | 100.74 (-0.02) | 50.8/17.3 | 55.1/22.6 | 22.6/12.1 | 3599/3393 (10301, 6762) | 106 | 0 | pass | no (10.1 GiB, 106 ms) |
| blk2m | 99.04 (-0.15) | 97.74 (+0.00) | 100.44 (-0.04) | 99.73 (-0.06) | 101.55 (-0.12) | 100.67 (+0.00) | 101.48 (-0.06) | 100.64 (-0.12) | 50.6/17.0 | 54.7/22.3 | 28.5/14.5 | 3880/3393 (6112, 6673) | 122 | 0 | pass | yes (6.5 GiB, 122 ms) |
| blk2m, 8 GiB | 99.04 (-0.15) | 97.74 (+0.00) | 100.44 (-0.04) | 99.73 (-0.06) | 101.55 (-0.12) | 100.67 (+0.00) | 101.48 (-0.06) | 100.64 (-0.12) | 50.8/16.9 | 55.0/22.3 | 28.7/14.5 | 3880/3393 (6112, 6673) | 122 | 0 | pass | yes (6.5 GiB, 122 ms) |
| light 192 + blk2m | 99.06 (-0.13) | 97.74 (+0.00) | 100.43 (-0.04) | 99.73 (-0.05) | 101.57 (-0.09) | 100.68 (+0.01) | 101.47 (-0.08) | 100.64 (-0.12) | 53.3/18.8 | 55.8/23.2 | 29.4/16.0 | 3880/3393 (6112, 6674) | 102 | 0 | pass | yes (6.5 GiB, 102 ms) |
| light 256 + blk2m | 99.04 (-0.15) | 97.74 (+0.00) | 100.44 (-0.04) | 99.73 (-0.05) | 101.54 (-0.13) | 100.67 (+0.00) | 101.47 (-0.08) | 100.64 (-0.12) | 52.9/18.1 | 55.1/22.6 | 29.3/15.7 | 3880/3393 (6112, 6674) | 105 | 0 | pass | yes (6.5 GiB, 105 ms) |
| T4 (q11) | - | - | - | - | 101.03 (-0.64) | 100.39 (-0.29) | 101.52 (-0.03) | 100.67 (-0.09) | -/15.1 | -/21.4 | -/8.4 | 6334/5216 (10287, 8070) | 246 | 0 | pass | no (10.0 GiB, 246 ms) |
| T4, 8 GiB | - | - | - | - | 101.03 (-0.64) | 100.39 (-0.29) | 101.52 (-0.03) | 100.67 (-0.09) | -/15.1 | -/21.4 | -/8.4 | 6334/5216 (7388, 7322) | 246 | 0 | pass | no (7.2 GiB, 246 ms) |
| T4 wave 2k | - | - | - | - | 101.03 (-0.64) | 100.39 (-0.29) | 101.52 (-0.03) | 100.67 (-0.09) | -/12.1 | -/15.4 | -/8.5 | 6065/4936 (10287, 7274) | 190 | 0 | pass | no (10.0 GiB, 190 ms) |
| T4 + blk2m | - | - | - | - | 100.91 (-0.76) | 100.39 (-0.29) | 101.44 (-0.11) | 100.66 (-0.10) | -/16.6 | -/21.4 | -/11.9 | 6917/5216 (11642, 9089) | 245 | 0 | pass | no (11.4 GiB, 245 ms) |
| T8 | - | - | - | - | 100.71 (-0.96) | 100.24 (-0.44) | 101.53 (-0.02) | 100.66 (-0.11) | -/16.1 | -/16.5 | -/6.6 | 11145/8929 (39526, 13601) | 482 | 0 | pass | no (38.6 GiB, 482 ms) |
| T8 inflight 2k | - | - | - | - | 100.71 (-0.96) | 100.24 (-0.44) | 101.53 (-0.02) | 100.66 (-0.11) | -/12.0 | -/16.0 | -/6.6 | 6250/5195 (20078, 9384) | 358 | 0 | pass | no (19.6 GiB, 358 ms) |
| T8 inflight 2k, 8 GiB | - | - | - | - | 100.71 (-0.96) | 100.24 (-0.44) | 101.53 (-0.02) | 100.66 (-0.11) | -/12.0 | -/15.9 | -/4.8 | 6250/5195 (6622, 7706) | 366 | 0 | pass | no (7.5 GiB, 366 ms) |
| T8 inflight 2k wave 1k | - | - | - | - | 100.71 (-0.96) | 100.24 (-0.44) | 101.53 (-0.02) | 100.66 (-0.11) | -/8.8 | -/11.3 | -/6.2 | 5986/4915 (19817, 9136) | 320 | 0 | pass | no (19.4 GiB, 320 ms) |

### 8 GiB budget (`VBR_MAX_VRAM_MB=8192`) and the two causes of the peak

(a) **Large-input waves.** The default's 10.1 GiB comes from Silesia (8 files up to 51 MB per wave, slots
holding the whole input). With the 8 GiB budget the wave logic keeps **W = 8 and zopfli_dp_tt** (no f9
fallback, same DP submissions) and only switches the grow-only slot / wave buffers to an exact layout:
Silesia peak 10.1 -> 7.2 GiB, ratio identical; cost on the iGPU -6 % / -3 % Silesia MB/s (22.5 -> 21.2,
12.0 -> 11.6), on the dGPU none (29.8 / 14.5 -> 29.7 / 14.6). block_size 2 MiB removes the cause instead:
4 streams per wave, 6.0 GiB without any budget.

(b) **tt scratch of the 4 / 8 KiB q11 tiles.** On the original auto W (ttC1) the tile configs packed all 12
Silesia files into one wave (W = 12: 19.8 GiB at 4 KiB, 20-39 GiB at 8 KiB). The budget then shrank the wave
to W = 5 (3 waves, 6.6 GiB) at -18 % (T4, wave 2k) / -27 % (T8, inflight 2k) Silesia MB/s; it never fell back
to f9. Commits 72b68d8 / 7c5d4fc cap such waves at 8 streams once they hold 64 MiB: T4 then peaks at the
default's 10.0 GiB (7.2 GiB with the budget, no speed loss) and its match-v5-new waves are unchanged
(15.1 MB/s, 58 waves; a plain 8-stream cap had cost -15 %). The match corpora stay under 7 GiB with every
candidate; T4 on match-v5-new uses 6.2 GiB (default 3.5 GiB) for the larger tile scratch.

| Silesia q11, iGPU | W | waves | peak | MB/s | kernels |
|---|---:|---:|---:|---:|---|
| default | 8 | 2 | 10.1 GiB | 12.0 | tt 14 / 428 DP submissions |
| default, 8 GiB | 8 | 2 | 7.2 GiB | 11.6 | same |
| T4 wave 2k (ttC1) | 12 | 1 | 19.4 GiB | 8.7 | all tt |
| T4 wave 2k, 8 GiB (ttC1) | 5 | 3 | 6.5 GiB | 7.1 | all tt |
| T8 inflight 2k (ttC1) | 12 | 1 | 19.6 GiB | 6.6 | all tt |
| T8 inflight 2k, 8 GiB (ttC1) | 5 | 3 | 6.5 GiB | 4.8 | all tt |
| T4 (ttC3 / ttC4 cap) | 8 | 2 | 10.0 GiB | 8.4 | all tt |
| T4, 8 GiB (cap) | 8 | 2 | 7.2 GiB | 8.4 | all tt |
| blk2m | 4 | 3 | 6.0 GiB | 14.5 | tt 48 / 192 |

## Candidate 1: long-match interior skipping in zopfli_dp_tt (`zopfli_tt_skip`, `zopfli_tt_skip_mode`)

`zopfli_dp_tt_l8_sk*.spv` (`-DTT_SKIP`, ZopfliVariant::skip / skip_mode, push constant `skip_len`, `skip_mode`).
After a fully evaluated node j whose longest backward candidate or ring-probe match has length L >= `skip`,
nodes j + 1 .. j + L - 1 are "interior": they are resolved as usual (cost, distance ring, path info; reachable
by the literal path and by every edge into them) but relax fewer out-edges:

- mode 0 (full, libbrotli's ZopfliComputeShortestPath skip): no out-edges at all;
- mode 1 (light): only ONE edge per backward candidate (its full length, as for matches above
  max_zopfli_len); no ring probes, short copies, dictionary or per-length segments.

| skip | L | match-v5-new q10 / q11 | json-batch q10 / q11 | Silesia / web | MB/s match-v5-new q10 / q11 (iGPU) | q11 DP ms/MB |
|---|---:|---|---|---|---|---:|
| (default) | - | 99.19 / 101.67 | 97.74 / 100.67 | | 50.5 / 16.3 | 28.7 |
| full | 16 | +26.65 / +31.64 | +20.60 / +24.45 | +0.49..+4.41 | 68.4 / 24.3 | |
| full | 64 | +5.22 / +6.58 | +3.76 / +5.07 | +0.05..+0.83 | 62.1 / 22.3 | |
| full | 128 | +1.54 / +1.67 | +0.30 / +0.35 | +0.02..+0.28 | 55.6 / 20.1 | 17.2 |
| full | 256 | +0.48 / +0.18 | +0.04 / +0.03 | | 52.9 / 17.6 | |
| full | 512 | +0.26 / +0.08 | | | 50.8 / 16.9 | |
| light | 32 | +5.85 / +5.73 | | | 56.9 / 21.0 | 15.5 |
| light | 64 | +1.16 / +1.41 | +0.60 / +0.51 | +0.00..+0.05 | 57.4 / 21.2 | 15.3 |
| light | 128 | +0.18 / +0.40 | | | 53.7 / 19.6 | 18.6 |
| **light** | **192** | **+0.02 / +0.03** | **+0.005 / +0.007** | **-0.02..+0.01** | **50.8 / 17.7** | **23.4** |
| light | 256 | -0.00 / -0.00 | +0.00 / +0.00 | -0.02..+0.00 | 50.8 / 17.3 | 25.1 |

dGPU (RX 9060 XT): light 192: match-v5-new 61.3 / 21.7 MB/s (default 59.8 / 20.1), json-batch 63.7 / 27.3
(63.7 / 26.5), Silesia 30.2 / 14.9 (29.8 / 14.5); light 256: 61.1 / 21.2.

Findings:
- Full skipping is far from ratio-neutral on this data: JSON has long matches almost everywhere, and the
  interior positions of one long match often start other long matches (other distances) that the optimal
  parse uses. libbrotli only skips above max_zopfli_len = 150 / 325; even at L = 512 we lose +0.26 / +0.08
  points on match-v5-new for +0.6 / +4 % MB/s.
- Light skipping keeps the long transitions: **L = 192 is ratio-neutral** (match-v5-new +0.02 / +0.03,
  json-batch +0.005 / +0.007, Silesia / web within 0.02 points) and shortens the q11 DP on match-v5-new by 19 %
  (28.7 -> 23.4 ms/MB on the iGPU): +9 % q11 MB/s on the iGPU, +8 % on the dGPU (20.1 -> 21.7). L = 256 is
  neutral to the third decimal with about half the gain; L = 128 and below cost ratio (128: +0.18 / +0.40).
- Bytes then depend on the kernel selection: rounds that run f9 (below the tt threshold) do not skip, so
  the same stream compressed alone or in another batch can give different (valid) bytes. The bench's
  json-batch re-run flags exactly this ("output differs from the match run": 6-8 streams per light config,
  68 with full skipping; all decode OK). See the Recommendation for the two ways to fix it.
- Register use / occupancy unchanged: RADV null-device stats (gfx1200) of `zopfli_dp_tt_l8_sk`: 96 VGPRs,
  16 subgroups per SIMD, 31,548 B code (tt8: 96, 16, 30,772 B). The mode is a push constant (one SPIR-V).

## Candidate 2: dropping the tie-break key (`zopfli_tt_nokey`)

`zopfli_dp_tt_l8_nk*.spv` (`-DTT_NOKEY`): relaxations compare the cost only and read 4 instead of 8 bytes of
the target record (the key still carries len / cand for the resolve). RADV shader stats (null device,
gfx1200): **96 VGPRs, 16 waves per SIMD before and after** (5,533 -> 5,482 instructions): the kernel is
VGPR-bound at 96 and the key costs no registers that would raise occupancy (17 waves would need <= 88). Ratio
neutral (+-0.01 points on match-v5-new / json-batch, web q10 +0.06), DP -1 %: not worth a default.

## Candidate 3: block_size 2 MiB (`Options::block_size` / `--block-size 2097152`)

`Options::block_size` = 2 MiB meta-blocks instead of 1 MiB (an existing option; stage B measured it as well).
Ratio better or equal on every corpus (match-v5-new -0.15 / -0.12, Silesia -0.04 / -0.06, web -0.06 / -0.12,
json-batch +-0.00). Larger inputs need fewer meta-block rounds: Silesia
+27 % / +21 % MB/s on the iGPU, +36 % / +39 % on the dGPU (29.8 / 14.5 -> 40.4 / 20.2), match-v5-new +5 % /
+6 % (dGPU). Silesia peak 10.1 -> 6.0 GiB (4 streams per wave), match-v5-new 3.5 -> 3.8 GiB. Max submission
unchanged (98 ms dGPU, 122 ms iGPU). Golden: 69 differences (only inputs above 1 MiB can change). Meets both targets.
Combined with light skip 192 it is the recommended configuration (row "light 192 + blk2m").

## Candidate 4: q11 tiles of 4 / 8 KiB (`zopfli_tt=8 zopfli_tile=4096|8192 zopfli_warm=128`)

q11 only (`--quality 11`, tile 4096 / 8192, warm-up 128; tiles are a q11 option because q10 already reaches
its ratio with 2 KiB tiles). Larger tiles reduce the tile-boundary loss: 4 KiB -0.64 / 8 KiB -0.96 points on
match-v5-new, -0.29 / -0.44 on json-batch. But each tile is a longer serial DP chain, so a submission of the
same number of tiles takes longer, and the auto wave (tiles in flight) holds more scratch:

- 4 KiB (T4): max submission 246 ms iGPU / 217 ms dGPU (target <= 200 ms: no); MB/s -7 % iGPU / -4 % dGPU on
  match-v5-new (15.1 / 19.2 vs 16.3 / 20.1), Silesia -30 % / -25 %. Halving the tiles per submission
  (`zopfli_tt_wave=2048`) gives 190 ms on the iGPU but -26 % MB/s. With 2 MiB blocks: -0.76 points,
  same MB/s as the default on match-v5-new (16.6 iGPU), 245 ms, 11.4 GiB peak. Golden: 808 of 897 q11 streams.
- 8 KiB (T8): 320-480 ms submissions on the iGPU, -26 %..-46 % MB/s with the bounded scratch (inflight 2k);
  without it 38.6 GiB on Silesia. Not viable as a default.

Verdict: the ratio gain is real but costs speed and misses the submission target on both GPUs (it would need
the DP itself to get faster per tile, not a host knob). Keep opt-in.

## Gates, golden, round trip

- iGPU gates (`igpu_gate.sh`, igpu-host Radeon 8060S, validation layer on, q9 -> q10 -> q11, decode-verified,
  no amdgpu lines): 24 PASS on the four stage C bundles (ttC1: def, nk, sk16, sk32nk, blk2m, T4, T4w2k,
  T8i2k, T8i2kw1k; ttC2: skl32, skl256blk2m; ttC3: def, skl192, skl256, blk2m, skl192blk2m, skl256blk2m, T4,
  T4w2k, T4blk2m; ttC4 = HEAD: def, T4, blk2m, skl192blk2m). One FAIL on ttC3 was a typo in my gate script
  (`T4--batch`: bench_compress rejected the arguments, rc 2, nothing ran on the GPU); re-gated as ttC3 T4 and
  ttC4 T4, both PASS. Every config was gated on its bundle before its sweep runs, except the four T8
  geometry rows (gated as T8i2k / T8i2kw1k: same kernel, only the wave knobs differ).
- Golden (2,691 streams: Silesia, web, match-v4 500, match-v5 240 at q9 / q10 / q11):
  - defaults: **0 differences** on the dGPU (HEAD, `tests/golden/m7-phase-b-defaults.tsv`) with tt
    automatic and with `zopfli_tt=0`, and on the iGPU (ttC3 and ttC4);
  - candidates (iGPU, vs the same golden): blk2m 69, light 256 602, light 192 787, light 256 + blk2m 656,
    light 192 + blk2m 837, nokey 1,652, T4 808 of 897 (q11 only).
- Round trip: every stream of every run (iGPU sweeps, gates, goldens, dGPU session) decoded by libbrotli
  byte-identical to its input; 0 decode failures. The bench's json-batch re-run reports 6-8 "output differs
  from the match run" per skip config: same-stream bytes differ between the two batch compositions (both
  valid), see Candidate 1.

## dGPU (single end-of-work session, RX 9060 XT)

One session (`res_run.sh --gpu`, HEAD = build-snapC4 = 7c5d4fc, 2026-12-09 00:05-00:29); no amdgpu
kernel lines during the session (`journalctl -k`; the only amdgpu lines are from the boot at 23:56). Golden
with defaults and with tt off: 0 differences each.

| config | % m5n q10 | % jb q10 | % sil q10 | % web q10 | % m5n q11 | % jb q11 | % sil q11 | % web q11 | MB/s m5n q10/q11 | MB/s jb q10/q11 | MB/s sil q10/q11 | peak MiB m5n/jb (sil, web) | max sub ms | decode bad | ratio gate | meets targets (<8 GiB, <=200 ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 99.19 | 97.74 | 100.48 | 99.79 | 101.67 | 100.67 | 101.55 | 100.77 | 59.8/20.1 | 63.7/26.5 | 29.8/14.5 | 3599/3393 (10301, 6761) | 98 | 0 | pass | no (10.1 GiB, 98 ms) |
| skl192 | 99.21 (+0.02) | 97.74 (+0.00) | 100.48 (+0.00) | 99.80 (+0.01) | 101.70 (+0.03) | 100.68 (+0.01) | 101.55 (-0.00) | 100.75 (-0.02) | 61.3/21.7 | 63.7/27.3 | 30.2/14.9 | 3598/3393 (10301, 6761) | 94 | 0 | pass | no (10.1 GiB, 94 ms) |
| skl256 | 99.19 (-0.00) | 97.74 (+0.00) | - | - | 101.67 (-0.00) | 100.67 (+0.00) | - | - | 61.1/21.2 | 63.7/26.8 | -/- | 3599/3393 (0, 0) | 98 | 0 | pass (partial) | yes (3.5 GiB, 98 ms) |
| blk2m | 99.04 (-0.15) | 97.74 (+0.00) | 100.44 (-0.04) | 99.73 (-0.06) | 101.55 (-0.12) | 100.67 (+0.00) | 101.48 (-0.06) | 100.64 (-0.12) | 62.9/21.3 | 64.2/26.7 | 40.4/20.2 | 3880/3393 (6112, 6673) | 98 | 0 | pass | yes (6.5 GiB, 98 ms) |
| light 192 + blk2m | 99.06 (-0.13) | 97.74 (+0.00) | 100.43 (-0.04) | 99.73 (-0.05) | 101.57 (-0.09) | 100.68 (+0.01) | 101.47 (-0.08) | 100.64 (-0.12) | 64.8/23.4 | 64.2/27.4 | 41.2/22.4 | 3880/3393 (6112, 6674) | 94 | 0 | pass | yes (6.5 GiB, 94 ms) |
| T4 (q11) | - | - | - | - | 101.03 (-0.64) | 100.39 (-0.29) | 101.52 (-0.03) | 100.67 (-0.09) | -/19.2 | -/26.7 | -/10.9 | 6334/5216 (10287, 8070) | 217 | 0 | pass | no (10.0 GiB, 217 ms) |
| base, 8 GiB | 99.19 (+0.00) | 97.74 (+0.00) | 100.48 (+0.00) | 99.79 (+0.00) | 101.67 (+0.00) | 100.67 (+0.00) | 101.55 (+0.00) | 100.77 (+0.00) | 59.8/20.1 | 63.7/26.5 | 29.7/14.6 | 3599/3393 (7402, 6761) | 98 | 0 | pass | yes (7.2 GiB, 98 ms) |
| blk2m, 8 GiB | 99.04 (-0.15) | 97.74 (+0.00) | 100.44 (-0.04) | 99.73 (-0.06) | 101.55 (-0.12) | 100.67 (+0.00) | 101.48 (-0.06) | 100.64 (-0.12) | 62.9/21.3 | 64.2/26.7 | 40.5/20.2 | 3880/3393 (6112, 6673) | 98 | 0 | pass | yes (6.5 GiB, 98 ms) |

## Recommendation

Defaults for the user's single golden regeneration, in order of confidence:

1. **block_size 2 MiB** (default `Options::block_size`): better ratio everywhere, +36 % / +39 % Silesia
   (dGPU), Silesia peak 6.0 GiB, no submission cost. Changes 69 golden streams (only inputs above 1 MiB can change).
2. **light interior skipping, L = 192** (`zopfli_tt_skip = 192`, `zopfli_tt_skip_mode = 1`): +8 % q11 on
   match-v5-new / +3 % json-batch (dGPU) within +0.03 points. **Only after the determinism fix** (below);
   L = 256 is the more conservative choice (+-0.00 points, +5 % q11). With (1): 64.8 / 23.4 MB/s on
   match-v5-new (+8 % / +16 %), peak 6.5 GiB, 94 ms: meets both targets.
3. Independently of output: run with an 8 GiB (or device-derived) memory budget when the device has more:
   no ratio change, no dGPU cost, the default's Silesia peak falls to 7.2 GiB.

Keep as opt-in only: 4 / 8 KiB q11 tiles, full skipping, nokey.

**Skip determinism (must be decided before (2) becomes a default).** zopfli_dp_tt skips; f9 `zopfli_dp`
(chosen per meta-block round when a submission averages fewer than 1,792 / 2,304 tiles) does not. So a stream
gets different (valid) bytes when compressed alone, in a small batch or in a large one. Two options:

- **A. Apply the same skip in f9** (`zopfli_dp.glsl`). Its phase X already resolves each chunk's nodes in
  order on every thread, so the skip-to position is a uniform value there; interior nodes then generate only
  their candidates' longest edges in phases A..C. Must be bit-identical to the tt variant (as today), in all
  f9 variants (portable, int64 atomics, the Track 1 fast variants). Effort: ~1.5-2 days of shader work +
  ~0.5 day gates / golden. Keeps the f9 speed for small batches and gives them the skip speedup too.
- **B. Batch-independent rule on the host**: when skip is on, run zopfli_dp_tt for every round (selector
  off). Effort: ~2-4 hours + measurement. Cost: small batches and single streams run tt below its crossover
  (stage 2: there f9 is faster), i.e. slower single-stream / small-batch q10 / q11.

My preference is A (no speed trade-off, f9 is the kernel small inputs use); B is the quick way to make the
batch benchmark numbers above deterministic.

## Risks

- Skip output is batch-dependent until A or B lands (above); do not change the default before that.
- The skip threshold was tuned on JSON (match-v5-new, json-batch) and checked on Silesia / web; text with many
  long repeats of different distances (logs, generated code) could lose more at L = 192 than measured; L = 256
  has more margin.
- block_size 2 MiB doubles the meta-block of large inputs: the decoder side (tier 1 / tier 2 GPU decode) was
  not re-measured in this stage (frozen; libbrotli decodes everything).
- Peak memory is measured by the bench's own accounting (reserve + warm-up + batch); the driver's own
  allocations are not included.
- iGPU MB/s is for direction; the dGPU numbers are one session each (no repeats).

## Reproduce

```
# iGPU (igpu-host): gate, then the three runs per configuration
igpu_gate.sh BUNDLE TAG --batch 0 --wave-log [config]
bench_compress --prod-dir @DATA@/match-v5-new --no-silesia --no-web --no-match --no-batch --quality 10,11 \
  --threads 0 --no-tier2 --no-sync-stats --profile --cpu-cache CACHE --csv rows.csv [config]
bench_compress --no-silesia --no-web ... (match corpora + json-batch)    bench_compress --no-match --no-batch --web-dir WEB ...
# configs: --block-size 2097152 | --copt zopfli_tt_skip=192 --copt zopfli_tt_skip_mode=1 | --copt zopfli_tt_nokey=1
#          --quality 11 --copt zopfli_tt=8 --copt zopfli_tile=4096 --copt zopfli_warm=128 [--copt zopfli_tt_wave=2048]
#          8 GiB budget: VBR_MAX_VRAM_MB=8192
# shader stats (no GPU): VK_DRIVER_FILES=radeon_icd.json RADV_FORCE_FAMILY=gfx1200 RADV_DEBUG=shaderstats,nocache \
#   test_zopfli --tt 8 [--tt-skip L] --no-check --bench 0 --silesia-cap 4096   (TT_NOKEY=1 for the _nk variant)
```
