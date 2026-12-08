# Milestone 7 Phase B report (2026-12-08)

Phase B goal (PLAN.md): maximize GPU-only batch throughput on the production JSON workload at q10 / q11,
with q10 held to **<= 101.0 % of libbrotli -10** on json-batch, Silesia and web. Branch `milestone-2`,
local commits only. Hardware: RX 9060 XT 16 GB (RADV); CPU baselines on this workstation's
Ryzen 7 9800X3D (8C/16T) and, for reference, cpu-9950x3d's Ryzen 9 9950X3D (16C/32T,
`docs/bench/cpu-9950x3d/`).

## Headline: json-batch (546 match.json.br pairs of 150-800 KiB; match-v4 sample 500 + match-v5 sample 240)

GPU = vbrotli `compress_batch`, waves of 8, end-to-end wall clock (upload + GPU + readback).
CPU = libbrotli 1.2.1 `BrotliEncoderCompress`, text mode, lgwin 22, one stream per thread.

| quality | GPU MB/s | libbrotli 1T | 8T | 16T | GPU vs 8T | GPU vs 16T | GPU % of libbrotli bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | **37.0** | 4.42 | 34.4 | 46.7 | 1.08x | 0.79x | **98.41** |
| 11 | **14.8** | 1.30 | 9.95 | 13.1 | 1.49x | 1.13x | **100.95** |

cpu-9950x3d (9950X3D) libbrotli for comparison: q10 8T 36.8, 16T 71.5, 32T 95.0 MB/s; q11 8T 11.0,
16T 21.2, 32T 25.7 MB/s.

Compressed size per match.json.br pair (KiB = 1024 bytes):

| quality | corpus | pairs | libbrotli KiB/pair | vbrotli GPU KiB/pair | GPU - libbrotli | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 14.48 | 14.13 | -0.35 | 97.58 |
| 10 | match-v5 | 240 | 35.66 | 35.33 | -0.33 | 99.07 |
| 10 | json-batch | 546 | 23.26 | 22.89 | -0.37 | 98.41 |
| 11 | match-v4 | 500 | 13.50 | 13.59 | +0.09 | 100.63 |
| 11 | match-v5 | 240 | 32.91 | 33.32 | +0.41 | 101.26 |
| 11 | json-batch | 546 | 21.56 | 21.76 | +0.21 | 100.95 |

## Silesia and web (gate corpora)

| quality | corpus | % of libbrotli | GPU MB/s | libbrotli 1T | 8T | 16T |
|---:|---|---:|---:|---:|---:|---:|
| 10 | Silesia (212 MB) | **100.48** | 24.7 | 2.39 | 7.03 | 7.01 |
| 10 | web (38.8 MB) | **99.79** | 22.0 | 4.29 | 27.0 | 24.4 |
| 11 | Silesia | 101.55 | 13.4 | 1.06 | 3.42 | 3.28 |
| 11 | web | 100.77 | 11.9 | 1.52 | 11.6 | 10.0 |

q10 passes the 101.0 % gate on all three corpora (json-batch 98.41, Silesia 100.48, web 99.79).
q11 has no hard gate; it is within 1.0 % of libbrotli -11 on json-batch and web, 1.55 % on Silesia.

Longest single GPU submission: 85.1 ms (web q11); json-batch <= 25.6 ms; Silesia <= 45.7 ms.

## Progression on json-batch

| step | commit | q10 | q11 |
|---|---|---|---|
| Phase A-lite (batching, bit-exact) | 9dfddf7 | 14.9 MB/s, 95.81 % | 8.33 MB/s, 102.28 % |
| + match-find / longer-match speedups (bit-exact) | 2754fa8 | 18.4 MB/s | 9.8 MB/s |
| + DP kernel speedups (bit-exact) | d55215e | ~22.6 MB/s (44.3 ms/MB GPU) | ~12.7 MB/s (78.9 ms/MB GPU) |
| + Phase B defaults (below) | 6d6321b | **37.0 MB/s, 98.41 %** | **14.8 MB/s, 100.95 %** |

## What changed in Phase B

- **Audit fixes** (3b6bac8, e84a98b): decoder IMTF work bound; CLI atomic, symlink-safe writes.
- **q11 ablation** (7a5cdf1): opt-in diagnostic knobs. Findings: q11's DP cost is the second pass;
  2/3 of the q11 ratio gap vs libbrotli was block splitting (512-symbol micro-blocks too coarse),
  1/3 the parse (tile seams); literal-context DP costs, distance-context clustering and R 2048 bought
  almost nothing.
- **Match-find** (merge 2754fa8): sorted-index candidate ranges, galloping run bounds, coverage skips
  in the long-match pass, time-estimated submissions. Bit-exact.
- **GPU DP block splitter** (merge b09b97d, `block_refine`): libbrotli's FindBlocks recipe at symbol
  granularity; recovers ~0.30 of the 0.33 KiB/pair back-end gap at q11.
- **Device-independent output** (merge 609f96f): exact integer log2 in M5 phase A and the q10/q11 cost
  tables; lavapipe and the RX 9060 XT now produce identical bytes on every golden stream (+0.18 ms/MB).
- **Submission bound** (8cfe0c8): multi-block candidate chunks scale with R (web q11 101.5 -> 43.5 ms).
- **DP kernel** (merge d55215e): 512-thread tiles, single-pass edge scan, 64-bit shared-atomic variant
  where `shaderSharedInt64Atomics` exists (portable variant otherwise). Bit-exact; ~30 % less DP time.
- **Phase B defaults** (6d6321b), chosen by a 3-stage sweep (22 option sets, each lavapipe-gated):
  - q10: DP block splitter, short_mask 0, match_r 64, match_k 4, max_zopfli_len 64, long matches only
    for streams >= 2 MiB (new per-stream `long_match_min_bytes`), long_match_r 256.
  - q11: DP block splitter, match_r 512, max_zopfli_len 150.
  - Every stream: effective_lgwin = clamp(ceil_log2(n + 16), 10, lgwin) (WBITS only; q9 +23 bytes in
    total over 2,691 streams, i.e. neutral).
  - `Options::short_mask`, `block_refine`, `long_match_min_bytes` are now `std::optional`
    (unset = quality default).

## Considered, not chosen

- q10 match_r 32 (with the rest of the q10 defaults): 38.7 MB/s on json-batch (+4.6 %), but Silesia
  100.78 % and web 100.16 %, leaving 0.22 points of gate margin.
- q10 max_zopfli_len 32: +1.6 points on json-batch for +1 MB/s.
- q11 match_k 4 / long_match_r 256 / long-match size gate: no meaningful speed for their ratio cost.

## Verification and golden files

- `tests/golden/m7-phase-b-defaults.tsv`: current defaults, 2,691 streams; two full GPU runs identical.
- `tests/golden/m7-phase-b.tsv`: pre-tuning, device-independent reference (bit-exact speedups were
  verified against it). `tests/golden/pre-m7-baseline.tsv`: historical, unchanged.
- Rule (PLAN.md): every exact configuration passes lavapipe with Vulkan validation (fixed subset,
  one job per quality, offloadable to igpu-host / cpu-9950x3d) before its GPU run; the full golden check runs
  on the GPU.

## Open items / follow-ups

- Phase C (opt-in workload advisor) is recorded only; not started.
- q11 Silesia stays 1.55 % above libbrotli -11 (remaining parse gap: DP tile seams / warm-up,
  ~0.18 KiB/pair on JSON; larger warm-up costs DP time).
- On this 8-core workstation, libbrotli 16T beats the GPU at q10 on json-batch (46.7 vs 37.0 MB/s);
  at q11 the GPU leads (14.8 vs 13.1 MB/s). A 16-core CPU (cpu-9950x3d) is faster at both.
- One transient lavapipe segfault (rc 139) was seen once by the DP agent and never reproduced.

Raw output of the final run: `docs/bench/m7-phase-b-raw.md`.
