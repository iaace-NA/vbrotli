# libbrotli CPU baseline on cpu-9950x3d (AMD Ryzen 9 9950X3D, 16C/32T)

Same 897 inputs as `docs/bench/pre-m7-baseline.md` (Silesia 12, web 145, match-v4 500, match-v5 240 sampled pairs; json-batch = the same 546 streams of 150-800 KiB). Inputs exported by `export_inputs.py` and SHA-256-verified against the local benchmark; libbrotli **1.2.1** built with GCC 13.3 `-O3 -DNDEBUG`; `BrotliEncoderCompress` with lgwin 22, size hint, text mode for match/json-batch, generic for Silesia/web. **Compressed sizes are byte-identical** to the local run (0 mismatches); every stream decodes byte-identically. MB/s = 10^6 uncompressed bytes/s, wall clock. Run 2026-12-08 with `cpu_bench.cpp`.

Two allocator modes: **default** = stock glibc malloc (what `bench_compress` and most callers get); **tuned** = `MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=17179869184 MALLOC_TOP_PAD_=268435456` (freed encoder tables are reused instead of being returned to the kernel and re-faulted/re-zeroed on every call). It matters only at q9.


## Compression MB/s

| corpus | q | 1T default | 1T tuned | 8T default | 8T tuned | 16T default | 16T tuned | 32T default | 32T tuned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| json-batch | 9 | 58.16 | 96.39 | 259.26 | 735.73 | 350.72 | 1406.19 | 272.54 | 1580.68 |
| json-batch | 10 | 5.04 | 5.04 | 36.82 | 37.01 | 71.50 | 71.94 | 94.98 | 95.41 |
| json-batch | 11 | 1.49 | 1.49 | 11.01 | 11.01 | 21.25 | 21.11 | 25.66 | 25.69 |
| match-v4 | 9 | 42.40 | 88.30 | 160.81 | 625.40 | 219.70 | 1148.60 | 161.16 | 1202.72 |
| match-v4 | 10 | 4.61 | 4.61 | 34.33 | 34.24 | 66.34 | 66.19 | 87.86 | 86.88 |
| match-v4 | 11 | 1.61 | 1.61 | 11.92 | 11.82 | 22.97 | 22.80 | 27.86 | 27.61 |
| match-v5 | 9 | 71.51 | 102.78 | 351.45 | 762.24 | 501.55 | 1456.70 | 447.84 | 1593.01 |
| match-v5 | 10 | 5.40 | 5.41 | 39.20 | 39.44 | 76.31 | 76.76 | 98.05 | 98.79 |
| match-v5 | 11 | 1.44 | 1.43 | 10.61 | 10.57 | 20.44 | 20.31 | 24.55 | 24.23 |
| web | 9 | 42.77 | 71.72 | 191.98 | 339.12 | 198.07 | 311.28 | 172.20 | 299.78 |
| web | 10 | 4.83 | 4.81 | 26.31 | 27.44 | 28.30 | 28.39 | 26.83 | 26.87 |
| web | 11 | 1.71 | 1.69 | 12.37 | 12.40 | 12.60 | 12.71 | 11.86 | 11.90 |
| silesia | 9 | 23.48 | 24.00 | 56.42 | 54.96 | 66.33 | 59.31 | 60.70 | 62.59 |
| silesia | 10 | 2.55 | 2.54 | 6.92 | 6.92 | 7.26 | 7.13 | 7.00 | 7.04 |
| silesia | 11 | 1.15 | 1.14 | 3.56 | 3.55 | 3.62 | 3.58 | 3.59 | 3.61 |

## Decompression MB/s

| corpus | q | 1T default | 1T tuned | 8T default | 8T tuned | 16T default | 16T tuned | 32T default | 32T tuned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| json-batch | 9 | 1686.44 | 1763.74 | 14055.47 | 13910.62 | 26190.63 | 25805.76 | 31262.31 | 32108.66 |
| json-batch | 10 | 1698.66 | 1700.58 | 12972.15 | 12712.07 | 25160.09 | 24440.14 | 35621.07 | 33260.51 |
| json-batch | 11 | 1790.97 | 1800.41 | 13772.15 | 13684.16 | 25695.79 | 25517.69 | 31256.40 | 32281.26 |
| match-v4 | 9 | 1378.92 | 1426.23 | 11329.16 | 10589.25 | 21734.18 | 19232.90 | 29516.81 | 29569.68 |
| match-v4 | 10 | 1317.37 | 1322.73 | 9944.05 | 9823.35 | 19246.21 | 18899.44 | 27968.43 | 28234.15 |
| match-v4 | 11 | 1384.62 | 1390.53 | 10404.83 | 10517.24 | 20683.61 | 20139.53 | 29403.05 | 29140.23 |
| match-v5 | 9 | 1923.29 | 2024.49 | 15351.61 | 14891.47 | 27411.37 | 28505.28 | 28717.23 | 32335.43 |
| match-v5 | 10 | 2012.35 | 2008.03 | 14737.94 | 14804.03 | 26679.90 | 26489.35 | 29035.71 | 30481.79 |
| match-v5 | 11 | 2122.95 | 2136.34 | 14692.85 | 15793.78 | 28666.13 | 27602.76 | 30842.09 | 29893.51 |
| web | 9 | 1204.13 | 1223.99 | 6824.87 | 6697.46 | 6586.20 | 6213.46 | 5008.32 | 6413.35 |
| web | 10 | 1053.35 | 1054.53 | 6259.83 | 6235.93 | 6192.37 | 5714.84 | 5521.31 | 5239.04 |
| web | 11 | 1132.95 | 1135.85 | 6867.70 | 6581.03 | 6130.92 | 5561.70 | 6011.19 | 5947.81 |
| silesia | 9 | 815.12 | 823.43 | 2178.21 | 2425.53 | 2112.49 | 2403.35 | 1965.66 | 2430.12 |
| silesia | 10 | 628.26 | 634.89 | 1783.38 | 1924.32 | 1735.69 | 1914.42 | 1731.55 | 1898.57 |
| silesia | 11 | 693.03 | 706.22 | 1820.84 | 2029.51 | 1810.09 | 2002.13 | 1826.35 | 2013.21 |

## Compressed KiB per pair (libbrotli; identical on both machines)

| corpus | q9 | q10 | q11 |
|---|---:|---:|---:|
| match-v4 | 17.05 | 14.48 | 13.50 |
| match-v5 | 43.72 | 35.66 | 32.91 |
| json-batch | 28.05 | 23.26 | 21.56 |

## Notes

- 1T rows are sums of per-file single-thread times; NT rows are real parallel runs (threads in one process, streams handed out big-first, as in bench_compress).
- SMT: 16T -> 32T adds +33 % at q10 and +21 % at q11 on json-batch (16 cores).
- `*_cpu_cache.txt` are drop-in `bench_compress --cpu-cache` files (single-thread keys `sha256:q:lgwin[:text]`) with this machine's sizes and times; multi-thread results are only in `*_summary.tsv`.
- Background load during the run: idle Node/PM2 services (< 1 % CPU).
