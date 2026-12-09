# libbrotli CPU baseline on this workstation (AMD Ryzen 7 9800X3D, 8C/16T)

Same tool, inputs and method as `../cpu-9950x3d/README.md` (897 SHA-256-verified inputs; json-batch = the same 546 streams of 150-800 KiB; libbrotli **1.2.1**, here built with GCC 15.2 `-O3 -DNDEBUG`; lgwin 22, size hint, text mode for match/json-batch, generic for Silesia/web). Compressed sizes byte-identical to the cpu-9950x3d run and to pre-m7-baseline (0 mismatches); every stream decodes byte-identically. Run 2026-12-09 in `scripts/res_run.sh --bench` mode (no CPU cap, nice 0, machine otherwise idle). MB/s = 10^6 uncompressed bytes/s, wall clock. Default vs tuned glibc malloc as on cpu-9950x3d.


## Compression MB/s

| corpus | q | 1T default | 1T tuned | 8T default | 8T tuned | 16T default | 16T tuned |
|---|---:|---:|---:|---:|---:|---:|---:|
| json-batch | 9 | 56.24 | 90.48 | 418.51 | 731.53 | 596.92 | 886.86 |
| json-batch | 10 | 4.66 | 4.70 | 36.82 | 37.19 | 49.93 | 50.53 |
| json-batch | 11 | 1.41 | 1.42 | 11.08 | 11.11 | 14.07 | 14.10 |
| match-v4 | 9 | 40.87 | 83.28 | 192.88 | 608.74 | 187.96 | 782.50 |
| match-v4 | 10 | 4.27 | 4.28 | 33.29 | 33.95 | 44.82 | 46.49 |
| match-v4 | 11 | 1.51 | 1.51 | 11.83 | 11.96 | 15.25 | 15.29 |
| match-v5 | 9 | 69.31 | 96.08 | 405.92 | 754.59 | 427.00 | 916.63 |
| match-v5 | 10 | 4.98 | 5.05 | 39.14 | 39.86 | 51.56 | 53.90 |
| match-v5 | 11 | 1.37 | 1.37 | 10.72 | 10.73 | 13.52 | 13.59 |
| web | 9 | 43.88 | 68.00 | 271.93 | 323.01 | 234.28 | 292.06 |
| web | 10 | 4.45 | 4.50 | 27.64 | 28.27 | 24.86 | 25.21 |
| web | 11 | 1.60 | 1.61 | 12.40 | 12.53 | 10.40 | 10.49 |
| silesia | 9 | 23.91 | 24.52 | 71.17 | 72.33 | 70.71 | 68.48 |
| silesia | 10 | 2.43 | 2.45 | 7.13 | 7.17 | 6.84 | 6.92 |
| silesia | 11 | 1.10 | 1.10 | 3.52 | 3.55 | 3.39 | 3.31 |

## Decompression MB/s

| corpus | q | 1T default | 1T tuned | 8T default | 8T tuned | 16T default | 16T tuned |
|---|---:|---:|---:|---:|---:|---:|---:|
| json-batch | 9 | 1633.52 | 1712.71 | 13567.32 | 13926.57 | 15309.03 | 19812.59 |
| json-batch | 10 | 1577.21 | 1585.54 | 12972.50 | 12951.27 | 19379.05 | 18751.02 |
| json-batch | 11 | 1669.54 | 1679.89 | 13542.06 | 13764.03 | 20547.14 | 20877.45 |
| match-v4 | 9 | 1324.87 | 1375.75 | 11495.25 | 11547.61 | 16586.26 | 16770.80 |
| match-v4 | 10 | 1232.83 | 1231.13 | 9674.62 | 10348.22 | 15404.35 | 15234.49 |
| match-v4 | 11 | 1292.02 | 1297.60 | 10790.43 | 10914.89 | 16581.19 | 16720.18 |
| match-v5 | 9 | 1873.66 | 1969.78 | 15309.60 | 15758.22 | 20627.91 | 22754.80 |
| match-v5 | 10 | 1854.54 | 1875.20 | 14885.81 | 15108.85 | 19958.20 | 22584.20 |
| match-v5 | 11 | 1978.35 | 1993.08 | 15873.11 | 15739.17 | 22672.84 | 22228.56 |
| web | 9 | 1148.96 | 1160.94 | 6238.06 | 6566.04 | 6126.15 | 5908.32 |
| web | 10 | 970.29 | 980.44 | 6329.82 | 6007.49 | 5440.82 | 5388.56 |
| web | 11 | 1048.05 | 1060.27 | 7206.82 | 6495.60 | 5734.69 | 5646.05 |
| silesia | 9 | 768.48 | 782.81 | 2229.40 | 2297.85 | 2248.94 | 2162.42 |
| silesia | 10 | 585.19 | 590.85 | 1774.01 | 1783.64 | 1751.09 | 1692.69 |
| silesia | 11 | 649.88 | 657.84 | 1879.25 | 1888.78 | 1811.20 | 1850.84 |

## Notes

- 16 threads = 8 cores with SMT; no 32-thread column on this CPU.
- 1T rows are sums of per-file single-thread times; NT rows are real parallel runs (threads in one process).
- These supersede the CPU columns of `../pre-m7-baseline.md` for json-batch (that run measured libbrotli inside the long-running bench_compress process, which left q9 between the default and tuned allocator behaviour).
