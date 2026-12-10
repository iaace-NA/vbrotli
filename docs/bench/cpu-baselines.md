# libbrotli CPU baselines: json-batch and match-v5-new side by side

libbrotli 1.2.1 (`BrotliEncoderCompress`, lgwin 22, size hint, text mode), built from source with `-O3 -DNDEBUG` on each machine; tool `cpu-9950x3d/cpu_bench.cpp`. N threads = one process, streams handed out largest first; 1T = sum of per-stream single-thread times. MB/s = 10^6 uncompressed bytes/s, wall clock. Compressed output is byte-identical on every machine. Per-machine details: `cpu-9800x3d/`, `cpu-9950x3d/`, `cpu-5950x/`, `cpu-ai-max-395/`; GPU comparison: `benchmarks.md`.

Malloc modes: **default** = stock glibc malloc; **tuned** = `MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=17179869184 MALLOC_TOP_PAD_=268435456` (freed encoder tables are reused instead of being returned to the kernel). Tuned matters only at q9, shown in parentheses.

## json-batch

json-batch = 546 production-shaped streams (packed match + timeline JSON, 150-800 KiB, 196.0 MB total).

### Compression MB/s (default malloc; q9 tuned in parentheses)

| CPU | threads | q9 | q10 | q11 |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 56.2 (90.5) | 4.66 | 1.41 |
| Ryzen 7 9800X3D | 8 | 418.5 (731.5) | 36.8 | 11.1 |
| Ryzen 7 9800X3D | 16 | 596.9 (886.9) | 49.9 | 14.1 |
| Ryzen 9 9950X3D | 1 | 58.2 (96.4) | 5.04 | 1.49 |
| Ryzen 9 9950X3D | 8 | 259.3 (735.7) | 36.8 | 11.0 |
| Ryzen 9 9950X3D | 16 | 350.7 (1406.2) | 71.5 | 21.2 |
| Ryzen 9 9950X3D | 32 | 272.5 (1580.7) | 95.0 | 25.7 |
| Ryzen 9 5950X | 1 | 26.7 (66.6) | 3.63 | 0.96 |
| Ryzen 9 5950X | 8 | 131.6 (497.4) | 25.9 | 6.96 |
| Ryzen 9 5950X | 16 | 139.7 (947.1) | 50.1 | 13.3 |
| Ryzen 9 5950X | 32 | 138.7 (131.8) | 61.3 | 15.1 |
| Ryzen AI Max+ 395 | 1 | 52.6 (82.5) | 4.46 | 1.33 |
| Ryzen AI Max+ 395 | 8 | 398.0 (593.1) | 30.5 | 8.82 |
| Ryzen AI Max+ 395 | 16 | 641.4 (1211.2) | 61.7 | 18.3 |
| Ryzen AI Max+ 395 | 32 | 772.7 (1433.4) | 82.4 | 22.4 |

### Decompression MB/s (default malloc)

| CPU | threads | q9 | q10 | q11 |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 1634 | 1577 | 1670 |
| Ryzen 7 9800X3D | 8 | 13567 | 12972 | 13542 |
| Ryzen 7 9800X3D | 16 | 15309 | 19379 | 20547 |
| Ryzen 9 9950X3D | 1 | 1686 | 1699 | 1791 |
| Ryzen 9 9950X3D | 8 | 14055 | 12972 | 13772 |
| Ryzen 9 9950X3D | 16 | 26191 | 25160 | 25696 |
| Ryzen 9 9950X3D | 32 | 31262 | 35621 | 31256 |
| Ryzen 9 5950X | 1 | 1392 | 1491 | 1559 |
| Ryzen 9 5950X | 8 | 11352 | 10496 | 10705 |
| Ryzen 9 5950X | 16 | 20005 | 18878 | 18459 |
| Ryzen 9 5950X | 32 | 3582 | 23417 | 21746 |
| Ryzen AI Max+ 395 | 1 | 1446 | 1461 | 1543 |
| Ryzen AI Max+ 395 | 8 | 11018 | 9624 | 10234 |
| Ryzen AI Max+ 395 | 16 | 22182 | 20531 | 22123 |
| Ryzen AI Max+ 395 | 32 | 33638 | 29904 | 30426 |

### Compressed size (identical on every machine)

| q | compressed MB | KiB per stream |
|---|---:|---:|
| 9 | 15.69 | 28.05 |
| 10 | 13.00 | 23.26 |
| 11 | 12.05 | 21.56 |

## match-v5-new

match-v5-new = 1,000 production match + timeline JSON streams (1,008.9 MB total, ~1 MiB average).

### Compression MB/s (default malloc; q9 tuned in parentheses)

| CPU | threads | q9 | q10 | q11 |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 85.2 (115.1) | 6.01 | 1.67 |
| Ryzen 7 9800X3D | 8 | 462.3 (889.0) | 46.9 | 13.0 |
| Ryzen 7 9800X3D | 16 | 501.1 (1049.4) | 63.5 | 16.4 |
| Ryzen 9 9950X3D | 1 | 87.8 (123.3) | 6.41 | 1.75 |
| Ryzen 9 9950X3D | 8 | 421.6 (891.1) | 45.2 | 12.9 |
| Ryzen 9 9950X3D | 16 | 570.2 (1723.8) | 90.1 | 25.0 |
| Ryzen 9 9950X3D | 32 | 538.0 (1874.8) | 117.3 | 30.2 |
| Ryzen 9 5950X | 1 | 44.5 (82.3) | 4.67 | 1.12 |
| Ryzen 9 5950X | 8 | 249.0 (605.1) | 33.0 | 8.20 |
| Ryzen 9 5950X | 16 | 311.3 (1142.7) | 63.7 | 15.7 |
| Ryzen 9 5950X | 32 | 304.7 (980.1) | 78.0 | 17.7 |
| Ryzen AI Max+ 395 | 1 | 80.5 (106.7) | 5.74 | 1.58 |
| Ryzen AI Max+ 395 | 8 | 656.9 (723.1) | 39.2 | 10.9 |
| Ryzen AI Max+ 395 | 16 | 1169.8 (1415.7) | 78.2 | 21.8 |
| Ryzen AI Max+ 395 | 32 | 1138.7 (1647.4) | 100.3 | 26.3 |

### Decompression MB/s (default malloc)

| CPU | threads | q9 | q10 | q11 |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 2146 | 1822 | 1898 |
| Ryzen 7 9800X3D | 8 | 17773 | 17723 | 19023 |
| Ryzen 7 9800X3D | 16 | 24173 | 23210 | 26966 |
| Ryzen 9 9950X3D | 1 | 2320 | 2025 | 2110 |
| Ryzen 9 9950X3D | 8 | 19415 | 18801 | 20156 |
| Ryzen 9 9950X3D | 16 | 34616 | 34350 | 35446 |
| Ryzen 9 9950X3D | 32 | 37882 | 40926 | 38771 |
| Ryzen 9 5950X | 1 | 1723 | 2045 | 2153 |
| Ryzen 9 5950X | 8 | 14282 | 14079 | 14646 |
| Ryzen 9 5950X | 16 | 21270 | 21581 | 21133 |
| Ryzen 9 5950X | 32 | 4463 | 19568 | 19418 |
| Ryzen AI Max+ 395 | 1 | 2026 | 2097 | 2251 |
| Ryzen AI Max+ 395 | 8 | 14644 | 14469 | 15384 |
| Ryzen AI Max+ 395 | 16 | 31437 | 30444 | 32235 |
| Ryzen AI Max+ 395 | 32 | 42152 | 39727 | 41304 |

### Compressed size (identical on every machine)

| q | compressed MB | KiB per stream |
|---|---:|---:|
| 9 | 56.45 | 55.13 |
| 10 | 46.50 | 45.41 |
| 11 | 43.00 | 41.99 |

## Notes

- The Ryzen 9 5950X is erratic at 32 threads at q9 (both malloc modes, and decompression drops the same way); its 32T q9 cells are not representative of its best case. q10 / q11 scale normally.
- The Ryzen 9 9950X3D ran with light background services (idle Node/PM2, < 1 % CPU).
- The Ryzen AI Max+ 395 shares its 128 GB LPDDR5X with its iGPU; the iGPU was idle during the CPU runs.
