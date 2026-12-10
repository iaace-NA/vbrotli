# vbrotli vs libbrotli: compression benchmarks

Compression throughput of vbrotli (GPU, Vulkan) and libbrotli 1.2.1 (CPU) at q9 / q10 / q11, lgwin 22, on four corpora. MB/s = 10^6 **uncompressed** bytes per second, wall clock. Collected 2026-12-08 .. 2026-12-10; vbrotli is the `main` code at the time (Tier 1 + Tier 2 round-trip reductions; the iGPU numbers were measured on the same compressor code).

## Machines

| device | type | details |
|---|---|---|
| Ryzen 7 9800X3D | CPU | 8 cores / 16 threads, 96 MiB L3, Linux 7.0, GCC 15.2 |
| Ryzen 9 9950X3D | CPU | 16 cores / 32 threads, 128 MiB L3, Linux 7.0, GCC 13.3 (light background services) |
| Ryzen 9 5950X | CPU | 16 cores / 32 threads, 64 MiB L3, Linux 7.0, GCC 13.3 |
| Ryzen AI Max+ 395 | CPU | 16 cores / 32 threads, 64 MiB L3, 128 GB LPDDR5X shared with its iGPU, Linux 7.0, GCC 15.2 |
| Radeon RX 9060 XT | GPU | RDNA 4 (GFX1200), 16 GB; runs here are capped to 8 GiB (`VBR_MAX_VRAM_MB=8192`), host CPU Ryzen 7 9800X3D; Mesa RADV 26.2.4 |
| Radeon 8060S | iGPU | RDNA 3.5, 40 CUs, of the Ryzen AI Max+ 395 (shared system memory); Mesa RADV 26.2.4 |

## Corpora

| corpus | streams | MB | what |
|---|---:|---:|---|
| silesia | 12 | 211.9 | the Silesia corpus (generic mode) |
| match-v5-new | 1,000 | 1,008.9 | production match + timeline JSON streams, ~1 MiB average (text mode) |
| json-batch | CPU: 546 / GPU: 3,774 | CPU: 196.0 / GPU: 851.1 | packed match + timeline JSON pairs of 150-800 KiB (text mode); see note 1 |
| match-v5 | 240 | 154.5 | packed match + timeline JSON pairs, newer format (text mode) |

## Results

CPU rows: libbrotli `BrotliEncoderCompress`, N threads in one process, streams handed out largest first; the 1T row is the sum of per-stream single-thread times. Each cell is the faster of stock glibc malloc and tuned malloc (note 2); tuned only matters at q9 (at q10 / q11 the two differ by 0.6 % in the median cell; the worst, 16.9 %, is run-to-run noise on the 5950X at 32T, note 5). GPU rows: `Compressor::compress_batch`, end to end (upload, GPU work, readback), one process. Size = compressed bytes as % of libbrotli at the same quality (libbrotli output is identical on every CPU).

### silesia

| engine | threads | q9 MB/s | q10 MB/s | q11 MB/s |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 24.5 | 2.45 | 1.10 |
| Ryzen 7 9800X3D | 8 | 72.3 | 7.17 | 3.55 |
| Ryzen 7 9800X3D | 16 | 70.7 | 6.92 | 3.39 |
| Ryzen 9 9950X3D | 1 | 24.0 | 2.55 | 1.15 |
| Ryzen 9 9950X3D | 8 | 56.4 | 6.92 | 3.56 |
| Ryzen 9 9950X3D | 16 | 66.3 | 7.26 | 3.62 |
| Ryzen 9 9950X3D | 32 | 62.6 | 7.04 | 3.61 |
| Ryzen 9 5950X | 1 | 17.2 | 1.95 | 0.82 |
| Ryzen 9 5950X | 8 | 44.5 | 5.53 | 2.62 |
| Ryzen 9 5950X | 16 | 45.9 | 5.59 | 2.62 |
| Ryzen 9 5950X | 32 | 48.4 | 5.59 | 2.62 |
| Ryzen AI Max+ 395 | 1 | 20.9 | 2.23 | 1.01 |
| Ryzen AI Max+ 395 | 8 | 43.5 | 5.99 | 3.11 |
| Ryzen AI Max+ 395 | 16 | 47.6 | 6.13 | 3.11 |
| Ryzen AI Max+ 395 | 32 | 48.6 | 6.11 | 3.15 |
| **vbrotli, RX 9060 XT, 8 GiB VRAM cap** | GPU | **68.6** | **41.0** | **20.3** |
| **vbrotli, Radeon 8060S iGPU (40 CU)** | GPU | **54.8** | **29.9** | **15.1** |
| vbrotli size vs libbrotli | | 98.19 % | 100.44 % | 101.48 % |

### match-v5-new

| engine | threads | q9 MB/s | q10 MB/s | q11 MB/s |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 115.1 | 6.12 | 1.68 |
| Ryzen 7 9800X3D | 8 | 889.0 | 47.5 | 13.0 |
| Ryzen 7 9800X3D | 16 | 1049.4 | 64.1 | 16.5 |
| Ryzen 9 9950X3D | 1 | 123.3 | 6.47 | 1.76 |
| Ryzen 9 9950X3D | 8 | 891.1 | 45.8 | 12.9 |
| Ryzen 9 9950X3D | 16 | 1723.8 | 90.9 | 25.1 |
| Ryzen 9 9950X3D | 32 | 1874.8 | 118.0 | 30.2 |
| Ryzen 9 5950X | 1 | 82.3 | 4.69 | 1.13 |
| Ryzen 9 5950X | 8 | 605.1 | 33.2 | 8.20 |
| Ryzen 9 5950X | 16 | 1142.7 | 64.2 | 15.7 |
| Ryzen 9 5950X | 32 | 980.1 | 78.0 | 17.7 |
| Ryzen AI Max+ 395 | 1 | 106.7 | 5.86 | 1.58 |
| Ryzen AI Max+ 395 | 8 | 723.1 | 39.5 | 11.1 |
| Ryzen AI Max+ 395 | 16 | 1415.7 | 78.7 | 22.0 |
| Ryzen AI Max+ 395 | 32 | 1647.4 | 100.8 | 26.4 |
| **vbrotli, RX 9060 XT, 8 GiB VRAM cap** | GPU | **101.4** | **63.1** | **21.4** |
| **vbrotli, Radeon 8060S iGPU (40 CU)** | GPU | **91.0** | **53.1** | **17.2** |
| vbrotli size vs libbrotli | | 109.50 % | 99.04 % | 101.55 % |

### json-batch

| engine | threads | q9 MB/s | q10 MB/s | q11 MB/s |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 90.5 | 4.70 | 1.42 |
| Ryzen 7 9800X3D | 8 | 731.5 | 37.2 | 11.1 |
| Ryzen 7 9800X3D | 16 | 886.9 | 50.5 | 14.1 |
| Ryzen 9 9950X3D | 1 | 96.4 | 5.04 | 1.49 |
| Ryzen 9 9950X3D | 8 | 735.7 | 37.0 | 11.0 |
| Ryzen 9 9950X3D | 16 | 1406.2 | 71.9 | 21.2 |
| Ryzen 9 9950X3D | 32 | 1580.7 | 95.4 | 25.7 |
| Ryzen 9 5950X | 1 | 66.6 | 3.63 | 0.96 |
| Ryzen 9 5950X | 8 | 497.4 | 25.9 | 6.96 |
| Ryzen 9 5950X | 16 | 947.1 | 50.1 | 13.3 |
| Ryzen 9 5950X | 32 | 138.7 | 61.3 | 15.1 |
| Ryzen AI Max+ 395 | 1 | 82.5 | 4.50 | 1.35 |
| Ryzen AI Max+ 395 | 8 | 593.1 | 30.7 | 8.91 |
| Ryzen AI Max+ 395 | 16 | 1211.2 | 61.8 | 18.4 |
| Ryzen AI Max+ 395 | 32 | 1433.4 | 82.9 | 22.5 |
| **vbrotli, RX 9060 XT, 8 GiB VRAM cap** | GPU | **91.9** | **63.6** | **26.6** |
| **vbrotli, Radeon 8060S iGPU (40 CU)** | GPU | **94.3** | **56.7** | **22.5** |
| vbrotli size vs libbrotli | | 104.44 % | 97.74 % | 100.67 % |

### match-v5

| engine | threads | q9 MB/s | q10 MB/s | q11 MB/s |
|---|---:|---:|---:|---:|
| Ryzen 7 9800X3D | 1 | 96.1 | 5.05 | 1.37 |
| Ryzen 7 9800X3D | 8 | 754.6 | 39.9 | 10.7 |
| Ryzen 7 9800X3D | 16 | 916.6 | 53.9 | 13.6 |
| Ryzen 9 9950X3D | 1 | 102.8 | 5.41 | 1.44 |
| Ryzen 9 9950X3D | 8 | 762.2 | 39.4 | 10.6 |
| Ryzen 9 9950X3D | 16 | 1456.7 | 76.8 | 20.4 |
| Ryzen 9 9950X3D | 32 | 1593.0 | 98.8 | 24.5 |
| Ryzen 9 5950X | 1 | 69.8 | 3.90 | 0.92 |
| Ryzen 9 5950X | 8 | 483.9 | 28.3 | 6.74 |
| Ryzen 9 5950X | 16 | 904.3 | 54.0 | 13.0 |
| Ryzen 9 5950X | 32 | 431.6 | 65.2 | 14.6 |
| Ryzen AI Max+ 395 | 1 | 87.4 | 4.85 | 1.30 |
| Ryzen AI Max+ 395 | 8 | 586.2 | 33.2 | 9.14 |
| Ryzen AI Max+ 395 | 16 | 1037.3 | 66.0 | 18.2 |
| Ryzen AI Max+ 395 | 32 | 1275.6 | 87.5 | 22.0 |
| **vbrotli, RX 9060 XT, 8 GiB VRAM cap** | GPU | **108.5** | **69.1** | **22.9** |
| **vbrotli, Radeon 8060S iGPU (40 CU)** | GPU | **101.9** | **56.8** | **18.7** |
| vbrotli size vs libbrotli | | 108.46 % | 99.07 % | 101.26 % |

## GPU vs best CPU configuration

vbrotli MB/s divided by the fastest thread count of each CPU (best malloc mode). > 1 = the GPU is faster.

| corpus | q | vs Ryzen 7 9800X3D | vs Ryzen 9 9950X3D | vs Ryzen 9 5950X | vs Ryzen AI Max+ 395 | GPU |
|---|---:|---:|---:|---:|---:|---|
| silesia | 9 | 0.95x (72.3 @ 8T) | 1.03x (66.3 @ 16T) | 1.42x (48.4 @ 32T) | 1.41x (48.6 @ 32T) | RX 9060 XT |
| silesia | 9 | 0.76x (72.3 @ 8T) | 0.83x (66.3 @ 16T) | 1.13x (48.4 @ 32T) | 1.13x (48.6 @ 32T) | Radeon 8060S iGPU (40 CU) |
| silesia | 10 | 5.72x (7.17 @ 8T) | 5.65x (7.26 @ 16T) | 7.33x (5.59 @ 16T) | 6.69x (6.13 @ 16T) | RX 9060 XT |
| silesia | 10 | 4.17x (7.17 @ 8T) | 4.12x (7.26 @ 16T) | 5.35x (5.59 @ 16T) | 4.88x (6.13 @ 16T) | Radeon 8060S iGPU (40 CU) |
| silesia | 11 | 5.72x (3.55 @ 8T) | 5.60x (3.62 @ 16T) | 7.73x (2.62 @ 32T) | 6.44x (3.15 @ 32T) | RX 9060 XT |
| silesia | 11 | 4.24x (3.55 @ 8T) | 4.15x (3.62 @ 16T) | 5.73x (2.62 @ 32T) | 4.77x (3.15 @ 32T) | Radeon 8060S iGPU (40 CU) |
| match-v5-new | 9 | 0.10x (1049.4 @ 16T) | 0.05x (1874.8 @ 32T) | 0.09x (1142.7 @ 16T) | 0.06x (1647.4 @ 32T) | RX 9060 XT |
| match-v5-new | 9 | 0.09x (1049.4 @ 16T) | 0.05x (1874.8 @ 32T) | 0.08x (1142.7 @ 16T) | 0.06x (1647.4 @ 32T) | Radeon 8060S iGPU (40 CU) |
| match-v5-new | 10 | 0.98x (64.1 @ 16T) | 0.53x (118.0 @ 32T) | 0.81x (78.0 @ 32T) | 0.63x (100.8 @ 32T) | RX 9060 XT |
| match-v5-new | 10 | 0.83x (64.1 @ 16T) | 0.45x (118.0 @ 32T) | 0.68x (78.0 @ 32T) | 0.53x (100.8 @ 32T) | Radeon 8060S iGPU (40 CU) |
| match-v5-new | 11 | 1.30x (16.5 @ 16T) | 0.71x (30.2 @ 32T) | 1.21x (17.7 @ 32T) | 0.81x (26.4 @ 32T) | RX 9060 XT |
| match-v5-new | 11 | 1.05x (16.5 @ 16T) | 0.57x (30.2 @ 32T) | 0.97x (17.7 @ 32T) | 0.65x (26.4 @ 32T) | Radeon 8060S iGPU (40 CU) |
| json-batch | 9 | 0.10x (886.9 @ 16T) | 0.06x (1580.7 @ 32T) | 0.10x (947.1 @ 16T) | 0.06x (1433.4 @ 32T) | RX 9060 XT |
| json-batch | 9 | 0.11x (886.9 @ 16T) | 0.06x (1580.7 @ 32T) | 0.10x (947.1 @ 16T) | 0.07x (1433.4 @ 32T) | Radeon 8060S iGPU (40 CU) |
| json-batch | 10 | 1.26x (50.5 @ 16T) | 0.67x (95.4 @ 32T) | 1.04x (61.3 @ 32T) | 0.77x (82.9 @ 32T) | RX 9060 XT |
| json-batch | 10 | 1.12x (50.5 @ 16T) | 0.59x (95.4 @ 32T) | 0.92x (61.3 @ 32T) | 0.68x (82.9 @ 32T) | Radeon 8060S iGPU (40 CU) |
| json-batch | 11 | 1.89x (14.1 @ 16T) | 1.04x (25.7 @ 32T) | 1.77x (15.1 @ 32T) | 1.18x (22.5 @ 32T) | RX 9060 XT |
| json-batch | 11 | 1.60x (14.1 @ 16T) | 0.88x (25.7 @ 32T) | 1.49x (15.1 @ 32T) | 1.00x (22.5 @ 32T) | Radeon 8060S iGPU (40 CU) |
| match-v5 | 9 | 0.12x (916.6 @ 16T) | 0.07x (1593.0 @ 32T) | 0.12x (904.3 @ 16T) | 0.09x (1275.6 @ 32T) | RX 9060 XT |
| match-v5 | 9 | 0.11x (916.6 @ 16T) | 0.06x (1593.0 @ 32T) | 0.11x (904.3 @ 16T) | 0.08x (1275.6 @ 32T) | Radeon 8060S iGPU (40 CU) |
| match-v5 | 10 | 1.28x (53.9 @ 16T) | 0.70x (98.8 @ 32T) | 1.06x (65.2 @ 32T) | 0.79x (87.5 @ 32T) | RX 9060 XT |
| match-v5 | 10 | 1.05x (53.9 @ 16T) | 0.57x (98.8 @ 32T) | 0.87x (65.2 @ 32T) | 0.65x (87.5 @ 32T) | Radeon 8060S iGPU (40 CU) |
| match-v5 | 11 | 1.69x (13.6 @ 16T) | 0.93x (24.5 @ 32T) | 1.57x (14.6 @ 32T) | 1.04x (22.0 @ 32T) | RX 9060 XT |
| match-v5 | 11 | 1.38x (13.6 @ 16T) | 0.76x (24.5 @ 32T) | 1.28x (14.6 @ 32T) | 0.85x (22.0 @ 32T) | Radeon 8060S iGPU (40 CU) |

## RX 9060 XT under the 8 GiB cap: memory and submissions

Peak device memory in use during each corpus (all waves) and the longest single GPU submission. The batch sizer reads the capped budget, so waves shrink to fit; output is identical at any cap.

| corpus | q | peak device MiB | longest submission ms | waves | largest wave (streams) |
|---|---:|---:|---:|---:|---:|
| silesia | 9 | 7446 | 43.2 | 2 | 8 |
| silesia | 10 | 6034 | 44.4 | 3 | 4 |
| silesia | 11 | 6112 | 76.7 | 3 | 4 |
| match-v5-new | 9 | 2213 | 11.0 | 128 | 8 |
| match-v5-new | 10 | 3654 | 52.1 | 132 | 24 |
| match-v5-new | 11 | 3880 | 98.3 | 132 | 24 |
| json-batch | 9 | 1096 | 5.2 | 473 | 8 |
| json-batch | 10 | 3189 | 58.8 | 105 | 53 |
| json-batch | 11 | 3393 | 97.6 | 105 | 53 |
| match-v5 | 9 | 1287 | 6.1 | 30 | 8 |
| match-v5 | 10 | 2515 | 50.7 | 20 | 23 |
| match-v5 | 11 | 2676 | 92.7 | 20 | 23 |

## Notes

1. json-batch is drawn from the same population on both sides but is a different sample: the CPU baselines use the 546-stream set of the earlier baseline reports (`cpu-9800x3d/`, `cpu-9950x3d/`), vbrotli the 3,774-stream set of `bench_compress`. libbrotli single-thread speed differs by about 8 % between the two (q10 4.66 vs 4.28 MB/s on the 9800X3D), in favour of the CPU set.
2. Tuned malloc = `MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=17179869184 MALLOC_TOP_PAD_=268435456`: freed encoder tables stay in the process instead of being returned to the kernel and re-faulted on every call. Stock malloc q9 numbers are in the per-machine summaries.
3. vbrotli output is decoded and checked byte for byte against the input on every run (0 failures); every GPU submission stays short (longest on the RX 9060 XT run: 98.3 ms). iGPU numbers are the mean of two runs (json-batch / match-v5 q9: one run); the RX 9060 XT numbers are one run.
4. CPU tool: `cpu-9950x3d/cpu_bench.cpp` (`--corpora` limits the summary to the listed corpora), libbrotli 1.2.1 built from source with `-O3 -DNDEBUG` on each machine; every stream is decoded and verified, and compressed sizes match the earlier baselines byte for byte. Per-machine summaries (compression and decompression, both malloc modes): `cpu-9800x3d/`, `cpu-9950x3d/`, `cpu-5950x/`, `cpu-ai-max-395/`.
5. The Ryzen 9 5950X is erratic at 32 threads at q9 (json-batch 139 MB/s vs 947 at 16T, match-v5 432 vs 904; decompression at 32T drops the same way), with both malloc modes; at q10 / q11 its 32T cells scale but are noisier than elsewhere (match-v5-new q10 78.0 MB/s stock vs 64.9 tuned). Its 32T cells are kept as measured; the q9 ones are not representative of its best case.

