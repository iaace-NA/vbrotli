# vbrotli compression benchmark

- device: AMD Radeon RX 9060 XT (RADV GFX1200); validation off
- lgwin 22; GPU time = vbr::Compressor::compress_batch() wall clock (waves of W <= 8 size-sorted streams; upload + GPU + readback) per corpus chunk, buffers pre-sized (Compressor::reserve) and one untimed warm-up batch first; per-stream GPU ms = the chunk's wall clock shared in proportion to size, with --profile timestamps
- CPU = libbrotli BrotliEncoderCompress (size hint = input length), single thread and 8, 16 std::threads over the corpus streams (16 hardware threads); MB/s = 10^6 bytes per second of uncompressed input
- libbrotli mode: generic for silesia / web / synthetic; ALWAYS text for match-v4 / match-v5 (production: q10, BROTLI_MODE_TEXT, lgwin 22). vbr::Compressor has no mode parameter.
- json-batch: production batch profile = the match-v4 / match-v5 streams of this run with packed (compressed-input) size in [150, 800] KiB. No extra compression: every per-stream number is reused from the match records; GPU / CPU 1T batch MB/s = subset bytes / sum of the subset's times; CPU NT = a real parallel libbrotli run over exactly the subset
- match-v4 / match-v5: one stream per match = JSON.stringify({ s: match file, t: timeline file }) as in production (production JSON packer)
- escaper self-test: ok
- note: match corpus tests/vectors/match: 5653 pairs (5413 match-v4, 240 match-v5); 0 match files without timeline, 1 timelines without match skipped
- note: match-v4: --match-sample 500 -> 500 of 5413 pairs
- note: match-v5: --match-sample 240 -> 240 of 240 pairs

### match-v4, quality 10 (lgwin 22, libbrotli mode text): distribution over 500 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 173.0 | 14.48 | 14.65 | 19.11 | 13.90 | 14.02 | 18.33 | -0.57 | 96.05 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 500 | 88583239 | 115 / 173 / 234 / 323 | 7411820 | 7118810 | 96.05 | 95.56 | 96.10 | 96.78 | 99.10 | 4.06 | 16.9 | 500/500 ok | 500/500 ok |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v4_033 | 10083 | 1774 | 1758 | 99.10 |
| match_v4_226 | 45500 | 4445 | 4358 | 98.04 |
| match_v4_329 | 45707 | 4432 | 4340 | 97.92 |
| match_v4_017 | 44852 | 4331 | 4228 | 97.62 |
| match_v4_137 | 100242 | 9290 | 9059 | 97.51 |

### match-v4, quality 11 (lgwin 22, libbrotli mode text): distribution over 500 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | match-v4 | 500 | 173.0 | 13.50 | 13.62 | 17.71 | 13.76 | 13.88 | 18.11 | +0.25 | 101.87 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 500 | 88583239 | 115 / 173 / 234 / 323 | 6913920 | 7043455 | 101.87 | 101.19 | 101.90 | 102.38 | 103.29 | 1.41 | 10.0 | 500/500 ok | 500/500 ok |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v4_046 | 26694 | 2738 | 2828 | 103.29 |
| match_v4_356 | 250827 | 19002 | 19587 | 103.08 |
| match_v4_037 | 130810 | 9841 | 10124 | 102.88 |
| match_v4_331 | 181672 | 14336 | 14742 | 102.83 |
| match_v4_019 | 241576 | 18419 | 18935 | 102.80 |

### match-v5, quality 10 (lgwin 22, libbrotli mode text): distribution over 240 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v5 | 240 | 628.5 | 35.66 | 35.72 | 44.96 | 34.11 | 34.25 | 42.96 | -1.55 | 95.66 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 240 | 154472351 | 428 / 626 / 827 / 1025 | 8764093 | 8383806 | 95.66 | 95.18 | 95.75 | 96.20 | 98.08 | 4.72 | 13.9 | 240/240 ok | 240/240 ok |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v5_146 | 96674 | 6972 | 6838 | 98.08 |
| match_v5_023 | 403975 | 24148 | 23384 | 96.84 |
| match_v5_085 | 380263 | 24056 | 23266 | 96.72 |
| match_v5_151 | 517552 | 29510 | 28529 | 96.68 |
| match_v5_236 | 413186 | 26646 | 25747 | 96.63 |

### match-v5, quality 11 (lgwin 22, libbrotli mode text): distribution over 240 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | match-v5 | 240 | 628.5 | 32.91 | 33.17 | 41.41 | 33.76 | 33.87 | 42.57 | +0.86 | 102.60 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 240 | 154472351 | 428 / 626 / 827 / 1025 | 8086885 | 8297246 | 102.60 | 101.98 | 102.57 | 103.11 | 103.60 | 1.25 | 7.54 | 240/240 ok | 240/240 ok |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v5_064 | 800134 | 41641 | 43139 | 103.60 |
| match_v5_037 | 839086 | 39960 | 41392 | 103.58 |
| match_v5_118 | 904146 | 44119 | 45699 | 103.58 |
| match_v5_197 | 795394 | 41536 | 42994 | 103.51 |
| match_v5_237 | 742892 | 38371 | 39686 | 103.43 |

### json-batch, quality 10 (lgwin 22, libbrotli mode text): distribution over 546 streams

**Batch throughput** (546 streams, 196.0 MB, whole batch, wall clock): GPU 14.9 MB/s (Compressor::compress_batch, W <= 8, incl. upload + readback), CPU 8T 34.4 MB/s, CPU 16T 46.7 MB/s, CPU 1T 4.42 MB/s

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | json-batch | 546 | 350.6 | 23.26 | 18.36 | 38.08 | 22.29 | 17.59 | 36.37 | -0.97 | 95.81 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 546 | 196049171 | 166 / 224 / 687 / 797 | 13004812 | 12460523 | 95.81 | 95.40 | 95.89 | 96.40 | 97.13 | 4.11 | 14.9 | 546/546 ok | 546/546 ok |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v4_144 | 167928 | 14754 | 14331 | 97.13 |
| match_v4_104 | 165475 | 13924 | 13507 | 97.01 |
| match_v4_476 | 202319 | 16742 | 16229 | 96.94 |
| match_v4_257 | 158287 | 13629 | 13207 | 96.90 |
| match_v4_255 | 174673 | 14736 | 14277 | 96.89 |

### json-batch, quality 11 (lgwin 22, libbrotli mode text): distribution over 546 streams

**Batch throughput** (546 streams, 196.0 MB, whole batch, wall clock): GPU 8.33 MB/s (Compressor::compress_batch, W <= 8, incl. upload + readback), CPU 8T 9.95 MB/s, CPU 16T 13.1 MB/s, CPU 1T 1.30 MB/s

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | json-batch | 546 | 350.6 | 21.56 | 17.13 | 35.12 | 22.05 | 17.38 | 36.00 | +0.49 | 102.28 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 546 | 196049171 | 166 / 224 / 687 / 797 | 12052195 | 12326972 | 102.28 | 101.48 | 102.14 | 102.80 | 103.60 | 1.37 | 8.33 | 546/546 ok | 546/546 ok |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v5_064 | 800134 | 41641 | 43139 | 103.60 |
| match_v5_197 | 795394 | 41536 | 42994 | 103.51 |
| match_v5_237 | 742892 | 38371 | 39686 | 103.43 |
| match_v5_233 | 577140 | 32076 | 33146 | 103.34 |
| match_v5_175 | 727535 | 39658 | 40969 | 103.31 |

### GPU stage breakdown: match-v4 (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 951.8 | 10.74 | 18.1 | 1363.0 | 15.39 | 15.5 |
| longer-match | 508.6 | 5.74 | 9.7 | 494.4 | 5.58 | 5.6 |
| dict-match | 72.1 | 0.81 | 1.4 | 71.7 | 0.81 | 0.8 |
| parse / Zopfli DP | 3010.4 | 33.98 | 57.4 | 6156.5 | 69.50 | 69.8 |
| cmd-encode / analysis | 32.6 | 0.37 | 0.6 | 32.6 | 0.37 | 0.4 |
| block-split + cluster | 411.2 | 4.64 | 7.8 | 414.3 | 4.68 | 4.7 |
| Huffman / trees / rle-opt | 72.4 | 0.82 | 1.4 | 71.7 | 0.81 | 0.8 |
| emit / bitpack | 5.5 | 0.06 | 0.1 | 5.5 | 0.06 | 0.1 |
| other/host | 179.5 | 2.03 | 3.4 | 210.4 | 2.38 | 2.4 |
| **total** | 5244.1 | 59.20 | 100.0 | 8820.1 | 99.57 | 100.0 |

### GPU stage breakdown: match-v5 (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 2648.2 | 17.14 | 23.8 | 5104.9 | 33.05 | 24.9 |
| longer-match | 2167.0 | 14.03 | 19.5 | 2097.8 | 13.58 | 10.2 |
| dict-match | 116.3 | 0.75 | 1.0 | 115.1 | 0.75 | 0.6 |
| parse / Zopfli DP | 5657.2 | 36.62 | 50.9 | 12602.8 | 81.59 | 61.5 |
| cmd-encode / analysis | 48.9 | 0.32 | 0.4 | 48.9 | 0.32 | 0.2 |
| block-split + cluster | 268.9 | 1.74 | 2.4 | 262.2 | 1.70 | 1.3 |
| Huffman / trees / rle-opt | 41.7 | 0.27 | 0.4 | 40.9 | 0.27 | 0.2 |
| emit / bitpack | 3.9 | 0.02 | 0.0 | 3.9 | 0.03 | 0.0 |
| other/host | 172.5 | 1.12 | 1.6 | 202.6 | 1.31 | 1.0 |
| **total** | 11124.5 | 72.02 | 100.0 | 20479.2 | 132.57 | 100.0 |

### GPU stage breakdown: json-batch (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 2911.9 | 14.85 | 22.1 | 5160.8 | 26.32 | 21.9 |
| longer-match | 2119.3 | 10.81 | 16.1 | 2036.3 | 10.39 | 8.7 |
| dict-match | 153.5 | 0.78 | 1.2 | 151.6 | 0.77 | 0.6 |
| parse / Zopfli DP | 6983.2 | 35.62 | 53.1 | 15127.0 | 77.16 | 64.3 |
| cmd-encode / analysis | 64.9 | 0.33 | 0.5 | 64.6 | 0.33 | 0.3 |
| block-split + cluster | 538.7 | 2.75 | 4.1 | 533.7 | 2.72 | 2.3 |
| Huffman / trees / rle-opt | 84.7 | 0.43 | 0.6 | 83.7 | 0.43 | 0.4 |
| emit / bitpack | 7.0 | 0.04 | 0.1 | 7.2 | 0.04 | 0.0 |
| other/host | 285.5 | 1.46 | 2.2 | 356.6 | 1.82 | 1.5 |
| **total** | 13148.7 | 67.07 | 100.0 | 23521.4 | 119.98 | 100.0 |

Stage -> group: index -> match-find; candidates -> match-find; dictionary -> dict-match; score -> parse / Zopfli DP; q9 parse -> parse / Zopfli DP; tokfix -> parse / Zopfli DP; cmd encode -> cmd-encode / analysis; analysis -> cmd-encode / analysis; ctx hist -> block-split + cluster; histograms -> Huffman / trees / rle-opt; huffman -> Huffman / trees / rle-opt; header+trees -> Huffman / trees / rle-opt; emit cmds -> emit / bitpack; emit lits -> emit / bitpack; bitpack -> emit / bitpack; blockfin -> emit / bitpack; layout -> emit / bitpack; concat -> emit / bitpack; zopfli dp -> parse / Zopfli DP; zopfli finish -> parse / Zopfli DP; zopfli costs -> parse / Zopfli DP; long matches -> longer-match; block split -> block-split + cluster; cluster -> block-split + cluster.

block-split + cluster = GPU timestamps of the block-split, ctx-hist and cluster stages; other/host = total - sum (upload, download, host recording, waits, host round trips).

### GPU batch waves (Compressor::compress_batch, --batch 8; timed runs only)

| quality | corpus | streams | waves | max W | multi-block streams | MB | wall ms | MB/s | upload ms | upload MB | download ms | download MB | submissions / wave | round trips / wave | split steps / wave | cluster steps / wave | max submission ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 63 | 8 | 0 | 88.6 | 5244.1 | 16.9 | 4.6 | 88.6 | 4.5 | 7.12 | 25.9 | 26.9 | 4.6 | 5.0 | 36.6 |
| 10 | match-v5 | 240 | 31 | 8 | 1 | 154.5 | 11124.5 | 13.9 | 8.2 | 154.5 | 2.9 | 8.38 | 46.0 | 47.0 | 5.1 | 5.1 | 39.7 |
| 10 | json-batch | 546 | 69 | 8 | 0 | 196.0 | 13148.7 | 14.9 | 9.5 | 196.1 | 5.8 | 12.46 | 33.9 | 34.9 | 5.0 | 5.0 | 39.2 |
| 11 | match-v4 | 500 | 63 | 8 | 0 | 88.6 | 8820.1 | 10.0 | 4.6 | 88.6 | 4.9 | 7.04 | 28.8 | 29.8 | 4.7 | 5.0 | 41.4 |
| 11 | match-v5 | 240 | 31 | 8 | 1 | 154.5 | 20479.2 | 7.54 | 7.9 | 154.5 | 3.0 | 8.30 | 52.5 | 53.5 | 5.1 | 5.1 | 48.4 |
| 11 | json-batch | 546 | 69 | 8 | 0 | 196.0 | 23521.4 | 8.33 | 9.1 | 196.1 | 5.6 | 12.33 | 38.2 | 39.2 | 5.0 | 5.0 | 46.6 |

### Time per stream: transfer / GPU compute / sync overhead / host (timed --sync-stats pass, means per stream)

| quality | corpus | streams | total ms | p95 | transfer ms | % | upload ms | upload MB | download ms | download MB | GPU compute ms | % | sync overhead ms | % | host ms | % | round trips mean | p95 | submit | upload | download |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 0 | n/a |||||||||||||||||||
| 10 | match-v5 | 0 | n/a |||||||||||||||||||
| 10 | json-batch | 0 | n/a |||||||||||||||||||
| 11 | match-v4 | 0 | n/a |||||||||||||||||||
| 11 | match-v5 | 0 | n/a |||||||||||||||||||
| 11 | json-batch | 0 | n/a |||||||||||||||||||

transfer = host blocked in upload()/download() staging-ring waits (incl. the copies' GPU time; MB = bytes moved through the staging ring); GPU compute = GPU timestamps of the non-transfer submissions (submit_and_wait); sync overhead = remaining blocked time (submission latency, fence signalling, GPU idle while the host waits); host = compress() wall - all blocked time. Timestamps are on in this pass only; every MB/s figure comes from the untimed pass. Round trips = host blocks on the GPU per stream (timed pass; 2572 stream(s) without timestamps).

### Workload sizing (device memory per stream)

| quality | corpus | streams | packed KiB mean | p95 | max | device MiB/stream mean | p95 | max | fixed MiB: context (staging) | Compressor ctor | streams in 4 GiB (p95) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 173.0 | 249.8 | 322.8 | 0.0 | 0.0 | 0.0 | 384.0 | 5.0 | 0 |
| 10 | match-v5 | 240 | 628.5 | 883.0 | 1025.3 | 0.0 | 0.0 | 0.0 | 384.0 | 5.0 | 0 |
| 10 | json-batch | 546 | 350.6 | 744.2 | 796.7 | 0.0 | 0.0 | 0.0 | 384.0 | 5.0 | 0 |
| 11 | match-v4 | 500 | 173.0 | 249.8 | 322.8 | 0.0 | 0.0 | 0.0 | 384.0 | 5.0 | 0 |
| 11 | match-v5 | 240 | 628.5 | 883.0 | 1025.3 | 0.0 | 0.0 | 0.0 | 384.0 | 5.0 | 0 |
| 11 | json-batch | 546 | 350.6 | 744.2 | 796.7 | 0.0 | 0.0 | 0.0 | 384.0 | 5.0 | 0 |

Device MiB/stream = peak memory_in_use during the stream's compress() minus the in-use bytes right after the Compressor constructor (the buffers compress() sizes for that input; they persist and only grow, hence the ascending-size order; streams below the 32 KiB warm-up input report the warm-up's size). Fixed = context staging ring (2 x 3 slots) + buffers the Compressor constructor allocates (tables etc.); bench-only Tier-2 tables (0.1 MiB) excluded. Streams in 4 GiB = floor((4096 MiB - fixed) / p95 MiB/stream).

### Per-stream throughput and latency (lgwin 22)

| quality | corpus | streams | mean KiB | CPU 1T MB/s | 1T streams/s | 1T ms/stream | CPU 8T MB/s | 8T streams/s | 8T ms/stream | CPU 16T MB/s | 16T streams/s | 16T ms/stream | GPU MB/s | GPU streams/s | GPU ms/stream | GPU vs 8T | GPU vs 16T |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 173.0 | 4.05 | 22.9 | 43.7 | 32.1 | 181.2 | 44.1 | 45.0 | 254.3 | 62.8 | 16.9 | 95.3 | 10.5 | 0.53x | 0.38x |
| 10 | match-v5 | 240 | 628.5 | 4.73 | 7.35 | 136.0 | 37.3 | 58.0 | 137.7 | 51.7 | 80.3 | 196.8 | 13.9 | 21.6 | 46.4 | 0.37x | 0.27x |
| 10 | json-batch | 546 | 350.6 | 4.42 | 12.3 | 81.2 | 34.4 | 95.9 | 83.2 | 46.7 | 130.1 | 122.4 | 14.9 | 41.5 | 24.1 | 0.43x | 0.32x |
| 11 | match-v4 | 500 | 173.0 | 1.41 | 7.94 | 126.0 | 11.0 | 62.2 | 128.4 | 14.5 | 81.7 | 195.3 | 10.0 | 56.7 | 17.6 | 0.91x | 0.69x |
| 11 | match-v5 | 240 | 628.5 | 1.24 | 1.93 | 518.3 | 9.70 | 15.1 | 528.6 | 12.5 | 19.5 | 817.3 | 7.54 | 11.7 | 85.3 | 0.78x | 0.60x |
| 11 | json-batch | 546 | 350.6 | 1.30 | 3.61 | 276.7 | 9.95 | 27.7 | 288.0 | 13.1 | 36.5 | 436.4 | 8.33 | 23.2 | 43.1 | 0.84x | 0.64x |

CPU NT: streams compressed in parallel by N std::threads (wall clock); ms/stream = mean single-stream latency inside the threads. GPU: one compress() call per stream, sequential.

### Summary (lgwin 22)

| quality | corpus | libbrotli mode | bytes | % of libbrotli | CPU 1T MB/s | CPU 8T MB/s | CPU 16T MB/s | GPU MB/s | GPU vs 1T | GPU vs 8T | GPU vs 16T |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | text | 88583239 | 96.05 | 4.05 | 32.1 | 45.0 | 16.9 | 4.17x | 0.53x | 0.38x |
| 10 | match-v5 | text | 154472351 | 95.66 | 4.73 | 37.3 | 51.7 | 13.9 | 2.93x | 0.37x | 0.27x |
| 10 | json-batch | text | 196049171 | 95.81 | 4.42 | 34.4 | 46.7 | 14.9 | 3.37x | 0.43x | 0.32x |
| 11 | match-v4 | text | 88583239 | 101.87 | 1.41 | 11.0 | 14.5 | 10.0 | 7.14x | 0.91x | 0.69x |
| 11 | match-v5 | text | 154472351 | 102.60 | 1.24 | 9.70 | 12.5 | 7.54 | 6.07x | 0.78x | 0.60x |
| 11 | json-batch | text | 196049171 | 102.28 | 1.30 | 9.95 | 13.1 | 8.33 | 6.42x | 0.84x | 0.64x |

GPU vs 1T / NT = GPU MB/s / libbrotli MB/s (end-to-end wall clock, untimed pass).

### Summary: compressed KiB per match.json.br pair (KiB = 1024 bytes)

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 173.0 | 14.48 | 14.65 | 19.11 | 13.90 | 14.02 | 18.33 | -0.57 | 96.05 |
| 10 | match-v5 | 240 | 628.5 | 35.66 | 35.72 | 44.96 | 34.11 | 34.25 | 42.96 | -1.55 | 95.66 |
| 10 | json-batch | 546 | 350.6 | 23.26 | 18.36 | 38.08 | 22.29 | 17.59 | 36.37 | -0.97 | 95.81 |
| 11 | match-v4 | 500 | 173.0 | 13.50 | 13.62 | 17.71 | 13.76 | 13.88 | 18.11 | +0.25 | 101.87 |
| 11 | match-v5 | 240 | 628.5 | 32.91 | 33.17 | 41.41 | 33.76 | 33.87 | 42.57 | +0.86 | 102.60 |
| 11 | json-batch | 546 | 350.6 | 21.56 | 17.13 | 35.12 | 22.05 | 17.38 | 36.00 | +0.49 | 102.28 |

PASSED: 0 verification failure(s)
