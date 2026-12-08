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

### silesia, quality 10 (lgwin 22, libbrotli mode generic)

| file | size | libbrotli | vbrotli GPU | % of libbrotli | CPU MB/s | GPU MB/s | speedup | libbrotli decode | Tier-2 decode |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| dickens | 10192446 | 2928520 | 2935395 | 100.23 | 2.61 | 24.7 | 9.48x | ok | skipped |
| mozilla | 51220480 | 14514668 | 14691015 | 101.21 | 1.74 | 24.7 | 14.2x | ok | skipped |
| mr | 9970564 | 2876562 | 2891394 | 100.52 | 2.83 | 24.7 | 8.73x | ok | skipped |
| nci | 33553445 | 1734707 | 1697197 | 97.84 | 4.09 | 24.7 | 6.04x | ok | skipped |
| ooffice | 6152192 | 2542637 | 2602130 | 102.34 | 1.63 | 24.7 | 15.2x | ok | skipped |
| osdb | 10085684 | 2866506 | 2884778 | 100.64 | 3.20 | 24.7 | 7.74x | ok | skipped |
| reymont | 6627202 | 1362106 | 1361933 | 99.99 | 2.86 | 24.7 | 8.66x | ok | skipped |
| samba | 21606400 | 3912193 | 3884002 | 99.28 | 3.15 | 24.7 | 7.86x | ok | skipped |
| sao | 7251944 | 4878810 | 4828204 | 98.96 | 1.45 | 24.7 | 17.0x | ok | skipped |
| webster | 41458703 | 8924465 | 9029515 | 101.18 | 2.90 | 24.7 | 8.52x | ok | skipped |
| x-ray | 8474240 | 4726264 | 4712499 | 99.71 | 1.16 | 24.7 | 21.4x | ok | skipped |
| xml | 5345280 | 442812 | 439487 | 99.25 | 5.12 | 24.7 | 4.83x | ok | skipped |
| **TOTAL** | 211938580 | 51710250 | 51957549 | 100.48 | 2.39 | 24.7 | 10.4x | | |

### silesia, quality 11 (lgwin 22, libbrotli mode generic)

| file | size | libbrotli | vbrotli GPU | % of libbrotli | CPU MB/s | GPU MB/s | speedup | libbrotli decode | Tier-2 decode |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| dickens | 10192446 | 2853158 | 2884367 | 101.09 | 1.10 | 13.4 | 12.2x | ok | skipped |
| mozilla | 51220480 | 14077215 | 14336574 | 101.84 | 0.85 | 13.4 | 15.8x | ok | skipped |
| mr | 9970564 | 2825713 | 2845237 | 100.69 | 1.06 | 13.4 | 12.6x | ok | skipped |
| nci | 33553445 | 1616326 | 1658008 | 102.58 | 1.18 | 13.4 | 11.4x | ok | skipped |
| ooffice | 6152192 | 2479758 | 2518455 | 101.56 | 0.78 | 13.4 | 17.2x | ok | skipped |
| osdb | 10085684 | 2825123 | 2835356 | 100.36 | 1.27 | 13.4 | 10.5x | ok | skipped |
| reymont | 6627202 | 1335805 | 1346898 | 100.83 | 1.20 | 13.4 | 11.2x | ok | skipped |
| samba | 21606400 | 3823126 | 3848362 | 100.66 | 1.35 | 13.4 | 9.91x | ok | skipped |
| sao | 7251944 | 4589967 | 4791198 | 104.38 | 0.99 | 13.4 | 13.6x | ok | skipped |
| webster | 41458703 | 8788708 | 8907968 | 101.36 | 1.17 | 13.4 | 11.5x | ok | skipped |
| x-ray | 8474240 | 4687298 | 4706179 | 100.40 | 0.93 | 13.4 | 14.4x | ok | skipped |
| xml | 5345280 | 430390 | 432893 | 100.58 | 1.58 | 13.4 | 8.50x | ok | skipped |
| **TOTAL** | 211938580 | 50332587 | 51111495 | 101.55 | 1.06 | 13.4 | 12.7x | | |

### web, quality 10 (lgwin 22, libbrotli mode generic)

| file | size | libbrotli | vbrotli GPU | % of libbrotli | CPU MB/s | GPU MB/s | speedup | libbrotli decode | Tier-2 decode |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| css/web_css_001.css | 38417 | 7140 | 7084 | 99.22 | 4.55 | 22.0 | 4.84x | ok | skipped |
| css/web_css_002.css | 21153 | 4236 | 4196 | 99.06 | 4.85 | 22.0 | 4.54x | ok | skipped |
| css/web_css_003.css | 317416 | 35383 | 35397 | 100.04 | 4.98 | 22.0 | 4.42x | ok | skipped |
| css/web_css_004.css | 10664 | 2439 | 2408 | 98.73 | 4.53 | 22.0 | 4.86x | ok | skipped |
| css/web_css_005.css | 9585 | 1913 | 1883 | 98.43 | 4.31 | 22.0 | 5.10x | ok | skipped |
| css/web_css_006.css | 11143 | 2308 | 2296 | 99.48 | 4.37 | 22.0 | 5.04x | ok | skipped |
| css/web_css_007.css | 14685 | 2963 | 2931 | 98.92 | 4.47 | 22.0 | 4.93x | ok | skipped |
| css/web_css_008.css | 18448 | 2188 | 2160 | 98.72 | 7.90 | 22.0 | 2.79x | ok | skipped |
| css/web_css_009.css | 37414 | 6027 | 6073 | 100.76 | 4.82 | 22.0 | 4.56x | ok | skipped |
| css/web_css_010.css | 77067 | 4303 | 4386 | 101.93 | 3.75 | 22.0 | 5.87x | ok | skipped |
| css/web_css_011.css | 344382 | 24178 | 24588 | 101.70 | 4.18 | 22.0 | 5.27x | ok | skipped |
| css/web_css_012.css | 322790 | 23845 | 24118 | 101.14 | 4.12 | 22.0 | 5.35x | ok | skipped |
| css/web_css_013.css | 319655 | 23805 | 24223 | 101.76 | 4.11 | 22.0 | 5.35x | ok | skipped |
| css/web_css_014.css | 12035 | 2732 | 2677 | 97.99 | 4.26 | 22.0 | 5.16x | ok | skipped |
| css/web_css_015.css | 25381 | 5446 | 5395 | 99.06 | 4.41 | 22.0 | 4.99x | ok | skipped |
| css/web_css_016.css | 140467 | 19086 | 18843 | 98.73 | 4.76 | 22.0 | 4.62x | ok | skipped |
| css/web_css_017.css | 43333 | 11469 | 11356 | 99.01 | 5.37 | 22.0 | 4.10x | ok | skipped |
| html/web_html_001.html | 5672816 | 143830 | 143877 | 100.03 | 12.4 | 22.0 | 1.77x | ok | skipped |
| html/web_html_002.html | 444755 | 46214 | 45806 | 99.12 | 3.97 | 22.0 | 5.55x | ok | skipped |
| html/web_html_003.html | 1247734 | 224952 | 224811 | 99.94 | 3.16 | 22.0 | 6.97x | ok | skipped |
| html/web_html_004.html | 691925 | 42340 | 42015 | 99.23 | 5.62 | 22.0 | 3.92x | ok | skipped |
| html/web_html_005.html | 807565 | 20490 | 17599 | 85.89 | 15.8 | 22.0 | 1.39x | ok | skipped |
| html/web_html_006.html | 1053439 | 45118 | 44144 | 97.84 | 9.31 | 22.0 | 2.36x | ok | skipped |
| html/web_html_007.html | 170598 | 22893 | 22559 | 98.54 | 3.90 | 22.0 | 5.64x | ok | skipped |
| html/web_html_008.html | 401133 | 77645 | 77369 | 99.64 | 3.51 | 22.0 | 6.27x | ok | skipped |
| html/web_html_009.html | 182044 | 20539 | 20365 | 99.15 | 4.73 | 22.0 | 4.65x | ok | skipped |
| html/web_html_010.html | 199171 | 16122 | 15827 | 98.17 | 6.28 | 22.0 | 3.51x | ok | skipped |
| html/web_html_011.html | 2672820 | 169751 | 165143 | 97.29 | 5.69 | 22.0 | 3.87x | ok | skipped |
| html/web_html_012.html | 1126383 | 76966 | 76301 | 99.14 | 6.01 | 22.0 | 3.66x | ok | skipped |
| html/web_html_013.html | 407735 | 64649 | 64112 | 99.17 | 3.98 | 22.0 | 5.53x | ok | skipped |
| html/web_html_014.html | 412646 | 65570 | 64990 | 99.12 | 4.00 | 22.0 | 5.51x | ok | skipped |
| html/web_html_015.html | 290782 | 46283 | 46213 | 99.85 | 4.18 | 22.0 | 5.27x | ok | skipped |
| html/web_html_016.html | 498877 | 69089 | 69079 | 99.99 | 4.68 | 22.0 | 4.71x | ok | skipped |
| html/web_html_017.html | 436078 | 57354 | 57280 | 99.87 | 4.98 | 22.0 | 4.42x | ok | skipped |
| html/web_html_018.html | 407157 | 68770 | 68652 | 99.83 | 3.81 | 22.0 | 5.78x | ok | skipped |
| html/web_html_019.html | 562093 | 80262 | 80192 | 99.91 | 4.13 | 22.0 | 5.33x | ok | skipped |
| html/web_html_020.html | 521355 | 64709 | 64703 | 99.99 | 4.94 | 22.0 | 4.46x | ok | skipped |
| html/web_html_021.html | 213474 | 22564 | 22067 | 97.80 | 5.99 | 22.0 | 3.68x | ok | skipped |
| html/web_html_022.html | 174621 | 14523 | 14268 | 98.24 | 7.76 | 22.0 | 2.84x | ok | skipped |
| html/web_html_023.html | 213488 | 22562 | 22095 | 97.93 | 5.99 | 22.0 | 3.67x | ok | skipped |
| html/web_html_024.html | 174555 | 14495 | 14220 | 98.10 | 7.74 | 22.0 | 2.84x | ok | skipped |
| html/web_html_025.html | 114958 | 7944 | 7771 | 97.82 | 6.04 | 22.0 | 3.65x | ok | skipped |
| html/web_html_026.html | 1871186 | 220635 | 219023 | 99.27 | 3.48 | 22.0 | 6.33x | ok | skipped |
| js/web_js_001.mjs | 33992 | 7623 | 7538 | 98.88 | 4.40 | 22.0 | 5.01x | ok | skipped |
| js/web_js_002.js | 8634 | 2794 | 2733 | 97.82 | 3.74 | 22.0 | 5.88x | ok | skipped |
| js/web_js_003.mjs | 178376 | 36453 | 36075 | 98.96 | 3.89 | 22.0 | 5.65x | ok | skipped |
| js/web_js_004.mjs | 2353160 | 537284 | 538998 | 100.32 | 2.83 | 22.0 | 7.79x | ok | skipped |
| js/web_js_005.js | 13953 | 3481 | 3421 | 98.28 | 4.11 | 22.0 | 5.36x | ok | skipped |
| js/web_js_006.mjs | 11832 | 2785 | 2754 | 98.89 | 4.73 | 22.0 | 4.65x | ok | skipped |
| js/web_js_007.mjs | 1379297 | 192383 | 193958 | 100.82 | 3.45 | 22.0 | 6.38x | ok | skipped |
| js/web_js_008.js | 22922 | 5751 | 5633 | 97.95 | 4.10 | 22.0 | 5.37x | ok | skipped |
| js/web_js_009.js | 8710 | 2394 | 2331 | 97.37 | 3.74 | 22.0 | 5.89x | ok | skipped |
| js/web_js_010.js | 15020 | 3562 | 3499 | 98.23 | 4.03 | 22.0 | 5.46x | ok | skipped |
| js/web_js_011.js | 14242 | 4348 | 4261 | 98.00 | 4.05 | 22.0 | 5.43x | ok | skipped |
| js/web_js_012.js | 15683 | 4194 | 4118 | 98.19 | 4.26 | 22.0 | 5.17x | ok | skipped |
| js/web_js_013.js | 19404 | 5810 | 5719 | 98.43 | 4.23 | 22.0 | 5.21x | ok | skipped |
| js/web_js_014.mjs | 3604095 | 818589 | 825446 | 100.84 | 2.65 | 22.0 | 8.31x | ok | skipped |
| js/web_js_015.js | 145655 | 41384 | 41006 | 99.09 | 3.36 | 22.0 | 6.55x | ok | skipped |
| js/web_js_016.js | 231354 | 62351 | 62081 | 99.57 | 3.16 | 22.0 | 6.97x | ok | skipped |
| js/web_js_017.js | 2319663 | 511444 | 512800 | 100.27 | 3.05 | 22.0 | 7.22x | ok | skipped |
| js/web_js_018.js | 48825 | 12816 | 12592 | 98.25 | 4.52 | 22.0 | 4.87x | ok | skipped |
| js/web_js_019.js | 20037 | 5756 | 5643 | 98.04 | 4.55 | 22.0 | 4.84x | ok | skipped |
| js/web_js_020.js | 27164 | 7680 | 7615 | 99.15 | 4.68 | 22.0 | 4.70x | ok | skipped |
| js/web_js_021.js | 47415 | 12683 | 12346 | 97.34 | 4.62 | 22.0 | 4.77x | ok | skipped |
| js/web_js_022.js | 26021 | 8034 | 7928 | 98.68 | 4.61 | 22.0 | 4.77x | ok | skipped |
| js/web_js_023.js | 17540 | 4411 | 4309 | 97.69 | 4.20 | 22.0 | 5.24x | ok | skipped |
| js/web_js_024.js | 17519 | 4658 | 4574 | 98.20 | 4.21 | 22.0 | 5.23x | ok | skipped |
| js/web_js_025.js | 196287 | 45015 | 45056 | 100.09 | 3.70 | 22.0 | 5.96x | ok | skipped |
| js/web_js_026.js | 68313 | 20864 | 20786 | 99.63 | 4.20 | 22.0 | 5.24x | ok | skipped |
| js/web_js_027.js | 16010 | 3119 | 3078 | 98.69 | 4.25 | 22.0 | 5.18x | ok | skipped |
| js/web_js_028.js | 26386 | 5972 | 5883 | 98.51 | 4.38 | 22.0 | 5.02x | ok | skipped |
| js/web_js_029.js | 34722 | 5122 | 5048 | 98.56 | 5.79 | 22.0 | 3.80x | ok | skipped |
| js/web_js_030.js | 97934 | 16111 | 16099 | 99.93 | 4.49 | 22.0 | 4.91x | ok | skipped |
| js/web_js_031.js | 36300 | 6708 | 6637 | 98.94 | 4.45 | 22.0 | 4.94x | ok | skipped |
| js/web_js_032.js | 13470 | 3078 | 3019 | 98.08 | 4.24 | 22.0 | 5.20x | ok | skipped |
| js/web_js_033.js | 8677 | 2129 | 2108 | 99.01 | 3.65 | 22.0 | 6.03x | ok | skipped |
| js/web_js_034.js | 34944 | 6665 | 6574 | 98.63 | 4.62 | 22.0 | 4.76x | ok | skipped |
| js/web_js_035.js | 9185 | 2429 | 2403 | 98.93 | 3.89 | 22.0 | 5.66x | ok | skipped |
| js/web_js_036.js | 20683 | 4917 | 4848 | 98.60 | 4.38 | 22.0 | 5.03x | ok | skipped |
| js/web_js_037.js | 17977 | 3711 | 3655 | 98.49 | 4.29 | 22.0 | 5.13x | ok | skipped |
| js/web_js_038.js | 23294 | 4938 | 4851 | 98.24 | 4.48 | 22.0 | 4.91x | ok | skipped |
| js/web_js_039.js | 35113 | 7264 | 7206 | 99.20 | 4.40 | 22.0 | 5.00x | ok | skipped |
| js/web_js_040.js | 29727 | 6017 | 5950 | 98.89 | 4.38 | 22.0 | 5.03x | ok | skipped |
| js/web_js_041.js | 17993 | 3881 | 3845 | 99.07 | 4.24 | 22.0 | 5.19x | ok | skipped |
| js/web_js_042.js | 25708 | 4006 | 3982 | 99.40 | 4.66 | 22.0 | 4.72x | ok | skipped |
| js/web_js_043.js | 13195 | 3013 | 2980 | 98.90 | 4.21 | 22.0 | 5.23x | ok | skipped |
| js/web_js_044.js | 26595 | 4447 | 4403 | 99.01 | 4.63 | 22.0 | 4.76x | ok | skipped |
| js/web_js_045.js | 22779 | 4931 | 4859 | 98.54 | 4.37 | 22.0 | 5.03x | ok | skipped |
| js/web_js_046.js | 16924 | 3664 | 3610 | 98.53 | 4.40 | 22.0 | 5.00x | ok | skipped |
| js/web_js_047.js | 18358 | 4563 | 4494 | 98.49 | 4.31 | 22.0 | 5.10x | ok | skipped |
| js/web_js_048.js | 38804 | 7923 | 7847 | 99.04 | 4.55 | 22.0 | 4.83x | ok | skipped |
| js/web_js_049.js | 13368 | 2979 | 2950 | 99.03 | 4.21 | 22.0 | 5.23x | ok | skipped |
| js/web_js_050.js | 8226 | 2221 | 2173 | 97.84 | 3.58 | 22.0 | 6.14x | ok | skipped |
| js/web_js_051.js | 11265 | 2040 | 2012 | 98.63 | 4.00 | 22.0 | 5.50x | ok | skipped |
| js/web_js_052.js | 19700 | 3909 | 3865 | 98.87 | 3.85 | 22.0 | 5.71x | ok | skipped |
| js/web_js_053.js | 15572 | 3219 | 3186 | 98.97 | 4.20 | 22.0 | 5.24x | ok | skipped |
| js/web_js_054.js | 14664 | 2890 | 2872 | 99.38 | 3.51 | 22.0 | 6.28x | ok | skipped |
| js/web_js_055.js | 9181 | 2274 | 2247 | 98.81 | 3.41 | 22.0 | 6.46x | ok | skipped |
| js/web_js_056.js | 14682 | 3301 | 3259 | 98.73 | 3.63 | 22.0 | 6.07x | ok | skipped |
| js/web_js_057.js | 10827 | 2197 | 2163 | 98.45 | 3.35 | 22.0 | 6.57x | ok | skipped |
| js/web_js_058.js | 13383 | 3096 | 3064 | 98.97 | 3.43 | 22.0 | 6.41x | ok | skipped |
| js/web_js_059.js | 11318 | 2529 | 2485 | 98.26 | 3.46 | 22.0 | 6.36x | ok | skipped |
| js/web_js_060.js | 26936 | 5579 | 5506 | 98.69 | 3.63 | 22.0 | 6.07x | ok | skipped |
| js/web_js_061.js | 27199 | 5597 | 5524 | 98.70 | 3.38 | 22.0 | 6.51x | ok | skipped |
| js/web_js_062.js | 22434 | 4643 | 4594 | 98.94 | 3.83 | 22.0 | 5.74x | ok | skipped |
| js/web_js_063.js | 40612 | 7908 | 7805 | 98.70 | 3.67 | 22.0 | 5.99x | ok | skipped |
| js/web_js_064.js | 27703 | 5319 | 5250 | 98.70 | 3.36 | 22.0 | 6.54x | ok | skipped |
| js/web_js_065.js | 63296 | 12423 | 12274 | 98.80 | 3.69 | 22.0 | 5.96x | ok | skipped |
| js/web_js_066.js | 9743 | 2826 | 2772 | 98.09 | 3.47 | 22.0 | 6.34x | ok | skipped |
| js/web_js_067.js | 57751 | 11263 | 11211 | 99.54 | 3.77 | 22.0 | 5.83x | ok | skipped |
| js/web_js_068.js | 34095 | 7206 | 7144 | 99.14 | 3.84 | 22.0 | 5.73x | ok | skipped |
| js/web_js_069.js | 21440 | 4242 | 4202 | 99.06 | 3.84 | 22.0 | 5.74x | ok | skipped |
| js/web_js_070.js | 60643 | 11763 | 11696 | 99.43 | 3.83 | 22.0 | 5.75x | ok | skipped |
| js/web_js_071.js | 100008 | 17773 | 17815 | 100.24 | 4.01 | 22.0 | 5.49x | ok | skipped |
| js/web_js_072.js | 50013 | 9506 | 9416 | 99.05 | 4.39 | 22.0 | 5.02x | ok | skipped |
| js/web_js_073.js | 285284 | 70891 | 70714 | 99.75 | 3.34 | 22.0 | 6.58x | ok | skipped |
| js/web_js_074.js | 14940 | 4284 | 4263 | 99.51 | 4.75 | 22.0 | 4.63x | ok | skipped |
| js/web_js_075.js | 21782 | 5862 | 5701 | 97.25 | 4.38 | 22.0 | 5.03x | ok | skipped |
| js/web_js_076.js | 26648 | 7242 | 7149 | 98.72 | 3.87 | 22.0 | 5.69x | ok | skipped |
| js/web_js_077.js | 770129 | 97702 | 95808 | 98.06 | 3.87 | 22.0 | 5.68x | ok | skipped |
| js/web_js_078.js | 71694 | 19908 | 19647 | 98.69 | 3.95 | 22.0 | 5.57x | ok | skipped |
| js/web_js_079.js | 908024 | 80250 | 81851 | 102.00 | 3.71 | 22.0 | 5.93x | ok | skipped |
| js/web_js_080.js | 137271 | 13524 | 13446 | 99.42 | 5.14 | 22.0 | 4.28x | ok | skipped |
| js/web_js_081.js | 907764 | 80159 | 81663 | 101.88 | 3.72 | 22.0 | 5.91x | ok | skipped |
| js/web_js_082.js | 137195 | 13684 | 13605 | 99.42 | 4.84 | 22.0 | 4.55x | ok | skipped |
| js/web_js_083.js | 20375 | 5114 | 4939 | 96.58 | 4.06 | 22.0 | 5.42x | ok | skipped |
| js/web_js_084.js | 20379 | 5098 | 4921 | 96.53 | 3.97 | 22.0 | 5.54x | ok | skipped |
| js/web_js_085.js | 19975 | 5054 | 4884 | 96.64 | 4.08 | 22.0 | 5.40x | ok | skipped |
| js/web_js_086.js | 19973 | 5041 | 4890 | 97.00 | 4.30 | 22.0 | 5.12x | ok | skipped |
| js/web_js_087.js | 10178 | 2715 | 2649 | 97.57 | 3.59 | 22.0 | 6.13x | ok | skipped |
| js/web_js_088.js | 9480 | 2420 | 2367 | 97.81 | 3.90 | 22.0 | 5.64x | ok | skipped |
| js/web_js_089.js | 29121 | 6070 | 5959 | 98.17 | 4.69 | 22.0 | 4.69x | ok | skipped |
| js/web_js_090.js | 112965 | 27123 | 26800 | 98.81 | 4.16 | 22.0 | 5.30x | ok | skipped |
| js/web_js_091.js | 132258 | 40061 | 39749 | 99.22 | 3.05 | 22.0 | 7.21x | ok | skipped |
| js/web_js_092.js | 50411 | 13501 | 13248 | 98.13 | 4.59 | 22.0 | 4.80x | ok | skipped |
| js/web_js_093.js | 9490 | 2983 | 2939 | 98.52 | 4.29 | 22.0 | 5.13x | ok | skipped |
| js/web_js_094.js | 25113 | 7123 | 6998 | 98.25 | 5.05 | 22.0 | 4.36x | ok | skipped |
| js/web_js_095.js | 35194 | 8184 | 8052 | 98.39 | 4.68 | 22.0 | 4.71x | ok | skipped |
| js/web_js_096.js | 14477 | 4945 | 4945 | 100.00 | 4.52 | 22.0 | 4.87x | ok | skipped |
| js/web_js_097.js | 72274 | 19720 | 19508 | 98.92 | 4.21 | 22.0 | 5.23x | ok | skipped |
| js/web_js_098.js | 8197 | 2442 | 2424 | 99.26 | 4.10 | 22.0 | 5.37x | ok | skipped |
| js/web_js_099.js | 10860 | 3418 | 3390 | 99.18 | 4.39 | 22.0 | 5.01x | ok | skipped |
| js/web_js_100.js | 11950 | 3395 | 3361 | 99.00 | 4.73 | 22.0 | 4.65x | ok | skipped |
| js/web_js_101.js | 42820 | 10403 | 10659 | 102.46 | 4.38 | 22.0 | 5.02x | ok | skipped |
| js/web_js_102.js | 15429 | 4435 | 4346 | 97.99 | 4.66 | 22.0 | 4.72x | ok | skipped |
| **TOTAL** | 38799023 | 5094339 | 5083454 | 99.79 | 4.29 | 22.0 | 5.13x | | |

### web, quality 11 (lgwin 22, libbrotli mode generic)

| file | size | libbrotli | vbrotli GPU | % of libbrotli | CPU MB/s | GPU MB/s | speedup | libbrotli decode | Tier-2 decode |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| css/web_css_001.css | 38417 | 7015 | 7014 | 99.99 | 1.71 | 11.9 | 6.97x | ok | skipped |
| css/web_css_002.css | 21153 | 4133 | 4164 | 100.75 | 1.70 | 11.9 | 6.99x | ok | skipped |
| css/web_css_003.css | 317416 | 34709 | 34748 | 100.11 | 1.81 | 11.9 | 6.55x | ok | skipped |
| css/web_css_004.css | 10664 | 2372 | 2395 | 100.97 | 1.73 | 11.9 | 6.86x | ok | skipped |
| css/web_css_005.css | 9585 | 1864 | 1871 | 100.38 | 1.68 | 11.9 | 7.07x | ok | skipped |
| css/web_css_006.css | 11143 | 2264 | 2277 | 100.57 | 1.69 | 11.9 | 7.04x | ok | skipped |
| css/web_css_007.css | 14685 | 2877 | 2911 | 101.18 | 1.66 | 11.9 | 7.18x | ok | skipped |
| css/web_css_008.css | 18448 | 2143 | 2142 | 99.95 | 3.05 | 11.9 | 3.90x | ok | skipped |
| css/web_css_009.css | 37414 | 5872 | 5959 | 101.48 | 1.75 | 11.9 | 6.79x | ok | skipped |
| css/web_css_010.css | 77067 | 3922 | 4202 | 107.14 | 1.05 | 11.9 | 11.3x | ok | skipped |
| css/web_css_011.css | 344382 | 23393 | 23617 | 100.96 | 1.25 | 11.9 | 9.55x | ok | skipped |
| css/web_css_012.css | 322790 | 23012 | 23271 | 101.13 | 1.24 | 11.9 | 9.62x | ok | skipped |
| css/web_css_013.css | 319655 | 23118 | 23353 | 101.02 | 1.24 | 11.9 | 9.63x | ok | skipped |
| css/web_css_014.css | 12035 | 2646 | 2665 | 100.72 | 1.68 | 11.9 | 7.07x | ok | skipped |
| css/web_css_015.css | 25381 | 5321 | 5336 | 100.28 | 1.62 | 11.9 | 7.34x | ok | skipped |
| css/web_css_016.css | 140467 | 18557 | 18644 | 100.47 | 1.67 | 11.9 | 7.12x | ok | skipped |
| css/web_css_017.css | 43333 | 11337 | 11326 | 99.90 | 1.80 | 11.9 | 6.61x | ok | skipped |
| html/web_html_001.html | 5672816 | 141002 | 143006 | 101.42 | 5.48 | 11.9 | 2.17x | ok | skipped |
| html/web_html_002.html | 444755 | 45060 | 44989 | 99.84 | 1.51 | 11.9 | 7.87x | ok | skipped |
| html/web_html_003.html | 1247734 | 219792 | 220791 | 100.45 | 1.33 | 11.9 | 8.96x | ok | skipped |
| html/web_html_004.html | 691925 | 40795 | 41001 | 100.50 | 1.23 | 11.9 | 9.64x | ok | skipped |
| html/web_html_005.html | 807565 | 17215 | 17300 | 100.49 | 1.10 | 11.9 | 10.8x | ok | skipped |
| html/web_html_006.html | 1053439 | 42729 | 42955 | 100.53 | 1.39 | 11.9 | 8.55x | ok | skipped |
| html/web_html_007.html | 170598 | 22215 | 22276 | 100.27 | 1.32 | 11.9 | 9.01x | ok | skipped |
| html/web_html_008.html | 401133 | 75928 | 76067 | 100.18 | 1.32 | 11.9 | 9.03x | ok | skipped |
| html/web_html_009.html | 182044 | 20063 | 20125 | 100.31 | 1.52 | 11.9 | 7.80x | ok | skipped |
| html/web_html_010.html | 199171 | 15543 | 15601 | 100.37 | 1.62 | 11.9 | 7.35x | ok | skipped |
| html/web_html_011.html | 2672820 | 163388 | 163728 | 100.21 | 1.50 | 11.9 | 7.91x | ok | skipped |
| html/web_html_012.html | 1126383 | 74376 | 74076 | 99.60 | 1.46 | 11.9 | 8.13x | ok | skipped |
| html/web_html_013.html | 407735 | 63146 | 63361 | 100.34 | 1.40 | 11.9 | 8.48x | ok | skipped |
| html/web_html_014.html | 412646 | 64085 | 64291 | 100.32 | 1.39 | 11.9 | 8.53x | ok | skipped |
| html/web_html_015.html | 290782 | 45406 | 45531 | 100.28 | 1.43 | 11.9 | 8.33x | ok | skipped |
| html/web_html_016.html | 498877 | 67497 | 67820 | 100.48 | 1.35 | 11.9 | 8.84x | ok | skipped |
| html/web_html_017.html | 436078 | 55977 | 56243 | 100.48 | 1.40 | 11.9 | 8.48x | ok | skipped |
| html/web_html_018.html | 407157 | 67398 | 67516 | 100.18 | 1.39 | 11.9 | 8.58x | ok | skipped |
| html/web_html_019.html | 562093 | 78572 | 78804 | 100.30 | 1.34 | 11.9 | 8.88x | ok | skipped |
| html/web_html_020.html | 521355 | 63170 | 63449 | 100.44 | 1.38 | 11.9 | 8.59x | ok | skipped |
| html/web_html_021.html | 213474 | 21981 | 21883 | 99.55 | 1.81 | 11.9 | 6.56x | ok | skipped |
| html/web_html_022.html | 174621 | 14053 | 14130 | 100.55 | 2.47 | 11.9 | 4.81x | ok | skipped |
| html/web_html_023.html | 213488 | 21938 | 21893 | 99.79 | 1.84 | 11.9 | 6.46x | ok | skipped |
| html/web_html_024.html | 174555 | 14112 | 14110 | 99.99 | 2.47 | 11.9 | 4.81x | ok | skipped |
| html/web_html_025.html | 114958 | 7561 | 7609 | 100.63 | 1.52 | 11.9 | 7.82x | ok | skipped |
| html/web_html_026.html | 1871186 | 213545 | 214588 | 100.49 | 1.30 | 11.9 | 9.12x | ok | skipped |
| js/web_js_001.mjs | 33992 | 7432 | 7467 | 100.47 | 1.59 | 11.9 | 7.47x | ok | skipped |
| js/web_js_002.js | 8634 | 2689 | 2708 | 100.71 | 1.54 | 11.9 | 7.72x | ok | skipped |
| js/web_js_003.mjs | 178376 | 35706 | 35864 | 100.44 | 1.53 | 11.9 | 7.78x | ok | skipped |
| js/web_js_004.mjs | 2353160 | 526671 | 533770 | 101.35 | 1.25 | 11.9 | 9.50x | ok | skipped |
| js/web_js_005.js | 13953 | 3388 | 3411 | 100.68 | 1.67 | 11.9 | 7.11x | ok | skipped |
| js/web_js_006.mjs | 11832 | 2731 | 2731 | 100.00 | 1.78 | 11.9 | 6.68x | ok | skipped |
| js/web_js_007.mjs | 1379297 | 188156 | 190931 | 101.47 | 1.35 | 11.9 | 8.82x | ok | skipped |
| js/web_js_008.js | 22922 | 5599 | 5597 | 99.96 | 1.59 | 11.9 | 7.47x | ok | skipped |
| js/web_js_009.js | 8710 | 2315 | 2326 | 100.48 | 1.61 | 11.9 | 7.38x | ok | skipped |
| js/web_js_010.js | 15020 | 3467 | 3479 | 100.35 | 1.58 | 11.9 | 7.52x | ok | skipped |
| js/web_js_011.js | 14242 | 4229 | 4247 | 100.43 | 1.62 | 11.9 | 7.35x | ok | skipped |
| js/web_js_012.js | 15683 | 4084 | 4100 | 100.39 | 1.67 | 11.9 | 7.14x | ok | skipped |
| js/web_js_013.js | 19404 | 5667 | 5698 | 100.55 | 1.45 | 11.9 | 8.19x | ok | skipped |
| js/web_js_014.mjs | 3604095 | 807970 | 818763 | 101.34 | 1.17 | 11.9 | 10.2x | ok | skipped |
| js/web_js_015.js | 145655 | 40711 | 40763 | 100.13 | 1.27 | 11.9 | 9.35x | ok | skipped |
| js/web_js_016.js | 231354 | 61381 | 61588 | 100.34 | 1.20 | 11.9 | 9.87x | ok | skipped |
| js/web_js_017.js | 2319663 | 503817 | 508634 | 100.96 | 1.26 | 11.9 | 9.46x | ok | skipped |
| js/web_js_018.js | 48825 | 12537 | 12559 | 100.18 | 1.57 | 11.9 | 7.57x | ok | skipped |
| js/web_js_019.js | 20037 | 5618 | 5622 | 100.07 | 1.64 | 11.9 | 7.24x | ok | skipped |
| js/web_js_020.js | 27164 | 7570 | 7576 | 100.08 | 1.55 | 11.9 | 7.68x | ok | skipped |
| js/web_js_021.js | 47415 | 12297 | 12329 | 100.26 | 1.49 | 11.9 | 7.97x | ok | skipped |
| js/web_js_022.js | 26021 | 7920 | 7934 | 100.18 | 1.53 | 11.9 | 7.75x | ok | skipped |
| js/web_js_023.js | 17540 | 4286 | 4278 | 99.81 | 1.48 | 11.9 | 8.05x | ok | skipped |
| js/web_js_024.js | 17519 | 4545 | 4557 | 100.26 | 1.53 | 11.9 | 7.79x | ok | skipped |
| js/web_js_025.js | 196287 | 44268 | 44529 | 100.59 | 1.33 | 11.9 | 8.95x | ok | skipped |
| js/web_js_026.js | 68313 | 20522 | 20592 | 100.34 | 1.41 | 11.9 | 8.43x | ok | skipped |
| js/web_js_027.js | 16010 | 3036 | 3043 | 100.23 | 1.59 | 11.9 | 7.46x | ok | skipped |
| js/web_js_028.js | 26386 | 5830 | 5831 | 100.02 | 1.61 | 11.9 | 7.39x | ok | skipped |
| js/web_js_029.js | 34722 | 5004 | 4999 | 99.90 | 1.74 | 11.9 | 6.82x | ok | skipped |
| js/web_js_030.js | 97934 | 15769 | 15779 | 100.06 | 1.56 | 11.9 | 7.60x | ok | skipped |
| js/web_js_031.js | 36300 | 6540 | 6546 | 100.09 | 1.58 | 11.9 | 7.54x | ok | skipped |
| js/web_js_032.js | 13470 | 2979 | 2993 | 100.47 | 1.64 | 11.9 | 7.24x | ok | skipped |
| js/web_js_033.js | 8677 | 2068 | 2081 | 100.63 | 1.48 | 11.9 | 8.04x | ok | skipped |
| js/web_js_034.js | 34944 | 6515 | 6520 | 100.08 | 1.66 | 11.9 | 7.14x | ok | skipped |
| js/web_js_035.js | 9185 | 2351 | 2367 | 100.68 | 1.56 | 11.9 | 7.64x | ok | skipped |
| js/web_js_036.js | 20683 | 4786 | 4793 | 100.15 | 1.66 | 11.9 | 7.18x | ok | skipped |
| js/web_js_037.js | 17977 | 3611 | 3624 | 100.36 | 1.56 | 11.9 | 7.60x | ok | skipped |
| js/web_js_038.js | 23294 | 4798 | 4807 | 100.19 | 1.68 | 11.9 | 7.09x | ok | skipped |
| js/web_js_039.js | 35113 | 7086 | 7096 | 100.14 | 1.62 | 11.9 | 7.35x | ok | skipped |
| js/web_js_040.js | 29727 | 5871 | 5880 | 100.15 | 1.59 | 11.9 | 7.46x | ok | skipped |
| js/web_js_041.js | 17993 | 3784 | 3794 | 100.26 | 1.56 | 11.9 | 7.60x | ok | skipped |
| js/web_js_042.js | 25708 | 3908 | 3928 | 100.51 | 1.67 | 11.9 | 7.11x | ok | skipped |
| js/web_js_043.js | 13195 | 2955 | 2944 | 99.63 | 1.57 | 11.9 | 7.57x | ok | skipped |
| js/web_js_044.js | 26595 | 4348 | 4349 | 100.02 | 1.64 | 11.9 | 7.27x | ok | skipped |
| js/web_js_045.js | 22779 | 4803 | 4814 | 100.23 | 1.60 | 11.9 | 7.46x | ok | skipped |
| js/web_js_046.js | 16924 | 3552 | 3557 | 100.14 | 1.52 | 11.9 | 7.83x | ok | skipped |
| js/web_js_047.js | 18358 | 4457 | 4468 | 100.25 | 1.58 | 11.9 | 7.51x | ok | skipped |
| js/web_js_048.js | 38804 | 7726 | 7729 | 100.04 | 1.63 | 11.9 | 7.30x | ok | skipped |
| js/web_js_049.js | 13368 | 2910 | 2919 | 100.31 | 1.60 | 11.9 | 7.45x | ok | skipped |
| js/web_js_050.js | 8226 | 2144 | 2160 | 100.75 | 1.57 | 11.9 | 7.56x | ok | skipped |
| js/web_js_051.js | 11265 | 1995 | 2003 | 100.40 | 1.73 | 11.9 | 6.88x | ok | skipped |
| js/web_js_052.js | 19700 | 3802 | 3804 | 100.05 | 1.54 | 11.9 | 7.70x | ok | skipped |
| js/web_js_053.js | 15572 | 3145 | 3156 | 100.35 | 1.85 | 11.9 | 6.44x | ok | skipped |
| js/web_js_054.js | 14664 | 2795 | 2813 | 100.64 | 1.55 | 11.9 | 7.65x | ok | skipped |
| js/web_js_055.js | 9181 | 2225 | 2233 | 100.36 | 1.62 | 11.9 | 7.36x | ok | skipped |
| js/web_js_056.js | 14682 | 3234 | 3249 | 100.46 | 1.66 | 11.9 | 7.15x | ok | skipped |
| js/web_js_057.js | 10827 | 2139 | 2152 | 100.61 | 1.69 | 11.9 | 7.03x | ok | skipped |
| js/web_js_058.js | 13383 | 2998 | 3026 | 100.93 | 1.60 | 11.9 | 7.42x | ok | skipped |
| js/web_js_059.js | 11318 | 2460 | 2477 | 100.69 | 1.69 | 11.9 | 7.02x | ok | skipped |
| js/web_js_060.js | 26936 | 5447 | 5453 | 100.11 | 1.63 | 11.9 | 7.30x | ok | skipped |
| js/web_js_061.js | 27199 | 5466 | 5472 | 100.11 | 1.64 | 11.9 | 7.27x | ok | skipped |
| js/web_js_062.js | 22434 | 4530 | 4545 | 100.33 | 1.65 | 11.9 | 7.19x | ok | skipped |
| js/web_js_063.js | 40612 | 7699 | 7697 | 99.97 | 1.58 | 11.9 | 7.53x | ok | skipped |
| js/web_js_064.js | 27703 | 5182 | 5191 | 100.17 | 1.55 | 11.9 | 7.66x | ok | skipped |
| js/web_js_065.js | 63296 | 12122 | 12118 | 99.97 | 1.55 | 11.9 | 7.70x | ok | skipped |
| js/web_js_066.js | 9743 | 2729 | 2747 | 100.66 | 1.57 | 11.9 | 7.58x | ok | skipped |
| js/web_js_067.js | 57751 | 11022 | 11036 | 100.13 | 1.61 | 11.9 | 7.37x | ok | skipped |
| js/web_js_068.js | 34095 | 7027 | 7047 | 100.28 | 1.62 | 11.9 | 7.36x | ok | skipped |
| js/web_js_069.js | 21440 | 4144 | 4154 | 100.24 | 1.69 | 11.9 | 7.05x | ok | skipped |
| js/web_js_070.js | 60643 | 11511 | 11521 | 100.09 | 1.59 | 11.9 | 7.48x | ok | skipped |
| js/web_js_071.js | 100008 | 17432 | 17474 | 100.24 | 1.44 | 11.9 | 8.24x | ok | skipped |
| js/web_js_072.js | 50013 | 9288 | 9308 | 100.22 | 1.66 | 11.9 | 7.14x | ok | skipped |
| js/web_js_073.js | 285284 | 69531 | 69774 | 100.35 | 1.25 | 11.9 | 9.48x | ok | skipped |
| js/web_js_074.js | 14940 | 4207 | 4232 | 100.59 | 1.78 | 11.9 | 6.67x | ok | skipped |
| js/web_js_075.js | 21782 | 5685 | 5679 | 99.89 | 1.62 | 11.9 | 7.35x | ok | skipped |
| js/web_js_076.js | 26648 | 7039 | 7069 | 100.43 | 1.53 | 11.9 | 7.76x | ok | skipped |
| js/web_js_077.js | 770129 | 94199 | 94983 | 100.83 | 1.37 | 11.9 | 8.70x | ok | skipped |
| js/web_js_078.js | 71694 | 19574 | 19608 | 100.17 | 1.55 | 11.9 | 7.66x | ok | skipped |
| js/web_js_079.js | 908024 | 77876 | 78692 | 101.05 | 1.37 | 11.9 | 8.66x | ok | skipped |
| js/web_js_080.js | 137271 | 13223 | 13247 | 100.18 | 1.63 | 11.9 | 7.30x | ok | skipped |
| js/web_js_081.js | 907764 | 77785 | 78513 | 100.94 | 1.37 | 11.9 | 8.70x | ok | skipped |
| js/web_js_082.js | 137195 | 13361 | 13392 | 100.23 | 1.66 | 11.9 | 7.14x | ok | skipped |
| js/web_js_083.js | 20375 | 4910 | 4916 | 100.12 | 1.59 | 11.9 | 7.47x | ok | skipped |
| js/web_js_084.js | 20379 | 4933 | 4918 | 99.70 | 1.60 | 11.9 | 7.45x | ok | skipped |
| js/web_js_085.js | 19975 | 4887 | 4848 | 99.20 | 1.60 | 11.9 | 7.41x | ok | skipped |
| js/web_js_086.js | 19973 | 4882 | 4848 | 99.30 | 1.59 | 11.9 | 7.49x | ok | skipped |
| js/web_js_087.js | 10178 | 2625 | 2644 | 100.72 | 1.46 | 11.9 | 8.16x | ok | skipped |
| js/web_js_088.js | 9480 | 2347 | 2358 | 100.47 | 1.55 | 11.9 | 7.68x | ok | skipped |
| js/web_js_089.js | 29121 | 5892 | 5922 | 100.51 | 1.61 | 11.9 | 7.39x | ok | skipped |
| js/web_js_090.js | 112965 | 26530 | 26600 | 100.26 | 1.50 | 11.9 | 7.93x | ok | skipped |
| js/web_js_091.js | 132258 | 39454 | 39570 | 100.29 | 1.29 | 11.9 | 9.24x | ok | skipped |
| js/web_js_092.js | 50411 | 13209 | 13197 | 99.91 | 1.67 | 11.9 | 7.12x | ok | skipped |
| js/web_js_093.js | 9490 | 2907 | 2920 | 100.45 | 1.70 | 11.9 | 6.98x | ok | skipped |
| js/web_js_094.js | 25113 | 6947 | 6966 | 100.27 | 1.79 | 11.9 | 6.66x | ok | skipped |
| js/web_js_095.js | 35194 | 7968 | 7987 | 100.24 | 1.74 | 11.9 | 6.85x | ok | skipped |
| js/web_js_096.js | 14477 | 4871 | 4869 | 99.96 | 1.68 | 11.9 | 7.07x | ok | skipped |
| js/web_js_097.js | 72274 | 19299 | 19355 | 100.29 | 1.62 | 11.9 | 7.33x | ok | skipped |
| js/web_js_098.js | 8197 | 2428 | 2421 | 99.71 | 1.68 | 11.9 | 7.09x | ok | skipped |
| js/web_js_099.js | 10860 | 3356 | 3368 | 100.36 | 1.72 | 11.9 | 6.90x | ok | skipped |
| js/web_js_100.js | 11950 | 3338 | 3333 | 99.85 | 1.70 | 11.9 | 7.01x | ok | skipped |
| js/web_js_101.js | 42820 | 10174 | 10425 | 102.47 | 1.49 | 11.9 | 7.96x | ok | skipped |
| js/web_js_102.js | 15429 | 4333 | 4336 | 100.07 | 1.76 | 11.9 | 6.75x | ok | skipped |
| **TOTAL** | 38799023 | 4979671 | 5017778 | 100.77 | 1.52 | 11.9 | 7.83x | | |

### match-v4, quality 10 (lgwin 22, libbrotli mode text): distribution over 500 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 173.0 | 14.48 | 14.65 | 19.11 | 14.13 | 14.26 | 18.67 | -0.35 | 97.58 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 500 | 88583239 | 115 / 173 / 234 / 323 | 7411820 | 7232414 | 97.58 | 96.62 | 97.66 | 98.54 | 99.61 | 4.06 | 33.2 | 500/500 ok | skipped |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v4_476 | 202319 | 16742 | 16676 | 99.61 |
| match_v4_339 | 145418 | 12670 | 12585 | 99.33 |
| match_v4_496 | 147120 | 12788 | 12694 | 99.26 |
| match_v4_451 | 128502 | 10835 | 10746 | 99.18 |
| match_v4_104 | 165475 | 13924 | 13808 | 99.17 |

### match-v4, quality 11 (lgwin 22, libbrotli mode text): distribution over 500 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | match-v4 | 500 | 173.0 | 13.50 | 13.62 | 17.71 | 13.59 | 13.68 | 17.88 | +0.09 | 100.63 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 500 | 88583239 | 115 / 173 / 234 / 323 | 6913920 | 6957506 | 100.63 | 99.92 | 100.60 | 101.41 | 102.54 | 1.41 | 15.3 | 500/500 ok | skipped |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v4_176 | 138334 | 10462 | 10728 | 102.54 |
| match_v4_403 | 206105 | 15846 | 16197 | 102.22 |
| match_v4_033 | 10083 | 1719 | 1757 | 102.21 |
| match_v4_164 | 257399 | 19435 | 19851 | 102.14 |
| match_v4_358 | 266206 | 20214 | 20633 | 102.07 |

### match-v5, quality 10 (lgwin 22, libbrotli mode text): distribution over 240 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v5 | 240 | 628.5 | 35.66 | 35.72 | 44.96 | 35.33 | 35.51 | 44.69 | -0.33 | 99.07 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 240 | 154472351 | 428 / 626 / 827 / 1025 | 8764093 | 8682428 | 99.07 | 98.07 | 98.96 | 100.24 | 100.79 | 4.72 | 39.1 | 240/240 ok | skipped |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v5_196 | 821479 | 42525 | 42863 | 100.79 |
| match_v5_213 | 543228 | 30451 | 30690 | 100.78 |
| match_v5_003 | 653545 | 35269 | 35529 | 100.74 |
| match_v5_037 | 839086 | 43569 | 43858 | 100.66 |
| match_v5_080 | 663618 | 35710 | 35924 | 100.60 |

### match-v5, quality 11 (lgwin 22, libbrotli mode text): distribution over 240 streams

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | match-v5 | 240 | 628.5 | 32.91 | 33.17 | 41.41 | 33.32 | 33.37 | 41.79 | +0.41 | 101.26 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 240 | 154472351 | 428 / 626 / 827 / 1025 | 8086885 | 8188617 | 101.26 | 100.72 | 101.22 | 101.74 | 103.25 | 1.25 | 14.5 | 240/240 ok | skipped |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v5_012 | 545113 | 29291 | 30243 | 103.25 |
| match_v5_205 | 682909 | 34684 | 35793 | 103.20 |
| match_v5_064 | 800134 | 41641 | 42571 | 102.23 |
| match_v5_222 | 849934 | 44432 | 45418 | 102.22 |
| match_v5_037 | 839086 | 39960 | 40827 | 102.17 |

### json-batch, quality 10 (lgwin 22, libbrotli mode text): distribution over 546 streams

**Batch throughput** (546 streams, 196.0 MB, whole batch, wall clock): GPU 37.0 MB/s (Compressor::compress_batch, W <= 8, incl. upload + readback), CPU 8T 34.4 MB/s, CPU 16T 46.7 MB/s, CPU 1T 4.42 MB/s

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | json-batch | 546 | 350.6 | 23.26 | 18.36 | 38.08 | 22.89 | 17.91 | 37.84 | -0.37 | 98.41 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 546 | 196049171 | 166 / 224 / 687 / 797 | 13004812 | 12797670 | 98.41 | 97.17 | 98.00 | 99.61 | 100.78 | 4.11 | 37.0 | 546/546 ok | skipped |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v5_213 | 543228 | 30451 | 30690 | 100.78 |
| match_v5_003 | 653545 | 35269 | 35529 | 100.74 |
| match_v5_080 | 663618 | 35710 | 35924 | 100.60 |
| match_v5_101 | 726052 | 38163 | 38380 | 100.57 |
| match_v5_162 | 788067 | 41574 | 41793 | 100.53 |

### json-batch, quality 11 (lgwin 22, libbrotli mode text): distribution over 546 streams

**Batch throughput** (546 streams, 196.0 MB, whole batch, wall clock): GPU 14.8 MB/s (Compressor::compress_batch, W <= 8, incl. upload + readback), CPU 8T 9.95 MB/s, CPU 16T 13.1 MB/s, CPU 1T 1.30 MB/s

Compressed size per match.json.br pair (one packed stream = one pair; KiB = 1024 bytes):

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | json-batch | 546 | 350.6 | 21.56 | 17.13 | 35.12 | 21.76 | 17.14 | 35.54 | +0.21 | 100.95 |

| streams | input bytes | stream KiB p10 / p50 / p90 / max | libbrotli bytes | vbrotli GPU bytes | % of libbrotli (total) | per-file % p10 | p50 | p90 | max | CPU MB/s p50 | GPU MB/s p50 | libbrotli decode | Tier-2 decode |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 546 | 196049171 | 166 / 224 / 687 / 797 | 12052195 | 12167159 | 100.95 | 100.10 | 100.82 | 101.58 | 103.25 | 1.37 | 14.8 | 546/546 ok | skipped |

Worst 5 by % of libbrotli:

| mid | size | libbrotli | vbrotli GPU | % of libbrotli |
|---|---:|---:|---:|---:|
| match_v5_012 | 545113 | 29291 | 30243 | 103.25 |
| match_v5_205 | 682909 | 34684 | 35793 | 103.20 |
| match_v5_064 | 800134 | 41641 | 42571 | 102.23 |
| match_v4_403 | 206105 | 15846 | 16197 | 102.22 |
| match_v4_164 | 257399 | 19435 | 19851 | 102.14 |

### GPU stage breakdown: silesia (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 1162.9 | 5.49 | 13.6 | 2673.2 | 12.61 | 16.9 |
| longer-match | 1145.1 | 5.40 | 13.4 | 1618.5 | 7.64 | 10.2 |
| dict-match | 157.1 | 0.74 | 1.8 | 156.9 | 0.74 | 1.0 |
| parse / Zopfli DP | 3473.8 | 16.39 | 40.5 | 8846.2 | 41.74 | 55.9 |
| cmd-encode / analysis | 97.1 | 0.46 | 1.1 | 97.3 | 0.46 | 0.6 |
| block-split + cluster | 2124.1 | 10.02 | 24.8 | 2002.3 | 9.45 | 12.7 |
| Huffman / trees / rle-opt | 173.1 | 0.82 | 2.0 | 163.4 | 0.77 | 1.0 |
| emit / bitpack | 14.9 | 0.07 | 0.2 | 14.6 | 0.07 | 0.1 |
| other/host | 220.4 | 1.04 | 2.6 | 244.1 | 1.15 | 1.5 |
| **total** | 8568.4 | 40.43 | 100.0 | 15816.5 | 74.63 | 100.0 |

### GPU stage breakdown: web (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 480.2 | 12.38 | 27.2 | 874.2 | 22.53 | 26.8 |
| longer-match | 109.9 | 2.83 | 6.2 | 144.7 | 3.73 | 4.4 |
| dict-match | 63.9 | 1.65 | 3.6 | 64.2 | 1.65 | 2.0 |
| parse / Zopfli DP | 690.3 | 17.79 | 39.2 | 1731.4 | 44.63 | 53.1 |
| cmd-encode / analysis | 18.0 | 0.46 | 1.0 | 17.8 | 0.46 | 0.5 |
| block-split + cluster | 296.2 | 7.64 | 16.8 | 318.8 | 8.22 | 9.8 |
| Huffman / trees / rle-opt | 35.3 | 0.91 | 2.0 | 36.7 | 0.95 | 1.1 |
| emit / bitpack | 2.5 | 0.06 | 0.1 | 2.5 | 0.06 | 0.1 |
| other/host | 66.2 | 1.71 | 3.8 | 72.2 | 1.86 | 2.2 |
| **total** | 1762.5 | 45.43 | 100.0 | 3262.5 | 84.09 | 100.0 |

### GPU stage breakdown: match-v4 (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 235.8 | 2.66 | 8.8 | 689.6 | 7.78 | 11.9 |
| longer-match | 0.0 | 0.00 | 0.0 | 120.8 | 1.36 | 2.1 |
| dict-match | 66.9 | 0.76 | 2.5 | 67.4 | 0.76 | 1.2 |
| parse / Zopfli DP | 1641.5 | 18.53 | 61.6 | 4210.2 | 47.53 | 72.5 |
| cmd-encode / analysis | 37.2 | 0.42 | 1.4 | 35.0 | 0.40 | 0.6 |
| block-split + cluster | 466.7 | 5.27 | 17.5 | 445.0 | 5.02 | 7.7 |
| Huffman / trees / rle-opt | 76.1 | 0.86 | 2.9 | 74.7 | 0.84 | 1.3 |
| emit / bitpack | 5.7 | 0.06 | 0.2 | 5.6 | 0.06 | 0.1 |
| other/host | 135.0 | 1.52 | 5.1 | 160.5 | 1.81 | 2.8 |
| **total** | 2665.0 | 30.08 | 100.0 | 5808.7 | 65.57 | 100.0 |

### GPU stage breakdown: match-v5 (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 526.8 | 3.41 | 13.3 | 1836.4 | 11.89 | 17.2 |
| longer-match | 0.0 | 0.00 | 0.0 | 661.0 | 4.28 | 6.2 |
| dict-match | 114.9 | 0.74 | 2.9 | 112.0 | 0.73 | 1.0 |
| parse / Zopfli DP | 2746.8 | 17.78 | 69.5 | 7487.2 | 48.47 | 70.1 |
| cmd-encode / analysis | 50.8 | 0.33 | 1.3 | 50.2 | 0.32 | 0.5 |
| block-split + cluster | 353.2 | 2.29 | 8.9 | 330.7 | 2.14 | 3.1 |
| Huffman / trees / rle-opt | 43.8 | 0.28 | 1.1 | 44.1 | 0.29 | 0.4 |
| emit / bitpack | 4.3 | 0.03 | 0.1 | 4.1 | 0.03 | 0.0 |
| other/host | 111.8 | 0.72 | 2.8 | 147.9 | 0.96 | 1.4 |
| **total** | 3952.7 | 25.59 | 100.0 | 10673.7 | 69.10 | 100.0 |

### GPU stage breakdown: json-batch (ms summed over the corpus, % of GPU time)

| stage group | q10 ms | q10 ms/MB | q10 % | q11 ms | q11 ms/MB | q11 % |
|---|---:|---:|---:|---:|---:|---:|
| match-find | 613.2 | 3.13 | 11.6 | 2043.3 | 10.42 | 15.5 |
| longer-match | 0.1 | 0.00 | 0.0 | 605.5 | 3.09 | 4.6 |
| dict-match | 147.1 | 0.75 | 2.8 | 144.9 | 0.74 | 1.1 |
| parse / Zopfli DP | 3534.7 | 18.03 | 66.8 | 9403.8 | 47.97 | 71.2 |
| cmd-encode / analysis | 69.0 | 0.35 | 1.3 | 67.6 | 0.34 | 0.5 |
| block-split + cluster | 638.6 | 3.26 | 12.1 | 605.5 | 3.09 | 4.6 |
| Huffman / trees / rle-opt | 89.8 | 0.46 | 1.7 | 88.8 | 0.45 | 0.7 |
| emit / bitpack | 7.5 | 0.04 | 0.1 | 7.5 | 0.04 | 0.1 |
| other/host | 194.6 | 0.99 | 3.7 | 244.9 | 1.25 | 1.9 |
| **total** | 5294.5 | 27.01 | 100.0 | 13212.0 | 67.39 | 100.0 |

Stage -> group: index -> match-find; candidates -> match-find; dictionary -> dict-match; score -> parse / Zopfli DP; q9 parse -> parse / Zopfli DP; tokfix -> parse / Zopfli DP; cmd encode -> cmd-encode / analysis; analysis -> cmd-encode / analysis; ctx hist -> block-split + cluster; histograms -> Huffman / trees / rle-opt; huffman -> Huffman / trees / rle-opt; header+trees -> Huffman / trees / rle-opt; emit cmds -> emit / bitpack; emit lits -> emit / bitpack; bitpack -> emit / bitpack; blockfin -> emit / bitpack; layout -> emit / bitpack; concat -> emit / bitpack; zopfli dp -> parse / Zopfli DP; zopfli finish -> parse / Zopfli DP; zopfli costs -> parse / Zopfli DP; long matches -> longer-match; block split -> block-split + cluster; cluster -> block-split + cluster.

block-split + cluster = GPU timestamps of the block-split, ctx-hist and cluster stages; other/host = total - sum (upload, download, host recording, waits, host round trips).

### GPU batch waves (Compressor::compress_batch, --batch 8; timed runs only)

| quality | corpus | streams | waves | max W | multi-block streams | MB | wall ms | MB/s | upload ms | upload MB | download ms | download MB | submissions / wave | round trips / wave | split steps / wave | cluster steps / wave | max submission ms |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | silesia | 12 | 2 | 8 | 12 | 211.9 | 8568.4 | 24.7 | 16.5 | 211.9 | 15.2 | 51.96 | 766.5 | 767.5 | 29.5 | 220.0 | 45.7 |
| 10 | web | 145 | 19 | 8 | 10 | 38.8 | 1762.5 | 22.0 | 3.6 | 38.8 | 2.3 | 5.08 | 27.1 | 28.1 | 1.5 | 7.9 | 44.0 |
| 10 | match-v4 | 500 | 63 | 8 | 0 | 88.6 | 2665.0 | 33.2 | 4.4 | 88.6 | 4.7 | 7.23 | 18.1 | 19.1 | 1.0 | 5.0 | 17.8 |
| 10 | match-v5 | 240 | 31 | 8 | 1 | 154.5 | 3952.7 | 39.1 | 7.6 | 154.5 | 3.0 | 8.68 | 31.0 | 32.0 | 1.1 | 5.1 | 18.5 |
| 10 | json-batch | 546 | 69 | 8 | 0 | 196.0 | 5294.5 | 37.0 | 9.7 | 196.1 | 5.8 | 12.80 | 23.0 | 24.0 | 1.0 | 5.0 | 18.1 |
| 11 | silesia | 12 | 2 | 8 | 12 | 211.9 | 15816.5 | 13.4 | 16.5 | 211.9 | 11.5 | 51.11 | 926.5 | 927.5 | 29.5 | 219.5 | 42.6 |
| 11 | web | 145 | 19 | 8 | 10 | 38.8 | 3262.5 | 11.9 | 1.9 | 38.8 | 1.7 | 5.02 | 32.3 | 33.3 | 1.5 | 8.1 | 85.1 |
| 11 | match-v4 | 500 | 63 | 8 | 0 | 88.6 | 5808.7 | 15.3 | 4.5 | 88.6 | 4.4 | 6.96 | 21.0 | 22.0 | 1.0 | 5.0 | 24.9 |
| 11 | match-v5 | 240 | 31 | 8 | 1 | 154.5 | 10673.7 | 14.5 | 7.9 | 154.5 | 2.9 | 8.19 | 37.5 | 38.5 | 1.1 | 5.1 | 25.4 |
| 11 | json-batch | 546 | 69 | 8 | 0 | 196.0 | 13212.0 | 14.8 | 9.6 | 196.1 | 5.5 | 12.17 | 27.3 | 28.3 | 1.0 | 5.0 | 25.6 |

### Workload sizing (device memory per stream)

| quality | corpus | streams | packed KiB mean | p95 | max | device MiB/stream mean | p95 | max | fixed MiB: context (staging) | Compressor ctor | streams in 4 GiB (p95) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 173.0 | 249.8 | 322.8 | 21.3 | 30.8 | 39.8 | 384.0 | 5.0 | 120 |
| 10 | match-v5 | 240 | 628.5 | 883.0 | 1025.3 | 79.6 | 111.8 | 129.8 | 384.0 | 5.0 | 33 |
| 10 | json-batch | 546 | 350.6 | 744.2 | 796.7 | 39.6 | 84.0 | 89.9 | 384.0 | 5.0 | 44 |
| 11 | match-v4 | 500 | 173.0 | 249.8 | 322.8 | 23.0 | 33.3 | 43.0 | 384.0 | 5.0 | 111 |
| 11 | match-v5 | 240 | 628.5 | 883.0 | 1025.3 | 95.6 | 134.4 | 156.0 | 384.0 | 5.0 | 27 |
| 11 | json-batch | 546 | 350.6 | 744.2 | 796.7 | 43.0 | 91.2 | 97.6 | 384.0 | 5.0 | 40 |

Device MiB/stream = peak memory_in_use during the stream's compress() minus the in-use bytes right after the Compressor constructor (the buffers compress() sizes for that input; they persist and only grow, hence the ascending-size order; streams below the 32 KiB warm-up input report the warm-up's size). Fixed = context staging ring (2 x 3 slots) + buffers the Compressor constructor allocates (tables etc.); bench-only Tier-2 tables (0.0 MiB) excluded. Streams in 4 GiB = floor((4096 MiB - fixed) / p95 MiB/stream).

Batch mode (--batch 8): per corpus chunk the peak in-use during reserve + warm-up + compress_batch minus the in-use bytes after the Compressor constructor = the W wave slots (and wave-shared scratch) sized for the chunk's largest stream; divided by W (Compressor::reserve) and ATTRIBUTED to each stream by bytes (x stream bytes / largest stream bytes), so the max column is the real per-slot footprint and smaller streams get a linear share.

### Per-stream throughput and latency (lgwin 22)

| quality | corpus | streams | mean KiB | CPU 1T MB/s | 1T streams/s | 1T ms/stream | CPU 8T MB/s | 8T streams/s | 8T ms/stream | CPU 16T MB/s | 16T streams/s | 16T ms/stream | GPU MB/s | GPU streams/s | GPU ms/stream | GPU vs 8T | GPU vs 16T |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | silesia | 12 | 17247.6 | 2.39 | 0.14 | 7396.1 | 7.03 | 0.40 | 8075.9 | 7.01 | 0.40 | 8632.0 | 24.7 | 1.40 | 714.0 | 3.52x | 3.53x |
| 10 | web | 145 | 261.3 | 4.29 | 16.0 | 62.3 | 27.0 | 100.9 | 65.1 | 24.4 | 91.1 | 86.0 | 22.0 | 82.3 | 12.2 | 0.81x | 0.90x |
| 10 | match-v4 | 500 | 173.0 | 4.05 | 22.9 | 43.7 | 32.1 | 181.2 | 44.1 | 45.0 | 254.3 | 62.8 | 33.2 | 187.6 | 5.33 | 1.04x | 0.74x |
| 10 | match-v5 | 240 | 628.5 | 4.73 | 7.35 | 136.0 | 37.3 | 58.0 | 137.7 | 51.7 | 80.3 | 196.8 | 39.1 | 60.7 | 16.5 | 1.05x | 0.76x |
| 10 | json-batch | 546 | 350.6 | 4.42 | 12.3 | 81.2 | 34.4 | 95.9 | 83.2 | 46.7 | 130.1 | 122.4 | 37.0 | 103.1 | 9.70 | 1.08x | 0.79x |
| 11 | silesia | 12 | 17247.6 | 1.06 | 0.06 | 16689.2 | 3.42 | 0.19 | 17634.4 | 3.28 | 0.19 | 19287.0 | 13.4 | 0.76 | 1318.0 | 3.92x | 4.09x |
| 11 | web | 145 | 261.3 | 1.52 | 5.68 | 176.2 | 11.6 | 43.3 | 184.5 | 10.0 | 37.4 | 258.7 | 11.9 | 44.4 | 22.5 | 1.03x | 1.19x |
| 11 | match-v4 | 500 | 173.0 | 1.41 | 7.94 | 126.0 | 11.0 | 62.2 | 128.4 | 14.5 | 81.7 | 195.3 | 15.3 | 86.1 | 11.6 | 1.38x | 1.05x |
| 11 | match-v5 | 240 | 628.5 | 1.24 | 1.93 | 518.3 | 9.70 | 15.1 | 528.6 | 12.5 | 19.5 | 817.3 | 14.5 | 22.5 | 44.5 | 1.49x | 1.15x |
| 11 | json-batch | 546 | 350.6 | 1.30 | 3.61 | 276.7 | 9.95 | 27.7 | 288.0 | 13.1 | 36.5 | 436.4 | 14.8 | 41.3 | 24.2 | 1.49x | 1.13x |

CPU NT: streams compressed in parallel by N std::threads (wall clock); ms/stream = mean single-stream latency inside the threads. GPU: one compress() call per stream, sequential.

### Summary (lgwin 22)

| quality | corpus | libbrotli mode | bytes | % of libbrotli | CPU 1T MB/s | CPU 8T MB/s | CPU 16T MB/s | GPU MB/s | GPU vs 1T | GPU vs 8T | GPU vs 16T |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | silesia | generic | 211938580 | 100.48 | 2.39 | 7.03 | 7.01 | 24.7 | 10.4x | 3.52x | 3.53x |
| 10 | web | generic | 38799023 | 99.79 | 4.29 | 27.0 | 24.4 | 22.0 | 5.13x | 0.81x | 0.90x |
| 10 | match-v4 | text | 88583239 | 97.58 | 4.05 | 32.1 | 45.0 | 33.2 | 8.21x | 1.04x | 0.74x |
| 10 | match-v5 | text | 154472351 | 99.07 | 4.73 | 37.3 | 51.7 | 39.1 | 8.26x | 1.05x | 0.76x |
| 10 | json-batch | text | 196049171 | 98.41 | 4.42 | 34.4 | 46.7 | 37.0 | 8.37x | 1.08x | 0.79x |
| 11 | silesia | generic | 211938580 | 101.55 | 1.06 | 3.42 | 3.28 | 13.4 | 12.7x | 3.92x | 4.09x |
| 11 | web | generic | 38799023 | 100.77 | 1.52 | 11.6 | 10.0 | 11.9 | 7.83x | 1.03x | 1.19x |
| 11 | match-v4 | text | 88583239 | 100.63 | 1.41 | 11.0 | 14.5 | 15.3 | 10.8x | 1.38x | 1.05x |
| 11 | match-v5 | text | 154472351 | 101.26 | 1.24 | 9.70 | 12.5 | 14.5 | 11.7x | 1.49x | 1.15x |
| 11 | json-batch | text | 196049171 | 100.95 | 1.30 | 9.95 | 13.1 | 14.8 | 11.4x | 1.49x | 1.13x |

GPU vs 1T / NT = GPU MB/s / libbrotli MB/s (end-to-end wall clock, untimed pass).

### Summary: compressed KiB per match.json.br pair (KiB = 1024 bytes)

| quality | corpus | pairs | packed KiB/pair | libbrotli KiB/pair mean | p50 | p90 | vbrotli GPU KiB/pair mean | p50 | p90 | GPU - libbrotli KiB/pair | % of libbrotli |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | match-v4 | 500 | 173.0 | 14.48 | 14.65 | 19.11 | 14.13 | 14.26 | 18.67 | -0.35 | 97.58 |
| 10 | match-v5 | 240 | 628.5 | 35.66 | 35.72 | 44.96 | 35.33 | 35.51 | 44.69 | -0.33 | 99.07 |
| 10 | json-batch | 546 | 350.6 | 23.26 | 18.36 | 38.08 | 22.89 | 17.91 | 37.84 | -0.37 | 98.41 |
| 11 | match-v4 | 500 | 173.0 | 13.50 | 13.62 | 17.71 | 13.59 | 13.68 | 17.88 | +0.09 | 100.63 |
| 11 | match-v5 | 240 | 628.5 | 32.91 | 33.17 | 41.41 | 33.32 | 33.37 | 41.79 | +0.41 | 101.26 |
| 11 | json-batch | 546 | 350.6 | 21.56 | 17.13 | 35.12 | 21.76 | 17.14 | 35.54 | +0.21 | 100.95 |

PASSED: 0 verification failure(s)
