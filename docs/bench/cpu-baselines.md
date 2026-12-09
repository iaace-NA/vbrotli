# libbrotli CPU baselines: json-batch side by side

json-batch = 546 production-shaped streams (packed match + timeline JSON, 150-800 KiB, 196.0 MB total), libbrotli 1.2.1, lgwin 22, text mode. Details: `cpu-9800x3d/README.md` and `cpu-9950x3d/README.md`. MB/s = 10^6 uncompressed bytes/s.

## Compression MB/s (default malloc; q9 tuned in parentheses)

| q | 9800X3D 1T | 9800X3D 8T | 9800X3D 16T | 9950X3D 1T | 9950X3D 8T | 9950X3D 16T | 9950X3D 32T |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9 | 56.2 (90) | 418.5 (732) | 596.9 (887) | 58.2 (96) | 259.3 (736) | 350.7 (1406) | 272.5 (1581) |
| 10 | 4.7 | 36.8 | 49.9 | 5.0 | 36.8 | 71.5 | 95.0 |
| 11 | 1.4 | 11.1 | 14.1 | 1.5 | 11.0 | 21.2 | 25.7 |

## Decompression MB/s (default malloc)

| q | 9800X3D 1T | 9800X3D 8T | 9800X3D 16T | 9950X3D 1T | 9950X3D 8T | 9950X3D 16T | 9950X3D 32T |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9 | 1634 | 13567 | 15309 | 1686 | 14055 | 26191 | 31262 |
| 10 | 1577 | 12972 | 19379 | 1699 | 12972 | 25160 | 35621 |
| 11 | 1670 | 13542 | 20547 | 1791 | 13772 | 25696 | 31256 |

## Compressed size (identical on both machines)

| q | KiB per pair (json-batch) |
|---|---:|
| 9 | 28.05 |
| 10 | 23.26 |
| 11 | 21.56 |
