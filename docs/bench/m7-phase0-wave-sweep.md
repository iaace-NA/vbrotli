# wave_probe (M7 Phase 0)

- device: AMD Radeon RX 9060 XT (RADV GFX1200); validation off; budget 4096 MiB
- json-batch: 546 streams (match-v4 sample 500, match-v5 sample 240, packed size 150..800 KiB), 196.0 MB, mean 350.6 KiB, min 150.0, p50 224.1, p95 744.2, max 796.7 KiB (loaded in 0.2 s)

### Device memory per stream (Compressor::memory_report), quality 10

#### p50: v4/match_v4_044, n = 229452 bytes (224.1 KiB), quality 10

| buffer | bytes after ctor | bytes after compress() | per input byte |
|---|---:|---:|---:|
| Compressor.lk_a | 0 | 918016 | 4.00 |
| Compressor.lv_a | 0 | 918016 | 4.00 |
| Compressor.lk_b | 0 | 918016 | 4.00 |
| Compressor.lv_b | 0 | 918016 | 4.00 |
| Compressor.lscr | 0 | 59392 | 0.26 |
| Compressor.input | 0 | 229632 | 1.00 |
| Compressor.cands | 0 | 14685184 | 64.00 |
| Compressor.ccounts | 0 | 229632 | 1.00 |
| Compressor.dcands | 0 | 1835776 | 8.00 |
| Compressor.tokens | 0 | 1835776 | 8.00 |
| Compressor.lits | 0 | 229632 | 1.00 |
| Compressor.ce_out | 0 | 2753792 | 12.00 |
| Compressor.ce_scratch | 0 | 2753792 | 12.00 |
| Compressor.entries | 0 | 1048576 | 4.57 |
| Compressor.bp_scratch | 0 | 512 | 0.00 |
| Compressor.csym | 0 | 229632 | 1.00 |
| Compressor.ctok | 0 | 459008 | 2.00 |
| Compressor.dscan | 0 | 459008 | 2.00 |
| Compressor.dsym | 0 | 229632 | 1.00 |
| Compressor.dctx | 0 | 114944 | 0.50 |
| Compressor.lsym | 0 | 459008 | 2.00 |
| Compressor.lpp | 0 | 459008 | 2.00 |
| Compressor.mode_hist | 262144 | 262144 | 1.14 |
| Compressor.dcost | 256 | 256 | 0.00 |
| Compressor.ainfo | 64 | 64 | 0.00 |
| Compressor.ctx_lut | 2048 | 2048 | 0.01 |
| Compressor.blen_tab | 208 | 208 | 0.00 |
| Compressor.chist | 0 | 262144 | 1.14 |
| Compressor.ctot | 65536 | 65536 | 0.29 |
| Compressor.desc | 0 | 4608 | 0.02 |
| Compressor.counts | 1521104 | 1521104 | 6.63 |
| Compressor.depths | 380276 | 380276 | 1.66 |
| Compressor.codes | 760552 | 760552 | 3.31 |
| Compressor.hres | 18624 | 18624 | 0.08 |
| Compressor.hjobs | 12416 | 12416 | 0.05 |
| Compressor.tsjobs | 18624 | 18624 | 0.08 |
| Compressor.bufs | 240 | 240 | 0.00 |
| Compressor.qcounts | 0 | 256 | 0.00 |
| Compressor.metas | 0 | 768 | 0.00 |
| Compressor.states | 0 | 256 | 0.00 |
| Compressor.status | 0 | 256 | 0.00 |
| Compressor.info | 0 | 256 | 0.00 |
| Compressor.runs | 0 | 256 | 0.00 |
| Compressor.tsres | 12416 | 12416 | 0.05 |
| Compressor.bits | 0 | 229888 | 1.00 |
| Compressor.out | 0 | 229632 | 1.00 |
| Compressor.result | 16 | 16 | 0.00 |
| MatchFinder.keys_a | 0 | 917808 | 4.00 |
| MatchFinder.vals_a | 0 | 917808 | 4.00 |
| MatchFinder.keys_b | 0 | 917808 | 4.00 |
| MatchFinder.vals_b | 0 | 917808 | 4.00 |
| MatchFinder.sort_scratch | 0 | 59392 | 0.26 |
| DictMatcher.dict | 122784 | 122784 | 0.54 |
| DictMatcher.meta | 11408 | 11408 | 0.05 |
| DictMatcher.slots | 4194304 | 4194304 | 18.28 |
| DictMatcher.terms | 919144 | 919144 | 4.01 |
| BlockSplitter.log2_table | 16384 | 16384 | 0.07 |
| BlockSplitter.desc | 232 | 232 | 0.00 |
| BlockSplitter.state | 104 | 104 | 0.00 |
| BlockSplitter.hist | 0 | 89088 | 0.39 |
| BlockSplitter.cost | 0 | 696 | 0.00 |
| BlockSplitter.dirty | 0 | 348 | 0.00 |
| BlockSplitter.pdelta | 0 | 696 | 0.00 |
| BlockSplitter.pcombo | 0 | 696 | 0.00 |
| BlockSplitter.blist0 | 0 | 348 | 0.00 |
| BlockSplitter.blist1 | 0 | 348 | 0.00 |
| BlockSplitter.merges | 0 | 356 | 0.00 |
| BlockSplitter.parent | 0 | 348 | 0.00 |
| BlockSplitter.label | 0 | 348 | 0.00 |
| BlockSplitter.clist0 | 0 | 604 | 0.00 |
| BlockSplitter.clist1 | 0 | 604 | 0.00 |
| BlockSplitter.cmat | 0 | 65536 | 0.29 |
| BlockSplitter.alive | 0 | 604 | 0.00 |
| BlockSplitter.rbest | 0 | 604 | 0.00 |
| BlockSplitter.rbestd | 0 | 1208 | 0.01 |
| BlockSplitter.gstate | 0 | 32 | 0.00 |
| BlockSplitter.firstkey | 0 | 348 | 0.00 |
| BlockSplitter.typeof | 0 | 348 | 0.00 |
| BlockSplitter.runlabel | 0 | 348 | 0.00 |
| BlockSplitter.outblocks | 0 | 696 | 0.00 |
| BlockSplitter.outtypes | 0 | 348 | 0.00 |
| BlockSplitter.outhist | 0 | 720896 | 3.14 |
| Q9Parser.best_score | 0 | 917808 | 4.00 |
| Q9Parser.best_len | 0 | 917808 | 4.00 |
| Q9Parser.best_key | 0 | 917808 | 4.00 |
| Q9Parser.take | 0 | 229453 | 1.00 |
| Q9Parser.reached | 0 | 229453 | 1.00 |
| Q9Parser.jump_a | 0 | 917812 | 4.00 |
| Q9Parser.jump_b | 0 | 917812 | 4.00 |
| Q9Parser.exit | 0 | 917812 | 4.00 |
| Q9Parser.nodes | 0 | 917812 | 4.00 |
| Q9Parser.rn | 0 | 229453 | 1.00 |
| Q9Parser.slot_pos | 0 | 229460 | 1.00 |
| Q9Parser.slot_len | 0 | 229460 | 1.00 |
| Q9Parser.slot_key | 0 | 229460 | 1.00 |
| Q9Parser.slot_li | 0 | 229460 | 1.00 |
| Q9Parser.cnt | 0 | 229464 | 1.00 |
| Q9Parser.scan_status | 0 | 464 | 0.00 |
| ZopfliParser.main | 0 | 1835616 | 8.00 |
| ZopfliParser.warm | 0 | 115712 | 0.50 |
| ZopfliParser.join | 0 | 1808 | 0.01 |
| ZopfliParser.fin | 0 | 1835624 | 8.00 |
| ZopfliParser.mark | 0 | 917812 | 4.00 |
| ZopfliParser.litf | 0 | 917812 | 4.00 |
| ZopfliParser.tokpos | 0 | 458940 | 2.00 |
| ZopfliParser.hist | 0 | 462848 | 2.02 |
| ZopfliParser.costs | 0 | 462848 | 2.02 |
| ZopfliParser.scan_status | 0 | 464 | 0.00 |
| CmdEncoder.scan_status | 0 | 240 | 0.00 |
| GpuScan(m5).status | 0 | 240 | 0.00 |
| **sum (memory_report)** | | 60678039 (57.87 MiB) | 264.4 |

context in-use: before ctor 384.00 MiB (staging ring), ctor +7.93 MiB, compress() +49.93 MiB (memory_report sum 57.87 MiB = ctor + per-stream: consistent)

#### p95: v5/match_v5_219, n = 762012 bytes (744.2 KiB), quality 10

| buffer | bytes after ctor | bytes after compress() | per input byte |
|---|---:|---:|---:|
| Compressor.lk_a | 0 | 3048192 | 4.00 |
| Compressor.lv_a | 0 | 3048192 | 4.00 |
| Compressor.lk_b | 0 | 3048192 | 4.00 |
| Compressor.lv_b | 0 | 3048192 | 4.00 |
| Compressor.lscr | 0 | 192512 | 0.25 |
| Compressor.input | 0 | 762112 | 1.00 |
| Compressor.cands | 0 | 48769024 | 64.00 |
| Compressor.ccounts | 0 | 762112 | 1.00 |
| Compressor.dcands | 0 | 6096128 | 8.00 |
| Compressor.tokens | 0 | 6096640 | 8.00 |
| Compressor.lits | 0 | 762112 | 1.00 |
| Compressor.ce_out | 0 | 9144832 | 12.00 |
| Compressor.ce_scratch | 0 | 9144832 | 12.00 |
| Compressor.entries | 0 | 1048576 | 1.38 |
| Compressor.bp_scratch | 0 | 512 | 0.00 |
| Compressor.csym | 0 | 762112 | 1.00 |
| Compressor.ctok | 0 | 1524224 | 2.00 |
| Compressor.dscan | 0 | 1524224 | 2.00 |
| Compressor.dsym | 0 | 762112 | 1.00 |
| Compressor.dctx | 0 | 381184 | 0.50 |
| Compressor.lsym | 0 | 1524224 | 2.00 |
| Compressor.lpp | 0 | 1524224 | 2.00 |
| Compressor.mode_hist | 262144 | 262144 | 0.34 |
| Compressor.dcost | 256 | 256 | 0.00 |
| Compressor.ainfo | 64 | 64 | 0.00 |
| Compressor.ctx_lut | 2048 | 2048 | 0.00 |
| Compressor.blen_tab | 208 | 208 | 0.00 |
| Compressor.chist | 0 | 262144 | 0.34 |
| Compressor.ctot | 65536 | 65536 | 0.09 |
| Compressor.desc | 0 | 4608 | 0.01 |
| Compressor.counts | 1521104 | 1521104 | 2.00 |
| Compressor.depths | 380276 | 380276 | 0.50 |
| Compressor.codes | 760552 | 760552 | 1.00 |
| Compressor.hres | 18624 | 18624 | 0.02 |
| Compressor.hjobs | 12416 | 12416 | 0.02 |
| Compressor.tsjobs | 18624 | 18624 | 0.02 |
| Compressor.bufs | 240 | 240 | 0.00 |
| Compressor.qcounts | 0 | 256 | 0.00 |
| Compressor.metas | 0 | 768 | 0.00 |
| Compressor.states | 0 | 256 | 0.00 |
| Compressor.status | 0 | 256 | 0.00 |
| Compressor.info | 0 | 256 | 0.00 |
| Compressor.runs | 0 | 256 | 0.00 |
| Compressor.tsres | 12416 | 12416 | 0.02 |
| Compressor.bits | 0 | 762368 | 1.00 |
| Compressor.out | 0 | 762368 | 1.00 |
| Compressor.result | 16 | 16 | 0.00 |
| MatchFinder.keys_a | 0 | 3048048 | 4.00 |
| MatchFinder.vals_a | 0 | 3048048 | 4.00 |
| MatchFinder.keys_b | 0 | 3048048 | 4.00 |
| MatchFinder.vals_b | 0 | 3048048 | 4.00 |
| MatchFinder.sort_scratch | 0 | 192512 | 0.25 |
| DictMatcher.dict | 122784 | 122784 | 0.16 |
| DictMatcher.meta | 11408 | 11408 | 0.01 |
| DictMatcher.slots | 4194304 | 4194304 | 5.50 |
| DictMatcher.terms | 919144 | 919144 | 1.21 |
| BlockSplitter.log2_table | 16384 | 16384 | 0.02 |
| BlockSplitter.desc | 232 | 232 | 0.00 |
| BlockSplitter.state | 104 | 104 | 0.00 |
| BlockSplitter.hist | 0 | 101376 | 0.13 |
| BlockSplitter.cost | 0 | 792 | 0.00 |
| BlockSplitter.dirty | 0 | 396 | 0.00 |
| BlockSplitter.pdelta | 0 | 792 | 0.00 |
| BlockSplitter.pcombo | 0 | 792 | 0.00 |
| BlockSplitter.blist0 | 0 | 396 | 0.00 |
| BlockSplitter.blist1 | 0 | 396 | 0.00 |
| BlockSplitter.merges | 0 | 404 | 0.00 |
| BlockSplitter.parent | 0 | 396 | 0.00 |
| BlockSplitter.label | 0 | 396 | 0.00 |
| BlockSplitter.clist0 | 0 | 652 | 0.00 |
| BlockSplitter.clist1 | 0 | 652 | 0.00 |
| BlockSplitter.cmat | 0 | 78408 | 0.10 |
| BlockSplitter.alive | 0 | 652 | 0.00 |
| BlockSplitter.rbest | 0 | 652 | 0.00 |
| BlockSplitter.rbestd | 0 | 1304 | 0.00 |
| BlockSplitter.gstate | 0 | 32 | 0.00 |
| BlockSplitter.firstkey | 0 | 396 | 0.00 |
| BlockSplitter.typeof | 0 | 396 | 0.00 |
| BlockSplitter.runlabel | 0 | 396 | 0.00 |
| BlockSplitter.outblocks | 0 | 792 | 0.00 |
| BlockSplitter.outtypes | 0 | 396 | 0.00 |
| BlockSplitter.outhist | 0 | 720896 | 0.95 |
| Q9Parser.best_score | 0 | 3048048 | 4.00 |
| Q9Parser.best_len | 0 | 3048048 | 4.00 |
| Q9Parser.best_key | 0 | 3048048 | 4.00 |
| Q9Parser.take | 0 | 762013 | 1.00 |
| Q9Parser.reached | 0 | 762013 | 1.00 |
| Q9Parser.jump_a | 0 | 3048052 | 4.00 |
| Q9Parser.jump_b | 0 | 3048052 | 4.00 |
| Q9Parser.exit | 0 | 3048052 | 4.00 |
| Q9Parser.nodes | 0 | 3048052 | 4.00 |
| Q9Parser.rn | 0 | 762013 | 1.00 |
| Q9Parser.slot_pos | 0 | 762020 | 1.00 |
| Q9Parser.slot_len | 0 | 762020 | 1.00 |
| Q9Parser.slot_key | 0 | 762020 | 1.00 |
| Q9Parser.slot_li | 0 | 762020 | 1.00 |
| Q9Parser.cnt | 0 | 762024 | 1.00 |
| Q9Parser.scan_status | 0 | 1504 | 0.00 |
| ZopfliParser.main | 0 | 6096096 | 8.00 |
| ZopfliParser.warm | 0 | 381952 | 0.50 |
| ZopfliParser.join | 0 | 5968 | 0.01 |
| ZopfliParser.fin | 0 | 6096104 | 8.00 |
| ZopfliParser.mark | 0 | 3048052 | 4.00 |
| ZopfliParser.litf | 0 | 3048052 | 4.00 |
| ZopfliParser.tokpos | 0 | 1524124 | 2.00 |
| ZopfliParser.hist | 0 | 1527808 | 2.00 |
| ZopfliParser.costs | 0 | 1527808 | 2.00 |
| ZopfliParser.scan_status | 0 | 1504 | 0.00 |
| CmdEncoder.scan_status | 0 | 760 | 0.00 |
| GpuScan(m5).status | 0 | 760 | 0.00 |
| **sum (memory_report)** | | 177076335 (168.87 MiB) | 232.4 |

context in-use: before ctor 384.00 MiB (staging ring), ctor +7.93 MiB, compress() +160.94 MiB (memory_report sum 168.87 MiB = ctor + per-stream: consistent)

#### max: v5/match_v5_188, n = 815836 bytes (796.7 KiB), quality 10

| buffer | bytes after ctor | bytes after compress() | per input byte |
|---|---:|---:|---:|
| Compressor.lk_a | 0 | 3263488 | 4.00 |
| Compressor.lv_a | 0 | 3263488 | 4.00 |
| Compressor.lk_b | 0 | 3263488 | 4.00 |
| Compressor.lv_b | 0 | 3263488 | 4.00 |
| Compressor.lscr | 0 | 205824 | 0.25 |
| Compressor.input | 0 | 816128 | 1.00 |
| Compressor.cands | 0 | 52213760 | 64.00 |
| Compressor.ccounts | 0 | 815872 | 1.00 |
| Compressor.dcands | 0 | 6526720 | 8.00 |
| Compressor.tokens | 0 | 6527232 | 8.00 |
| Compressor.lits | 0 | 815872 | 1.00 |
| Compressor.ce_out | 0 | 9790720 | 12.00 |
| Compressor.ce_scratch | 0 | 9790720 | 12.00 |
| Compressor.entries | 0 | 1048576 | 1.29 |
| Compressor.bp_scratch | 0 | 512 | 0.00 |
| Compressor.csym | 0 | 816128 | 1.00 |
| Compressor.ctok | 0 | 1632000 | 2.00 |
| Compressor.dscan | 0 | 1632000 | 2.00 |
| Compressor.dsym | 0 | 816128 | 1.00 |
| Compressor.dctx | 0 | 408064 | 0.50 |
| Compressor.lsym | 0 | 1631744 | 2.00 |
| Compressor.lpp | 0 | 1631744 | 2.00 |
| Compressor.mode_hist | 262144 | 262144 | 0.32 |
| Compressor.dcost | 256 | 256 | 0.00 |
| Compressor.ainfo | 64 | 64 | 0.00 |
| Compressor.ctx_lut | 2048 | 2048 | 0.00 |
| Compressor.blen_tab | 208 | 208 | 0.00 |
| Compressor.chist | 0 | 196608 | 0.24 |
| Compressor.ctot | 65536 | 65536 | 0.08 |
| Compressor.desc | 0 | 4608 | 0.01 |
| Compressor.counts | 1521104 | 1521104 | 1.86 |
| Compressor.depths | 380276 | 380276 | 0.47 |
| Compressor.codes | 760552 | 760552 | 0.93 |
| Compressor.hres | 18624 | 18624 | 0.02 |
| Compressor.hjobs | 12416 | 12416 | 0.02 |
| Compressor.tsjobs | 18624 | 18624 | 0.02 |
| Compressor.bufs | 240 | 240 | 0.00 |
| Compressor.qcounts | 0 | 256 | 0.00 |
| Compressor.metas | 0 | 768 | 0.00 |
| Compressor.states | 0 | 256 | 0.00 |
| Compressor.status | 0 | 256 | 0.00 |
| Compressor.info | 0 | 256 | 0.00 |
| Compressor.runs | 0 | 256 | 0.00 |
| Compressor.tsres | 12416 | 12416 | 0.02 |
| Compressor.bits | 0 | 816128 | 1.00 |
| Compressor.out | 0 | 816128 | 1.00 |
| Compressor.result | 16 | 16 | 0.00 |
| MatchFinder.keys_a | 0 | 3263344 | 4.00 |
| MatchFinder.vals_a | 0 | 3263344 | 4.00 |
| MatchFinder.keys_b | 0 | 3263344 | 4.00 |
| MatchFinder.vals_b | 0 | 3263344 | 4.00 |
| MatchFinder.sort_scratch | 0 | 205824 | 0.25 |
| DictMatcher.dict | 122784 | 122784 | 0.15 |
| DictMatcher.meta | 11408 | 11408 | 0.01 |
| DictMatcher.slots | 4194304 | 4194304 | 5.14 |
| DictMatcher.terms | 919144 | 919144 | 1.13 |
| BlockSplitter.log2_table | 16384 | 16384 | 0.02 |
| BlockSplitter.desc | 232 | 232 | 0.00 |
| BlockSplitter.state | 104 | 104 | 0.00 |
| BlockSplitter.hist | 0 | 78848 | 0.10 |
| BlockSplitter.cost | 0 | 608 | 0.00 |
| BlockSplitter.dirty | 0 | 304 | 0.00 |
| BlockSplitter.pdelta | 0 | 608 | 0.00 |
| BlockSplitter.pcombo | 0 | 608 | 0.00 |
| BlockSplitter.blist0 | 0 | 304 | 0.00 |
| BlockSplitter.blist1 | 0 | 304 | 0.00 |
| BlockSplitter.merges | 0 | 312 | 0.00 |
| BlockSplitter.parent | 0 | 304 | 0.00 |
| BlockSplitter.label | 0 | 304 | 0.00 |
| BlockSplitter.clist0 | 0 | 560 | 0.00 |
| BlockSplitter.clist1 | 0 | 560 | 0.00 |
| BlockSplitter.cmat | 0 | 65536 | 0.08 |
| BlockSplitter.alive | 0 | 560 | 0.00 |
| BlockSplitter.rbest | 0 | 560 | 0.00 |
| BlockSplitter.rbestd | 0 | 1120 | 0.00 |
| BlockSplitter.gstate | 0 | 32 | 0.00 |
| BlockSplitter.firstkey | 0 | 304 | 0.00 |
| BlockSplitter.typeof | 0 | 304 | 0.00 |
| BlockSplitter.runlabel | 0 | 304 | 0.00 |
| BlockSplitter.outblocks | 0 | 608 | 0.00 |
| BlockSplitter.outtypes | 0 | 304 | 0.00 |
| BlockSplitter.outhist | 0 | 720896 | 0.88 |
| Q9Parser.best_score | 0 | 3263344 | 4.00 |
| Q9Parser.best_len | 0 | 3263344 | 4.00 |
| Q9Parser.best_key | 0 | 3263344 | 4.00 |
| Q9Parser.take | 0 | 815837 | 1.00 |
| Q9Parser.reached | 0 | 815837 | 1.00 |
| Q9Parser.jump_a | 0 | 3263348 | 4.00 |
| Q9Parser.jump_b | 0 | 3263348 | 4.00 |
| Q9Parser.exit | 0 | 3263348 | 4.00 |
| Q9Parser.nodes | 0 | 3263348 | 4.00 |
| Q9Parser.rn | 0 | 815837 | 1.00 |
| Q9Parser.slot_pos | 0 | 815844 | 1.00 |
| Q9Parser.slot_len | 0 | 815844 | 1.00 |
| Q9Parser.slot_key | 0 | 815844 | 1.00 |
| Q9Parser.slot_li | 0 | 815844 | 1.00 |
| Q9Parser.cnt | 0 | 815848 | 1.00 |
| Q9Parser.scan_status | 0 | 1608 | 0.00 |
| ZopfliParser.main | 0 | 6526688 | 8.00 |
| ZopfliParser.warm | 0 | 408576 | 0.50 |
| ZopfliParser.join | 0 | 6384 | 0.01 |
| ZopfliParser.fin | 0 | 6526696 | 8.00 |
| ZopfliParser.mark | 0 | 3263348 | 4.00 |
| ZopfliParser.litf | 0 | 3263348 | 4.00 |
| ZopfliParser.tokpos | 0 | 1631776 | 2.00 |
| ZopfliParser.hist | 0 | 1634304 | 2.00 |
| ZopfliParser.costs | 0 | 1634304 | 2.00 |
| ZopfliParser.scan_status | 0 | 1608 | 0.00 |
| CmdEncoder.scan_status | 0 | 808 | 0.00 |
| GpuScan(m5).status | 0 | 808 | 0.00 |
| **sum (memory_report)** | | 188731867 (179.99 MiB) | 231.3 |

context in-use: before ctor 384.00 MiB (staging ring), ctor +7.93 MiB, compress() +172.06 MiB (memory_report sum 179.99 MiB = ctor + per-stream: consistent)

Wmax(q10) = floor((4096 MiB budget - 391.9 MiB fixed [staging 384.0 + ctor 7.9]) / 172.1 MiB per stream [largest stream 796.7 KiB]) = 21

### Device memory per stream (Compressor::memory_report), quality 11

#### p50: v4/match_v4_044, n = 229452 bytes (224.1 KiB), quality 11

| buffer | bytes after ctor | bytes after compress() | per input byte |
|---|---:|---:|---:|
| Compressor.lk_a | 0 | 918016 | 4.00 |
| Compressor.lv_a | 0 | 918016 | 4.00 |
| Compressor.lk_b | 0 | 918016 | 4.00 |
| Compressor.lv_b | 0 | 918016 | 4.00 |
| Compressor.lscr | 0 | 59392 | 0.26 |
| Compressor.input | 0 | 229632 | 1.00 |
| Compressor.cands | 0 | 14685184 | 64.00 |
| Compressor.ccounts | 0 | 229632 | 1.00 |
| Compressor.dcands | 0 | 1835776 | 8.00 |
| Compressor.tokens | 0 | 1835776 | 8.00 |
| Compressor.lits | 0 | 229632 | 1.00 |
| Compressor.ce_out | 0 | 2753792 | 12.00 |
| Compressor.ce_scratch | 0 | 2753792 | 12.00 |
| Compressor.entries | 0 | 1048576 | 4.57 |
| Compressor.bp_scratch | 0 | 512 | 0.00 |
| Compressor.csym | 0 | 229632 | 1.00 |
| Compressor.ctok | 0 | 459008 | 2.00 |
| Compressor.dscan | 0 | 459008 | 2.00 |
| Compressor.dsym | 0 | 229632 | 1.00 |
| Compressor.dctx | 0 | 114944 | 0.50 |
| Compressor.lsym | 0 | 459008 | 2.00 |
| Compressor.lpp | 0 | 459008 | 2.00 |
| Compressor.mode_hist | 262144 | 262144 | 1.14 |
| Compressor.dcost | 256 | 256 | 0.00 |
| Compressor.ainfo | 64 | 64 | 0.00 |
| Compressor.ctx_lut | 2048 | 2048 | 0.01 |
| Compressor.blen_tab | 208 | 208 | 0.00 |
| Compressor.chist | 0 | 262144 | 1.14 |
| Compressor.ctot | 65536 | 65536 | 0.29 |
| Compressor.desc | 0 | 4608 | 0.02 |
| Compressor.counts | 1521104 | 1521104 | 6.63 |
| Compressor.depths | 380276 | 380276 | 1.66 |
| Compressor.codes | 760552 | 760552 | 3.31 |
| Compressor.hres | 18624 | 18624 | 0.08 |
| Compressor.hjobs | 12416 | 12416 | 0.05 |
| Compressor.tsjobs | 18624 | 18624 | 0.08 |
| Compressor.bufs | 240 | 240 | 0.00 |
| Compressor.qcounts | 0 | 256 | 0.00 |
| Compressor.metas | 0 | 768 | 0.00 |
| Compressor.states | 0 | 256 | 0.00 |
| Compressor.status | 0 | 256 | 0.00 |
| Compressor.info | 0 | 256 | 0.00 |
| Compressor.runs | 0 | 256 | 0.00 |
| Compressor.tsres | 12416 | 12416 | 0.05 |
| Compressor.bits | 0 | 229888 | 1.00 |
| Compressor.out | 0 | 229632 | 1.00 |
| Compressor.result | 16 | 16 | 0.00 |
| MatchFinder.keys_a | 0 | 917808 | 4.00 |
| MatchFinder.vals_a | 0 | 917808 | 4.00 |
| MatchFinder.keys_b | 0 | 917808 | 4.00 |
| MatchFinder.vals_b | 0 | 917808 | 4.00 |
| MatchFinder.sort_scratch | 0 | 59392 | 0.26 |
| DictMatcher.dict | 122784 | 122784 | 0.54 |
| DictMatcher.meta | 11408 | 11408 | 0.05 |
| DictMatcher.slots | 4194304 | 4194304 | 18.28 |
| DictMatcher.terms | 919144 | 919144 | 4.01 |
| BlockSplitter.log2_table | 16384 | 16384 | 0.07 |
| BlockSplitter.desc | 232 | 232 | 0.00 |
| BlockSplitter.state | 104 | 104 | 0.00 |
| BlockSplitter.hist | 0 | 96256 | 0.42 |
| BlockSplitter.cost | 0 | 752 | 0.00 |
| BlockSplitter.dirty | 0 | 376 | 0.00 |
| BlockSplitter.pdelta | 0 | 752 | 0.00 |
| BlockSplitter.pcombo | 0 | 752 | 0.00 |
| BlockSplitter.blist0 | 0 | 376 | 0.00 |
| BlockSplitter.blist1 | 0 | 376 | 0.00 |
| BlockSplitter.merges | 0 | 384 | 0.00 |
| BlockSplitter.parent | 0 | 376 | 0.00 |
| BlockSplitter.label | 0 | 376 | 0.00 |
| BlockSplitter.clist0 | 0 | 632 | 0.00 |
| BlockSplitter.clist1 | 0 | 632 | 0.00 |
| BlockSplitter.cmat | 0 | 70688 | 0.31 |
| BlockSplitter.alive | 0 | 632 | 0.00 |
| BlockSplitter.rbest | 0 | 632 | 0.00 |
| BlockSplitter.rbestd | 0 | 1264 | 0.01 |
| BlockSplitter.gstate | 0 | 32 | 0.00 |
| BlockSplitter.firstkey | 0 | 376 | 0.00 |
| BlockSplitter.typeof | 0 | 376 | 0.00 |
| BlockSplitter.runlabel | 0 | 376 | 0.00 |
| BlockSplitter.outblocks | 0 | 752 | 0.00 |
| BlockSplitter.outtypes | 0 | 376 | 0.00 |
| BlockSplitter.outhist | 0 | 720896 | 3.14 |
| Q9Parser.best_score | 0 | 917808 | 4.00 |
| Q9Parser.best_len | 0 | 917808 | 4.00 |
| Q9Parser.best_key | 0 | 917808 | 4.00 |
| Q9Parser.take | 0 | 229453 | 1.00 |
| Q9Parser.reached | 0 | 229453 | 1.00 |
| Q9Parser.jump_a | 0 | 917812 | 4.00 |
| Q9Parser.jump_b | 0 | 917812 | 4.00 |
| Q9Parser.exit | 0 | 917812 | 4.00 |
| Q9Parser.nodes | 0 | 917812 | 4.00 |
| Q9Parser.rn | 0 | 229453 | 1.00 |
| Q9Parser.slot_pos | 0 | 229460 | 1.00 |
| Q9Parser.slot_len | 0 | 229460 | 1.00 |
| Q9Parser.slot_key | 0 | 229460 | 1.00 |
| Q9Parser.slot_li | 0 | 229460 | 1.00 |
| Q9Parser.cnt | 0 | 229464 | 1.00 |
| Q9Parser.scan_status | 0 | 464 | 0.00 |
| ZopfliParser.main | 0 | 1835616 | 8.00 |
| ZopfliParser.warm | 0 | 115712 | 0.50 |
| ZopfliParser.join | 0 | 1808 | 0.01 |
| ZopfliParser.fin | 0 | 1835624 | 8.00 |
| ZopfliParser.mark | 0 | 917812 | 4.00 |
| ZopfliParser.litf | 0 | 917812 | 4.00 |
| ZopfliParser.tokpos | 0 | 458940 | 2.00 |
| ZopfliParser.hist | 0 | 462848 | 2.02 |
| ZopfliParser.costs | 0 | 462848 | 2.02 |
| ZopfliParser.scan_status | 0 | 464 | 0.00 |
| CmdEncoder.scan_status | 0 | 240 | 0.00 |
| GpuScan(m5).status | 0 | 240 | 0.00 |
| **sum (memory_report)** | | 60691031 (57.88 MiB) | 264.5 |

context in-use: before ctor 384.00 MiB (staging ring), ctor +7.93 MiB, compress() +49.95 MiB (memory_report sum 57.88 MiB = ctor + per-stream: consistent)

#### p95: v5/match_v5_219, n = 762012 bytes (744.2 KiB), quality 11

| buffer | bytes after ctor | bytes after compress() | per input byte |
|---|---:|---:|---:|
| Compressor.lk_a | 0 | 3048192 | 4.00 |
| Compressor.lv_a | 0 | 3048192 | 4.00 |
| Compressor.lk_b | 0 | 3048192 | 4.00 |
| Compressor.lv_b | 0 | 3048192 | 4.00 |
| Compressor.lscr | 0 | 192512 | 0.25 |
| Compressor.input | 0 | 762112 | 1.00 |
| Compressor.cands | 0 | 48769024 | 64.00 |
| Compressor.ccounts | 0 | 762112 | 1.00 |
| Compressor.dcands | 0 | 6096128 | 8.00 |
| Compressor.tokens | 0 | 6096640 | 8.00 |
| Compressor.lits | 0 | 762112 | 1.00 |
| Compressor.ce_out | 0 | 9144832 | 12.00 |
| Compressor.ce_scratch | 0 | 9144832 | 12.00 |
| Compressor.entries | 0 | 1048576 | 1.38 |
| Compressor.bp_scratch | 0 | 512 | 0.00 |
| Compressor.csym | 0 | 762112 | 1.00 |
| Compressor.ctok | 0 | 1524224 | 2.00 |
| Compressor.dscan | 0 | 1524224 | 2.00 |
| Compressor.dsym | 0 | 762112 | 1.00 |
| Compressor.dctx | 0 | 381184 | 0.50 |
| Compressor.lsym | 0 | 1524224 | 2.00 |
| Compressor.lpp | 0 | 1524224 | 2.00 |
| Compressor.mode_hist | 262144 | 262144 | 0.34 |
| Compressor.dcost | 256 | 256 | 0.00 |
| Compressor.ainfo | 64 | 64 | 0.00 |
| Compressor.ctx_lut | 2048 | 2048 | 0.00 |
| Compressor.blen_tab | 208 | 208 | 0.00 |
| Compressor.chist | 0 | 262144 | 0.34 |
| Compressor.ctot | 65536 | 65536 | 0.09 |
| Compressor.desc | 0 | 4608 | 0.01 |
| Compressor.counts | 1521104 | 1521104 | 2.00 |
| Compressor.depths | 380276 | 380276 | 0.50 |
| Compressor.codes | 760552 | 760552 | 1.00 |
| Compressor.hres | 18624 | 18624 | 0.02 |
| Compressor.hjobs | 12416 | 12416 | 0.02 |
| Compressor.tsjobs | 18624 | 18624 | 0.02 |
| Compressor.bufs | 240 | 240 | 0.00 |
| Compressor.qcounts | 0 | 256 | 0.00 |
| Compressor.metas | 0 | 768 | 0.00 |
| Compressor.states | 0 | 256 | 0.00 |
| Compressor.status | 0 | 256 | 0.00 |
| Compressor.info | 0 | 256 | 0.00 |
| Compressor.runs | 0 | 256 | 0.00 |
| Compressor.tsres | 12416 | 12416 | 0.02 |
| Compressor.bits | 0 | 762368 | 1.00 |
| Compressor.out | 0 | 762368 | 1.00 |
| Compressor.result | 16 | 16 | 0.00 |
| MatchFinder.keys_a | 0 | 3048048 | 4.00 |
| MatchFinder.vals_a | 0 | 3048048 | 4.00 |
| MatchFinder.keys_b | 0 | 3048048 | 4.00 |
| MatchFinder.vals_b | 0 | 3048048 | 4.00 |
| MatchFinder.sort_scratch | 0 | 192512 | 0.25 |
| DictMatcher.dict | 122784 | 122784 | 0.16 |
| DictMatcher.meta | 11408 | 11408 | 0.01 |
| DictMatcher.slots | 4194304 | 4194304 | 5.50 |
| DictMatcher.terms | 919144 | 919144 | 1.21 |
| BlockSplitter.log2_table | 16384 | 16384 | 0.02 |
| BlockSplitter.desc | 232 | 232 | 0.00 |
| BlockSplitter.state | 104 | 104 | 0.00 |
| BlockSplitter.hist | 0 | 98304 | 0.13 |
| BlockSplitter.cost | 0 | 768 | 0.00 |
| BlockSplitter.dirty | 0 | 384 | 0.00 |
| BlockSplitter.pdelta | 0 | 768 | 0.00 |
| BlockSplitter.pcombo | 0 | 768 | 0.00 |
| BlockSplitter.blist0 | 0 | 384 | 0.00 |
| BlockSplitter.blist1 | 0 | 384 | 0.00 |
| BlockSplitter.merges | 0 | 392 | 0.00 |
| BlockSplitter.parent | 0 | 384 | 0.00 |
| BlockSplitter.label | 0 | 384 | 0.00 |
| BlockSplitter.clist0 | 0 | 640 | 0.00 |
| BlockSplitter.clist1 | 0 | 640 | 0.00 |
| BlockSplitter.cmat | 0 | 73728 | 0.10 |
| BlockSplitter.alive | 0 | 640 | 0.00 |
| BlockSplitter.rbest | 0 | 640 | 0.00 |
| BlockSplitter.rbestd | 0 | 1280 | 0.00 |
| BlockSplitter.gstate | 0 | 32 | 0.00 |
| BlockSplitter.firstkey | 0 | 384 | 0.00 |
| BlockSplitter.typeof | 0 | 384 | 0.00 |
| BlockSplitter.runlabel | 0 | 384 | 0.00 |
| BlockSplitter.outblocks | 0 | 768 | 0.00 |
| BlockSplitter.outtypes | 0 | 384 | 0.00 |
| BlockSplitter.outhist | 0 | 720896 | 0.95 |
| Q9Parser.best_score | 0 | 3048048 | 4.00 |
| Q9Parser.best_len | 0 | 3048048 | 4.00 |
| Q9Parser.best_key | 0 | 3048048 | 4.00 |
| Q9Parser.take | 0 | 762013 | 1.00 |
| Q9Parser.reached | 0 | 762013 | 1.00 |
| Q9Parser.jump_a | 0 | 3048052 | 4.00 |
| Q9Parser.jump_b | 0 | 3048052 | 4.00 |
| Q9Parser.exit | 0 | 3048052 | 4.00 |
| Q9Parser.nodes | 0 | 3048052 | 4.00 |
| Q9Parser.rn | 0 | 762013 | 1.00 |
| Q9Parser.slot_pos | 0 | 762020 | 1.00 |
| Q9Parser.slot_len | 0 | 762020 | 1.00 |
| Q9Parser.slot_key | 0 | 762020 | 1.00 |
| Q9Parser.slot_li | 0 | 762020 | 1.00 |
| Q9Parser.cnt | 0 | 762024 | 1.00 |
| Q9Parser.scan_status | 0 | 1504 | 0.00 |
| ZopfliParser.main | 0 | 6096096 | 8.00 |
| ZopfliParser.warm | 0 | 381952 | 0.50 |
| ZopfliParser.join | 0 | 5968 | 0.01 |
| ZopfliParser.fin | 0 | 6096104 | 8.00 |
| ZopfliParser.mark | 0 | 3048052 | 4.00 |
| ZopfliParser.litf | 0 | 3048052 | 4.00 |
| ZopfliParser.tokpos | 0 | 1524124 | 2.00 |
| ZopfliParser.hist | 0 | 1527808 | 2.00 |
| ZopfliParser.costs | 0 | 1527808 | 2.00 |
| ZopfliParser.scan_status | 0 | 1504 | 0.00 |
| CmdEncoder.scan_status | 0 | 760 | 0.00 |
| GpuScan(m5).status | 0 | 760 | 0.00 |
| **sum (memory_report)** | | 177068295 (168.87 MiB) | 232.4 |

context in-use: before ctor 384.00 MiB (staging ring), ctor +7.93 MiB, compress() +160.93 MiB (memory_report sum 168.87 MiB = ctor + per-stream: consistent)

#### max: v5/match_v5_188, n = 815836 bytes (796.7 KiB), quality 11

| buffer | bytes after ctor | bytes after compress() | per input byte |
|---|---:|---:|---:|
| Compressor.lk_a | 0 | 3263488 | 4.00 |
| Compressor.lv_a | 0 | 3263488 | 4.00 |
| Compressor.lk_b | 0 | 3263488 | 4.00 |
| Compressor.lv_b | 0 | 3263488 | 4.00 |
| Compressor.lscr | 0 | 205824 | 0.25 |
| Compressor.input | 0 | 816128 | 1.00 |
| Compressor.cands | 0 | 52213760 | 64.00 |
| Compressor.ccounts | 0 | 815872 | 1.00 |
| Compressor.dcands | 0 | 6526720 | 8.00 |
| Compressor.tokens | 0 | 6527232 | 8.00 |
| Compressor.lits | 0 | 815872 | 1.00 |
| Compressor.ce_out | 0 | 9790720 | 12.00 |
| Compressor.ce_scratch | 0 | 9790720 | 12.00 |
| Compressor.entries | 0 | 1048576 | 1.29 |
| Compressor.bp_scratch | 0 | 512 | 0.00 |
| Compressor.csym | 0 | 816128 | 1.00 |
| Compressor.ctok | 0 | 1632000 | 2.00 |
| Compressor.dscan | 0 | 1632000 | 2.00 |
| Compressor.dsym | 0 | 816128 | 1.00 |
| Compressor.dctx | 0 | 408064 | 0.50 |
| Compressor.lsym | 0 | 1631744 | 2.00 |
| Compressor.lpp | 0 | 1631744 | 2.00 |
| Compressor.mode_hist | 262144 | 262144 | 0.32 |
| Compressor.dcost | 256 | 256 | 0.00 |
| Compressor.ainfo | 64 | 64 | 0.00 |
| Compressor.ctx_lut | 2048 | 2048 | 0.00 |
| Compressor.blen_tab | 208 | 208 | 0.00 |
| Compressor.chist | 0 | 196608 | 0.24 |
| Compressor.ctot | 65536 | 65536 | 0.08 |
| Compressor.desc | 0 | 4608 | 0.01 |
| Compressor.counts | 1521104 | 1521104 | 1.86 |
| Compressor.depths | 380276 | 380276 | 0.47 |
| Compressor.codes | 760552 | 760552 | 0.93 |
| Compressor.hres | 18624 | 18624 | 0.02 |
| Compressor.hjobs | 12416 | 12416 | 0.02 |
| Compressor.tsjobs | 18624 | 18624 | 0.02 |
| Compressor.bufs | 240 | 240 | 0.00 |
| Compressor.qcounts | 0 | 256 | 0.00 |
| Compressor.metas | 0 | 768 | 0.00 |
| Compressor.states | 0 | 256 | 0.00 |
| Compressor.status | 0 | 256 | 0.00 |
| Compressor.info | 0 | 256 | 0.00 |
| Compressor.runs | 0 | 256 | 0.00 |
| Compressor.tsres | 12416 | 12416 | 0.02 |
| Compressor.bits | 0 | 816128 | 1.00 |
| Compressor.out | 0 | 816128 | 1.00 |
| Compressor.result | 16 | 16 | 0.00 |
| MatchFinder.keys_a | 0 | 3263344 | 4.00 |
| MatchFinder.vals_a | 0 | 3263344 | 4.00 |
| MatchFinder.keys_b | 0 | 3263344 | 4.00 |
| MatchFinder.vals_b | 0 | 3263344 | 4.00 |
| MatchFinder.sort_scratch | 0 | 205824 | 0.25 |
| DictMatcher.dict | 122784 | 122784 | 0.15 |
| DictMatcher.meta | 11408 | 11408 | 0.01 |
| DictMatcher.slots | 4194304 | 4194304 | 5.14 |
| DictMatcher.terms | 919144 | 919144 | 1.13 |
| BlockSplitter.log2_table | 16384 | 16384 | 0.02 |
| BlockSplitter.desc | 232 | 232 | 0.00 |
| BlockSplitter.state | 104 | 104 | 0.00 |
| BlockSplitter.hist | 0 | 81664 | 0.10 |
| BlockSplitter.cost | 0 | 608 | 0.00 |
| BlockSplitter.dirty | 0 | 304 | 0.00 |
| BlockSplitter.pdelta | 0 | 608 | 0.00 |
| BlockSplitter.pcombo | 0 | 608 | 0.00 |
| BlockSplitter.blist0 | 0 | 304 | 0.00 |
| BlockSplitter.blist1 | 0 | 304 | 0.00 |
| BlockSplitter.merges | 0 | 312 | 0.00 |
| BlockSplitter.parent | 0 | 304 | 0.00 |
| BlockSplitter.label | 0 | 304 | 0.00 |
| BlockSplitter.clist0 | 0 | 560 | 0.00 |
| BlockSplitter.clist1 | 0 | 560 | 0.00 |
| BlockSplitter.cmat | 0 | 65536 | 0.08 |
| BlockSplitter.alive | 0 | 560 | 0.00 |
| BlockSplitter.rbest | 0 | 560 | 0.00 |
| BlockSplitter.rbestd | 0 | 1120 | 0.00 |
| BlockSplitter.gstate | 0 | 32 | 0.00 |
| BlockSplitter.firstkey | 0 | 304 | 0.00 |
| BlockSplitter.typeof | 0 | 304 | 0.00 |
| BlockSplitter.runlabel | 0 | 304 | 0.00 |
| BlockSplitter.outblocks | 0 | 608 | 0.00 |
| BlockSplitter.outtypes | 0 | 304 | 0.00 |
| BlockSplitter.outhist | 0 | 720896 | 0.88 |
| Q9Parser.best_score | 0 | 3263344 | 4.00 |
| Q9Parser.best_len | 0 | 3263344 | 4.00 |
| Q9Parser.best_key | 0 | 3263344 | 4.00 |
| Q9Parser.take | 0 | 815837 | 1.00 |
| Q9Parser.reached | 0 | 815837 | 1.00 |
| Q9Parser.jump_a | 0 | 3263348 | 4.00 |
| Q9Parser.jump_b | 0 | 3263348 | 4.00 |
| Q9Parser.exit | 0 | 3263348 | 4.00 |
| Q9Parser.nodes | 0 | 3263348 | 4.00 |
| Q9Parser.rn | 0 | 815837 | 1.00 |
| Q9Parser.slot_pos | 0 | 815844 | 1.00 |
| Q9Parser.slot_len | 0 | 815844 | 1.00 |
| Q9Parser.slot_key | 0 | 815844 | 1.00 |
| Q9Parser.slot_li | 0 | 815844 | 1.00 |
| Q9Parser.cnt | 0 | 815848 | 1.00 |
| Q9Parser.scan_status | 0 | 1608 | 0.00 |
| ZopfliParser.main | 0 | 6526688 | 8.00 |
| ZopfliParser.warm | 0 | 408576 | 0.50 |
| ZopfliParser.join | 0 | 6384 | 0.01 |
| ZopfliParser.fin | 0 | 6526696 | 8.00 |
| ZopfliParser.mark | 0 | 3263348 | 4.00 |
| ZopfliParser.litf | 0 | 3263348 | 4.00 |
| ZopfliParser.tokpos | 0 | 1631776 | 2.00 |
| ZopfliParser.hist | 0 | 1634304 | 2.00 |
| ZopfliParser.costs | 0 | 1634304 | 2.00 |
| ZopfliParser.scan_status | 0 | 1608 | 0.00 |
| CmdEncoder.scan_status | 0 | 808 | 0.00 |
| GpuScan(m5).status | 0 | 808 | 0.00 |
| **sum (memory_report)** | | 188734683 (179.99 MiB) | 231.3 |

context in-use: before ctor 384.00 MiB (staging ring), ctor +7.93 MiB, compress() +172.06 MiB (memory_report sum 179.99 MiB = ctor + per-stream: consistent)

Wmax(q11) = floor((4096 MiB budget - 391.9 MiB fixed [staging 384.0 + ctor 7.9]) / 172.1 MiB per stream [largest stream 796.7 KiB]) = 21

### W-sweep, quality 10: GPU ms per MB of input (10^6 bytes), stage-major waves

| W | streams | waves | MB | index | candidates | **match-find** | **longer-match** | dictionary | **zopfli dp** | **DP total** | finish+merge | total | speedup vs W=1 | calib (unbatched) | wave wall ms | wall ms/MB | max sub ms | submissions | parse == compress() |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 64 | 64 | 22.66 | 0.40 | 11.67 | 12.08 | 13.07 | 0.84 | 42.36 | 42.36 | 0.32 | 68.66 | 1.00x | 0.69 | 24.6 | 69.62 | 15.6 | 430 | 64/64 ok |
| 4 | 64 | 16 | 22.66 | 0.31 | 11.03 | 11.34 | 11.22 | 0.77 | 35.93 | 35.93 | 0.24 | 59.49 | 1.15x | 0.77 | 84.8 | 59.91 | 38.4 | 134 | 64/64 ok |
| 8 | 64 | 8 | 22.66 | 0.30 | 10.98 | 11.27 | 10.90 | 0.77 | 35.93 | 35.93 | 0.23 | 59.11 | 1.16x | 0.78 | 168.4 | 59.47 | 38.3 | 104 | 64/64 ok |
| 16 | 64 | 4 | 22.66 | 0.30 | 10.89 | 11.19 | 10.67 | 0.75 | 35.91 | 35.91 | 0.24 | 58.77 | 1.16x | 0.77 | 334.9 | 59.13 | 38.5 | 104 | 64/64 ok |
| 21 | 84 | 4 | 29.86 | 0.29 | 10.88 | 11.17 | 10.67 | 0.74 | 35.33 | 35.33 | 0.24 | 58.15 | 1.18x | 0.77 | 436.7 | 58.50 | 36.8 | 128 | 84/84 ok |

Per-stage speedup vs W=1 (ms/MB ratio):

| W | match-find | longer-match | dictionary | DP total | finish+merge | total |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |
| 4 | 1.07x | 1.16x | 1.09x | 1.18x | 1.35x | 1.15x |
| 8 | 1.07x | 1.20x | 1.09x | 1.18x | 1.37x | 1.16x |
| 16 | 1.08x | 1.22x | 1.11x | 1.18x | 1.32x | 1.17x |
| 21 | 1.08x | 1.23x | 1.13x | 1.20x | 1.33x | 1.18x |

Reference: vbr::Compressor::compress() --profile over the 136 distinct streams above (47.97 MB), GPU ms/MB per stage (production W=1 path; 'q9 parse' = calibration incl. score):

| stage | ms/MB |
|---|---:|
| index | 0.41 |
| candidates | 11.65 |
| dictionary | 0.83 |
| q9 parse | 0.67 |
| tokfix | 0.03 |
| cmd encode | 0.16 |
| analysis | 0.37 |
| ctx hist | 0.03 |
| histograms | 2.61 |
| huffman | 0.14 |
| header+trees | 0.29 |
| emit cmds | 0.01 |
| emit lits | 0.01 |
| bitpack | 0.04 |
| blockfin | 0.01 |
| layout | 0.01 |
| concat | 0.01 |
| zopfli dp | 42.08 |
| zopfli finish | 0.34 |
| long matches | 12.94 |
| **all stages** | 72.65 |

### W-sweep, quality 11: GPU ms per MB of input (10^6 bytes), stage-major waves

| W | streams | waves | MB | index | candidates | **match-find** | **longer-match** | dictionary | **zopfli dp** (2 passes) | finish p1 | costs | **DP total** | finish+merge | total | speedup vs W=1 | calib (unbatched) | wave wall ms | wall ms/MB | max sub ms | submissions | parse == compress() |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 64 | 64 | 22.66 | 0.39 | 21.67 | 22.07 | 12.89 | 0.83 | 103.66 | 0.33 | 0.02 | 104.01 | 0.29 | 140.09 | 1.00x | 0.67 | 50.2 | 141.75 | 25.1 | 668 | 64/64 ok |
| 4 | 64 | 16 | 22.66 | 0.31 | 20.33 | 20.64 | 10.93 | 0.77 | 81.42 | 0.25 | 0.01 | 81.69 | 0.23 | 114.26 | 1.22x | 0.77 | 162.8 | 114.97 | 49.4 | 205 | 64/64 ok |
| 8 | 64 | 8 | 22.66 | 0.29 | 20.01 | 20.30 | 10.50 | 0.76 | 80.19 | 0.25 | 0.01 | 80.45 | 0.23 | 112.25 | 1.24x | 0.77 | 319.5 | 112.80 | 50.2 | 163 | 64/64 ok |
| 16 | 64 | 4 | 22.66 | 0.30 | 19.99 | 20.29 | 10.44 | 0.74 | 79.93 | 0.26 | 0.01 | 80.21 | 0.25 | 111.92 | 1.25x | 0.77 | 637.4 | 112.52 | 51.4 | 163 | 64/64 ok |
| 21 | 84 | 4 | 29.86 | 0.30 | 19.91 | 20.21 | 10.42 | 0.73 | 77.92 | 0.26 | 0.01 | 78.19 | 0.25 | 109.80 | 1.27x | 0.77 | 824.2 | 110.39 | 51.8 | 202 | 84/84 ok |

Per-stage speedup vs W=1 (ms/MB ratio):

| W | match-find | longer-match | dictionary | DP total | finish+merge | total |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |
| 4 | 1.07x | 1.18x | 1.08x | 1.27x | 1.23x | 1.23x |
| 8 | 1.09x | 1.23x | 1.10x | 1.29x | 1.24x | 1.25x |
| 16 | 1.09x | 1.23x | 1.12x | 1.30x | 1.18x | 1.25x |
| 21 | 1.09x | 1.24x | 1.14x | 1.33x | 1.17x | 1.28x |

Reference: vbr::Compressor::compress() --profile over the 136 distinct streams above (47.97 MB), GPU ms/MB per stage (production W=1 path; 'q9 parse' = calibration incl. score):

| stage | ms/MB |
|---|---:|
| index | 0.41 |
| candidates | 21.50 |
| dictionary | 0.83 |
| q9 parse | 0.68 |
| tokfix | 0.03 |
| cmd encode | 0.16 |
| analysis | 0.37 |
| ctx hist | 0.03 |
| histograms | 2.56 |
| huffman | 0.13 |
| header+trees | 0.25 |
| emit cmds | 0.01 |
| emit lits | 0.01 |
| bitpack | 0.04 |
| blockfin | 0.00 |
| layout | 0.01 |
| concat | 0.01 |
| zopfli dp | 102.59 |
| zopfli finish | 0.65 |
| zopfli costs | 0.02 |
| long matches | 12.76 |
| **all stages** | 143.07 |

correctness guard: 680 stream comparisons vs compress(), 0 mismatch(es)
