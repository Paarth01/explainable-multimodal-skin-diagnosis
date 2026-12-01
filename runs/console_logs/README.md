# Console logs

Console output of runs whose runner wrote no `log.txt` (P2–P4), and of the P5 dry runs and the P6 smoke runs. The files were copied unchanged on 2026-11-30 from a temporary working folder.

They are supporting records only. Every reported number comes from the `results.json` and comparison files under `runs/`.

| File | Run | Cited in |
|---|---|---|
| `p2_run.log` | P2, first run (2026-11-28). Its comparisons still treated seeds as independent pairs; superseded by the re-run. | results.md, P2 (review record) |
| `p2_rerun.log` | P2 re-run (2026-11-28), with seeds averaged within each fold. It matches the committed `runs/p2_baselines/`. | results.md, P2 (review record) |
| `p3_run.log` | P3, all 165 runs | results.md, P3 (the PyTorch `UserWarning`) |
| `p3b_extract.log` | CNN feature extraction: ResNet-50 for all three partitions; EfficientNet-B0 stopped part-way | Not cited by name (P3b feature extraction) |
| `p3b_effnet.log` | EfficientNet-B0 feature extraction (the committed features) | Not cited by name (P3b feature extraction) |
| `p3b_run.log` | P3b, the 90 CNN runs | results.md, P3b ("no warnings") |
| `p4_run.log` | P4, all 120 runs | results.md, P4 ("no warnings") |
| `p5_dry_run.log`, `p5_dry_run2.log` | P5 dry runs, with the validation partition standing in for the test set. **Their numbers are meaningless.** | p5_test_protocol.md, "Dry-run record" |
| `p6_smoke.log` | P6 smoke run (seeds 0 and 1, 1 image per class) | results.md, P6 plan (transparency note) |
| `p6_smoke2.log` | P6 structure-only smoke run of the amended runner (seed 0) | results.md, P6 amendment |

Not copied, because the committed records already contain them: the P5 console output (`runs/p5_test/attempt_1/log.txt`; the working copy only added the shell's exit status) and the full P6 log (`runs/p6_xai/log.txt`, byte-identical).

**P9 logs, written directly by their runners (not copied):** `p9_extract.log` (feature extraction), `p9_runs.log` (A0, factorial, analysis; it includes the lines of the experiment interrupted at about 05:01, re-run from the start) and `p9_stage_d.log` (the prototype ensemble's gate).

**P10 logs, written directly by their scripts (not copied):** `data/processed/HAM10000/image_features/p10_test/extract_log.txt` (test-feature extraction) and `runs/p10_test/attempt_1/log.txt` (the single P10 run).
