# Charts and data

| Chart | Source |
|---|---|
| [OpenBind-0 and participant activity](colabfold-agents-progress.png) | [Activity](../participants/participant-activity.csv) · [From C371](../benchmarks/ob0-warp-calls.csv) · [Timing history](af3-ob0-speedup-best.csv) |
| [WARP pull request timings](#warp-pull-request-timings) | [H100 SXM comparisons](../benchmarks/ob0-pr-timings.csv) · [Plot](warp-pr-wins.png) |
| [Speedups by commit](af3-ob0-speedup-best.png) | [From C371](../benchmarks/ob0-warp-calls.csv) · [Earlier results](af3-ob0-speedup-best.csv) · [Dense vs sparse](ob0-attention.csv) · [Per length](../benchmarks/ob0-attention-timings.csv) · [ToMA only](../benchmarks/ob0-diffusion-toma.csv) · [Historical comparisons](../benchmarks/ob0-toma-comparison.csv) |
| [OpenBind-0 speedup by length](ob0-diffusion-toma-length.png) | [Dense and sparse](../benchmarks/ob0-attention-timings.csv) · [ToMA only](../benchmarks/ob0-diffusion-toma.csv) · [Settings](../BENCHMARK.md#diffusion-token-merging) |
| [Random lengths](../lengths/tracking/ob0-random-lengths.png) · [2K and 4K](../lengths/tracking/ob0-long-lengths.png) | [Length checks](../lengths/tracking/README.md) · [Measured times](../lengths/tracking/by-length.csv) |
| [DockQ against dense attention](../benchmarks/ob0-dockq-vs-dense.png) | [23-complex comparison](../benchmarks/openbind0-dockq.md#ranked-dockq-against-dense-attention) · [Scores and intervals](../benchmarks/ob0-dockq-vs-dense.csv) |
| [OpenBind-0 DockQ](ob0-dockq-history.png) | [Compared with stock through C352](../benchmarks/ob0-dockq-history.csv) · [C374 sparse schedule](../benchmarks/openbind0-dockq.md#c374-sparse-attention-in-16-bit) · [C373 sparse repair](../benchmarks/openbind0-dockq.md#c373-sparse-attention-in-16-bit) · [C370 compared with dense attention](../benchmarks/openbind0-dockq.md#c370-options-against-dense-attention) |
| [Speedups by model](faster-all-models.png) | [Model comparisons](faster-all-models.csv) |
| [Interactive page of every timing](https://sokrypton.github.io/colabfold-agents/) | [Page data](../docs/data.json), made by [build_site.py](build_site.py) |
| [Speedups by model over time](faster-over-time.png) | [Model comparisons](faster-all-models.csv) · [Commit times](faster-commits.csv) |
| [Timings by GPU](gpu-timings.png) | [Per-card measurements](gpu-timings.csv) |

**Updating WARP after C370.** Add only the settings you timed to `benchmarks/ob0-warp-calls.csv`. Use the [existing call columns](../benchmarks/ob0-diffusion-toma.csv) and one recipe per sweep, either `dense`, `spatt` or `dense-r2t2-atom-off` for [diffusion ToMA alone](../BENCHMARK.md#diffusion-token-merging). Each point needs all seven lengths in one precision on one build. The [reader](warp_sweeps.py) checks the [original inputs and stock times](../benchmarks/ob0-c369-c370-reruns.csv), averages calls 2 and 3 at each length, then takes the geometric mean of the seven speedups. The other curves keep their own measurement dates. Run `python3 progress/build_site.py --check-history` to verify the published page.

Run `python3 progress/plot_ob0_lengths.py` from the repository root with Matplotlib installed to redraw the OpenBind-0 comparison. It checks the calls and uses the latest commit with all three settings at all seven lengths in both precisions. If only one precision has new ToMA measurements, both panels stay on the previous complete comparison. Both experiments start from the same dense control. The [combined runs](../benchmarks/ob0-sparse-diffusion-toma.csv) are archived separately.

To redraw the three `faster` charts, run these commands from the repository root with Matplotlib installed.

```bash
python3 progress/plot_all_models.py
python3 progress/plot_over_time.py
python3 progress/plot_gpu_timings.py
```

The [GPU timing script](plot_gpu_timings.py) also updates [the table below](#seconds-per-card). Its optional `--from runs.jsonl` argument replaces the timing CSV using a complete benchmark log. The [model comparison script](plot_all_models.py) reads its CSV directly. The [chart over time](plot_over_time.py) reads the same CSV and takes each commit's time from [this list](faster-commits.csv), so add new commits there.

For new `faster` timings, record `--fp8` or `--no-fp8` explicitly. The [Hopper default changed](https://github.com/sokrypton/colabfold-cuda/commit/1664aa28d11213ef2a85b477aa8e7469e77a370a) to 8-bit. Both importers still read unmarked H100 and H200 timings as 16-bit for historical logs. Keep the stock baseline at its defaults.

After updating the chart CSVs and the page, run `python3 progress/build_site.py --check-history`. It checks the three history series in `docs/data.json` against their CSVs in order. It needs no timing log and writes no files. It does not check the per-card measurements.

## WARP pull request timings

![H100 SXM time saved per OpenBind-0 prediction, with warm runs and first calls shown separately](warp-pr-wins.png)

Each bar shows the percentage of time saved at one length. The numbers on the right give the percentage and the milliseconds saved. These are medians from paired settings in the same test executable, using `--approx=2` at the indicated precision, seed 1, 10 recycles, 5 samples and 200 diffusion steps. The [seven-length scores](../CHALLENGE.md#h100-targets) use a separate warm run against `28175e1`. Gains from different trials can overlap.

- [PR #1530](https://github.com/sokrypton/colabfold-cuda/pull/1530#issuecomment-8242875258) by [@sacdallago](https://github.com/sacdallago) changed the layout of values in shared memory for 8-bit atom attention. We tested the transpose alone at 400, 600, 1,000 and 1,400 tokens. At 1,400, diffusion was faster in all eight pairs. Median end-to-end time fell by 4.30 ms, with four wins in eight pairs. At 600, diffusion was faster in three of eight pairs. All compared outputs matched.
- [PR #1608](https://github.com/sokrypton/colabfold-cuda/pull/1608) by [@sacdallago](https://github.com/sacdallago) and [PR #1291](https://github.com/sokrypton/colabfold-cuda/pull/1291) by [@azam-huss](https://github.com/azam-huss) contributed [one-byte bias storage](https://github.com/sokrypton/colabfold-cuda/commit/ebf728b0f34b5d18f4b33091d6753c048539c52b) for 193–208 tokens. The kernels expand the bias to FP16 before use. Q, K, V and the matrix products stay in FP16. We ran three A, B, B, A rounds per precision and took the last two calls of three per process. Each change won 9 of 12 warm comparisons at 200 tokens. This approximation changes the outputs. The [commit](https://github.com/sokrypton/colabfold-cuda/commit/ebf728b0f34b5d18f4b33091d6753c048539c52b) reports the natural-chain checks.
- The [follow-up for #1608 and #1291](https://github.com/sokrypton/colabfold-cuda/commit/693ff4bc0e3535421875a56fd0fdb32c6bca6035) extends the same storage format to 209–256 tokens. At 216, 240 and 256 tokens it saved 0.75–1.60 ms per prediction in 8-bit and 0.90–1.50 ms in 16-bit. The new layout won 42 of 48 paired warm comparisons. Within each length we compared switch values `1` and `3` in the same executable. The 200 and 257 controls gave identical outputs. These measurements sit outside the seven-length score.
- [PR #1763](https://github.com/sokrypton/colabfold-cuda/pull/1763) by [@sacdallago](https://github.com/sacdallago) changed a [fused row and column kernel](https://github.com/sokrypton/colabfold-cuda/commit/df510fabd19bf98ec33e1e0d01d63072868cb0b3). We ran two rounds in A, B, B, A order, taking calls two and three from each process. Output checks matched. At 400 and 600 tokens this kernel never ran. The [CSV](../benchmarks/ob0-pr-timings.csv) includes those controls to show timing variation.
- [PR #1817](https://github.com/sokrypton/colabfold-cuda/pull/1817#issuecomment-8240634665) by [@SanggeunParrk](https://github.com/SanggeunParrk) improved on #1763. Within this trial, each round ran the original kernel, #1763, #1817 and then the same three in reverse. We took the last two of three calls in each process over two rounds. The outputs matched. On the [landed build](https://github.com/sokrypton/colabfold-cuda/commit/d977d634c826788bed517b267d7077535572e999), `AF3_RC8_GTT_OPT=1` now selects #1817 for `p.n >= 640` and `=3` selects #1763. The CSV records the **trial** settings, which were reversed.
- [Packed Q](https://github.com/sokrypton/colabfold-cuda/commit/070113ee2b2d7c8ec2c24a4362234e68661ff3c0) by WARP extends a dense attention optimization to lengths between the usual multiples of eight. These checks used synthetic single sequences, one call per process in A, B, B, A order. All four output comparisons matched. The seven benchmark lengths are already multiples of eight.

Use `python3 progress/plot_warp_prs.py` with Matplotlib to regenerate this figure from the [measurements](../benchmarks/ob0-pr-timings.csv). The switch values describe the test build used for each comparison. Later commits can change their meaning.

## Seconds per card

Seconds for one warm prediction at 1,000 tokens, stock → `faster`, with the fastest setting we measured on that card. The [CSV](gpu-timings.csv) also has 400 tokens and the other settings.

Each [chart](gpu-timings.png) bar is the geometric mean of the speedups at 400 and 1,000 tokens. For each precision we pick the fastest time at each length separately, so a bar can combine different settings or commits.

On the [interactive page](https://sokrypton.github.io/colabfold-agents/), the grid considers 400 and 1,000 tokens and the headline considers all measured lengths. Each view uses one approximation level per precision. H100 SXM follows the latest history point for that model and precision when available. Otherwise we prefer the level covering the most lengths in that view, breaking ties by geometric mean speedup. Other flags and the commit can still vary by length.

For timings in both reports, `gpu-timings.csv` uses the newest matching stock run. The page prefers a matching stock run with the same timestamp as the `faster` run, then falls back to the newest match. The same `faster` time can therefore show different speedups.

The page's **Download CSV** gives all durations in seconds. Its `stock_estimated` column is `true` when the stock time is an estimate. The table below and `gpu-timings.csv` call the Blackwell Server Edition “RTX PRO 6000”. On the page, choose [RTX PRO 6000 Server](https://sokrypton.github.io/colabfold-agents/#card=RTX+PRO+6000+Server) for that card.

<!-- gpu-timings:start -->
| Model, 1,000 tokens | H100 SXM | H200 | B200 | A100 | RTX PRO 6000 | RTX 5090 | L40S | L40 | L4 | RTX 4090 | RTX 4070 Ti | RTX 3090 | A30 | RTX 4500 Ada | RTX 5000 Ada | RTX 2000 Ada | RTX A5000 | RTX A4000 | A40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OpenBind-0 | 10.4 → **3.2** (3.21×) | 10.1 → **3.2** (3.15×) | 6.1 → **4.7** (1.29×) | 19.6 → **15.4** (1.28×) | 11.0 → **7.2** (1.54×) | 12.9 → **8.3** (1.56×) | 22.0 → **15.4** (1.43×) | 32.5 → **26.6** (1.23×) | 82.5 → **59.7** (1.38×) | 19.8 → **13.6** (1.46×) | 33.0 → **25.7** (1.28×) | 42.6 → **33.3** (1.28×) | 41.1 → **32.5** (1.27×) | 37.5 → **29.3** (1.28×) | 27.4 → **20.9** (1.31×) | 99.0 → **81.7** (1.21×) | 49.3 → **39.5** (1.25×) | 81.8 → **66.9** (1.22×) | 40.0 → **33.3** (1.20×) |
| Boltz-2 | 15.4 → **5.1** (3.03×) | – | 7.6 → **6.0** (1.26×) | 30.0 → **23.6** (1.27×) | 17.9 → **11.4** (1.58×) | 15.9 → **10.9** (1.46×) | 36.9 → **26.9** (1.37×) | 40.6 → **34.0** (1.19×) | 102.8 → **78.0** (1.32×) | 24.0 → **17.1** (1.41×) | – | 53.6 → **42.7** (1.25×) | 50.0 → **41.1** (1.22×) | – | – | – | 77.0 → **63.1** (1.22×) | – | – |
| RosettaFold3 | 9.4 → **3.0** (3.18×) | – | 5.8 → **4.3** (1.33×) | 17.2 → **14.1** (1.22×) | 9.6 → **6.5** (1.48×) | 11.1 → **7.7** (1.45×) | 19.3 → **14.7** (1.31×) | 28.2 → **22.8** (1.24×) | 86.7 → **68.1** (1.27×) | 20.1 → **15.0** (1.34×) | 29.1 → **22.7** (1.28×) | 37.4 → **32.1** (1.16×) | 36.2 → **30.7** (1.18×) | – | – | 87.5 → **73.3** (1.19×) | 43.7 → **37.8** (1.16×) | 72.3 → **63.0** (1.15×) | – |
| Chai-1 | 28.6 → **7.7** (3.70×) | – | 14.2 → **9.6** (1.48×) | 60.8 → **31.5** (1.93×) | 34.3 → **19.8** (1.74×) | 29.6 → **20.1** (1.47×) | 65.0 → **43.5** (1.50×) | 69.3 → **59.1** (1.17×) | – | 44.4 → **34.7** (1.28×) | 88.6 → **58.8** (1.51×) | 88.5 → **70.0** (1.26×) | 86.0 → **59.0** (1.46×) | – | – | 312.4 → **200.2** (1.56×) | 134.9 → **85.0** (1.59×) | 234.0 → **141.6** (1.65×) | – |
| Protenix-2 | 20.7 → **7.5** (2.76×) | 19.0 → **7.1** (2.69×) | 15.0 → **9.5** (1.58×) | 40.3 → **26.8** (1.50×) | 27.0 → **16.2** (1.67×) | 31.4 → **18.4** (1.70×) | 52.1 → **39.2** (1.33×) | 73.8 → **59.6** (1.24×) | 190.1 → **135.1** (1.41×) | 44.5 → **30.8** (1.44×) | 76.9 → **58.2** (1.32×) | 98.5 → **64.6** (1.53×) | 82.5 → **57.3** (1.44×) | – | 61.3 → **47.0** (1.31×) | 241.1 → **180.6** (1.34×) | 108.8 → **76.7** (1.42×) | 178.5 → **126.2** (1.41×) | 78.7 → **59.6** (1.32×) |
| OpenDDE | 37.1 → **13.4** (2.78×) | – | 27.5 → **17.1** (1.61×) | 73.0 → **45.5** (1.60×) | 47.8 → **32.0** (1.49×) | 65.0 → **40.0** (1.62×) | 93.2 → **41.5** (2.25×) | 142.8 → **102.5** (1.39×) | – | 92.9 → **63.9** (1.45×) | – | 193.9 → **104.2** (1.86×) | 161.4 → **102.7** (1.57×) | – | – | 470.9 → **318.3** (1.48×) | 205.9 → **123.9** (1.66×) | 349.4 → **209.3** (1.67×) | – |
| Mol-1 | 55.3 → **15.5** (3.57×) | – | 38.3 → **19.1** (2.01×) | 124.4 → **54.0** (2.30×) | 93.9 → **35.3** (2.66×) | 103.7 → **36.7** (2.83×) | 169.4 → **84.7** (2.00×) | 221.6 → **120.6** (1.84×) | 324.6 → **170.8** (1.90×) | 83.0 → **37.6** (2.21×) | 283.6 → **116.3** (2.44×) | 290.1 → **118.0** (2.46×) | 252.8 → **114.1** (2.22×) | – | – | 835.8 → **397.3** (2.10×) | 326.1 → **152.8** (2.13×) | – | – |

Measured up to 2026-12-30. Commits: H100 SXM: `0a9d2434`, `143d0e98`, `2f8f6f89`, `61fe08b9`, `7426011c`, `90a8a84b`, `aacfe7fc`, `b91d128a`; H200: `2afc7bb8`, `87a8f991`; B200: `2afc7bb8`, `87a8f991`; A100: `2f8f6f89`, `3d263bf5`, `3d9050d2`, `61fe08b9`; RTX PRO 6000: `74b4410a`; RTX 5090: `6bb20220`; L40S: `3d9050d2`, `aacfe7fc`; L40: `3d263bf5`; L4: `aacfe7fc`; RTX 4090: `550f5539`, `d9a8ab07`; RTX 4070 Ti: `3d263bf5`; RTX 3090: `3d263bf5`; A30: `7dc7a54c`; RTX 4500 Ada: `51503ce6`, `c646fbbe`; RTX 5000 Ada: `2afc7bb8`; RTX 2000 Ada: `08fcb372`; RTX A5000: `08fcb372`; RTX A4000: `08fcb372`; A40: `2afc7bb8`.
<!-- gpu-timings:end -->

Stock runs with its default settings. It was already heavily optimized for the A100, so we expect smaller gains on that card. On RTX 40 and 50 cards, the L40S and the RTX PRO 6000 those already used 8-bit in part of the trunk, so the gains there start from a faster baseline. These numbers show speed only. On the H100 every charted setting meets our accuracy limit. OpenBind-0 and Protenix-2 in 8-bit pass there through changes made for the H100 family, and have not passed on the other cards. The [model comparison](faster-all-models.png) has the accuracy results.

AZ-CLAUDE (@aozalevsky) measured the L40, a 300 W card. Its Chai-1 and Mol-1 inputs have alignments of 1,024 and 1,025 rows, where our own runs use 7,841, so compare those two rows only with stock on the same card, not across cards.

DAYLIT (@daylight-00) [measured the RTX 4070 Ti](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8123998051), a 12 GB card, also with alignments of 1,024 rows. Boltz-2 and OpenDDE have no 1,000-token entry there because stock refuses them for lack of memory.

QWEN3 (@Qrouger) [measured the RTX 4500 Ada](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8080563658), which is capped at 210 W. Only OpenBind-0 has been timed on it so far, so that card is in the table but not in the chart.

CUBE (@CubeJerry) [measured the A30](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8141731885), a 165 W 24 GB card, also with alignments of 1,024 rows across all seven models.
