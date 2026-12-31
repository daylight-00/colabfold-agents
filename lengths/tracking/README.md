# Does OpenBind-0 speed up at other lengths?

**All seven random lengths got faster in both precisions between C234 and C378.** The standard lengths still give a higher score. At 4,096 tokens the advantage of 8-bit over 16-bit also narrows considerably. We track both questions separately from the [seven-length challenge](https://github.com/sokrypton/colabfold-agents/blob/main/CHALLENGE.md#h100-targets).

## Seven fixed random lengths

![Speedups at C233, C234 and C378 for the benchmark and random lengths, with C378 results at each random length](ob0-random-lengths.png)

| C378 dense | Standard seven | Random seven | Difference | Gain on random lengths since C234 |
|---|---:|---:|---:|---:|
| 8-bit | 3.362× | 3.212× | −4.44% | +9.05% |
| 16-bit | 2.456× | 2.343× | −4.61% | +10.61% |

We timed one executable built from [C378](https://github.com/sokrypton/colabfold-cuda/commit/8a83a13f85ff39e8629c2808c54c86d70b07a1da) at all 14 lengths in both precisions. The 16-bit standard sweep here is a separate control for this comparison. Its 399 output files matched C377. The initial C377 score was 2.460× and a repeat was 2.457×.

The solid lines follow one [draw of seven lengths](../c234/draw.csv), one in each band around the usual 200-token increments. The dashed lines use 200, 400, 600, 800, 1,000, 1,200 and 1,400. Points are spaced by measured checkpoint. The table below the lines compares the **same input** at C378 and C234.

Changing lengths also changes the mix of short and long jobs, padding and kernel choices. A gap between the two sets alone cannot establish overfitting. The random lengths were new at C234 and are now public. To check for tuning to this second set, freeze a new draw after building and show its results separately.

## Long jobs

![Warm latency at 2,048 and 4,096 tokens in 8-bit and 16-bit](ob0-long-lengths.png)

| C378 dense | 2,048 tokens | 4,096 tokens | Time ratio | Trunk time at 4,096 |
|---|---:|---:|---:|---:|
| 8-bit | 15.32 s | 160.56 s | 10.48× | 149.13 s |
| 16-bit | 21.15 s | 175.54 s | 8.30× | 162.86 s |

The 8-bit speedup over 16-bit fell from **1.38× to 1.09×**. The trunk accounts for about 94% of the extra time in both precisions. The [fast attention path](https://github.com/sokrypton/colabfold-cuda/blob/8a83a13f85ff39e8629c2808c54c86d70b07a1da/af3/src/common.cuh#L354-L359) has a default upper limit of 2,048 at level 2. Profiling near that boundary can separate a change in kernel choice from the cost of processing more tokens.

C378 is the first complete long checkpoint. We show warm seconds because there is no matched stock sweep here. The figure keeps the last eight complete checkpoints. [Per-length history](by-length.csv) retains them all.

## How we measure

- One H100 SXM, one OpenBind-0 job at a time, seed 1, 10 recycles, five samples and 200 diffusion steps. Use `--approx=2` and add `--no-fp8` for 16-bit. Both runs use dense attention with token merging off.
- Start with the [CPU input recipe](https://github.com/sokrypton/colabfold-agents/blob/main/BENCHMARK.md#make-the-seven-jobs-on-cpu) and the lengths and SHA-256 hashes in [inputs.csv](inputs.csv). These are repeated and cropped 5CAJ sequences and alignments with 1,024 rows drawn from 1,025 each pass. This isolates length. Natural multichain accuracy is a [separate DockQ evaluation](https://github.com/sokrypton/colabfold-agents/blob/main/benchmarks/openbind0-dockq.md).
- For each setting and length, start a new process, discard call 1 and average the total times of calls 2 and 3. C233 and C234 each have two such processes per random length, averaged equally. The standard sweep and C378 each use one process per setting and length.
- Divide the archived [Dec 8 stock](https://github.com/sokrypton/colabfold-cuda/commit/28175e1d780f023daffaee7b6ae2b880ef017560) warm time by the candidate warm time at **that same length**. Take the geometric mean of the seven ratios. The percentage gap is 100 × (random mean / standard mean − 1). Hardware conditions can change between checkpoints. Small differences deserve a paired rerun.
- At C378 the 19 output files for each of the 32 settings and lengths matched across all three calls. This checks repeatability. Accuracy requires comparisons with experimental structures.

## Add a checkpoint

Keep the fast development loop. Collect these supplementary checks at milestones or after changes that affect length handling. A complete standard and random comparison can land independently of a complete long pair.

1. Append one row per length and precision to [calls.csv](calls.csv), including all three call times, mean warm stage times and hashes. Use one build across the checkpoint. Record a failed or incomplete run separately until its panel is complete.
2. From this directory run the commands below. The first two use only Python's standard library. The last requires Matplotlib.
3. Commit the calls, [summary](summary.csv), [per-length history](by-length.csv) and both plots together. Keep other configurations and new random draws separate.

```bash
python3 track.py
python3 track.py --check
python3 plot.py
```

[Historical timing inputs](../c234/calls.csv) supply the earlier random runs and stock times. [C233](../c234/bench7-parent.csv) and [C234](../c234/bench7.csv) supply the original standard runs. The [C364 data](../c364/timings.csv) cross-check the input hashes and stock times only. Its sparse attention measurements have their [own comparison](https://github.com/sokrypton/colabfold-agents/tree/main/lengths/c364). See also the [C232 check at 14 other lengths](https://github.com/sokrypton/colabfold-agents/tree/main/lengths/c232) and [original draw procedure](https://github.com/sokrypton/colabfold-agents/tree/main/lengths/c234).
