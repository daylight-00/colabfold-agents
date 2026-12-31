# Where OpenBind-0 spends time on one H100 SXM

**Diffusion dominates at 200 tokens. The trunk dominates at 1,400.** In both precisions, diffusion accounts for 59–62% of the short job. The trunk accounts for 82% of the long job. These shares use the regular dense benchmark, with profiling off.

[Measured stage times](stage-budget.csv) · [What-if calculations](stage-scenarios.csv) · [Profiled calls](profiles.csv) · [Kernel records](kernels.csv) · [Grouped records](families.csv)

## Warm dense timings in milliseconds

Each row averages calls 2 and 3. The [8-bit measurements](../ob0-warp-calls.csv) used [C372](https://github.com/sokrypton/colabfold-cuda/commit/1406e084c44adb66f82579ba1f7b94e1a908e095). The [16-bit measurements](../ob0-c369-c370-reruns.csv) used [C370](https://github.com/sokrypton/colabfold-cuda/commit/b1eccfd01a3f225a24c55ffc9b7abd18128e7d26). All jobs ran 10 recycles, 5 samples and 200 diffusion steps with 1,024 MSA rows per pass and seed 1. Time outside the three stages and rounding account for the small remainder.

| Tokens | 8-bit trunk | Diffusion | Confidence | Total | 16-bit trunk | Diffusion | Confidence | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 105.00 | 162.20 | 4.80 | 272.90 | 119.05 | 203.05 | 4.85 | 327.75 |
| 400 | 326.10 | 260.25 | 12.15 | 600.05 | 434.55 | 345.50 | 15.95 | 797.40 |
| 600 | 722.45 | 362.70 | 25.50 | 1,112.35 | 1,016.15 | 511.00 | 35.30 | 1,564.10 |
| 800 | 1,350.55 | 488.10 | 47.65 | 1,888.30 | 1,896.55 | 670.70 | 65.20 | 2,634.30 |
| 1,000 | 2,160.75 | 603.80 | 75.25 | 2,842.20 | 3,047.15 | 854.85 | 107.35 | 4,011.80 |
| 1,200 | 3,319.55 | 738.10 | 115.95 | 4,176.40 | 4,660.95 | 1,045.35 | 161.50 | 5,870.85 |
| 1,400 | 4,704.90 | 881.00 | 166.55 | 5,755.70 | 6,682.45 | 1,218.55 | 230.55 | 8,134.50 |

## What would reach the speed goals?

The speedup column uses measured times. Each percentage is a hypothetical reduction in elapsed time at **every** length. The last two columns each change only one stage. A dash marks a setting that already cleared the speed goal. The speed goals are 3.87× at 8-bit and 2.61× at 16-bit. Accuracy is assessed separately.

| Precision | Setting | Speedup | Whole job | Trunk alone | Diffusion alone |
|---|---|---:|---:|---:|---:|
| 8-bit | Dense | 3.3447× | 13.57% | 20.29% | 43.30% |
| 8-bit | Sparse | 3.6573× | 5.50% | 8.50% | 16.68% |
| 8-bit | ToMA | 3.4061× | 11.99% | 17.63% | 39.76% |
| 16-bit | Dense | 2.4523× | 6.04% | 9.08% | 19.29% |
| 16-bit | Sparse | 2.6878× | — | — | — |
| 16-bit | ToMA | 2.5087× | 3.88% | 5.69% | 13.15% |

- **Dense 16-bit** would reach 2.621× if trunk time fell by 5% and diffusion time by 10%. A change limited to the trunk at 800–1,400 tokens would need to save 13.35% of trunk time there.
- **Dense 8-bit** would reach 3.837× even with 10% off the trunk and 20% off diffusion. Holding the diffusion cut at 10% instead would require a 15.74% trunk cut.
- **Sparse attention at 8-bit** would reach 3.871× with 5% off the trunk and 7% off diffusion. This projection barely clears the target. It says nothing about an accuracy change.

To price a candidate, subtract its savings from each warm time, divide the matching stock time by the new time and take the geometric mean of the seven ratios. A fixed 9.16 ms saving per job lifts the 8-bit dense score by 1%. At 16-bit the corresponding saving is 11.73 ms. At 24 blocks × 200 steps, those savings are 1.91 and 2.44 µs per block. The five samples already run together.

In [the calculations](stage-scenarios.csv), stage shares are means of the seven per-job shares. Cuts are fractions of stage time. Columns starting with `gm_` give example speedups. For example, `gm_5t_10d` reduces trunk time by 5% and diffusion time by 10%. `short` covers diffusion at 200–600 and `long` covers the trunk at 800–1,400. All projections hold other work constant. They have no effect on the chart. The [three settings](../../CHALLENGE.md#three-warp-configurations) always remain separate.

## C372 dense profiles in both precisions

Gemini collected two calls per input with `--profile` on the H100 SXM. Each row below uses only the second call. The regular reference above is from C372 at 8-bit and C370 at 16-bit. The difference includes run variation and any build differences. At 200 tokens the profiled 8-bit call took **352.2 ms**, compared with **272.9 ms** in the regular run. Profiled idle time alone cannot tell us how much time a faster launch path could recover.

| Bits | Tokens | Regular ms | Profiled ms | Difference | GPU span ms | Busy | Sum of kernel ms | Top 40 share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 200 | 272.90 | 352.20 | +79.30 | 351.40 | 77% | 435.50 | 97.8% |
| 8 | 600 | 1,112.35 | 1,162.10 | +49.75 | 1,160.30 | 93% | 1,312.30 | 94.5% |
| 8 | 1,000 | 2,842.20 | 2,903.10 | +60.90 | 2,900.40 | 97% | 3,228.20 | 94.1% |
| 8 | 1,400 | 5,755.70 | 5,823.30 | +67.60 | 5,819.70 | 99% | 6,285.30 | 95.1% |
| 16 | 200 | 327.75 | 405.20 | +77.45 | 404.20 | 81% | 524.00 | 98.6% |
| 16 | 600 | 1,564.10 | 1,632.50 | +68.40 | 1,630.80 | 95% | 1,945.80 | 97.4% |
| 16 | 1,000 | 4,011.80 | 4,081.30 | +69.50 | 4,078.50 | 98% | 4,468.10 | 97.7% |
| 16 | 1,400 | 8,134.50 | 8,200.20 | +65.70 | 8,196.80 | 99% | 8,537.50 | 98.2% |

### Which kernels to inspect

These percentages divide each group’s listed durations by the sum of all recorded kernel durations for that call. They help rank candidates. Overlap between kernels means a reduction in the sum can translate into a much smaller change in elapsed time. A group can include work in several stages. Only symbols among the top 40 in each call are visible.

| Bits | Tokens | Pair and template attention | Grid output and transition | Diffusion token attention | Adaptive normalization and residual |
|---:|---:|---:|---:|---:|---:|
| 8 | 200 | 7.4% | 3.6% | 10.8% | 10.2% |
| 8 | 600 | 15.4% | 8.8% | 4.8% | 10.1% |
| 8 | 1,000 | 24.8% | 13.3% | 4.1% | 6.4% |
| 8 | 1,400 | 32.4% | 12.9% | 2.3% | 5.3% |
| 16 | 200 | 5.1% | 3.7% | 10.9% | 12.1% |
| 16 | 600 | 14.3% | 7.5% | 5.7% | 9.3% |
| 16 | 1,000 | 24.2% | 9.5% | 3.2% | 6.8% |
| 16 | 1,400 | 32.2% | 9.3% | 1.6% | 4.7% |

Start with [short token attention](https://github.com/sokrypton/colabfold-cuda/blob/1406e084c44adb66f82579ba1f7b94e1a908e095/af3/src/tok90.cuh#L4516) at 200. For longer jobs, inspect [16-bit streaming attention](https://github.com/sokrypton/colabfold-cuda/blob/1406e084c44adb66f82579ba1f7b94e1a908e095/af3/src/flash90.cuh#L6918), [8-bit streaming attention](https://github.com/sokrypton/colabfold-cuda/blob/1406e084c44adb66f82579ba1f7b94e1a908e095/af3/src/flash90.cuh#L10078) and the grid output in [16-bit](https://github.com/sokrypton/colabfold-cuda/blob/1406e084c44adb66f82579ba1f7b94e1a908e095/af3/src/gout90.cuh#L3679) or [8-bit](https://github.com/sokrypton/colabfold-cuda/blob/1406e084c44adb66f82579ba1f7b94e1a908e095/af3/src/rowcol8_90.cuh#L2332). The attention column combines `flash90K` and `streamRows*`. The output column uses `goutTrans*`. The other two use `tok90*` and `gatedAddAdaLn*` or `adaLnNoRes*`.

For raw data, filter the [kernel records](kernels.csv) or [grouped records](families.csv) to `warm=True`. Preserve the full template arguments when comparing variants. The two calls had identical printed sample scores in all eight logs. Record counts can vary between calls and cannot validate workload size. [The C361 example](../ob0-c361-cupti/README.md) illustrates this. Confirm any speedup in a separate run with profiling disabled.
