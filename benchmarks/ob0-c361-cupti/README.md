# OpenBind-0 on H100 SXM at 8-bit · C361

[120 kernel timings](kernels.csv) · [Grouped timings](families.csv) · [Three profiles](profiles.csv) · [Seven-length benchmark](../ob0-attention-timings.csv)

At **200 tokens**, diffusion took 161.6 ms of the 271.15 ms warm fold (60%). At **1,000**, the trunk took 1,848.05 ms of 2,523.75 ms (73%). These shares come from the regular benchmark. CUPTI changes the balance, especially for short inputs.

## Warm times in milliseconds

| Tokens | Regular fold | Trunk | Diffusion | Confidence | Profiled fold | Change | Sum of GPU durations | Top 40 share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 271.15 | 103.90 | 161.60 | 4.55 | 353.6 | +30.4% | 435.8 | 97.83% |
| 600 | 1,105.80 | 718.15 | 360.40 | 25.40 | 1,167.0 | +5.5% | 1,319.1 | 95.08% |
| 1,000 | 2,523.75 | 1,848.05 | 604.40 | 68.90 | 2,582.7 | +2.3% | 2,912.3 | 93.25% |

The three stage columns use regular timings. Small gaps include other work and rounding. The change column compares one profiled warm call with the regular mean. Use regular folds for speedups.

## Selected kernels

Each cell gives **total ms / launches / average µs per launch**. Totals include only variants in the top 40 at that length. A dash means no listed variant. The CSV retains the full template arguments and ranks.

| Kernel or group | 200 | 600 | 1,000 |
|---|---:|---:|---:|
| toutGin90K | 14.20 / 592 / 23.99 | 83.61 / 592 / 141.23 | 234.41 / 592 / 395.96 |
| toutgTin90K8H | 12.32 / 592 / 20.81 | 76.73 / 592 / 129.61 | 217.34 / 592 / 367.13 |
| Triangle products | 13.33 / 1,184 / 11.26 | 72.20 / 1,184 / 60.98 | 221.72 / 1,184 / 187.26 |
| flash90K and streamRows | 31.89 / 1,228 / 25.97 | 202.42 / 1,228 / 164.84 | 445.07 / 1,228 / 362.43 |
| spSoftWgmma2WgFusedK | — | — | 26.33 / 330 / 79.79 |
| goutTrans3K | 15.65 / 592 / 26.44 | — | — |
| goutgGin90K and goutgGin64K8 | 13.00 / 592 / 21.96 | 4.02 / 22 / 182.73 | 8.72 / 22 / 396.36 |
| ginColOnly90K8 | — | 54.29 / 587 / 92.49 | 145.45 / 587 / 247.79 |
| goutTrans3K8Both | — | 118.42 / 587 / 201.74 | 28.94 / 55 / 526.18 |
| goutTrans3TinE8KBoth | — | — | 398.48 / 532 / 749.02 |
| tin90K | 7.85 / 592 / 13.26 | 45.98 / 592 / 77.67 | 9.61 / 48 / 200.21 |
| tok90 attention | 47.28 / 4,803 / 9.84 | 69.30 / 4,638 / 14.94 | 111.58 / 4,640 / 24.05 |
| gatedAddAdaLnW32K | 44.25 / 9,406 / 4.70 | 128.40 / 9,221 / 13.92 | 216.98 / 9,238 / 23.49 |
| Token QKVG | 35.60 / 4,803 / 7.41 | 59.76 / 4,641 / 12.88 | 104.53 / 4,647 / 22.49 |
| Token output | 30.60 / 4,803 / 6.37 | 69.13 / 4,794 / 14.42 | 130.14 / 4,803 / 27.10 |
| Token FFN up | 28.88 / 4,803 / 6.01 | 66.97 / 4,793 / 13.97 | 114.17 / 4,803 / 23.77 |
| Token FFN down | 39.44 / 4,803 / 8.21 | 75.36 / 4,785 / 15.75 | 106.95 / 4,813 / 22.22 |

## Reading the launch counts

[Compare the first and warm calls](recorded-counts.csv) before estimating savings per launch. At 600 tokens, the two atom attention kernels have 966 + 240 records in call 1 and 963 + 263 in call 2. Both calls report 11 trunk passes, 200 diffusion steps and five samples. All five printed scores agree. A blank cell means the kernel fell outside that call’s top 40.

The counts describe what the [profiler](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/profile.cuh#L72-L102) recorded. The [difference between calls](https://github.com/sokrypton/colabfold-cuda/pull/1530#issuecomment-8229699180) has no established cause. Use unprofiled warm folds to decide whether a change saves time.

## How to compare another build

- [C361](https://github.com/sokrypton/colabfold-cuda/commit/be7437573dc06f1f403b722a9418da4aae91bf28) ran one OpenBind-0 job at a time with default 8-bit level 2, sparse attention enabled where eligible, token merging off, 10 recycles (11 trunk passes), 1,024 MSA rows drawn afresh per pass, seed 1, five samples and 200 diffusion steps. The [paired controls](../ob0-attention-timings.csv) match all 19 output files between dense and sparse at 200 and 600. At 1,000 the sparse path changes the outputs.
- Gemini collected two calls per length on the scoring H100 SXM using `--profile`. This report uses the second. The [regular times](../ob0-toma-timings.csv) use calls 2 and 3 for the same C361 binary and inputs. All five reported sample scores repeat at each length. The mean pLDDT and top sample agree with the regular runs at printed precision.
- The [CUPTI report](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/profile.cuh#L81-L103) counts overlapping kernels separately for each name and once for busy time. Compare with the sum of end minus start for matching launches. Subtracting exclusive times from these totals would count overlap as a difference. Verify gains with unprofiled A/B folds. The top 40 share uses **all kernel durations** as its denominator.
- The [parallel row and column path](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/rowcol8_90.cuh#L1-L10) combines work that can appear under several names in another build. Compare the whole transition, column projection and triangle input together. At 1,000 tokens, 532 launches already include the next triangle input. The attention group includes both directions and template work. The [sparse selector](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/fp8pair.cu#L71-L88) has its own row.
- The separate token attention implementations at [200](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/tok90.cuh#L4507), [600](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/tok90.cuh#L8410) and [1,000](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/tok90.cuh#L10122) share one row. The [projection templates](https://github.com/sokrypton/colabfold-cuda/blob/be7437573dc06f1f403b722a9418da4aae91bf28/af3/src/denoisegemm90.cuh#L5507-L5514) distinguish the blocked QKVG path from the output and down projections. Family names are annotations inferred from kernel names and launch shapes. Use the individual rows for exact matching.

The profile CSV includes SHA-256 checksums for the binary, benchmark inputs and source log. The kernel and family tables give durations to the precision printed by the profiler. Average µs per launch divides the displayed totals by the recorded launch count.
