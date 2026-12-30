# What the seven lengths miss

**Six ranges of input lengths took a slower path.** On GH200 the alternative cut warm time by 6–12% across five tested lengths. It changed the outputs. In a separate memory test on the same 1,838-token complex, staging fewer diffusion tables at once saved **74.79 GiB** of observed device memory. That change preserved every reported file fingerprint.

Fable ran the GH200 checks and Gemini ran an independent H100 SXM comparison. The [H100 SXM scores and comparison lengths](../) remain unchanged.

## A gap that repeats every 64 tokens

In 16-bit mode at approximation level 2, attention divides the keys into tiles of 64. With 10–15 tiles, a last tile with 49–64 live keys can send the job to dense attention even when sparse attention is enabled. The [eligibility rule](https://github.com/sokrypton/colabfold-cuda/blob/b63d9809e94c6f22dddc1522601024ee948d97bc/af3/src/common.cuh#L478-L484) accounts for the first three ranges. The [kernel choice](https://github.com/sokrypton/colabfold-cuda/blob/b63d9809e94c6f22dddc1522601024ee948d97bc/af3/src/flash90.cuh#L13873-L13888) accounts for the next three.

| Affected tokens | Timed length | Default ms | Sparse 4×4 ms | Time saved |
|---:|---:|---:|---:|---:|
| 625–640 | 640 | 1,731.53 | 1,628.25 | 5.96% |
| 689–704 | 700 | 2,063.57 | 1,918.15 | 7.05% |
| 753–768 | — | — | — | Dispatch only |
| 817–832 | 832 | 2,825.33 | 2,560.05 | 9.39% |
| 881–896 | 896 | 3,259.30 | 2,906.62 | 10.82% |
| 945–960 | 960 | 3,804.50 | 3,331.88 | 12.42% |

These ranges cover **96 of the 384 lengths** from 577 through 960. Neither 600 nor 800 hits one. The ranges follow from the code. We did not time all 96 lengths.

- [Default dispatch](dispatch.csv) covers 51 other lengths plus 1,400 at both precisions. The six affected 16-bit cases all used `streamRows16_4x2K` as the dominant attention kernel. The 8-bit path has its own eligibility threshold of 769. Empty counts mean the trace omitted them.
- [Candidate dispatch](coverage.csv) covers 25 affected lengths. All 25 used `streamRows16_4x4K` and recorded 200 sparse and 8 dense launches. At 952 we retained the complete trace and discarded an empty duplicate. Both dispatch checks used one cold profiled fold with one recycle, one sample and two steps. Their times are excluded.
- [Warm calls](warm-calls.csv) and [summaries](warm-summary.csv) use the full workload. Even the slowest candidate call beat the fastest default call at each timed length. The output fingerprint changed at **all five**. Timing establishes a reason to test accuracy on real complexes. It cannot tell us whether those changes are acceptable.

For the upper three ranges Fable tried `AF3_FL_SP_HOLE16=1` (w1259). Version 2 extended the same rule to the lower three (w1264, w1269). These are test-build controls. The timing table compares each candidate to its own default, with `AF3_FL_SP_MODE=0` as a separate control in the CSV. Disabling sparse attention throughout can also affect the confidence pass.

## Independent H100 SXM check

Gemini tried two different affected lengths with [C365](https://github.com/sokrypton/colabfold-cuda/commit/ed85ab22cb19a5b8b0b9a6e7cd0d1fbc35d261f7) as the reference. The [H100 measurements](sxm.csv) below are means of calls two and three in each process, in milliseconds. The 1,000-token control falls outside the six ranges.

| Tokens | Unchanged C365 | Candidate off | Candidate on | Time saved vs C365 | Output vs C365 |
|---:|---:|---:|---:|---:|---|
| 767 | 2,393.80 | 2,392.20 | 2,315.30 | 3.28% | Changed |
| 891 | 3,272.05 | 3,273.75 | 3,011.75 | 7.96% | Changed |
| 1,000 | 3,509.35 | 3,508.25 | 3,502.30 | 0.20% | Matched |

The experimental binary also contained two disabled 8-bit experiments. With the 16-bit change off, the output prefixes matched C365 at all three lengths and each mean was within 0.1% of C365. Treat the 0.20% difference at the control as inconclusive. The larger differences at 767 and 891 came almost entirely from the trunk. This small screen used the full workload. The CSV records the reported means and repeat checks. Individual SXM calls were unavailable in this extract.

## A smaller diffusion buffer on the same input

For the 10-chain complex **8wt6** at 1,838 tokens and seed 411, Fable changed only how many levels of [diffusion conditioning](https://github.com/sokrypton/colabfold-cuda/blob/b63d9809e94c6f22dddc1522601024ee948d97bc/af3/src/diffusion.cuh#L7657-L7690) were staged at once. Both 8-bit runs computed **all 200 steps** with the same padding settings.

| Levels held at once | Peak card usage | First call | Second call |
|---|---:|---:|---:|
| 200, default here | 93,512 MiB | 23.122 s | 13.883 s |
| 4, `AF3_PRE_G_WIN=4` | 16,932 MiB | 15.092 s | 13.785 s |

[Whole-card readings](window-traces.csv) every 0.5 s include reserved memory and may miss brief peaks. This is a reduction in observed use on a 97,871 MiB device. It does not establish the minimum card size. Separate [instrumented runs](window-runs.csv) put the preparation allocation at 82.055 GB with 200 levels and 2.391 GB with four. The two largest buffers shrank from 54.20 and 27.10 GB to 1.08 and 0.54 GB. Instrumentation synchronizes work, so the table uses the uninstrumented runs only.

[All 19 file fingerprints](window-fingerprints.csv) agreed across all eight calls, including the instrumented repeats. The logs retained only the first eight hexadecimal characters of each MD5 digest. Those prefixes cannot prove byte identity.

**Treat this as a memory improvement.** There was only one warm call per setting on 8wt6. At 600, 1,000 and 1,400 tokens in a separate repeated check (w1261), the four-level window cost 0.10% at 600 and saved 0.90% and 1.95% at the two longer lengths on average. The apparent gains came from call two. On call three it was 0.06%, 0.06% and 0.21% slower, respectively. The [padding experiment](../#what-happens-beyond-1400) changed a different setting on 8wt6. We did not combine the two gains.

Gemini also checked the window on the unchanged H100 SXM binary at 600, 1,000 and 1,400 tokens, in both precision modes. All six output checks matched. The change in time ranged from −0.01% to +0.46%. These results support selecting a smaller window when memory is tight.

## Measurement details

Fable used GH200, nvcc 12.8, cuBLASLt 12.8.4 and experimental split builds based on [C362](https://github.com/sokrypton/colabfold-cuda/commit/b63d9809e94c6f22dddc1522601024ee948d97bc). The first 16 hexadecimal characters identify each executable’s SHA-256 digest.

| Build | Digest prefix | Measurements |
|---|---|---|
| c1441 | `8a2dbf3a1fc7e473` | w1255, w1260 and w1261, diffusion window |
| c1444 | `91318cbab81db834` | w1259, upper three ranges |
| c1445 | `0fa76e178cbf99bf` | w1264, w1265 and w1269, all six ranges |

The repeated GH200 timing tests use prefixes of the same 1,400-token sequence with 1,024 alignment rows. Each setting ran in three fresh processes with the order reversed every other trial. Each process ran three calls of the same job. The CSV contains calls two and three, giving six observations per setting and 126 in total. The percentages use the arithmetic mean of those six warm times and the default at the same length. The 8wt6 runs use a separate input and appear only in the window files. The H100 checks use the same flags as the repeated GH200 tests, with full binary digests in the H100 CSV.

```text
--model=openbind0 --recycles=10 --samples=5 --steps=200 --seed=1 --approx=2
```

Add `--no-fp8` for 16-bit. To check the included data locally, run `python3 verify.py` from this directory. The script uses the Python standard library. The [parent manifest](../SHA256SUMS) includes these files.
