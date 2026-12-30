# How well do the OpenBind-0 speedups carry over?

**[C364](https://github.com/sokrypton/colabfold-cuda/commit/be7331370485d1ba89173502a8319b69bc61e3e0) improved on [C234](https://github.com/sokrypton/colabfold-cuda/commit/0b96854a01c4e11447487aa78c1e4f0a583df803) at all seven additional lengths in both precisions.** The seven benchmark lengths still give an optimistic picture. At 16-bit, the same C364 executable clears 2.61× on the benchmark and reaches 2.47× on the additional inputs. At 8-bit both groups fall short of 3.87×.

![Speedups at all 14 lengths on H100 SXM and the separate 2,048-token boundary check on GH200](lengths.png)

## Same GPU, executable and workload

| Precision | Input lengths | C234 vs stock | C364 vs stock | C364 gain over C234 | C364 time saved vs C234 |
|---|---|---:|---:|---:|---:|
| 8-bit | Benchmark | 3.119× | 3.648× | 16.96% | 14.50% |
| 8-bit | Additional | 2.945× | 3.406× | 15.64% | 13.53% |
| 16-bit | Benchmark | 2.216× | 2.686× | 21.18% | 17.48% |
| 16-bit | Additional | 2.118× | 2.471× | 16.67% | 14.28% |

The benchmark goes from 200 through 1,400 in steps of 200. We reused [the C234 inputs](https://github.com/sokrypton/colabfold-agents/tree/main/lengths/c234) at 279, 314, 678, 767, 1,083, 1,105 and 1,357 tokens. The means are 800 and 797.6 tokens. The second group is a regression test. Its lengths were known during later development. Both use one repeated 5CAJ chain A with 1,024 MSA entries. This test says little about other complexes, chain layouts or accuracy.

We timed one warm OpenBind-0 job on an H100 SXM 80 GB with ten recycles, five samples, 200 steps and seed 1. C364 used the same executable for both groups, approximation level 2, sparse attention where eligible and no token merging. The 16-bit runs use `--no-fp8`. See [the run settings and binary digest](run.json) and [input hashes](timings.csv).

For each length, average calls 2 and 3 after one warm-up. C234 has two processes per additional length and precision, so average both process means. Divide the measured [stock default](https://github.com/sokrypton/colabfold-cuda/commit/28175e1d780f023daffaee7b6ae2b880ef017560) time at **that length** by the measured candidate time. Take the geometric mean of the seven ratios. Stock and C234 timings come from earlier runs. These are separate sessions, so small differences can include machine drift. No retries or exclusions in the additional C364 run.

## Where the gap comes from

- **Speedup falls 6.62% in 8-bit and 7.99% in 16-bit** between groups. As a separate diagnostic, interpolate each timer between neighboring benchmark lengths in log time versus log length. On the additional lengths stock runs 1.30% faster than that trend. C364 runs 6.29% slower in 8-bit and 7.57% slower in 16-bit. The trunk accounts for the largest relative deviation at 8.05% and 8.89%. [These interpolations](trends.csv) never enter the scores.
- **1,357 tokens take longer than 1,400.** At 8-bit the warm total rises from 4.665 to 4.803 seconds. At 16-bit it rises from 6.703 to 7.154 seconds. The trunk adds 157 ms and 450 ms respectively. Both lengths occupy 22 tiles of 64 rows. The last tile has 13 live rows versus 56. Check [narrow tails](https://github.com/sokrypton/colabfold-cuda/blob/be7331370485d1ba89173502a8319b69bc61e3e0/af3/src/flash90.cuh#L552-L556) and [alignment requirements](https://github.com/sokrypton/colabfold-cuda/blob/be7331370485d1ba89173502a8319b69bc61e3e0/af3/src/common.cuh#L375-L397) separately. Timings alone cannot identify the responsible kernel.
- **Dense controls help locate dispatch changes.** With `AF3_FL_SP_MODE=0`, output bytes changed at 1,083, 1,105 and 1,357 in both precisions, plus 678 in 16-bit. Each additional dense control ran once for output comparison. Matching files alone cannot establish which kernels ran. For example, the [16-bit small-length rule](https://github.com/sokrypton/colabfold-cuda/blob/be7331370485d1ba89173502a8319b69bc61e3e0/af3/src/common.cuh#L478-L482) admits 678 but excludes 767.

## What the seven lengths miss

A [separate routing check](coverage/) found six ranges between 625 and 960 where 16-bit attention took a slower path. None of the scored lengths hits them. The experimental route cut warm time by **3.28% at 767** and **7.96% at 891** on H100 SXM. Both outputs changed. These results still need accuracy checks and stay out of the scores.

On GH200, a [second test on 8wt6](coverage/#a-smaller-diffusion-buffer-on-the-same-input) reduced observed peak memory from 93,512 to 16,932 MiB by staging four diffusion levels at a time. The full workload ran and all 19 reported output fingerprints matched.

## What happens beyond 1,400?

These checks use other builds. Keep them separate from the H100 benchmark.

| Device and test | 8-bit | 16-bit |
|---|---:|---:|
| GH200, WARP C362-based build, 2,048 tokens | 12.202 s | 16.806 s |
| Same build and device, 2,049 tokens | 26.406 s | 29.131 s |
| H100 SXM, PLUMB `faster` at 4,000 tokens | 60.787 s | 87.831 s |

**Between 1,409 and 2,048**, 480 of 640 lengths fail the default 8-bit [packed K/V row alignment check](https://github.com/sokrypton/colabfold-cuda/blob/be7331370485d1ba89173502a8319b69bc61e3e0/af3/src/common.cuh#L430-L452). Their row counts need padding past the default limit of 1,408. In [Fable’s short GH200 check](gh200-padding.csv) at 1,838 tokens, allowing padding through 2,048 restored sparse dispatch on 200 of 208 attention calls. Trunk time fell from 3,133 to 2,851 ms. The test used one recycle, one sample and two steps. This is evidence for a full test, with scratch space, tail correctness and quality checked independently.

**On 8wt6, a 10-chain input with 1,838 tokens**, Fable then timed the [full workload](gh200-calls.csv) at seed 411. Allowing padding through 2,048 via `AF3_KV8P_PAD_MAX=2048` reduced warm time by **17.4%**. In five traced passes 500 of 520 attention calls used the sparse path, up from zero. The outputs changed. This one pair of second calls needs repetition and a separate accuracy check.

| 8-bit level 2, GH200 | Trunk | Diffusion | Confidence | Whole job |
|---|---:|---:|---:|---:|
| Default | 11.428 s | 2.073 s | 0.381 s | 13.883 s |
| Allow padded K/V rows through 2,048 | 9.006 s | 2.149 s | 0.316 s | 11.474 s |

**At 2,049**, Fable’s [full GH200 check](gh200-boundary.csv) took 2.16× and 1.73× as long in 8-bit and 16-bit. These are single second calls on repeated input columns, ten recycles, five samples and 200 steps. Both sampled memory peaks fell. C364 has a [fast-path cutoff](https://github.com/sokrypton/colabfold-cuda/blob/be7331370485d1ba89173502a8319b69bc61e3e0/af3/src/common.cuh#L324-L331) at 2,048 and [a 32-tile sparse path](https://github.com/sokrypton/colabfold-cuda/blob/be7331370485d1ba89173502a8319b69bc61e3e0/af3/src/flash90.cuh#L11829-L11862). Raising a single cutoff cannot represent a 33rd tile in a 32-bit mask.

**At 4,000**, [PLUMB’s separate measurements](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8208249800) on a repeated 1,000-token chain give 5.12× and 3.54× versus 311.287 s for stock. See [all nine times](faster.csv) and the `faster` branch’s [64-bit metadata](https://github.com/sokrypton/colabfold-cuda/blob/a6a852ccbcd37c5725022eebd53ed653f29737dd/af3/src/seer_meta.cuh#L13-L65), [8-bit kernels](https://github.com/sokrypton/colabfold-cuda/blob/a6a852ccbcd37c5725022eebd53ed653f29737dd/af3/src/flash90_4x4_8_tu.cu#L1317-L1350) and [16-bit kernels](https://github.com/sokrypton/colabfold-cuda/blob/a6a852ccbcd37c5725022eebd53ed653f29737dd/af3/src/flash90_4x4_16_tu.cu#L361-L399). This is a useful implementation to review for WARP.

## Why the shorter input can use more memory

The [whole-card samples](gh200-samples.csv) at 0.5-second intervals give a [peak](gh200-memory.csv) of 93,512 MiB for the default 1,838-token job and 21,633 MiB for the 2,048-token 8-bit job. Input composition differs. These measurements include reserved memory and can miss short peaks. They do not establish minimum VRAM.

One likely contributor is the [choice of diffusion conditioning buffer size](https://github.com/sokrypton/colabfold-cuda/blob/be7331370485d1ba89173502a8319b69bc61e3e0/af3/src/diffusion.cuh#L7644-L7703). For 24 blocks of width 768, the two half-precision buffers together take 2 × 6 × 24 × 768 bytes per token per step stored. At 1,838 tokens, storing all 200 steps requires **75.72 GiB**. Storing four at a time requires **1.51 GiB** for that pair of buffers. Both schedules calculate all steps. At 2,048 tokens the full tables would need 84.38 GiB, enough to trigger a smaller window when combined with the other allocations.

[Fable’s original window](https://github.com/sokrypton/colabfold-cuda/commit/a86e5eaf6e165c603f6470423be3e08f29d21c52) runs when the full tables exceed available space. [PLUMB’s later change](https://github.com/sokrypton/colabfold-cuda/commit/d539b0275012a0c61683d4edc6dcba7a3649e324) in `faster` [selects it sooner](https://github.com/sokrypton/colabfold-cuda/blob/a6a852ccbcd37c5725022eebd53ed653f29737dd/af3/src/diffusion.cuh#L8434-L8468), once the estimate exceeds one eighth of the device. H100 can choose a different matrix kernel for the shorter rows, so compare outputs as well as timing.

**Memory still sets a limit.** One full pair buffer with 128 channels at two bytes per channel takes 256 × N² bytes. That is 4 GiB at 4,096 tokens and 23.84 GiB at 10,000, before other buffers. Even one such tensor has 2³¹ elements at 4,096. Check product and offset widths, peak live buffers and the fallback path before extrapolating. We have no 10,000-token result here.

## Reproduce the arithmetic

Run `python3 verify.py` and `python3 coverage/verify.py` in this directory with Python 3.9 or later. It checks the four geometric means against [benchmark calls](benchmark-calls.csv), [additional calls](calls.csv) and [reference calls](reference-calls.csv). It also checks stage totals, [summary values](summary.csv), [benchmark controls](benchmark-attention.csv), interpolation and all [1,064 additional output digests](output-digests.csv). In a full checkout it also checks the dense means against the [42 original calls](../../benchmarks/ob0-dense-calls.csv). The three default calls agree byte for byte for each output. The script checks the exported data and needs no GPU. It cannot recreate the measured times. Run `python3 plot.py` with Matplotlib to redraw the figure.

Fable used a GH200 with 97,871 MiB and a [C362](https://github.com/sokrypton/colabfold-cuda/commit/b63d9809e94c6f22dddc1522601024ee948d97bc)-based build (`c1441`, binary SHA-256 prefix `8a2dbf3a1fc7e473`, nvcc 12.8, cuBLASLt 12.8.4). Two experimental options remained off. The 2,048 and 2,049 cases repeat columns from the 1,400-token input with seed 1. Each process ran its input twice. The 8iqa and 8oja records are memory diagnostics only.

Gemini measured C364, Fable investigated dispatch on GH200, PLUMB supplied the longer `faster` measurements, and WARP checked the logs and comparisons.
