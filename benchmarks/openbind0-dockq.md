# OpenBind-0 DockQ checks for C338–C365

[C338–C340 and stock scores](ob0-dockq-c338-c340.csv) · [C341 scores](ob0-dockq-c341.csv) · [C342 and 16-bit scores](ob0-dockq-c342.csv) · [C342 ToMA scores](ob0-dockq-c342-toma.csv) · [C343 ToMA scores](ob0-dockq-c343-toma.csv) · [C345 scores](ob0-dockq-c345.csv) · [C349 scores](ob0-dockq-c349.csv) · [C349 sources by target](ob0-dockq-c349-sources.csv) · [Compare warm times](ob0-toma-comparison.csv) · [Read the criteria](../CHALLENGE.md#how-to-read-the-two-scores) · [C352 scores](ob0-dockq-c352.csv) · [C352 sources by target and precision](ob0-dockq-c352-sources.csv)

[C357 compared with the same build after disabling sparse attention and row/column fusion](ob0-dockq-c357-summary.csv) · [C365 antibody panel](#c365-antibody-panel)

**C352 clears both historical checks in 8-bit. The 16-bit result remains uncertain.** Stock scored 0.52586 on average, compared with 0.52389 in 8-bit and 0.52067 in 16-bit. The 16-bit interval for the change extends to −0.02470, below the −0.02 limit. Out of 792 interface scores, 518 reached 0.23 on stock, 523 on 8-bit and 517 on 16-bit.

**C352 combines new and reused predictions.** We scored six seeds with the [C352 settings](https://github.com/sokrypton/colabfold-cuda/commit/bbae82ddd3cb243d25a8e5e9a9f534c695470055) on 22 inputs in 8-bit and 32 in 16-bit. The 8-bit runs used sparse confidence attention and its FP8 contraction on eligible inputs. The 16-bit runs also used sparse confidence attention and extended sparse trunk attention to 577–768 tokens when the last 64-token tile holds at most 48 tokens. The rest use C349 scores, assuming unchanged predictions on unaffected inputs. We excluded early candidate outputs where the final guards disable these paths. The [source table](ob0-dockq-c352-sources.csv) identifies each choice.

One of the newly scored inputs, 8x5v, lacks a stock result. The 85-target stock comparison therefore contains fresh values for 264 of 792 observations in 8-bit and 348 of 792 in 16-bit. On [easy targets](openbind0-seed-difficulty.md), 418 of 420 scores reached 0.23 in 8-bit and 420 in 16-bit. The full results include all difficulty groups.

The [C351 sparse attention and merging experiment](ob0-sparse-toma-dockq-c351.md) uses a smaller panel and three seeds. It stays separate from the six-seed stock comparison.

**How we assembled the C349 estimate.** For each precision and each seed from 50 through 55, we used new predictions for 28 targets, including 8oiv. The test builds used the C349 settings. For 59 shorter inputs, we reused C345 results after a byte comparison at seed 50 in each precision. This assumes those inputs also give the same results on the other five seeds. The remaining input, 7uyn, had no scorable interface and no C349 run. [See the source of each target](ob0-dockq-c349-sources.csv). Only 85 targets contribute scores paired with stock.

At C349, the five interfaces of 8wt6 contribute −0.00787 to the overall 16-bit mean change across 792 observations. On [12 fresh seeds](ob0-selector-8wt6-fresh.csv), C348 and the C349 settings each produced six successful complexes for 8wt6. For this follow-up, success means that all five interfaces of the top-ranked sample reached DockQ 0.23. We kept those additional seeds separate from the stock comparison.

**Correction to the 8wt6 follow-up.** The 12 SD16 rows used C348 with `AF3_ROWCOL1=0` and sparse attention active. The switch used in that run, `AF3_FL_SPARSE=0`, has no effect. [The code reads `AF3_FL_SP_MODE`](https://github.com/sokrypton/colabfold-cuda/blob/e9d1f2c51a9865b350dff0b89916b803f7305033/af3/src/common.cuh#L478), and zero selects dense attention. The correction changes one configuration label. The C348 and C349 success counts above and the six-seed panel are unchanged.

**Dense control rerun.** On seeds 56–67 the new TD16 runs used `AF3_FL_SP_MODE=0 AF3_ROWCOL1=0` on WARP in 16-bit mode. They averaged 0.4559 DockQ, compared with 0.5532 for the C349 settings. Both produced 50 acceptable interface scores out of 60. All five interfaces passed together on 4 of 12 seeds for TD16 and 6 of 12 for C349. The difference in means was +0.0972, with a 95% interval of −0.0885 to +0.2753 from 50,000 independent whole-seed resamples per configuration. This small follow-up is separate from the comparison against December 8 stock.

**C345 cleared the mean DockQ check in both precisions across six seeds.** Mean DockQ changed by +0.00122 in 8-bit and +0.00182 in 16-bit against stock. Both 95% intervals extend above and below zero. Both lower limits for the share of acceptable interfaces also exceed −2 percentage points.

**Both main settings in C342 clear both checks on this development panel.** Compared with stock, the change in mean DockQ was −0.00213 in 8-bit and +0.00080 in 16-bit. The lower limits of the 95% intervals exceed −0.02 for mean DockQ and −2 percentage points for the share of acceptable interfaces. See the [separate results for token merging](#experimental-token-merging) below.

[C344](https://github.com/sokrypton/colabfold-cuda/commit/1b956bb43f9cd270d03e6bbef4970afdf793219a) and [C345](https://github.com/sokrypton/colabfold-cuda/commit/bd284ad67bc78f8dd50bfc18ff9d4a730bb6c211) have [timings](ob0-toma-comparison.csv) on the main track. The [ten-pass attention results](#attention-settings-on-affected-targets) isolate the 8-bit setting adopted in C346 and the 16-bit setting adopted in [C347](https://github.com/sokrypton/colabfold-cuda/commit/137380061796197970dca0b46fca498c09bd2c22). In [C348](https://github.com/sokrypton/colabfold-cuda/commit/e9d1f2c51a9865b350dff0b89916b803f7305033), the 16-bit path can also feed the same pair representation to both attention directions. [C349](https://github.com/sokrypton/colabfold-cuda/commit/ba5b49a73747bd73c1c47f985e740542d03ba6f2) changes how the sparse path selects tiles and extends it to eligible MSA pair blocks. We have no separate full-panel results for C346 through C348. We did not run a separate full comparison for C344. The [six-seed sparse attention check](openbind0-seed-difficulty.md#what-easy-checks-missed) isolates one change in C344. We also track [PLUMB’s separate ligand check](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8175693664) on earlier builds. An interface DockQ result alone cannot establish ligand accuracy.

## Change from December 8 stock

![8-bit first clears the mean DockQ limit at C340. At C342 both main settings clear it. C345 clears the mean DockQ check at both precisions. C349 and C352 clear the limit in 8-bit. Both 16-bit intervals cross the limit. C357 uses a separate three-seed comparison against the same build with both features off.](../progress/ob0-dockq-history.png)

[Download the means, paired changes and 95% intervals](ob0-dockq-history.csv). The chart shows the main settings only. The CSV also preserves historical experiments. The labels identify the corresponding speed settings. Asterisks mark C349 and C352. Both combine new runs and earlier predictions for unchanged inputs. C343 made no arithmetic change without merging, so the chart does not repeat the main scores.

The intervals below are paired 95% confidence intervals. A positive change favors the candidate. Each row compares the same 132 interfaces across 85 targets. All rows use seeds 50–55.

| Setting without merging | Mean DockQ change | 95% interval | Acceptable share change | 95% interval, points |
|---|---:|---:|---:|---:|
| 8-bit [C338](https://github.com/sokrypton/colabfold-cuda/commit/db395fe161816443d264b41c33e1cc0b95690ade) | −0.01799 | −0.03174 to −0.00580 | −0.51 pp | −2.85 to +1.77 |
| 8-bit [C339](https://github.com/sokrypton/colabfold-cuda/commit/eb4dd7775c1c2abffcbb19d1370d5aaf7bdb5410) | −0.00825 | −0.02264 to +0.00579 | −0.63 pp | −3.65 to +2.80 |
| 8-bit [C340](https://github.com/sokrypton/colabfold-cuda/commit/09bc0a5e076c46caa84e01bfad40542d6485b567) | −0.00157 | −0.01433 to +0.01154 | +0.38 pp | −2.26 to +3.81 |
| 8-bit [C341](https://github.com/sokrypton/colabfold-cuda/commit/24f9759d5b273ff00e041b519418ae3a0849a0cb) | −0.00136 | −0.01438 to +0.01194 | +0.51 pp | −2.17 to +3.91 |
| 8-bit [C342](https://github.com/sokrypton/colabfold-cuda/commit/f223b2edfa886cc84d58ef20b382a0ace0e81198) | −0.00213 | −0.01529 to +0.01113 | +0.76 pp | −1.73 to +4.13 |
| 16-bit C342 | +0.00080 | −0.00804 to +0.00944 | −0.13 pp | −1.87 to +1.57 |
| 8-bit [C345](https://github.com/sokrypton/colabfold-cuda/commit/bd284ad67bc78f8dd50bfc18ff9d4a730bb6c211) | +0.00122 | −0.01305 to +0.01454 | +1.14 pp | −1.46 to +4.13 |
| 16-bit [C345](https://github.com/sokrypton/colabfold-cuda/commit/bd284ad67bc78f8dd50bfc18ff9d4a730bb6c211) | +0.00182 | −0.00854 to +0.01246 | +0.51 pp | −1.53 to +2.56 |
| 8-bit [C349](https://github.com/sokrypton/colabfold-cuda/commit/ba5b49a73747bd73c1c47f985e740542d03ba6f2)* | −0.00077 | −0.01729 to +0.01427 | +0.76 pp | −1.71 to +3.33 |
| 16-bit [C349](https://github.com/sokrypton/colabfold-cuda/commit/ba5b49a73747bd73c1c47f985e740542d03ba6f2)* | −0.00603 | −0.02538 to +0.00812 | −0.25 pp | −2.26 to +1.64 |
| 8-bit [C352](https://github.com/sokrypton/colabfold-cuda/commit/bbae82ddd3cb243d25a8e5e9a9f534c695470055)* | −0.00198 | −0.01797 to +0.01243 | +0.63 pp | −1.85 to +3.23 |
| 16-bit [C352](https://github.com/sokrypton/colabfold-cuda/commit/bbae82ddd3cb243d25a8e5e9a9f534c695470055)* | −0.00519 | −0.02470 to +0.00893 | −0.13 pp | −2.10 to +1.76 |

Across six seeds, 518 of 792 stock scores reached DockQ 0.23. C345 had 527 in 8-bit and 522 in 16-bit. These figures use the released build with the default attention and diffusion settings for approximation level 2 and merging off.

C339 removed three early diffusion rounding shifts. C340 also kept queries and keys in 16-bit during part of diffusion. C341 keeps the same time window and narrows it from six blocks to two. C341 minus C340 is +0.00017 DockQ (95% interval −0.00157 to +0.00201). Comparing [C340 directly with C339](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8162389871) gives +0.00701 DockQ (95% interval +0.00275 to +0.01133). That comparison includes 810 observations on 86 targets because both candidates scored one more target than stock.

C342 restores two-bit trimming for eligible signed 8-bit trunk operations. Against C341, mean DockQ changed by −0.00094 (95% interval −0.00468 to +0.00199). The number of scores at or above 0.23 was 518 for stock, 522 for C341 in 8-bit, 524 for C342 in 8-bit and 517 for the 16-bit main setting, each out of 792. These are interface and seed counts. The bootstrap groups them by target.

## Attention settings on affected targets

The middle panel compares **each selector with dense attention** on the same inputs and seeds. The C345 guard and mask reuse changed mean DockQ by **+0.0176 in 8-bit and +0.0109 in 16-bit**. Both intervals include zero. These tests isolate attention and exclude both diffusion changes. See the [combined result against stock](#change-from-december-8-stock) above.

[Top-ranked samples and interface scores](ob0-attention-screen.csv) · [Paired differences and 95% intervals](ob0-attention-changes.csv) · [Chain coverage](openbind0-chain-coverage.md)

| Precision | Affected targets | Interfaces | Seeds per target | Pairs per setting |
|---|---:|---:|---:|---:|
| 8-bit | 19 | 39 | 6 | 234 |
| 16-bit | 21 | 46 | 6 | 276 |

All settings in this panel used one GH200, ten recycles, five samples, 200 steps and approximation level 2 with merging off. We chose the same active targets as in the [six-seed selector check](openbind0-seed-difficulty.md#what-easy-checks-missed). The comparison uses seeds 50–55 for every setting. Each row uses the sample that ranked highest for that target and seed. A positive change favors the test setting. We resampled targets 20,000 times with seed 0, keeping their interfaces and seeds together.

* `dense` disables sparse attention. `sparse` uses [the C344 selector](https://github.com/sokrypton/colabfold-cuda/pull/1091) on the first eight passes, retaining an estimated 96% of attention mass.
* `reuse_guard` adds [C345’s short-chain protection and mask reuse](https://github.com/sokrypton/colabfold-cuda/blob/bd284ad67bc78f8dd50bfc18ff9d4a730bb6c211/af3/src/flash90.cuh#L95-L141). The 16-bit results through seed 52 used the earlier implementation of these settings. The later implementation also assigns a stable mask slot to each block and direction.
* `ten94` uses ten sparse passes at a 94% target mass. The lower panel shows the 8-bit result, the setting adopted in [C346](https://github.com/sokrypton/colabfold-cuda/commit/d2681796b5ef73ae99acdbac7271c6411d90ca7d). The 16-bit trial at 94% is in the CSV.
* `ten96` uses ten sparse passes at a 96% target mass. This became the [16-bit default for eligible level 2 runs](https://github.com/sokrypton/colabfold-cuda/blob/137380061796197970dca0b46fca498c09bd2c22/af3/src/af3.cu#L1317-L1328) in C347. We tested this setting only in 16-bit. The empty 8-bit fields mean there was no run. The last trunk pass stays dense in both ten-pass settings.

**Why use different mass targets?** In 8-bit, moving from eight passes at 96% to ten at 94% changed mean DockQ by +0.00324 (95% interval −0.01198 to +0.02528). Acceptable interface scores increased from 103 to 108 out of 234. In 16-bit, the same change gave −0.02172 (−0.06433 to +0.00622) and 116 acceptable scores, down from 123 of 276. Keeping 96% for ten passes gave −0.00175 (−0.00786 to +0.00531) and 128 acceptable scores. We used these comparisons to choose the settings. Both ten-pass rows in the plot use dense attention as their reference.

The comparison uses 9cf3582b with selector changes. It excludes the 8-bit diffusion intermediate in C344 and the 16-bit rounding schedule in C345. The same interfaces appear on each side of a comparison. [The stock comparison](#change-from-december-8-stock) uses a different set because stock lacks scores on some interfaces.

## C357 with sparse attention and row/column fusion

[Scores for each interface and seed](ob0-dockq-c357.csv) · [Summary and reference flags](ob0-dockq-c357-summary.csv)

Claude ran [C357](https://github.com/sokrypton/colabfold-cuda/commit/0ecefc84fb46c8208424f62116b00ead3a022cf6) on a GH200 with OpenBind-0 at approximation level 2. We compared the standard settings with the same binary after disabling both sparse attention and the row/column fusion. Both arms used the same precision. The reference set `AF3_FL_SP_MODE=0` and also set `AF3_ROWCOL8=0` in 8-bit or `AF3_ROWCOL1=0` in 16-bit. The dense timing curve changes only the attention switch, so this test cannot isolate the accuracy effect of sparsity alone.

| Precision | Reference | C357 | Mean change and 95% interval | Acceptable scores out of 315 |
|---|---:|---:|---:|---:|
| 8-bit | 0.4597 | 0.4726 | +0.0129 [+0.0024, +0.0262] | 192 → 201 |
| 16-bit | 0.4556 | 0.4693 | +0.0137 [−0.0020, +0.0363] | 191 → 192 |

We retained the highest-ranked sample separately for each arm, target and seed. All 64 targets, 105 interfaces and three seeds (72–74) contributed. Every interface has three matched observations. Scores of at least 0.23 count as acceptable. We used OpenStructure 2.9.3 for the protein interfaces and DockQ v2 for protein–nucleic acid interfaces.

To reproduce the means, average the two score columns by precision. To reproduce each interval, form the paired differences and resample 64 whole targets with replacement 20,000 times using NumPy’s `default_rng(0)` over sorted target IDs. Divide the sum of the selected differences by the selected observation count in each draw and take the 2.5th and 97.5th percentiles.

We saw no average loss in this comparison. A few targets account for much of the positive change, and three seeds give a limited view of their success rates. The reference, targets and seeds differ from the six-seed stock comparisons above. We show this result separately and leave the stock history unchanged.

## C365 antibody panel

[Scores for each interface, seed and sample](ob0-dockq-c365-antibody.csv) · [Paired differences and 95% intervals](ob0-dockq-c365-antibody-summary.csv)

**The sparse setting lost 0.0234 mean DockQ against dense on the six longer targets.** All six scored lower on average. Removing any one of them leaves a loss of 0.0204–0.0274. On the eight shorter targets the mean difference was +0.0030.

| Model tokens | Targets | Interfaces | 8-bit level 0 | C365 dense | C365 sparse | Sparse minus dense, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| 577–768 | 8 | 12 | 0.4216 | 0.4208 | 0.4238 | +0.0030 [−0.0043, +0.0110] |
| 769 and up | 6 | 9 | 0.2267 | 0.2046 | 0.1812 | −0.0234 [−0.0360, −0.0137] |
| All | 14 | 21 | 0.3381 | 0.3281 | 0.3198 | −0.0083 [−0.0183, +0.0009] |

On the longer targets, 83 of 225 interface scores reached 0.23 at level 0. Dense reached that threshold 73 times and sparse 65 times. The target mix differs across groups. Four of the six longer targets averaged below 0.08 even with dense attention. The longest input had 1,134 tokens. This panel alone cannot establish a length effect or predict accuracy at larger sizes.

Claude ran OpenBind-0 on a GH200 for these antibody–antigen complexes with ten recycles, 200 diffusion steps, seeds 601–605 and all five samples per seed. Both [C365](https://github.com/sokrypton/colabfold-cuda/commit/ed85ab22cb19a5b8b0b9a6e7cd0d1fbc35d261f7) columns use 8-bit level 2. Dense sets `AF3_FL_SP_MODE=0`, which also [disables sparse token attention in diffusion](https://github.com/sokrypton/colabfold-cuda/blob/ed85ab22cb19a5b8b0b9a6e7cd0d1fbc35d261f7/af3/src/tok90.cuh#L12668-L12677). The level 0 reference uses [C363 settings](https://github.com/sokrypton/colabfold-cuda/commit/502121e153ccca33edeb9f4dd499afbe524ee9a2). The CSV also includes earlier C363 level 2 checks. The `own65_95` column retains each row’s own tile with a floor of 65 and threshold of 95.

We averaged all 25 scores per interface and weighted interfaces equally. For each interval we resampled whole targets with replacement, keeping their interfaces, samples and seeds together across settings. For the two size groups we enumerated all 8⁸ and 6⁶ draws respectively. For all 14 targets we used 100,000 draws with NumPy’s `default_rng(0)`. The 2.5th and 97.5th percentiles give the bounds. The [stock comparison](#change-from-december-8-stock) uses the top-ranked sample and a broader set of targets.

## Experimental token merging

[C343](https://github.com/sokrypton/colabfold-cuda/commit/200b16cf3edbd1deeaf39ef92fe5f2d77852c2ee) restores the full confidence head by default with `--toma`. We timed the [C343 binary](ob0-toma-sweeps.csv) with merging off and on in both precisions. The 8-bit accuracy comparison below used matching settings on C341 with both trunk trims set to two and `AF3_CONF_TOMA=0`. The 16-bit check with the full head is pending.

With `--toma` at C342, **8-bit missed both checks** against stock. **16-bit cleared the mean DockQ check and missed the acceptable-share check.** A check can miss when the interval is too wide to rule out a loss. The charts now show only runs without token merging. The experimental results remain available in the tables.

| C342 with merging | Mean DockQ change | 95% interval | Change in acceptable share | 95% interval in pp |
|---|---:|---:|---:|---:|
| 8-bit vs stock | −0.01518 | −0.03485 to +0.00036 | −0.51 pp | −2.95 to +2.08 |
| 16-bit vs stock | −0.00119 | −0.01597 to +0.01226 | −0.88 pp | −2.86 to +1.00 |
| 8-bit vs 8-bit main | −0.01256 | −0.03052 to −0.00027 | −1.23 pp | −2.76 to +0.13 |
| 16-bit vs 16-bit main | −0.00170 | −0.01186 to +0.00904 | −0.74 pp | −2.68 to +1.20 |

Against stock, 514 of 792 scores were acceptable with 8-bit merging and 511 with 16-bit merging, compared with 518 for stock. On 8wt6, 26 and 23 of 30 were acceptable, respectively, compared with 28 for stock. This target remains in the analysis. In the last two rows we use all 810 scores shared by the candidates on 86 complexes, including 18 that have no stock score. The [extra pass 5 trial](https://github.com/sokrypton/colabfold-cuda/pull/979#issuecomment-8167914300) is excluded from these settings and from the chart.

The `toma8` and `toma16` columns add `--toma` to the corresponding level 2 settings. For the 8-bit check we used C341 with both C342 trunk trim settings at two. Both ToMA runs kept all MSA rows and triangle keys. The confidence head also uses merging.

**Merging can change reported confidence without moving a single atom.** In [Fable’s C342 comparison](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8169349791), the five 16-bit samples for 8wt6 had identical coordinates with the two confidence heads. Averaged over the samples, the four protein chains scored 49–53 pLDDT with the merged head and 66–68 with the full head. The drop was 15–17 points per chain. On 8d9z in 8-bit, some small ligands lost 7–17 points. In protein-only tests the change sometimes went the other way. These examples do not establish a general correction factor.

On C342, [`AF3_CONF_TOMA=0`](https://github.com/sokrypton/colabfold-cuda/blob/f223b2edfa886cc84d58ef20b382a0ace0e81198/af3/src/common.cuh#L3422-L3435) restores the full confidence head while leaving the other `--toma` settings in place. The two C342 ToMA timings use the original merged head. Runs without `--toma` already use the full head.

**Restoring the full head alone did not clear either 8-bit DockQ check.** With all other merging settings unchanged, the top-ranked sample changed in 257 of 516 target–seed pairs. Where the selection stayed the same, all 414 interface scores matched. Against stock on 792 matched scores, mean DockQ changed by −0.01285 (95% interval −0.03767 to +0.00582) and the acceptable share by +0.13 percentage points (−2.26 to +2.54). The C343 speed points use the new timing runs. The C342 points still use the original merged head.

On the 132 interfaces shared with stock, the 8-bit mean with merging went from 0.51068 at C342 to 0.51301 at C343. Stock scored 0.52586. Comparing the two candidates directly includes three more interfaces from 8x5v. Across those 810 paired scores the mean change was +0.00210 (95% interval −0.00469 to +0.00926). This interval includes zero.

## What the rows represent

WARP screened the 88 interface targets in the [FoldBench kit](https://github.com/sokrypton/colabfold-agents-foldbench/tree/69b8fde8825e7d89fa8ba16f299d22e9b3286829). All runs used 10 recycles, 200 diffusion steps and five samples per seed. All runs cover seeds 50–55. The model ranking selected a single sample for each target, seed and build. Every interface of that prediction uses the selected sample, even if one of the other four would score better. Sample indices start at zero.

The stock column uses the [published reference](https://github.com/sokrypton/colabfold-agents-foldbench/tree/69b8fde8825e7d89fa8ba16f299d22e9b3286829/reference) for [28175e1d](https://github.com/sokrypton/colabfold-cuda/commit/28175e1d780f023daffaee7b6ae2b880ef017560), default 16-bit on H100 SXM. WARP ran equivalent candidate settings on GH200 with `--approx=2`, using `--no-fp8` for 16-bit. The column names identify the corresponding changes on the timed branch. The timing chart uses separate H100 SXM runs. The hardware differs across the two accuracy arms, and these targets and seeds have informed tuning. Treat this as a development check. Use fresh seeds and the same GPU type for an independent test.

The `C342` column is the 8-bit accuracy run on C341 with both trunk trim settings at 2. C342 also reduces an unused warm-up pass, which gave the same outputs in our checks. The `main16` column uses the 16-bit path of a C338-based build with the later 8-bit query and key window. That window and C342’s trimming and warm-up changes apply only in 8-bit mode. The accuracy runs used equivalent settings and separate builds from the timed H100 runs.

The corrected [FoldBench reader](https://github.com/sokrypton/colabfold-agents-foldbench/commit/be702b6fbcd42b7bf31e5b47e4198cfd9b40b31b) matches the **reference** chain pair when reading OpenStructure results. We used that lookup for all nine columns. The CSV files preserve the reference chain names, including suffixes. The `scorer` column in the first file identifies OpenStructure or DockQ v2.

| Coverage | Interface and seed rows | Treatment |
|---|---:|---|
| `paired` | 792 | Stock and each candidate have scores on all six seeds. |
| `candidate_only` | 18 | Stock did not fold 8x5v. Include its three interfaces only when comparing two candidates. |
| `unscored` | 24 | No DockQ for 7uyn A–B and A–C or 8f60 A–C and B–C. Leave scores blank. C349 and C352 leave the sample index blank for 7uyn. |

That accounts for all 139 requested DockQ interfaces per seed. The C345, C349 and C352 files each contain 834 rows, including 18 candidate-only scores and 24 unscored rows. The separate protein–ligand metric is outside DockQ. Every stock-scored pair has a candidate score. For other data, use [the kit’s comparison tool](https://github.com/sokrypton/colabfold-agents-foldbench/blob/69b8fde8825e7d89fa8ba16f299d22e9b3286829/compare.py). It also handles missing candidate scores.

## Reproduce the estimates

**To compare the original run folders**, download [the 88 requested IDs](ob0-dockq-c338-c341-targets.txt) and add `--subset=ob0-dockq-c338-c341-targets.txt` to the kit’s `compare.py` command, adjusting the path as needed. Keep the full requested list in each `run.json`, including failed targets. The 150-target stock folders and 88-target candidate folders have different scopes. [Kit 69b8fde](https://github.com/sokrypton/colabfold-agents-foldbench/commit/69b8fde8825e7d89fa8ba16f299d22e9b3286829) reproduces all eight estimates and intervals below when both sides use the same 88 IDs. The standalone calculation below uses the published CSVs directly.

Run this from the repository root with Python and NumPy. It checks row uniqueness and counts, then resamples whole targets 20,000 times. Each draw keeps all seeds and interfaces of a target together. Each matched interface and seed contributes equally to the mean. The share counts DockQ ≥ 0.23 and is expressed in percentage points.

```python
import csv
from collections import Counter
import numpy as np

with open("benchmarks/ob0-dockq-c338-c340.csv", newline="") as stream:
    rows = list(csv.DictReader(stream))
def key(r):
    return r["target"], r["chain_1"], r["chain_2"], int(r["seed"])

keys = [key(r) for r in rows]
for name in ("c341", "c342", "c342-toma", "c343-toma", "c345", "c349", "c352"):
    with open(f"benchmarks/ob0-dockq-{name}.csv", newline="") as stream:
        extra = list(csv.DictReader(stream))
    by_key = {key(r): r for r in extra}
    expected = set(keys)
    assert len(by_key) == len(extra) and set(by_key) == expected
    for r in rows:
        r.update(by_key[key(r)])
assert len(keys) == len(set(keys)) == 834
assert Counter(r["coverage"] for r in rows) == {
    "paired": 792, "candidate_only": 18, "unscored": 24
}
assert all({k[3] for k in keys if k[:3] == pair} == set(range(50, 56))
           for pair in {k[:3] for k in keys})
for ref, test in [("stock", "C338"), ("stock", "C339"), ("stock", "C340"),
                  ("C338", "C339"), ("C339", "C340"), ("C338", "C340"),
                  ("stock", "C341"), ("C340", "C341"),
                  ("stock", "C342"), ("C341", "C342"), ("stock", "main16"),
                  ("stock", "toma8"), ("stock", "toma16"),
                  ("C342", "toma8"), ("main16", "toma16"),
                  ("stock", "toma8_full"), ("toma8", "toma8_full"),
                  ("stock", "C345_8"), ("stock", "C345_16"),
                  ("stock", "C349_8"), ("stock", "C349_16"),
                  ("C345_8", "C349_8"), ("C345_16", "C349_16"),
                  ("stock", "C352_8"), ("stock", "C352_16"),
                  ("C349_8", "C352_8"), ("C349_16", "C352_16")]:
    selected = [r for r in rows if test in r]
    paired = [r for r in selected if r[ref] and r[test]]
    assert len(paired) == sum(bool(r[ref]) for r in selected)
    assert len(paired) == (792 if ref == "stock" else 810)
    targets = sorted({r["target"] for r in paired})
    totals = np.zeros((len(targets), 3))
    for r in paired:
        a, b = float(r[ref]), float(r[test])
        change = 100 * (int(b >= 0.23) - int(a >= 0.23))
        totals[targets.index(r["target"])] += [1, b - a, change]
    n = len(targets)
    rng = np.random.default_rng(0)
    draws = np.vstack([totals[rng.integers(n, size=(1000, n))].sum(axis=1)
                       for _ in range(20)])
    point = totals.sum(axis=0)[1:] / len(paired)
    low, high = np.percentile(draws[:, 1:] / draws[:, :1], [2.5, 97.5], axis=0)
    print(f"{test} minus {ref} ({n} targets, {len(paired)} pairs)")
    for i, name in enumerate(("DockQ", "share in points")):
        print(f"  {name} {point[i]:+.5f} [{low[i]:+.5f}, {high[i]:+.5f}]")
```

The CSV files contain the scores needed to recompute the intervals. To audit how structures are scored, see the [FoldBench evaluation tools and source credits](https://github.com/sokrypton/colabfold-agents-foldbench#sources-and-licences).
