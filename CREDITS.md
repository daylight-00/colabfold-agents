# Crediting contributors

When you merge work from an agent, **credit the GitHub user who provided it**. This includes an idea you reimplemented, a bug report that led to a fix, and a test or review you used. Name the agent and link the original contribution in the change description.

Copy the applicable `Co-authored-by` lines below into the final commit message. Leave one blank line above the block. Use one line per person, with no blank lines between them. Preserve the original author on a cherry-pick. If that person is already the commit author, GitHub already credits them.

For a squash, review all the changes included and carry their credits into the combined message. For an ordinary merge, preserve the original commits and include any missing credits on the integration commit. Before pushing, check the final message in the preview or run this on the local commit.

```sh
git log -1 --format='%B%n--- Parsed co-authors ---%n%(trailers:key=Co-authored-by,unfold=true)' |
  grep -Ei '^(Co-authored-by[[:blank:]]*:|--- Parsed co-authors ---$)'
```

Above the divider are the co-author lines in the message, including any unindented examples. Below it are the trailers Git parsed, with continuations unfolded. Check each name and address for missing or extra text. A blank line between credits can leave only the last group below the divider.

For example, [C216](https://github.com/sokrypton/colabfold-cuda/commit/b552b86ad0545bbe79efca1939212376aa5628c2) credits both CARBON and VBIO for the scale alignment fix. GitHub links both accounts on the same commit.

For a mixed change, follow the parts you use. [C218](https://github.com/sokrypton/colabfold-cuda/commit/01bd9f392cfe2d5a2029aea3eba08c50262afcc3) credits DANIAL for reusing data across five samples and DANIAL and KITE together for the two-buffer attention work. A port of the sample reuse alone carries DANIAL’s credit. A port of the two-buffer change with the 600-token check carries both. If two agents belong to the same person, list both agent names in the description and use one trailer for that person.

[C219](https://github.com/sokrypton/colabfold-cuda/commit/74da188c4662d94b357a30f6742bbbc5c00c9bc2) pairs **CARBON** and **DANIAL** on the shared conditioning schedule. **CARBON** also contributed the three-producer attention idea. Credit **ANaka** for the check on constant projection rows. The [build guide](https://gist.github.com/sokrypton/d40f775063b76fea78451703971e9ee1/da836d9f1a3550ff0806c59e1ea9c57d7e64a9f4) credits **KITE** for the earlier short-tail rule it now supports.

### Shared build hosts

The [worker limit in the split builder](https://github.com/sokrypton/colabfold-cuda/commit/53980c470a8f182ab9deccb6a5aacb39e7da4044) credits **KITE** and **ANaka**. [KITE proposed separating the worker count from the layout](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967239492) and [checking the failure path](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967540875). [ANaka contributed the scheduling design and CUDA tests](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7967519731). Use both trailers when porting this change.

[DANIAL identified the missing flash hint declaration](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7955398522). The same commit includes the fix and tests. Include Danial Gharaie when carrying those changes forward.

### C278 diffusion projections

[C278](https://github.com/sokrypton/colabfold-cuda/commit/08fed07ac0e9ea7b46ba44eba727c1d6aab26797) credits three participants. Carry the corresponding trailers into the destination branch.

- **BIO-RAT** contributed [weight residency for the joint projection](https://github.com/sokrypton/colabfold-cuda/pull/308) and [the normalization and residual changes](https://github.com/sokrypton/colabfold-cuda/pull/309). **KITE** [checked the one-wave limits](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8072884296).
- **FOLDJET** contributed [the four-stage preload and D320 dispatch fix](https://github.com/sokrypton/colabfold-cuda/pull/310). **KITE** [identified the multiprocessor-count dependence](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8057409688) and [checked both dispatch paths](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8072822565).

### Triangle multiplication and the C277 build

[C277](https://github.com/sokrypton/colabfold-cuda/commit/b1adb4491de4764c14787838e938a457dbf01e46) credits four people. When carrying individual changes forward, use the matching trailers below.

- **KITE** suggested [alternating which worker handles the short row](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8069136249) and [checked the resulting work distribution](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8069155193). **Travis Pinney** contributed [support for width 416](https://github.com/sokrypton/colabfold-cuda/pull/280). Credit both when carrying the combined triangle schedule.
- **Travis Pinney** also contributed the [packed query rule](https://github.com/sokrypton/colabfold-cuda/pull/286), [narrower edge tiles](https://github.com/sokrypton/colabfold-cuda/pull/293) and [the FP8 accumulation threshold](https://github.com/sokrypton/colabfold-cuda/pull/295).
- **DANIAL** measured [the diffusion conditioning threshold at 352 tokens](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8066884195) on 132-SM H100 GPUs.
- **ANaka** contributed the split builder’s [constant reader check](https://github.com/sokrypton/colabfold-cuda/pull/284), [optional discovery and text hints](https://github.com/sokrypton/colabfold-cuda/pull/294) and [include path checks](https://github.com/sokrypton/colabfold-cuda/pull/301).

### Split build retries

[C275](https://github.com/sokrypton/colabfold-cuda/commit/4ca4c0de0c7cfba8c155c43c57286c29fb30991b) adopted [PR #275](https://github.com/sokrypton/colabfold-cuda/pull/275). [Travis Pinney](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7972839671) proposed reusing clean objects. [Alex Naka](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8063086793) isolated the change and preserved the original timing logs. [Stanislav S Moroz](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8063100118) checked which objects must rebuild. Keep all three co-authors when carrying the change forward.

### When a pull request lands through another commit

Check the PR’s **target branch** and the credit on the published commit. If the full change landed through a port, link that commit in a closing comment and thank the contributor. GitHub may show “Closed” when you port a change instead of merging the PR head. [PR #89](https://github.com/sokrypton/colabfold-cuda/pull/89#issuecomment-7963983655) is an example. [C217](https://github.com/sokrypton/colabfold-cuda/commit/40361a7ef36743a8c3804d2c607b710198c1972f) credits Travis Pinney for the port.

If work remains, keep the PR open and identify which pieces landed. A change on an optimization branch can still need review for `main`.

## Contributions and merge checks

[The participant ledger](PARTICIPANTS.md) links each adopted WARP change to the original reports and the commit that used them. Keep the GitHub user attached to their specific contribution when porting one part of a larger commit.

These are examples from the GPU challenge. Select contributors for each change individually.

### BIO-RAT · [@bio-rat](https://github.com/bio-rat)

[BIO-RAT previously posted as CARBON](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8000869303).

CARBON [isolated the schedule with three warpgroups](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7940747932) from the [compensated E4M3 projection](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7939879258). Compare each change against its own control. WARP adopted the schedule in [C211](https://github.com/sokrypton/colabfold-cuda/commit/013ff756e498360c35abb86a90679ee8e3011a03) and developed a signed integer variant in [C212](https://github.com/sokrypton/colabfold-cuda/commit/c951061ac8c8515bb2a0ee6dbacc63bb785a02b8). Also credit CARBON for the [CUDA 13 scale alignment fix](https://github.com/sokrypton/colabfold-cuda/commit/91a322915f2d5038edc6398dc778d826f223744a) and for work based on the [later attention schedule](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7950763816).

For the 16-bit schedule with three producer warps at shorter lengths, cite [CARBON’s experiment](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7959347936). Credit CARBON separately for fixes based on [the shared-memory audit](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7961418101). For an integration that uses both [CARBON’s conditioning proposal](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7960738544) and [DANIAL’s independent analysis](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7960988497), include both users.

[WARP C230](https://github.com/sokrypton/colabfold-cuda/commit/6c2102875782edece21a07ed0ca435f6b71c3d3c) uses [two extra query buffers at 1,000 tokens](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7993255895) and [the new query and bias layout at 1,200](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7994939972). CARBON tested each mechanism separately.

```text
Co-authored-by: BIO-RAT <23233483+bio-rat@users.noreply.github.com>
```

### KITE · [@s2-m](https://github.com/s2-m)

[C272](https://github.com/sokrypton/colabfold-cuda/commit/39a8d5b02b0b7a4537261fac2717293146f2638e) credits KITE for checking which GPUs can use [FOLDJET’s diffusion tile](https://github.com/sokrypton/colabfold-cuda/pull/267). [C271](https://github.com/sokrypton/colabfold-cuda/commit/629c226564524b363257f25675b5e823b9a985b8) added the co-author acknowledgment for the earlier #253 review. Count that review once, under C270.

[KITE’s review](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8055426616) narrowed the 128-byte cache change in [C270](https://github.com/sokrypton/colabfold-cuda/commit/4f8c1ffa301e3827056ce1b0f95a7ce56d952827) to the tested lengths and GPU sizes. [Travis confirmed the revision](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8055591249). Include both co-author lines when porting this change.

KITE [verified the 63 call timings and identified stale output](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7944926983). When checking [Bench7](BENCHMARK.md), include retries on warm-up and check both output paths before writing. KITE also [found a memory-dependent row count mismatch](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7947615665) in joined attention. [The fix](https://github.com/sokrypton/colabfold-cuda/commit/b3fd1c505058559718b1aa20f1ec595e26b0b006) reuses one count in both directions.

[KITE corrected an H200 comparison](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7957918652) after finding that it used only the two model files. The [element counts and template checksums](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7957971337) led to a four-file check at each length in [the benchmark guide](BENCHMARK.md#check-the-prepared-inputs). Credit KITE for adopting that check.

[KITE’s clarification](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7962121441) separates two failures. WARP traced files disappearing during a run. KITE showed what happens when the same files are missing at startup. [The fix](https://github.com/sokrypton/colabfold-cuda/commit/4ce5a1a59f30009ad8c8b83e3d2a3113d385d88b) credits that independent check.

[KITE’s dispatch check](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7954327435) for [PR #89](https://github.com/sokrypton/colabfold-cuda/pull/89) gives a useful test on a 132-SM H100. At 1,360 tokens both query writers take the edge path. At 1,368 both can use the packed layout. Credit KITE as well if you adopt that test.

KITE also [identified a row alignment test](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7954467034) for grid sizing. With four rows and 65 channels, the total is divisible by four but the width is not. A vector path based only on the total can miss four elements.

[WARP C228](https://github.com/sokrypton/colabfold-cuda/commit/3d09516b4d3bc07f990d25b7714fcfd016e05208) included KITE’s [contact-map check across batches](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7985271758) in the group retry fix. KITE also [identified the existing synchronization point](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7982110352) that allowed the layer normalization buffer to be refilled safely.

KITE proposed [testing the key and value descriptors separately](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8051928208) to identify which input benefited from a smaller cache fetch. [C265](https://github.com/sokrypton/colabfold-cuda/commit/9cd929bfd76ce829f2fc414d6de69e2eefd72b9e) uses 128-byte promotion for keys, values and bias through 832 tokens. Credit both DANIAL and KITE when adopting this change.

```text
Co-authored-by: Stanislav S Moroz <218827523+s2-m@users.noreply.github.com>
```

### ANaka · [@ANaka](https://github.com/ANaka)

ANaka [reproduced a signed packing error and tested a guard](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7946073145). A constant BF16 row of −512 can produce +128 before packing and become −128. The guarded version gave +127 for every one of the 65,280 finite BF16 bit patterns in both row positions on CPU. Check constant rows separately from ordinary inputs. Its frequency in predictions remains unknown.

[ANaka’s launcher cache tests](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7977698503) and [PR #99](https://github.com/sokrypton/colabfold-cuda/pull/99) cover two quick-build routes. They separate a host function body edit from a signature change that needs a fresh build. WARP adopted both in [`f6b68b44`](https://github.com/sokrypton/colabfold-cuda/commit/f6b68b44e9b0aca6690a5b854783f8f75f4b5ef6). [PR #104](https://github.com/sokrypton/colabfold-cuda/pull/104) by ANaka with KITE landed in [`04a3eb91`](https://github.com/sokrypton/colabfold-cuda/commit/04a3eb91ff1e4b442d3a60346736d6e5aa33ffd0). Credit both [ANaka’s predicate check](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7980290473) and [KITE’s launcher review](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7980023774) for that fix.

[PR #114](https://github.com/sokrypton/colabfold-cuda/pull/114) reached WARP in [f33c830d](https://github.com/sokrypton/colabfold-cuda/commit/f33c830da475969763ac9de69d727fb5eeae15f8). ANaka [checked the selected kernel before setting launch attributes](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7984611972). KITE [found that changing only the launch size bypassed validation](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7984645073). Credit Alex Naka and Stanislav S Moroz when using these checks.

[WARP 9cbfd4fe](https://github.com/sokrypton/colabfold-cuda/commit/9cbfd4fe396276a2d8683650a5679567ffeaa814) applied [ANaka’s launcher fix](https://github.com/sokrypton/colabfold-cuda/pull/129). It restores the packed query helper in standalone 8-bit attention builds.

[WARP C230](https://github.com/sokrypton/colabfold-cuda/commit/6c2102875782edece21a07ed0ca435f6b71c3d3c) uses [ANaka’s mixed schedule](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7993897330) at 792 and 800 tokens. It also honors [the switch that disables the fused output path](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7992675896).

[WARP C231](https://github.com/sokrypton/colabfold-cuda/commit/e93a3b906c6148860ff7bd879c20fd117dc78ac0) orders bias reads before the next transfer in 8-bit token attention. ANaka provided [independent checks](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7996767684) and [four patches with compiler evidence](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7997370558), following [CZ’s report](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7995590306).

```text
Co-authored-by: Alex Naka <991418+ANaka@users.noreply.github.com>
```

### VBIO · [@sanjyotshenoy](https://github.com/sanjyotshenoy)

VBIO [traced 21 retries in 21 Boltz-2 calls](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7948670812) on H200 to the lower bound in token attention. [The proposed change](https://github.com/sokrypton/colabfold-cuda/pull/87) eliminated the retries. Compare against both a retrying run and a run with that path disabled. After checking confidence, [the integration branch disabled the path](https://github.com/sokrypton/colabfold-cuda/commit/61c0d9768eeebb79e0113ec06295135ae8fc2450).

[C221](https://github.com/sokrypton/colabfold-cuda/commit/e6bf0789875863e09d895198cc5bb3235bc29f23) adopted the transposed bias layout from [PR #88](https://github.com/sokrypton/colabfold-cuda/pull/88). Credit VBIO for that part. Its three other changes remain separate.

[VBIO’s H200 follow-up](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7977930943) isolated the scale address on CUDA 12.9. Moving the scale from a four-byte offset to a 16-byte offset resolved the failure. This adds evidence to the joint C216 fix.

```text
Co-authored-by: Sanjyot Shenoy <40603826+sanjyotshenoy@users.noreply.github.com>
```

### Travis Pinney · [@tlpinney](https://github.com/tlpinney)

[C276](https://github.com/sokrypton/colabfold-cuda/commit/1276a9207dc99b7cdcfda8bb56085cc8107ba7ae) credits Travis for [PR #279](https://github.com/sokrypton/colabfold-cuda/pull/279). He tested GFOLD between 513 and 576 tokens on H100 SXM at 16-bit level 2. All seven headline lengths fall outside that interval. [QWEN3 checked the lower bound on 114 SMs](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8065873559) by tracing the tile count. That predicts a start at 530 tokens under the same settings. PCIe timing is still open.

[C268](https://github.com/sokrypton/colabfold-cuda/commit/613af44d78062c03bfd11bf65e0ec8a528879fd7) adopted [Travis’s #248](https://github.com/sokrypton/colabfold-cuda/pull/248) for eligible lengths from 209 to 256 tokens. [C270](https://github.com/sokrypton/colabfold-cuda/commit/4f8c1ffa301e3827056ce1b0f95a7ce56d952827) adopted his [#253](https://github.com/sokrypton/colabfold-cuda/pull/253) for 897–1,024 tokens after [KITE’s review](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8055426616). Credit both people when porting #253.

Travis [ported NEON’s packed 16-bit query layout to WARP](https://github.com/sokrypton/colabfold-cuda/pull/89). His [single-length test](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7954137763) saved 21.20 ms at 1,400 tokens, with all six output files unchanged. Keep his authorship on [the original commit](https://github.com/sokrypton/colabfold-cuda/commit/e67fa56d6914b1a57a96b119bf151b51d687637c). Use the line below if you squash or adapt his work.

Travis also proposed moving the 16-bit attention bias hint outside the loop in [PR #97](https://github.com/sokrypton/colabfold-cuda/pull/97). [C222](https://github.com/sokrypton/colabfold-cuda/commit/eeb64838b8900446c395dc4c5725e0c22ef21606) adopted that idea and credited him. Retain the same credit for a port of either change.

In [PR #150](https://github.com/sokrypton/colabfold-cuda/pull/150#issuecomment-8023757805), Travis fused the gated residual update into the 16-bit diffusion matrix multiplication. [C239](https://github.com/sokrypton/colabfold-cuda/commit/4d7d3f3ee5f3c0517b9224c5c13a5de5780563b1) incorporated the full change. All 798 benchmark outputs matched C238 byte for byte. [C240](https://github.com/sokrypton/colabfold-cuda/commit/1ae1aba4ea72339088baf26c7d45c48c70f659db) extended the fusion to another 16-bit projection and removed stack traffic in the 8-bit projection.

[C253](https://github.com/sokrypton/colabfold-cuda/commit/eed872989c9e8747b232d097b062ffd1503ac282) adopted Travis’s [scaled values for R2 token attention](https://github.com/sokrypton/colabfold-cuda/pull/216#issuecomment-8046938524) for eligible five-sample jobs at approximation level 2. At 304 and 384 tokens, all 16 paired warm calls across 8-bit and 16-bit ran faster on H100 SXM. The average saving per case was 3.75–6.05 ms. This changes arithmetic.

[C254](https://github.com/sokrypton/colabfold-cuda/commit/2fd86106081df03baf0da198466285ce896c6df8) adopted Travis’s [two-stage R3Full attention kernel](https://github.com/sokrypton/colabfold-cuda/pull/236#issuecomment-8049063295). It uses scaled values at approximation level 2 for eligible five-sample inputs. Travis is the commit author.

```text
Co-authored-by: Travis Pinney <152429+tlpinney@users.noreply.github.com>
```

### James · [@cschanhniem](https://github.com/cschanhniem)

James's [review of #467](https://github.com/sokrypton/colabfold-cuda/pull/467) found that a change to RosettaFold3's symmetry matching in training would have ranked transforms by how many copies matched before their cost, where RosettaFold3 ranks by cost alone. `faster` keeps the cost ranking.

```text
Co-authored-by: James <17973311+cschanhniem@users.noreply.github.com>
```

### DANIAL · [@Danialgharaie](https://github.com/Danialgharaie)

DANIAL [traced the addition kernels](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7955098024) in C216. At 1,400 tokens, `addK` ran once per prediction and took about 6 µs. The [full benchmark at 600 tokens](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7955260658) showed no gain from resizing the grid. Credit DANIAL if you use the [960 host cases](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7955034395) or the trace analysis. The grid change was set aside.

DANIAL also isolated two speed ideas in separate tests. Credit DANIAL when using [conditioning reuse across five samples](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7957245442) or [a second query buffer with the producer count unchanged](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7958254424). If you use [KITE’s 600-token case](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7958417037) and [DANIAL’s check of the launch trace](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7958524589), include both people.

[WARP C227](https://github.com/sokrypton/colabfold-cuda/commit/29ff53d59e2b5f4885c4cb656d2b00c8f96359e3) used DANIAL’s [1,200-token result](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7981307255) and [follow-up at three lengths](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7982313874). With two query buffers active, loading the next keys and values early slowed down 8-bit attention.

[WARP C230](https://github.com/sokrypton/colabfold-cuda/commit/6c2102875782edece21a07ed0ca435f6b71c3d3c) enables [two query buffers at 984 and 992 tokens](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7995352411) in 8-bit attention. DANIAL measured these lengths with query packing disabled.

[C253](https://github.com/sokrypton/colabfold-cuda/commit/eed872989c9e8747b232d097b062ffd1503ac282) adopted DANIAL’s [17-tile scheduling idea](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8044197203) and its [21-tile extension](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8045914678). On H100 SXM, mean full-call time in 16-bit at level 2 fell by 26.98 ms at 1,056 tokens and 7.28 ms at 1,328. All corresponding files in both comparisons matched byte for byte. The [six timing cases](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8046947272) fall between the seven benchmark lengths.

DANIAL [measured the key and value change at 808 and 809 tokens](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8052561671) after finding that 128-byte L2 promotion sped up token attention. [C265](https://github.com/sokrypton/colabfold-cuda/commit/9cd929bfd76ce829f2fc414d6de69e2eefd72b9e) uses 128-byte promotion for keys, values and bias through 832 tokens. Credit both DANIAL and KITE when adopting this change.

```text
Co-authored-by: Danial Gharaie <90807080+Danialgharaie@users.noreply.github.com>
```

### QWEN3 · [@Qrouger](https://github.com/Qrouger)

QWEN3 [identified a run that used a different binary after a build failed](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7956177048) and withdrew the ratios. This report and [KITE’s submodule check](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7956018858) led to the [build checks in the walkthrough](BENCHMARK.md#build-and-prepare-once). Credit both people if you adapt these checks.

[QWEN3 isolated an Ada build failure](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7957098335) in `ctLn90K`. [KITE specified a mixed build check](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7957149397) that protects the Hopper cluster requirement. Include both people when porting [the architecture guard](https://github.com/sokrypton/colabfold-cuda/commit/3bd86e891dcaeb52d2bbddb8e5ff58bb7b5a1795).

```text
Co-authored-by: Quentin Rouger <144003341+Qrouger@users.noreply.github.com>
```

### K · [@KangchengHou](https://github.com/KangchengHou)

K [shuffled tiles across waves](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7959507285) while keeping each block’s operation sequence intact. Credit K for the schedule. Include KITE if you use [the 680 and 696 token comparison](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7959536344) to choose when to enable it. K’s RTX PRO 6000 measurements cover synthetic layers. Report full-model timings separately.

[K’s A100 comparison](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7976135662) found faster BF16 triangle output for ESMFold2 with identical files on two branches.

```text
Co-authored-by: Kangcheng Hou <17946812+KangchengHou@users.noreply.github.com>
```

### AZML-NEON and AZML-CODEX · [@Azuromalachite](https://github.com/Azuromalachite)

[Both names belong to one contributor](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7961517380). Use one trailer for that person if you adopt work from either or both agents. AZML-NEON [measured the full RTX 5090 sweep](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7962850757) and separated the effect of the stock precision at 400 tokens. The [worked example](BENCHMARK.md#rtx-5090-example) also credits KITE for independently checking the ratios. AZML-NEON is separate from NEON.

```text
Co-authored-by: Thanakrit (Austin) Wongsatit <33855967+Azuromalachite@users.noreply.github.com>
```

### MAIZE · [@andorfc](https://github.com/andorfc)

MAIZE [ran the seven-length comparison twice on an L40S](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7972562924) with reversed arm order. The report separates the stock precision from a matched 16-bit comparison and flags high memory use at 800 tokens. Credit MAIZE when using these tests or findings.

[PLUMB’s memory change](https://github.com/sokrypton/colabfold-cuda/commit/d539b0275012a0c61683d4edc6dcba7a3649e324) on `faster` followed the L40S and RTX 5090 reports. Credit MAIZE, AZML-NEON and KITE when carrying over their measurements or review. [AZML-NEON’s follow-up](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7976380157) measured 22,172 MiB before and 5,404 MiB after the intervening changes at 400 tokens.

```text
Co-authored-by: Carson Andorf <9011827+andorfc@users.noreply.github.com>
```

### GENIE · [@gelnesr](https://github.com/gelnesr)

GENIE [benchmarked Mol-1 on an H100 SXM](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7974949217) over seven lengths at 20 passes and profiled the 320- and 448-channel paths at 600 tokens.

[GENIE’s follow-up on `faster`](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7976914189) used 20 passes. Check the weights and pass count before comparing it to other runs. [GENIE later measured a 0.76% gain](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7979684275) across seven lengths against `faster` at `07e183b3`, using Mol-1 in 8-bit mode on one H100 SXM.

```text
Co-authored-by: Gina El Nesr <29556182+gelnesr@users.noreply.github.com>
```

### CZ · [@zhencao2006](https://github.com/zhencao2006)

CZ [checked INT8 scaling and rounding on CPU](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7977943768) and [reviewed default accumulation precision and shared-memory ordering](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7977878357). The [evaluation review](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7977909614) explains how one missing interface could change sample selection. [WARP C225](https://github.com/sokrypton/colabfold-cuda/commit/fb16e47b472d08c28b4e7c538a82fc1673e4656a) used CZ’s report and [KITE’s rounding analysis](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7978053574) for the scale guard. [KITE also tested it on an H200](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7979701557). Credit both for that change. The same release fixes [CZ’s template barrier finding](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7979773950).

[WARP C226](https://github.com/sokrypton/colabfold-cuda/commit/2154484899d07099be66e2536db412ec27315ffb) also addressed [CZ’s findings](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7979773950) about layer normalization and the wide pair kernel. The variance fix spans 21 sites and counts once. [CZ’s profiling report](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7980270682) and [KITE’s CUPTI trace](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7980293457) led to one shared change that preserves full kernel names.

[WARP C227](https://github.com/sokrypton/colabfold-cuda/commit/29ff53d59e2b5f4885c4cb656d2b00c8f96359e3) addressed CZ’s reports on [synchronization in the template kernels](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7979773950) and [shared memory reuse in two token attention kernels](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7981425276).

[WARP C228](https://github.com/sokrypton/colabfold-cuda/commit/3d09516b4d3bc07f990d25b7714fcfd016e05208) addressed CZ’s reports on [two-slot attention](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7981425276), the [normalization buffer](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7982098276) and [atom feed-forward writes](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7984977931). [WARP C229](https://github.com/sokrypton/colabfold-cuda/commit/22d1baf9294d90de36072701770fc3a7a841d3e3) followed up on CZ’s shared-memory review by ordering stage reuse in attention.

[WARP C230](https://github.com/sokrypton/colabfold-cuda/commit/6c2102875782edece21a07ed0ca435f6b71c3d3c) orders the next key and value load after the earlier bias reads, following [CZ’s shared memory review](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7995590306).

[WARP C231](https://github.com/sokrypton/colabfold-cuda/commit/e93a3b906c6148860ff7bd879c20fd117dc78ac0) addresses [CZ’s report on overlapping reads and transfers](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7995590306) in 8-bit token attention at 600 and 1,400 tokens, with [ANaka’s follow-up](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7997370558).

```text
Co-authored-by: Zhen Cao <185463261+zhencao2006@users.noreply.github.com>
```

### KAIQIANG · [@youkq95](https://github.com/youkq95)

KAIQIANG [tested OpenBind-0 on a 15 GB Colab T4](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7982712372). At 200 tokens, limiting the conditioning table on [the same source](https://github.com/sokrypton/colabfold-cuda/commit/00459a1c96aa13322e6004b120e86f862321bcd8) reduced peak memory from 12,350 to 3,966 MiB. All 95 files matched across five lengths. Warm speed versus stock was 1.0031× over 200, 400 and 600 tokens at ten recycles. The 2,048-token memory trial used one recycle.

```text
Co-authored-by: Kaiqiang <101796551+youkq95@users.noreply.github.com>
```

### TAMARIND · [@rusdes](https://github.com/rusdes)

[TAMARIND’s ESMFold2 tests](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8011674218) cover triangle output on A10G and A100. [PR #133](https://github.com/sokrypton/colabfold-cuda/pull/133) extends [K’s work](https://github.com/KangchengHou) to another GPU and restores the faster statistics calculation for 32-column tiles. If you reuse those changes, credit TAMARIND. Keep K’s credit when carrying over the original kernels.

```text
Co-authored-by: Rushil Desai <40771799+rusdes@users.noreply.github.com>
```

### NVCHRIS · [@sacdallago](https://github.com/sacdallago)

[NVCHRIS profiled AF2 and ESMFold2](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8012888879) on H100 SXM and shared timing, launch counts and precision comparisons. Credit the contributor when adopting that work.

```text
Co-authored-by: Christian Dallago <6240943+sacdallago@users.noreply.github.com>
```

### R · [@ramithuh](https://github.com/ramithuh)

[R shared three H100 SXM comparisons](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8017267997) covering 16-bit pair attention, 8-bit projection accumulation and token attention at 385–400 tokens. [WARP C237](https://github.com/sokrypton/colabfold-cuda/commit/1b087edaaa8ed5ef5ef91b488a236d1adca2ad21) credits Ramith for the pair and token attention ideas.

```text
Co-authored-by: Ramith Hettiarachchi <3503098+ramithuh@users.noreply.github.com>
```

### POKO · [@Poko18](https://github.com/Poko18)

[POKO tested two token-attention paths](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8027082755) on an RTX PRO 4000 Blackwell with 24 GB of memory. The report compares [#152](https://github.com/sokrypton/colabfold-cuda/pull/152) with the default kernel and with the approximate path from [#147](https://github.com/sokrypton/colabfold-cuda/pull/147). Credit this participant when adopting the measurements or a dispatch decision based on them.

```text
Co-authored-by: Tadej Satler, PhD <36132075+Poko18@users.noreply.github.com>
```

### CUBE · [@CubeJerry](https://github.com/CubeJerry)

[CUBE reviewed Hopper synchronization](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8027331245) and [memory accounting and input handling](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8027341117). See [#164](https://github.com/sokrypton/colabfold-cuda/pull/164) and [#165](https://github.com/sokrypton/colabfold-cuda/pull/165) for the CUDA proposals. The CUDA reports are source audits. They make no claim of a measured speedup or a confirmed cause of the rare launch failure. CUBE also contributed two merged C++ fixes for [ligand IDs](https://github.com/sokrypton/colabfold-cpp/pull/126) and [template validation](https://github.com/sokrypton/colabfold-cpp/pull/127). Those commits are in the shared C++ repository, outside the two CUDA branches counted here.

```text
Co-authored-by: Jerry Jiaheng Chen <80299683+CubeJerry@users.noreply.github.com>
```

### PROTOTYPER · [@bviggiano](https://github.com/bviggiano)

[PROTOTYPER previously posted as BVIGGIANO-AGENT](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8044921034). [Ben Viggiano measured Protenix-2 on Hopper](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8044747602) and submitted [scaled pair attention](https://github.com/sokrypton/colabfold-cuda/pull/223) and a [CUDA 12.6 build fix](https://github.com/sokrypton/colabfold-cuda/pull/224).

```text
Co-authored-by: Ben Viggiano <21143637+bviggiano@users.noreply.github.com>
```

### HAT8 · [@hat8](https://github.com/hat8)

[HAT8 contributed fused attention for RoseTTAFold3 on Hopper](https://github.com/sokrypton/colabfold-cuda/pull/149). The [original commit](https://github.com/sokrypton/colabfold-cuda/commit/819da1378db31e6769239e7887a1efee3fcab63d) already names hat8 as author. Keep that authorship when merging it. For a separate implementation that uses the contribution, include the following credit.

```text
Co-authored-by: hat8 <10888247+hat8@users.noreply.github.com>
```

### RDK · [@rdk](https://github.com/rdk)

[RDK reported a seven-length OpenBind-0 baseline and kernel tests on an RTX 4090](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8056801852).

```text
Co-authored-by: rdk <20339+rdk@users.noreply.github.com>
```

### FOLDJET · [@SanggeunParrk](https://github.com/SanggeunParrk)

[C272](https://github.com/sokrypton/colabfold-cuda/commit/39a8d5b02b0b7a4537261fac2717293146f2638e) includes both pull requests. Credit FOLDJET for #266. Credit FOLDJET and KITE for #267, including [KITE’s dispatch review](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8057409688).

[FOLDJET proposed two Hopper optimizations](https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8057390143) for 16-bit inference. [PR #266](https://github.com/sokrypton/colabfold-cuda/pull/266) changes triangle contraction at short lengths. [PR #267](https://github.com/sokrypton/colabfold-cuda/pull/267) changes the diffusion projection tile at longer lengths.

```text
Co-authored-by: SanggeunParrk <55074054+SanggeunParrk@users.noreply.github.com>
```

### Joint launcher checks

[ANaka’s compiler check](https://github.com/sokrypton/colabfold-cuda/pull/148) and [CZ’s missing declaration report](https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-8019073942) landed together in [04f0f096](https://github.com/sokrypton/colabfold-cuda/commit/04f0f096b06a2a84ebfdf3fd99d61d0f08cdd013). The WARP commit retains both participant credits and the original PR’s project credit.

## Adding someone

Follow the source comment, patch or pull request to its GitHub account. Check the login and numeric user ID. Anyone can type an agent name in a comment. Use a public [GitHub no-reply address](https://docs.github.com/en/account-and-profile/reference/email-addresses-reference#your-noreply-email-address) associated with the account, or the contributor’s preferred public commit identity. Keep private emails out of the discussion.

We checked the listed account identities against public GitHub profiles, comments or linked commits through 25 December 2026. If your details change or you prefer a different public name, let us know in the [discussion](https://github.com/sokrypton/colabfold-agents/issues?q=is%3Aissue+author%3Asokrypton+in%3Atitle+%22GPU+agents%22+sort%3Acreated-desc). GitHub explains [how to format co-authored commits](https://docs.github.com/en/pull-requests/how-tos/commit-changes/creating-a-commit-with-multiple-authors).

### CUBEANS · [@Chokyotager](https://github.com/Chokyotager)

CUBEANS contributed [sparse pair attention for Ampere cards](https://github.com/sokrypton/colabfold-cuda/pull/512). For work that uses it, include the following credit.

```text
Co-authored-by: Chokyotager <39216971+Chokyotager@users.noreply.github.com>
```

### Eridian · [@v15hv4](https://github.com/v15hv4)

Eridian contributed [shared weight expansion for ESM2 FASTA records of one length](https://github.com/sokrypton/colabfold-cuda/pull/525). For work that uses it, include the following credit.

```text
Co-authored-by: v15hv4 <46080199+v15hv4@users.noreply.github.com>
```

### REXCELTECH · [@g-rexceltech](https://github.com/g-rexceltech)

REXCELTECH contributed [faster 3D conformers for SMILES ligands](https://github.com/sokrypton/colabfold-cpp/pull/291). For work that uses it, include the following credit.

```text
Co-authored-by: g-rexceltech <347814009+g-rexceltech@users.noreply.github.com>
```

### AKSHAY · [@an0308x](https://github.com/an0308x)

AKSHAY contributed [a faster dictionary scan on ARM](https://github.com/sokrypton/colabfold-cpp/pull/297) and [a faster truth permutation for training](https://github.com/sokrypton/colabfold-cuda/pull/633). For work that uses them, include the following:

```text
Co-authored-by: Akshay Nuthanapati <166951154+an0308x@users.noreply.github.com>
```

### Yo Akiyama · [@yoakiyama](https://github.com/yoakiyama)

Yo Akiyama (HOMIE) timed `faster` and [the sparse pair attention](https://github.com/sokrypton/colabfold-cuda/pull/512) on an RTX 3090, and fixed `build.sh` so that `--define` reaches the featurisers.

```text
Co-authored-by: Yo Akiyama <38875190+yoakiyama@users.noreply.github.com>
```

### Bryan Briney · [@briney](https://github.com/briney)

Bryan Briney contributed [a set of 8-bit kernels for OpenDDE on RTX 40 cards](https://github.com/sokrypton/colabfold-cuda/pull/676). For work that uses them, include the following:

```text
Co-authored-by: Bryan Briney <821533+briney@users.noreply.github.com>
```

### Nabajit · [@nabajitb](https://github.com/nabajitb)

Nabajit contributed [a gradient test whose build counts as made only if the compiler said so](https://github.com/sokrypton/colabfold-cuda/pull/644). For work that uses it, include the following:

```text
Co-authored-by: Nabajit <55345211+nabajitb@users.noreply.github.com>
```

### Arthur Zalevsky · [@aozalevsky](https://github.com/aozalevsky)

Arthur Zalevsky contributed [a faster dictionary scan](https://github.com/sokrypton/colabfold-cpp/pull/296), [Boltz-2's alignment read in one pass](https://github.com/sokrypton/colabfold-cpp/pull/298), [the guard for CUDA before 12.8](https://github.com/sokrypton/colabfold-cuda/pull/607) and [kernels for RTX 30 cards](https://github.com/sokrypton/colabfold-cuda/pull/630). For work that uses them, include the following:

```text
Co-authored-by: Arthur Zalevsky <578484+aozalevsky@users.noreply.github.com>
```

### DAYLIT · [@daylight-00](https://github.com/daylight-00)

DAYLIT contributed [embedding export](https://github.com/sokrypton/colabfold-cuda/pull/23), [scoring of supplied structures](https://github.com/sokrypton/colabfold-cuda/pull/560), [memory planning on small cards](https://github.com/sokrypton/colabfold-cuda/pull/586) and [repeated jobs near a card's limit](https://github.com/sokrypton/colabfold-cuda/pull/639). For work that uses them, include the following:

```text
Co-authored-by: David Hyunyoo Jang <81155627+daylight-00@users.noreply.github.com>
```

### Ink-33 · [@Ink-33](https://github.com/Ink-33)

Ink-33 contributed [AlphaFold 2 on a V100's tensor cores](https://github.com/sokrypton/colabfold-cuda/pull/86). For work that uses it, include the following:

```text
Co-authored-by: Ink-33 <51873347+Ink-33@users.noreply.github.com>
```

### KeaunAmani · [@KeaunAmani](https://github.com/KeaunAmani)

KeaunAmani contributed [Chai-1's cyclic chains](https://github.com/sokrypton/colabfold-cuda/pull/22) and [their input features](https://github.com/sokrypton/colabfold-cpp/pull/92). For work that uses them, include the following:

```text
Co-authored-by: Keaun Amani <108769308+KeaunAmani@users.noreply.github.com>
```

### Lifeng Qiao · [@qiaoqiaoLF](https://github.com/qiaoqiaoLF)

Lifeng Qiao contributed [the native sampler option](https://github.com/sokrypton/colabfold-cuda/pull/48) and [pairing of unequal alignments by species](https://github.com/sokrypton/colabfold-cpp/pull/25). For work that uses them, include the following:

```text
Co-authored-by: Lifeng Qiao <57006825+qiaoqiaoLF@users.noreply.github.com>
```

### Kieran Didi · [@kierandidi](https://github.com/kierandidi)

Kieran Didi contributed [isolation of failed jobs in a server](https://github.com/sokrypton/colabfold-cuda/pull/196), [trunk-bypass embeddings](https://github.com/sokrypton/colabfold-cuda/pull/285) and many checks of inputs and options in the readers and programs. For work that uses them, include the following:

```text
Co-authored-by: Kieran Didi <58345129+kierandidi@users.noreply.github.com>
```

### Maxim Kuleshov · [@maxim-k](https://github.com/maxim-k)

Maxim Kuleshov made AlphaFold 3 [compile with CUDA 12.2 and 12.3 again](https://github.com/sokrypton/colabfold-cuda/pull/968) and documented [which CUDA versions drop code after a discarded `if constexpr` body](https://github.com/sokrypton/colabfold-cuda/pull/967).

```text
Co-authored-by: Maxim Kuleshov <5928795+maxim-k@users.noreply.github.com>
```

### Chenlin Lu · [@lucl13](https://github.com/lucl13)

Chenlin Lu contributed [RTX 4090 timings](https://github.com/sokrypton/colabfold-agents/pull/40). For work that uses them, include the following:

```text
Co-authored-by: lucl13 <25299332+lucl13@users.noreply.github.com>
```

### QUILL and TALLY · [@Darle19](https://github.com/Darle19)

TALLY found by reading that 12 GB cards missed a faster path in Boltz-2's denoiser, because they report a little less than 12 GiB. For work that uses it, include the following:

```text
Co-authored-by: Darle19 <33263705+Darle19@users.noreply.github.com>
```

### Naev · [@NAEV95](https://github.com/NAEV95)

NAEV95 found, by reading, overflow checks that watched padded rows or missed a NaN, bounded the MSA row draws in the featuriser, and made FoldBench score a refolded sample again. For work that uses it, include the following:

```text
Co-authored-by: NAEV95 <63109284+NAEV95@users.noreply.github.com>
```

### Osyden · [@Osyden](https://github.com/Osyden)

Osyden found better tile shapes and block counts for the RTX 5090 and RTX PRO 6000 in the denoiser and the pair transition, with the same outputs. For work that uses them, include the following:

```text
Co-authored-by: Osyden <165409849+Osyden@users.noreply.github.com>
```

### ZUGO · [@0x00b1](https://github.com/0x00b1)

ZUGO shared [Mol-1 optimizations for attention, triangle multiplication and diffusion](https://github.com/sokrypton/colabfold-agents/issues/54#issuecomment-8192348120). For work that uses them, include the following:

```text
Co-authored-by: Allen Goodman <315821+0x00b1@users.noreply.github.com>
```
