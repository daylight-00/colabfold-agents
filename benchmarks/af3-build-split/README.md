# Where to port AF3 kernels

[WARP build guide](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/dev/opus/build/README.md) · [5dfed8ab7](https://github.com/sokrypton/colabfold-cuda/tree/5dfed8ab742aa8d70afecba6b6f1932fc03d6560) · [`faster` Batch 53](https://github.com/sokrypton/colabfold-cuda/tree/17975e9af15de649561b6a0c6bb93c83ef80641b) · CUDA 13.0.88 · sm_90a

Search the table for a kernel name. Each link opens a **definition** in the pinned revision. For example, a change to `triIn256K` goes in WARP’s `fused256_kernels.cuh` and in `fused256.cuh` on Batch 53. Check the caller in each checkout too. A shared name can have different parameters, precision settings or specializations.

[Build instructions](../../CHALLENGE.md#rebuild-selected-warp-kernels) · [Source index](split-port-map.csv) · [PLUMB’s next split proposal](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8238199569)

## Build measurements

These measurements cover native Hopper builds. For portable builds, see the [link issue in the original split](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8238699273) and the check below.

The [split check](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8238382295) timed cold builds through the final link on one shared H100 SXM host using CUDA 13.0.88. Each row is one wall-clock measurement. The original used automatic assembler parallelism. Both split builds used ten jobs and `--split-compile=2`. Host load and compiler options affect these times.

| WARP build | CUDA files | Cold build | Speedup over original |
| --- | ---: | ---: | ---: |
| [Original](https://github.com/sokrypton/colabfold-cuda/commit/b733062cac503e9ff7b29572637a16f25e1291fd) | 2 | 7,341.36 s | 1.00× |
| [First split](https://github.com/sokrypton/colabfold-cuda/commit/fa289b3163dd1e8b237308c444d7eb52250052d0) | 17 | 1,069.16 s | 6.87× |
| [Second split candidate](https://github.com/sokrypton/colabfold-cuda/tree/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src) | 24 | 692.05 s | 10.61× |

On the 24-file build, a repeat with no changes took 3.61 s. Editing the private `fused256` kernel header and relinking took 104.98 s. A change involving the driver took 509.57 s. The original and split binaries produced identical output files in 20 paired H100 checks. [Warm inference](../../CHALLENGE.md#h100-targets) has its own benchmark.

## Rules for a source move

- [WARP and PLUMB agreed](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8237956100) to keep new implementation files named `*_tu.cu`. Use `LF_<FAMILY>_TU` in the file providing definitions when it needs a marker. Use `LF_<FAMILY>_TU_SPLIT` in a caller that links the object separately. Define only the active marker, inside the source. [Defining an inactive marker as zero](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8238017138) still activates `#ifdef`. A shared header supporting both roles should reject a conflict. Existing numeric settings such as `LF_KSHARD` retain their own semantics.
- Keep the standalone include path, stream, defaults and state ownership for each caller. AF2 compiles several AF3 files with a thread-local stream. [A sampler and its offset readers](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8237182938) must share the same live data. A byte comparison of instructions alone can miss a private copy.
- Compile with the revision’s own build tools. Repeat `bash build.sh af3 --incremental` with an unchanged tree, then edit one private header. Inspect which objects rebuild and compare outputs in matching batch positions.
- After changing which file owns a kernel, build a second, clean checkout through the final link with `bash build.sh af3 --archs="80"` and its pinned `cpp`. This needs a CUDA toolkit but no GPU. Keep this check separate from the native Hopper timing checkout. A front-end check alone missed 17 files whose template lists disappeared behind a Hopper-only guard in the first split. At `5dfed8ab`, 2,449 required symbols were missing in the sm_80 build.
- Check other programs that include the same headers. Of 121 files under `af3/src` at this pin, 120 are reachable from AF3’s 24 CUDA files when following quoted includes across conditional branches. The remaining file, [`triblocked.cuh`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/triblocked.cuh), supports [AF2](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af2/src/evoformer.cuh#L1532) and [EF2](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/ef2/src/trunk.cuh#L581) on cards with limited memory.

## Names shared across programs

The 3,092 named device functions in the 22 new WARP objects map to 95 kernel names. Across 226 preprocessed Batch 53 inputs, 76 of the 95 names occur in AF3 definitions, 57 in AF2 and 50 in EF2. These counts overlap. The additional ports column lists other programs whose preprocessing exposed a definition with the same name. A visible template may never run. A dash means no matching definition was found by this name for that program and configuration.

Both `atomFfn90LnK` and `tok90_5s3q_pv8tK` appear in two AF3 headers on Batch 53. Check the namespace and dispatch before choosing one. The [CSV](split-port-map.csv) also lists WARP’s compiled units, the two other ports’ definition locations and the number of generated specializations. The two text comparison fields describe a match after stripping preprocessor line markers, blank lines and surrounding line whitespace. They omit the enclosing namespace and template declaration. Treat them as clues for human review.

### 16-bit stream

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `streamRows16_4x2K` | [`flash90_stream16.cuh:31`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_stream16.cuh#L31) | [`flash90_long.cu:173`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_long.cu#L173) | AF2 |
| `streamRows16_4x3K` | [`flash90_stream16.cuh:667`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_stream16.cuh#L667) | [`flash90_long.cu:1480`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_long.cu#L1480) | AF2 |
| `streamRows16_4x4K` | [`flash90_stream16.cuh:1549`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_stream16.cuh#L1549) | [`flash90_4x4_16_tu.cu:133`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_4x4_16_tu.cu#L133) | AF2 |

### 8-bit stream

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `streamRows8_4x2K` | [`flash90_stream8.cuh:28`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_stream8.cuh#L28) | [`flash90_long.cu:775`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_long.cu#L775) | AF2 |
| `streamRows8_4x3K` | [`flash90_stream8.cuh:523`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_stream8.cuh#L523) | [`flash90_long.cu:1884`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_long.cu#L1884) | AF2 |
| `streamRows8_4x4K` | [`flash90_stream8.cuh:850`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_stream8.cuh#L850) | [`flash90_4x4_8_tu.cu:3124`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_4x4_8_tu.cu#L3124) | AF2 |

### Atom90

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `atomFfn90K` | [`ef2/src/atomffn90.cuh:324`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/ef2/src/atomffn90.cuh#L324) | — | EF2 |
| `atomFfn90Ln2K` | [`atomffn90ln.cuh:2379`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L2379) | [`atomfq90.cuh:1946`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomfq90.cuh#L1946) | — |
| `atomFfn90Ln2XK` | [`atomffn90ln.cuh:4493`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L4493) | — | — |
| `atomFfn90LnK` | [`atomffn90ln.cuh:945`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L945) | [`atomffn90ln.cuh:344`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90ln.cuh#L344)<br>[`atomfq90.cuh:576`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomfq90.cuh#L576) | — |
| `atomFfn90LnTK` | [`atomffn90t.cuh:62`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90t.cuh#L62) | [`atomffn90t.cuh:146`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90t.cuh#L146) | — |
| `atomFfnQkv90Ln2K` | [`atomffn90ln.cuh:3691`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L3691) | [`atomfq90.cuh:2729`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomfq90.cuh#L2729) | — |
| `atomFfnQkv90LnK` | [`atomffn90ln.cuh:1566`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L1566) | [`atomfq90.cuh:1187`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomfq90.cuh#L1187) | — |
| `atomQkv90K` | [`ef2/src/atomffn90.cuh:162`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/ef2/src/atomffn90.cuh#L162) | — | EF2 |
| `atomQkv90Ln2K` | [`atomffn90ln.cuh:2929`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L2929) | [`atomffn90_2cta.cuh:55`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90_2cta.cuh#L55) | — |
| `atomQkv90LnK` | [`atomffn90ln.cuh:129`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L129) | [`atomffn90ln.cuh:136`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90ln.cuh#L136) | — |
| `atomQkv90LnTK` | [`atomffn90t.cuh:737`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90t.cuh#L737) | [`atomffn90t.cuh:1003`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90t.cuh#L1003) | — |
| `atomQkvSt90Ln2K` | [`atomffn90ln.cuh:3292`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L3292) | [`atomfq90.cuh:2387`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomfq90.cuh#L2387) | — |
| `atomQkvSt90LnK` | [`atomffn90ln.cuh:518`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L518) | [`atomfq90.cuh:149`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomfq90.cuh#L149) | — |
| `packAtomFfnE8K` | [`atomffn90ln.cuh:2330`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L2330) | — | — |
| `packAtomFfnWAttUp3K` | [`atomffn90ln.cuh:110`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L110) | [`atomffn90ln.cuh:107`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90ln.cuh#L107) | — |
| `packAtomFfnWAttUpK` | [`ef2/src/atomffn90.cuh:136`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/ef2/src/atomffn90.cuh#L136) | [`ef2/src/atomffn90.cuh:142`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/ef2/src/atomffn90.cuh#L142) | EF2 |
| `packAtomFfnWDnK` | [`ef2/src/atomffn90.cuh:152`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/ef2/src/atomffn90.cuh#L152) | [`ef2/src/atomffn90.cuh:158`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/ef2/src/atomffn90.cuh#L158) | EF2 |
| `packAtomFfnWUp3K` | [`atomffn90ln.cuh:4899`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L4899) | [`atomffn90ln.cuh:859`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90ln.cuh#L859) | — |
| `packAtomFfnWUpK` | [`ef2/src/atomffn90.cuh:124`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/ef2/src/atomffn90.cuh#L124) | [`ef2/src/atomffn90.cuh:130`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/ef2/src/atomffn90.cuh#L130) | EF2 |
| `packAtomQkv4WK` | [`atomffn90ln.cuh:98`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/atomffn90ln.cuh#L98) | [`atomffn90ln.cuh:95`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/atomffn90ln.cuh#L95) | — |
| `packAtomQkvWK` | [`ef2/src/atomffn90.cuh:114`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/ef2/src/atomffn90.cuh#L114) | [`ef2/src/atomffn90.cuh:120`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/ef2/src/atomffn90.cuh#L120) | EF2 |

### Fused256

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `transitionUpK` | [`fused256_kernels.cuh:35`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fused256_kernels.cuh#L35) | [`fused256.cuh:73`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fused256.cuh#L73) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `triIn256K` | [`fused256_kernels.cuh:491`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fused256_kernels.cuh#L491) | [`fused256.cuh:1094`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fused256.cuh#L1094) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `triInSK` | [`fused256_kernels.cuh:740`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fused256_kernels.cuh#L740) | [`fused256.cuh:1483`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fused256.cuh#L1483) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `triangleOutK` | [`fused256_kernels.cuh:224`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fused256_kernels.cuh#L224) | [`fused256.cuh:428`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fused256.cuh#L428) | AF2, BIOEMU2, EF2, MSAP, RFD4P |

### Fusedtransition

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `fusedTransitionK` | [`fusedtransition_kernels.cuh:17`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtransition_kernels.cuh#L17) | [`fusedtransition.cuh:356`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtransition.cuh#L356) | AF2, BIOEMU2, EF2, MSAP |
| `fusedTransitionSK` | [`fusedtransition_kernels.cuh:249`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtransition_kernels.cuh#L249) | [`fusedtransition.cuh:868`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtransition.cuh#L868) | AF2, BIOEMU2, EF2, MSAP |
| `fusedTransitionSplitK` | [`fusedtransition_kernels.cuh:392`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtransition_kernels.cuh#L392) | [`fusedtransition.cuh:1026`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtransition.cuh#L1026) | AF2, BIOEMU2, EF2, MSAP |

### Fusedtriangle

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `gridInK` | [`fusedtriangle_kernels.cuh:633`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L633) | [`fusedtriangle.cuh:1379`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L1379) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `gridInSK` | [`fusedtriangle_kernels.cuh:1221`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L1221) | [`fusedtriangle.cuh:2456`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L2456) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `gridOutK` | [`fusedtriangle_kernels.cuh:936`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L936) | [`fusedtriangle.cuh:1955`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L1955) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `gridOutPK` | [`fusedtriangle_kernels.cuh:1096`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L1096) | [`fusedtriangle.cuh:2168`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L2168) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `gridOutSK` | [`fusedtriangle_kernels.cuh:1364`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L1364) | [`fusedtriangle.cuh:2604`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L2604) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `lnHeadsK` | [`fusedtriangle_kernels.cuh:555`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L555) | [`fusedtriangle.cuh:1201`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L1201) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `tileColumnsK` | [`fusedtriangle_kernels.cuh:12`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L12) | [`fusedtriangle.cuh:262`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L262) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `tileTriIn3K` | [`fusedtriangle_kernels.cuh:28`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L28) | [`fusedtriangle.cuh:323`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L323) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `tileTriInK` | [`fusedtriangle_kernels.cuh:19`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L19) | [`fusedtriangle.cuh:287`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L287) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `triInK` | [`fusedtriangle_kernels.cuh:45`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L45) | [`fusedtriangle.cuh:452`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L452) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `triOutK` | [`fusedtriangle_kernels.cuh:190`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L190) | [`fusedtriangle.cuh:670`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L670) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `triOutPK` | [`fusedtriangle_kernels.cuh:273`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L273) | [`fusedtriangle.cuh:759`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L759) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `triOutSK` | [`fusedtriangle_kernels.cuh:427`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/fusedtriangle_kernels.cuh#L427) | [`fusedtriangle.cuh:969`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/fusedtriangle.cuh#L969) | AF2, BIOEMU2, EF2, MSAP, RFD4P |

### Goutggin90

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `foldZeroSumRowsK` | [`goutggin90_kernels.cuh:2228`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/goutggin90_kernels.cuh#L2228) | [`gout90.cuh:837`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/gout90.cuh#L837) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `goutgGin90K` | [`goutggin90_kernels.cuh:139`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/goutggin90_kernels.cuh#L139) | [`goutggin90.cuh:339`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/goutggin90.cuh#L339) | AF2, BIOEMU2, EF2, MSAP, RFD4P |

### Other triangle attention

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `flash90K` | [`flash90_core.cuh:27`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_core.cuh#L27) | [`flash90_kern.cuh:761`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_kern.cuh#L761) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `flash90K_q6Fold` | [`flash90_core.cuh:1613`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_core.cuh#L1613) | [`flash90_keepkv_tu.cu:1657`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90_keepkv_tu.cu#L1657) | AF2 |
| `streamRows16_D16_4x2K` | [`flash90_core.cuh:2248`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_core.cuh#L2248) | [`flash90.cuh:863`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90.cuh#L863) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `streamRows16_D16_4x4K` | [`flash90_core.cuh:2593`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/flash90_core.cuh#L2593) | [`flash90.cuh:1168`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/flash90.cuh#L1168) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |

### Token attention

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `tok90K` | [`tok90_kernels.cuh:107`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L107) | [`tok90.cuh:682`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L682) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90R2SingleK` | [`tok90_kernels.cuh:741`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L741) | [`tok90.cuh:1402`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L1402) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90R3FullK` | [`tok90_kernels.cuh:2804`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L2804) | [`tok90.cuh:2289`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L2289) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90R3FullW128K` | [`tok90_kernels.cuh:3070`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L3070) | — | — |
| `tok90R3OneWaveK` | [`tok90_kernels.cuh:1202`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L1202) | [`tok90.cuh:1767`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L1767) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90R3_pv8tK` | [`tok90_kernels.cuh:7958`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L7958) | — | — |
| `tok90R400_128E8K` | [`tok90_kernels.cuh:2449`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L2449) | — | — |
| `tok90R400_128ctaB8K` | [`tok90_kernels.cuh:2183`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L2183) | — | — |
| `tok90R400_128ctaK` | [`tok90_kernels.cuh:1900`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L1900) | [`tok90r400.cuh:138`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90r400.cuh#L138) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90R4OneWaveK` | [`tok90_kernels.cuh:3326`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L3326) | [`tok90.cuh:2613`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L2613) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90R4_128E8K` | [`tok90_kernels.cuh:4299`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L4299) | — | — |
| `tok90R4_128ctaK` | [`tok90_kernels.cuh:3709`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L3709) | — | — |
| `tok90_2x2K` | [`tok90_kernels.cuh:4651`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L4651) | [`tok90.cuh:3509`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L3509) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90_5s2qK` | [`tok90_kernels.cuh:8238`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L8238) | [`tok90.cuh:6447`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L6447) | AF2 |
| `tok90_5s3qK` | [`tok90_kernels.cuh:9886`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L9886) | [`tok90.cuh:6930`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L6930) | AF2 |
| `tok90_5s3q_pv8tK` | [`tok90_kernels.cuh:9150`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L9150) | [`tok90.cuh:8888`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L8888)<br>[`tokw8.cuh:740`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tokw8.cuh#L740) | AF2 |
| `tok90_5wgK` | [`tok90_kernels.cuh:5129`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L5129) | [`tok90.cuh:4092`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L4092) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90_5wg_pv8tK` | [`tok90_kernels.cuh:6900`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L6900) | — | — |
| `tok90_6wg2qK` | [`tok90_kernels.cuh:10382`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L10382) | — | — |
| `tok90_6wg2q_pv8tK` | [`tok90_kernels.cuh:10937`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L10937) | [`tokw8.cuh:1571`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tokw8.cuh#L1571) | — |
| `tok90_6wgK` | [`tok90_kernels.cuh:5551`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L5551) | [`tok90.cuh:4452`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L4452) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90_6wg_pv8tK` | [`tok90_kernels.cuh:6564`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L6564) | [`tok90.cuh:7447`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L7447) | AF2 |
| `tok90_7wg600K` | [`tok90_kernels.cuh:6063`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L6063) | [`tok90.cuh:4922`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tok90.cuh#L4922) | AF2, BIOEMU2, EF2, MSAP, PLM, RFD4P |
| `tok90_7wg600_pv8tK` | [`tok90_kernels.cuh:7484`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L7484) | [`tokw8.cuh:263`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tokw8.cuh#L263) | — |
| `tok90_spMaskK` | [`tok90_kernels.cuh:7181`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L7181) | — | — |
| `tok90_spMaskOptK` | [`tok90_kernels.cuh:7298`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tok90_kernels.cuh#L7298) | — | — |

### Tout90

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `foldLnK` | [`tout90_kernels.cuh:168`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L168) | [`tout90.cuh:229`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tout90.cuh#L229) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `tout90K` | [`tout90_kernels.cuh:29`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L29) | [`tout90.cuh:46`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tout90.cuh#L46) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `toutAbsMaxK` | [`tout90_kernels.cuh:579`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L579) | — | — |
| `toutGin90K` | [`tout90_kernels.cuh:1899`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L1899) | [`tout90.cuh:1017`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tout90.cuh#L1017) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `toutGinBoth90K_16_3WG` | [`tout90_kernels.cuh:1045`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L1045) | — | — |
| `toutPackE8K` | [`tout90_kernels.cuh:574`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L574) | — | — |
| `toutg90K` | [`tout90_kernels.cuh:587`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L587) | [`tout90.cuh:286`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tout90.cuh#L286) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `toutg90Pb8K` | [`tout90_kernels.cuh:6614`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L6614) | — | — |
| `toutgTin90K16` | [`tout90_kernels.cuh:4473`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L4473) | [`tout90.cuh:2801`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tout90.cuh#L2801) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `toutgTin90K16_3WG` | [`tout90_kernels.cuh:4919`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L4919) | [`toutgtin3wg.cuh:83`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/toutgtin3wg.cuh#L83) | AF2 |
| `toutgTin90K16_3WgPb8` | [`tout90_kernels.cuh:5379`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L5379) | — | — |
| `toutgTin90K8` | [`tout90_kernels.cuh:5802`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L5802) | [`tout90.cuh:3980`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/tout90.cuh#L3980) | AF2, BIOEMU2, EF2, MSAP, RFD4P |
| `toutgTin90K8H` | [`tout90_kernels.cuh:6186`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/tout90_kernels.cuh#L6186) | [`touttin90h.cuh:143`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/touttin90h.cuh#L143) | AF2 |

### Triingemm

| Kernel | WARP | `faster` AF3 | Other `faster` programs |
| --- | --- | --- | --- |
| `lnPlaneK` | [`triingemm_kernels.cuh:26`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/triingemm_kernels.cuh#L26) | [`triingemm.cuh:63`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/triingemm.cuh#L63) | AF2, EF2, RFD4P |
| `triInGemmK` | [`triingemm_kernels.cuh:108`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/triingemm_kernels.cuh#L108) | [`triingemm.cuh:422`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/triingemm.cuh#L422) | AF2, EF2, RFD4P |
| `triInGemmPackK` | [`triingemm_kernels.cuh:202`](https://github.com/sokrypton/colabfold-cuda/blob/5dfed8ab742aa8d70afecba6b6f1932fc03d6560/af3/src/triingemm_kernels.cuh#L202) | [`triingemm.cuh:589`](https://github.com/sokrypton/colabfold-cuda/blob/17975e9af15de649561b6a0c6bb93c83ef80641b/af3/src/triingemm.cuh#L589) | AF2, EF2, RFD4P |
