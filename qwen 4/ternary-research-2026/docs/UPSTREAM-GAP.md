# Upstream / fork gap — 2026-12-10

> **Appendix to [`SCION-PLAN.md`](SCION-PLAN.md).** The master plan is
> authoritative for engine priorities. This file keeps the branch/commit gap
> analysis and the do-not-pull list.

**Scope:** what to pull from `ggml-org/llama.cpp`, `PrismML-Eng/llama.cpp`, and
our own Loom branches (release and Scion feature); what not to pull.

---

## 1. Repos and tips

| repo | ref | tip | note |
|---|---|---|---|
| upstream | `ggml-org/llama.cpp` `master` | `03ab4fa` (2026-12-10) | one day ahead of Prism |
| Prism | `PrismML-Eng/llama.cpp` `prism` | `cefef7c` (2026-12-09) | merged an upstream consolidation Dec 9 |
| our Prism fork | `sky-is-green/prism-ml-llama.cpp` `moe-corr-runtime` | 27 commits ahead of `prism` | base `1a07bfa5f`; has our Lloyd/virtual-target stack |
| Loom Scion feature branch (removed) | `sky-is-green/loom-llama.cpp` `mtp/qwen4-35b` | `e28d242a8` | removed after its model work was replayed into `loom-base` |
| Loom base (unified/default) | same repo, `loom-base` | `9ca0f87` | RDNA3 release engine + Scion containers/correction + PLE-on-SSD; release `loom-v1.1.1` |
| Loom release branch | same repo, `loom-v1.0.1-src` | `525dbc73f` | **28 `rdna-boosts` commits**; source for the v1.0.1 tag |

---

## 2. Key finding: two Loom branches, one engine

Loom is the engine family; Scion and Facet are model families on it. These are
two branches of Loom, not two engines:

- `mtp/qwen4-35b` is the **historical Loom Scion feature branch**, removed
  after its model work was replayed into `loom-base`.
- `loom-base` is the **unified Loom engine** (default branch): RDNA3 release
  base + Scion containers/adapters/correction hook + PLE/top-k runtime.
- `loom-v1.0.1-src` is the **Loom release branch** (Facet/RDNA3). It has the
  `rdna-boosts` stack: 18 numbered blocks (0000–0017) plus the 0300
  tensor-split cut and release/CI commits (27 commits), which the old Scion
  branch did not.

The 12,419-commit count is mostly upstream llama.cpp history between the two
branch points, not extra Scion work. The real engine gap is the 28 release
commits:

- `0000–0003`: backend scaffolding, HIP all-reduce, quantize/dispatch API.
- `0004`: FA family (tile/MMA/band).
- `0005`: GDN family (chunked).
- `0006`: MoE family (MMB quantized).
- `0007`: small kernels (norm, …).
- `0008`: expert-cache engine (slab).
- `0009`: TQ1_0/TQ2_0 ternary weights.
- `0010`: qwen4exp hyper-connection.
- `0011`: fusion extension.
- `0012`: model/loader/graph/context.
- `0013`: MTP draft family (adaptive).
- `0014`: streamed KV (growable).
- `0015`: UMA GTT expert store.
- `0016`: server prompt admission.
- `0017`: CLI/args surface.
- `0300`: temporary `-sm relaxed-tensor`.

The Scion feature branch has the newer upstream/Qwen4/Scion base but does not
have these 28. Concretely:

- The Scion branch’s `llama-moe-cache.cpp` is **944 lines**; the release
  branch has the newer O_DIRECT/pinned-slot reader.
- Neither branch has Prism’s **tiered KV** (`--kv-vram-cells`) or `pq2_0m`
  2-bit KV.
- The release branch’s expert cache/streamed KV/UMA GTT blocks are the
  6 GB/12 GB path.

**Recommendation (corrected 2026-12-11):** start from the release branch and
absorb the Scion model stack. `loom-base` (formerly `loom/scion-absorb`) does
this: the Scion v1 container/adapter/correction layer is merged, the PLE/top-k
runtime and PLE-on-SSD reader are in, and release `loom-v1.1.1` is published.
The reverse direction
(the release blocks onto the Scion feature branch) conflicts in 35 files at
block 0000 and is not the path. The release base is older upstream, so the
replay brings the Scion **model** commits, not the whole upstream history, and
validates them against the release engine. Do not treat the branches as
separate engines.
The first unified build (`work/loom-scion-absorb`, `build-hip-unified`) is
green: `llama-perplexity` and `llama-server` link with both Q4_0_G128 and the
Scion containers.

---

## 3. Prism fork rebase

Our `moe-corr-runtime` is 27 commits ahead of current `prism`. A dry-run
rebase onto `prism` (`cefef7c`) gets through the first commit and conflicts at
**commit 2, the Lloyd-Max rule, in `ggml/src/ggml-quants.c` and `.h`**. The
rest was not attempted; the conflict is expected because Prism changed the
quant code. It is bounded: re-apply the opt-in Lloyd rule to the new
quantizer, keep `GGML_PQ2_0_LLOYD`, then run the canary.

Prism adds, beyond our base:

- PQ2_0/PTQ1_0 containers and kernels; PQ2_0M 2-bit KV.
- Fused RMSNorm + signed Hadamard, block-diagonal Hadamard, FWHT+q8_1
  fusions, PQ2/PTQ decode optimizations.
- `prism.hadamard` correctness: skip unloaded tensors, refuse PQ2/PTQ output
  without metadata, DFlash drafters, `-sm tensor` for folded qwen35.
- Tiered KV (`--kv-vram-cells`: VRAM head + pinned-host tail).
- MTP speculative draft window/depth improvements.
- HIP/RDNA release targets and kernel fixes.

The canary after rebase: OLMoE 8-chunk CPU **13.7365**, full-file GPU
**14.4918** (within the known 0.05% build delta).

---

## 4. Upstream changes worth pulling

### Qwen4 / PLE / MTP

- `5f490d7bf` external PLE file loading.
- `d820375bd` PLE conv via `ggml_conv_2d_dw_direct`; `7dca4a8da` simplify.
- `d521ac526` QSA selection through K/V row lists.
- `0a069810e` MTP hidden input over full `hc*n_embd`.
- `a105b1924` MTP `eh_proj` as one matmul.
- `a8fad21e9` MTP target hidden states in a device buffer.
- `d3064fddc` FP8 qwen4exp checkpoint fix (n-gram scale, block-scaled FP8).
- `ad9d9e8f5` graph reallocation from n-gram table scale.
- `64aa64d1d` `--ple`/`--shard` in moe-cache-tune.

Our Scion has external PLE, MTP `hc`, and QSA kpool; Loom has newer
Qwen4/MTP/QSA3. Diff the specific functions before pulling; do not merge the
whole file (Scion 2095 lines, Loom 3831, upstream 1643 — three different
implementations).

### MoE cache / streaming

Upstream `llama-moe-cache.cpp` is 2147 lines: O_DIRECT/pinned slots, graph
fill, CPU fallback, LRU/ClassLRU, direct I/O, `--ple`/`--shard` tuning. Loom
has the newer reader; Scion has the old 944-line one. Port Loom's/upstream's
into Scion.

### Tiered KV

Prism `--kv-vram-cells` (VRAM head + pinned-host tail) and `pq2_0m` KV are
not in Scion/Loom. These are direct 20 GB long-context and 6 GB streaming
levers; evaluate on the 7900 XT.

### Quantization tools

- `30ec35ae2` auto quant type selection to hit a target file/bpw at lowest
  error — useful for the bit-width ladder.
- `76f186df7` IQ2 creation speedup via caching.
- `b54752df4` x86 VNNI Q2_0 dot.

### HIP / RDNA

- `0bc838c75` Q4_K/Q5_K MMVQ-to-MMQ crossover on RDNA2.
- `8d19519d4` few-row MMQ WMMA for RDNA3.5.
- `98c7da373` GDN prolog fusion on non-warp32.
- `30b900181` MMA FA for maskless attention on RDNA.
- `8e821c729` HIP dpp warp prefix.
Test each on gfx1100; Loom already has its own RDNA tuning, so cherry-pick
only measured wins.

### Hadamard

Prism's fused `RMS_NORM + FWHT` (`e75baeeb2`, `dc21b2cf4`, `c9c34bc9c`,
`ef119d136`, `28b9655b1`), PQ2/PTQ fusions, and the `prism.hadamard`
skip/refuse fixes are the latest. Our Scion/Loom have the metadata path and
graph check; pull the correctness fixes and use the fused-kernel pattern for
the Facet fold. The AMD runtime path is the `native_quant_act`/FWHT route,
not the CUDA/Metal fusions.

---

## 5. Do not pull

- Vulkan/SYCL/Hexagon/Metal/OpenCL/UI/server-only churn.
- New model families (DSpark, Gemma, Inkling, MiniCPM, etc.).
- NVFP4/FP8 quant types (different family; not our ternary/IQ line).
- Upstream Q1_0/Q2_0 (g64) in place of Prism PQ2_0/PTQ1_0; the containers
  differ and Prism is ahead for ternary.
- Whole-file merges of `qwen4exp.cpp` between Scion/Loom/upstream; the
  implementations have diverged.

---

## 6. Priority

**P0 — consumer path**
1. **Done:** `loom-base` unifies the RDNA3 release engine with the Scion
   containers/correction hook and the PLE-on-SSD reader; release
   `loom-v1.1.1` is published. The PLE table (10,071 MiB) is lazy in the GGUF
   mapping, and an explicit `MOE_EXPERT_CACHE_MIB` caps the slab arena
   (6 GB streaming arm: 4.28 GB idle). No loader port is outstanding.
2. Rebase `moe-corr-runtime` onto current `prism`; resolve the Lloyd conflict;
   run the OLMoE canary.

**P1 — VRAM/context**
3. Port Loom/upstream `llama-moe-cache` into Scion.
4. Evaluate Prism `--kv-vram-cells` and `pq2_0m` KV on the 7900 XT.
5. Diff/port Qwen4 PLE/MTP/QSA fixes; add the auto quant selector.

**P2 — performance/Hadamard**
6. Test HIP RDNA MMQ/FA/GDN fixes on gfx1100.
7. Pull `prism.hadamard` correctness fixes and the fused H128 pattern for the
   Facet fold.

---

## 7. Next actions

1. **Done:** the RDNA3 release engine and Scion model work are unified on
   `loom-base`; Facet 1ch 4.2490, 20ch 9.1542, chat clean. PLE-on-SSD is
   verified, and the 6 GB streaming arm is 4.32/4.37 GB. Release
   `loom-v1.1.1` is published.
2. Dry-run the Prism rebase with the Lloyd conflict resolved; canary.
3. Only then decide whether to port tiered KV or use Strata's streaming.
