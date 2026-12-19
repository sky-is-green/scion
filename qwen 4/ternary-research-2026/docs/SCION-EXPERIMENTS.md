# Scion experiment docket

> **Appendix to [`SCION-PLAN.md`](SCION-PLAN.md).** The master plan is
> authoritative for the queue, priorities, and decisions. This file is the
> run-log appendix: exact builds, commands, hashes, and as-run records.

**Status:** run-log appendix; update the status column as runs finish.  
**Date:** 2026-12-10  
**Rule:** a row is an experiment, not a wish. Each has a question, a build, a
gate, and a cost.

**Anchors**

| anchor | body | PPL | HS1000 | AIME-30 |
|---|---:|---:|---:|---:|
| Facet quality (IQ2_S/IQ3_XXS) | 15.00 GB | 8.4371 | 81.3% | 19/30 |
| Facet small (IQ2_XS/IQ2_S) | 12.85 GB | 8.6939 | 80.7% | 20/30 |
| Scion S0 (Q2_0-Lloyd + branch) | 11.55 GB | 10.5326 | 70.9% | 0/30 |
| Hybrid Facet small + pod branch 0.5x | 13.27 GB | 7.2326 held-out | 81.1% | 14/30 vs 17/30 same-engine |

The hybrid is **diagnostic only**, not a Scion checkpoint. See
[`SCION-PLAN.md`](SCION-PLAN.md).

---

## P0 — Scion model

### E1 — S1 Q2_0-LSQ4 base
- **Question:** does LSQ4 + imatrix close enough of the Q2_0 codec gap to
  justify a matched branch?
- **Build:** `Q2_0_G128` with `--expert-quant lsq4 --expert-imatrix
  own-q2k-q3k.imatrix`, same Q6/Q5/Q8 body, F16 MTP, Q4 PLE.
- **Eval:** existing Lloyd branch as a cross-codec diagnostic; PPL 200x512
  top-12, HS1000, AIME-30. Held-out wikitext2-test for PPL.
- **Gate:** S0 is 10.5326 / 70.9% / 0/30. Target below ~9.5 PPL before the
  matched branch; if it stays above ~12, LSQ4 is not enough.
- **Cost:** local export + eval; no pod.
- **Status:** **failed the reasoning gate (2026-12-11).** Build dir
  `scion-build-s1-2026-12-11/`. Exports complete (11.55 GB each):
  - `s1-base.gguf` — LSQ4 experts, original FP8 routers, no branch
    (SHA256 `e5c20b1a…c57afe07`)
  - `s1-diag.gguf` — same LSQ4 experts, S0-trained routers + S0 branch
    (SHA256 `387db0d6…5ae70ef`)
  - The codec-only comparison is `s1-diag` with the embedded adapter disabled
    at load time (`--override-kv adapter.embedded=bool:false`). That keeps the
    S0-trained routers and differs from S0 only in the expert scale rule,
    matching the S0 no-branch control (15.1879). `s1-base` uses the original
    routers, so it is a secondary reference, not the gate.
  - **50-chunk screen (2026-12-11, top-12):** S0 Lloyd codec-only 15.1879 →
    **S1 LSQ4 codec-only 11.8755** (−3.31); S1 + S0 branch **9.3312** vs S0
    branch 10.4081.
  - **200-chunk diagnostic (2026-12-11):** S1 codec-only **12.9521** train /
    **70.9%** HS; S1 + S0 branch **9.5957** train, **8.1855** held-out,
    **74.0%** HS. S0 branch was 10.5326 / 70.9%; Facet small is
    8.6939 / 7.6172 / 80.7%.
  - **AIME-30 (2026-12-11):** S1 + S0 branch **0/30, 30 capped** — identical
    to S0, so the PPL/HS gain did not carry into hard reasoning.
  - **Generation smoke (2026-12-11):** base, branch and codec-only all answer
    2+2 correctly but **do not stop**; they ramble into unrelated Q&A/Chinese
    repetition. Fibonacci is prose-only or corrupt (`a Set, b = b, a + b`).
    Facet small and the hybrid are clean with the same template/engine.
  - **Verdict:** Q2_0 scalar codec is the blocker. The branch changes PPL/HS,
    not termination/reasoning. Do not start the 1-bit ladder from S1.
  - Verified: the imatrix has all 120 expert tensors (`[256, n_in]`, expert-major),
    and `llama-quantize` preserves the Q2_0 expert bytes exactly (SHA match).

### E2 — S1 LSQ4-matched branch
- **Question:** does an LSQ4-trained both-branch beat the Q2_0 branch and reach
  Facet small?
- **Build:** rank-512 both-branch, same KD recipe, trained on the LSQ4 bank;
  pod. The trainer now supports the matched bank:
  `qwen4exp_proxy.py train --compact-banks --bank-quant lsq4
  --bank-imatrix <imatrix>`; keep `--quant lloyd` for the deployed branch
  weights. Unit-tested: batched LSQ4 == per-expert encode, and the fused
  gate/up bank matches the deployed gate/up halves bit-for-bit.
- **Pod inputs:** FP8 source, Q4 PLE table, `own-q2k-q3k.imatrix` (378 MB),
  and the S0 `cache.pt` (teacher logits) if the volume still has it; otherwise
  rebuild the cache first. Upload the patched `qwen4exp_proxy.py` +
  `tests/test_qwen4exp_compact.py`.
- **Gate:** Facet small 8.6939 / 80.7% / 20/30 at ≤12.85 GB. Pure Scion only.
- **Cost:** one pod run, same envelope as S0; rotate the RunPod key first.
- **Depends:** E1 promising (PPL/HS yes; AIME no: diag is 0/30, 30 capped).
- **Status:** **trainer ready; not recommended as a reasoning rescue.** The
  matched branch can plausibly close the PPL gap (codec-only 12.95 → branch
  9.60, and matching should beat the cross-codec 3.36 gain), but S1 AIME is
  still 0/30 with all items capped and short generation does not stop. Treat
  E2 as an optional PPL/HS ceiling test, not the critical path. Validated on a
  real-weights 2-layer prefix: LSQ4+imatrix banks built and verified bit-equal
  to the encoder, rank-512 both-branch attached, one LM+KD step
  (`lm 12.5944`, `kd 0.0094`, `tcond 0.0079`, finite grads).

### E3 — H128 fold on S1
- **Question:** does a block-Hadamard fold add enough to an LSQ4 base?
- **Build:** input-side H128 with explicit signs on the folded experts; reuse
  the Loom `prism.hadamard` path if Q2_0 rotation is added, or fold offline.
- **Gate:** full-model PPL/HS/AIME; the local probe is only ~3.5% weight error
  at ternary, so treat this as a small lever.
- **Cost:** local build + eval; engine rotation support needed for Q2_0.
- **Status:** parked until E2 says the base is close.

### E4 — Trellis codec for Scion
- **Question:** is a trellis codec (EXL3/QTIP or the TQ family) the only way to
  a viable pure 2-bit Scion?
- **Build:** one-layer parity first, then a full GGUF type or a TQ bridge; use
  the Strata HIP `exl3.cu` and `tests/testlib/trellis.py` as the reference.
- **Gate:** beat Facet small at ≤12.85 GB with a Scion branch.
- **Cost:** weeks; research.
- **Status:** **conditional on G-Codec** in the master plan. Primary candidate
  only if E5 restores reasoning and E14 shows a real 2-bit/3-bit upside.
  One-layer parity first; the hybrid (2-bit IQ + branch = 14/30 AIME) is the
  evidence that a codebook codec can work.

### E17 — Scion-VQ2 learned codebook
- **Question:** can a learned IQ2-style codebook (256×8 grid + signs, 2.0625
  bpw) beat Q2_0 and match/beat IQ2_XXS on real Qwen4 experts?
- **Build:** fidelity probe first (weight + expert-output error), then a GGUF
  type and a codec-matched branch. See
  [`SCION-CODEC-DESIGN.md`](SCION-CODEC-DESIGN.md).
- **Gate:** VQ2 must beat Q2_0 by a large margin and be at least as good as
  IQ2_XXS; otherwise the codec is not differentiated enough.
- **Cost:** probe local; type/kernels weeks.
- **Status:** **probe done (2026-12-11).** Best VQ2 (per-projection + H128) is
  0.473 expert-output error vs IQ2 0.484, at 2.21 vs 2.40 bpw. Per-tensor
  codebooks add no gain. This is IQ2-class at a lower rate, not a decisive win;
  the next step is a trellis/residual stage or accepting IQ2-class.

### E18 — Facet on Strata
- **Question:** can Facet use Strata's consumer streaming path?
- **Build:** pack with `tools/iq_pack.py`; run on the `qwen4exp` engine.
- **Gate:** load + generation parity with Loom, then the 6 GB streaming test.
- **Status:** **blocked on a 35B geometry port.** The pack builds, but Strata
  0.2.10 is compiled for 2560/640; Facet is 2048/512 with hyper-connections.
  The Qwen3.6 path has the right widths but the wrong block graph. A scoping
  build hit `fused_gr`/QSA tiling asserts (`LR=320`, `NB=80`, 12 heads/KV);
  this is kernel work, not constants. Scope:
  [`STRATA-FACET-PORT.md`](STRATA-FACET-PORT.md).

### E5 — 3-bit Scion bridge
- **Question:** does an IQ3_XXS Scion point beat Facet quality?
- **Build:** IQ3_XXS experts + the existing branch as a cross-codec arm.
- **Gate:** 8.4371 / 81.3% / 19/30 at ~15–16 GB. It is not smaller than Facet
  quality, so it is only a bridge.
- **Status:** **next P0 diagnostic** in the master plan; local build. Use it to
  confirm that a better codec restores generation/reasoning before committing
  to the trellis.

### E6 — 1-bit ladder
- **Question:** where is the cliff below 2 bits?
- **Build:** TQ1/IQ1_M, IQ1_S, Q1_0_G128 with codec-matched branches.
- **Gate:** only after a pure 2-bit Scion checkpoint holds.
- **Status:** blocked on E2.

---

## P1 — Facet

### E7 — Folded Facet IQ2/IQ3
- **Question:** does `prism.hadamard` folding improve the released Facet IQ
  bodies at the same size?
- **Build:** fold routed experts with block-128 explicit signs, quantize
  IQ2_XS/IQ2_S and IQ2_S/IQ3_XXS, add `prism.hadamard.*` metadata, run on
  Loom.
- **Gate:** PPL/HS/AIME vs the released bodies; keep only on a real win.
- **Cost:** days; pipeline + full-model eval.
- **Status:** **next (parallel, Facet family).**

### E8 — Fold scope
- **Question:** experts-only vs attention/dense too?
- **Build:** start experts-only (the 85–90% of the bytes); add attention only
  if E7 wins.
- **Status:** after E7.

---

## P1 — Consumer / engine

### E9 — 6 GB streaming test on Loom release + Facet small
- **Question:** does the existing Loom RDNA stack (expert cache, streamed KV,
  UMA GTT) put a 12.85 GB model on a 6 GB card acceptably?
- **Build:** Loom v1.1.1, Facet small + Q4 table, `-cmoe` /
  `MOE_EXPERT_CACHE_MIB` / streamed KV.
- **Gate:** 6 GB card, acceptable PPL/HS, measured tok/s and VRAM.
- **Cost:** local; no model change.
- **Status:** **6 GB path measured (2026-12-11) on the Scion engine.**
  Facet small + Q4 table on SSD, `-cmoe --moe-cache-mib 2048`:
  **4.79 GiB VRAM idle / 4.92 GiB after decode**, ~32.7 tok/s decode
  (32 tokens / 979 ms), 13-token prompt / 541 ms. The 9.2 GiB host expert
  set stays in RAM; the table is read from SSD.
  - **Corrected 2026-12-11:** the unified Loom `loom-v1.1.1` engine has the
    PLE-on-SSD path. `per_layer_token_embd.weight` (10,071 MiB) is created
    with `TENSOR_READ_LAZY` and stays in the GGUF mapping (`CPU_Mapped`); it
    is not a device tensor. With `-cmoe MOE_EXPERT_CACHE_MIB=0` (pure
    streaming) the unified engine measures **4.28 GB idle / 4.37 GB after**,
    answer `4`, stop. With a 2 GiB expert cache it is **8.84 GB**.
  - **20-chunk PPL: 9.2504 at the 6 GB configuration, and 9.2504 on the
    full GPU** — identical, so the offload/cache changes speed, not quality.
  - Chat: 2+2 is clean (`4`, stop). Fibonacci is a correct iterative function;
    at 512 tokens it keeps adding examples and hits the length cap, but the
    code is valid.
  - **Verdict: the 6 GB consumer target is met on both the Scion engine and
    the unified Loom `loom-v1.1.1` engine.** Strata is now an optional
    distribution/engine port, not a requirement for the VRAM result.

### E10 — Tiered KV / pq2_0m- **Question:** do Prism's `--kv-vram-cells` and `pq2_0m` 2-bit KV buy usable
  context on 20 GB/6 GB?
- **Build:** Prism HIP build on the 7900 XT; measure VRAM, tok/s, retrieval.
- **Gate:** no quality regression at the target context.
- **Status:** after E9 or E11.

### E11 — Prism rebase + canary
- **Question:** can we bring the latest ternary/Hadamard/KV work into our Prism
  fork?
- **Build:** rebase `moe-corr-runtime` onto `PrismML-Eng/prism`; resolve the
  Lloyd rule in `ggml-quants.c/h`; run the OLMoE canary (13.7365 / 14.49).
- **Gate:** canary passes; then use as the ternary tooling base.
- **Status:** tooling; not on the Scion checkpoint path.

### E12 — Loom rdna-boost port
- **Question:** which of the 28 release-branch blocks does Scion actually need?
- **Build:** no merge base; cherry-pick block 0000 already conflicts in 35
  files. Port only the blocks E9 proves necessary (expert cache, streamed KV,
  UMA GTT), one at a time.
- **Status:** **first build green and Facet-parity smoke passed (2026-12-11).**
  `loom-base` (default branch; build worktree `work/loom-scion-absorb`), based
  on `loom-v1.0.1-src`. The Scion v1 container/adapter/correction layer is
  merged (5 conflicts) and `build-hip-unified` builds `llama-perplexity` and
  `llama-server` (EXIT 0). Q4_0_G128 and PQ2_0/PTQ1_0/Q4X160 coexist.
  Release `loom-v1.1.1` is published (v1.1.0 was the first unified build).
  - Facet small 1-chunk PPL: **4.2490**, identical to the release and Scion
    engines.
  - 20-chunk PPL: **9.1542** vs the Scion engine's 9.2504 (~1% difference,
    better; kernel numerics, not a regression).
  - Chat 2+2: clean (`4`, stop, 0.53 s); full-GPU VRAM 12.4 GiB.
  - **6 GB cache test on the unified engine (first run): 20.15 GiB.** The
    diagnosis was wrong: the PLE table was already lazy (`lazy read enabled`,
    10,071 MiB in `CPU_Mapped`); the 20 GiB was the new movable-boundary slab
    mapping every free byte of VRAM for the expert-cache arena, even when
    `MOE_EXPERT_CACHE_MIB=2048` limited the cache itself.
  - **PLE/top-k runtime applied (2026-12-11):** `d228f6353` brings the
    PLE/top-k changes onto the unified branch. The loop/MTP sidecar conflicts
    were resolved to the release side, and `n_embd_nextn` references are
    aliased to the release’s `n_embd_out` (same hc-wide MTP width). Build is
    green again.
  - **Fixed in `loom-v1.1.1` (`e675c0387`):** an explicit `MOE_EXPERT_CACHE_MIB`
    now caps the slab's mapped arena (at init and in `slab_extend`). Same run:
    **8.84 GB** with a 2 GiB cache; **4.28 GB idle / 4.37 GB after** with
    `MOE_EXPERT_CACHE_MIB=0` (pure streaming). Both answer 2+2 with a clean
    stop. The PLE-on-SSD path is in the unified engine; no loader port is
    outstanding.
  - **CUDA port (2026-12-11):** the unified branch builds CUDA cleanly after
    separating the HIP-only VMM/MMB/qsa3 paths. Facet small PPL **4.2562** on
    an L4 (sm_89) vs 4.2490 ROCm. The MWR fusion is CUDA-off (it produced NaN);
    the standard reduction is used.

### E13 — Fused H128 + q8_1 microbenchmark
- **Question:** is the existing HIP Hadamard/quantize path a bottleneck?
- **Build:** benchmark `native_quant_act` / FWHT against a fused H128+q8_1
  kernel on gfx1100.
- **Status:** performance-only; after the model work.

---

## P2 — Reference

### E14 — EXL3 2.17/3.17 bpw reference
- **Question:** how much quality does the trellis codec actually buy on Qwen4?
- **Build:** run the existing quants (local 7900 XT if MoE works, else a short
  CUDA pod) on PPL/HS/AIME.
- **Gate:** reference only; not a Scion checkpoint.
- **Status:** **unblocked; P0 reference** in the master plan. E1 is done/failed;
  run 2.17/3.17 bpw before committing to the trellis.

### E15 — Upstream Qwen4/PLE/MTP pull
- **Question:** which upstream fixes are missing from Loom?
- **Build:** diff external PLE, PLE conv, QSA K/V rows, MTP normalization/
  `eh_proj`, FP8 checkpoint, auto-quant selector; port only confirmed gaps.
- **Status:** reference/tooling.

### E16 — 100-item AIME confirm
- **Question:** is the hybrid branch's AIME regression real?
- **Build:** 100-item reasoning set, hybrid vs Facet small.
- **Status:** optional; hybrid is diagnostic only.

---

## Parked / not now

- Full EXL3 GGUF tensor type (weeks; only if E14 wins).
- flash-hadamard CUDA→HIP port (the Hadamard part is already covered; FP8/FP4
  does not map to gfx1100).
- Full Loom release-branch merge (orphan stack; no merge base; block 0000
  conflicts in 35 files).
- PLE table compression (table lives on SSD; not a priority).
- Strata fork rebase (after a solid 12 GB/6 GB model exists).
- 3-bit Scion unless E2 fails.

---

## Protocol

- Hold body/MTP/PLE/table constant when comparing expert codecs.
- PPL: 200x512, top-12, plus held-out wikitext2-test.
- HS1000; AIME-30 directional, 100-item only for confirmation.
- Every checkpoint is one self-contained family file with its own hash.
- Hybrid/Facet/EXL3 results never count as Scion checkpoints.

## Status log

| date | experiment | result |
|---|---|---|
| 2026-12-10 | S0 Q2_0-Lloyd | failed: 10.5326 / 70.9% / 0/30 |
| 2026-12-10 | Hybrid Facet + pod branch 0.5x | diagnostic: 7.2326 held-out / 81.1% / 14 vs 17 same-engine |
| 2026-12-10 | H128 probe (real Qwen4 experts) | ternary ~3.5% rel-L2 gain; 9-level ~7.5% |
| 2026-12-11 | E1 S1 Q2_0-LSQ4 | codec 12.9521 / 70.9% HS; +S0 branch 9.5957 / 8.1855 held-out / 74.0% HS; AIME 0/30, 30 capped |
| 2026-12-11 | E1 generation smoke | base/branch/codec-only all fail to stop; Fibonacci prose/corrupt; Q2_0 codec is the blocker |
| 2026-12-11 | Facet on Strata | pack builds; 0.2.10 refuses 35B geometry (compiled 2560/640); port scoped 2-4 weeks |
| 2026-12-11 | Scion-VQ2 probe | VQ2+H128 0.473 vs IQ2 0.484 output error at 2.21 vs 2.40 bpw; per-tensor no gain |
| 2026-12-11 | E9 6 GB Facet | Scion engine: 4.85 GiB idle / 4.97 GiB after, ~32.7 tok/s; 20ch PPL 9.2504 == full GPU 9.2504 |
| 2026-12-11 | E12 Loom unification | `loom-base` builds; Facet 1ch 4.2490 identical, 20ch 9.1542 vs Scion 9.2504, chat clean; release `loom-v1.1.1` published; PLE-on-SSD verified (10,071 MiB lazy), 6 GB streaming 4.28/4.37 GB, 2 GiB cache 8.84 GB |
| 2026-12-11 | E12b slab cap | explicit `MOE_EXPERT_CACHE_MIB` now caps the slab arena; 20.15 -> 8.84 GB with a 2 GiB cache; 4.28/4.37 GB streaming |
| 2026-12-11 | E2 trainer prep | `--bank-quant lsq4 --bank-imatrix` added; 39 tests pass; 2-layer compact-check passed (`compact-check ok`) |

---

## Appendix — pod recipe

Preserved from the retired phase-1 runbook so E1/E2 remain reproducible.
Paths are examples; use the current source tree and the pod's mount points.

```sh
# 1. F16 body + MTP (no PLE)
python "scion/qwen 3.8/moe/qwen4exp_export.py" \
  --model-dir "$MODEL" --layers 40 --experts f16 --body f16 --ple none --mtp \
  --out "$WORK/f16-body-mtp.gguf"

# 2. full PLE donor (table + small PLE tensors)
python "scion/qwen 3.8/moe/qwen4exp_export.py" \
  --model-dir "$MODEL" --layers 40 --experts f16 --body f16 --ple q4_0_g128 \
  --out "$WORK/f16-ple-full.gguf"

# 3. imatrix
"$BIN/llama-imatrix" -m "$WORK/f16-body-mtp.gguf" -f "$CORPUS" \
  -c 512 -b 512 --chunks 256 -o "$WORK/imatrix.gguf"

# 4. S1: LSQ4 + imatrix + corrections + MTP (no PLE)
python "scion/qwen 3.8/moe/qwen4exp_export.py" \
  --model-dir "$MODEL" --layers 40 --experts pq2_0 --expert-quant lsq4 \
  --expert-imatrix "$WORK/imatrix.gguf" --body f16 --ple none --mtp \
  --branches "$BRANCHES" --routers none --branch-quant g128 --deploy-quant lloyd \
  --out "$WORK/scion-body.gguf"

# 5. small PLE tensors + table shard
python "$WORK/Facet/scripts/add_ple_small.py" \
  --base "$WORK/scion-body.gguf" --donor "$WORK/f16-ple-full.gguf" \
  --out "$WORK/scion-body-ple.gguf"
python "$WORK/Facet/scripts/extract_ple_shard.py" \
  --src "$WORK/f16-ple-full.gguf" --out "$WORK/scion-table-q4g128.gguf"

# 6. eval (A4B default)
"$BIN/llama-perplexity" -m "$WORK/scion-body-ple.gguf" \
  --ple "$WORK/scion-table-q4g128.gguf" -f "$CORPUS" \
  -c 512 -b 512 -ub 512 --chunks 200 \
  --override-kv qwen4exp.expert_used_count=int:12
"$BIN/llama-perplexity" -m "$WORK/scion-body-ple.gguf" \
  --ple "$WORK/scion-table-q4g128.gguf" -f "$WORK/corpora/hellaswag_val_full.txt" \
  --hellaswag --hellaswag-tasks 1000 -c 512 -b 512 -ub 512 \
  --override-kv qwen4exp.expert_used_count=int:12
```

Branch training (E2) uses the same `qwen4exp_proxy.py train` KD recipe as the
S0 branch: rank 512, target both, `--branch-quant g128`, KD from the FP8
teacher cache, and a bank built from the **same LSQ4 codec**. The S0 branch was
trained on Lloyd; do not reuse it as the S1 checkpoint. The pod run used 4,096
steps; the local 300-step `qwen4_loop_train.py` run is only a proxy.

**E2 delta (2026-12-11):** take the exact S0 pod command and add:

```sh
--bank-quant lsq4 --bank-imatrix /workspace/own-q2k-q3k-exps.npz
```

Keep `--quant lloyd` for the deployed branch weights. The trainer reads the
imatrix (GGUF or 189 MB `.npz` with the 120 expert `in_sum2` arrays), builds
the compact banks with the same 4-level encoder the S1 GGUF uses, and verifies
them against the reference encoder. No other recipe change is needed.


