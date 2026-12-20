# Qwen4 / Scion status

**Updated:** 2026-12-19
**Phase:** PAUSED and published (S1-063…069). Canonical copy: this file in
`sky-is-green/scion` (`qwen 4/ternary-research-2026/docs/STATUS.md`).
**Plan:** [`SCION-PLAN.md`](SCION-PLAN.md) is the single authoritative plan.
**Rules:** `~/Desktop/system-rules.md` read this session.

## Last completed

- **S1 new path (2026-12-14):** 40-layer centered ternary base (31 GB int8,
  ~25 min, one spare card); 40-layer rank-16 adapters done (calibration gain
  17.1%); full pack **7.01 GB at 1.740 bpw**, exact trit round-trip.
  Held-out layer-0 expert error: base **0.4955**, adapter **0.4759** (4.0%);
  adapters overfit calibration, but the base still beats Q2_0 0.609.
  40-layer held-out layer-output error: **0.1031** mean (0.0398–0.2612).
  **Full ternary body runs at 12.98 GB.** Calibration data is a first-order
  lever: 8k base PPL **6.041**/arithmetic 5/10; **32k base PPL 4.989** and
  **19/20**; 64k is worse (5.119), so 32k is the sweet spot. The exportable
  rank-1 centering fold gives PPL **4.998** (vs 4.989 centered, 6.330 raw), and
  a Facet-container GGUF splice built a **10.25 GB** Loom model (body/PLE/
  tokenizer preserved, PTQ1_0 experts). It loads and is coherent, but **does
  not emit EOS** (gap 11–20 logits). The S0 panel was stopped at 0/100 instead
  of burning ~20 h on 16k caps. **The loop is not caused by splicing:** the
  clean PyTorch model (BF16 body, exact head, no Facet container) also fails to
  emit EOS. The splice is packaging-only and is not a clean fidelity result
  (Facet body is Q6_K; experts were calibrated on BF16 inputs; fold + PTQ1_0
  add error). Termination is now a first-class gate; recovery must train
  EOS/chat-end targets on the PyTorch model, then export from the BF16 source.
- **EOS diagnostics complete (2026-12-15, S1-035…037):** teacher-forced gold
  (teacher median gap 1.12, student 1.88); free-run chat 0/8 stops in both
  centered and fold (post-think boundary median gaps 2.38 / 3.00); Facet-quality
  control stops 16/16, and on those endings BF16 teacher is EOS rank-1 16/16
  while centered is 2/16 (median 1.88) and fold 0/16 (median 3.06). Deficit is
  a systematic ~2–3 logit EOS→`\n\n` flip at true ends. Artifacts:
  `calib/diag_eos.py`, `calib/diag_freerun.py`, `calib/diag_eos_facet.py`,
  `s1/eos-diag-teacher.json`, `s1/eos-freerun.json`, `s1/facet-endings.json`,
  `s1/eos-diag-facet.json`.
- Consolidated all Qwen4/Scion docs into `SCION-PLAN.md`; old plan archived at
  `archive/SCION-PLAN-2026-12-11.md`; README and appendix headers updated.
- E2 (LSQ4-matched branch) closed by user decision; no pod run.
- RunPod key rotated (user-confirmed).
- Pre-flight: work disk 458 GB free, 19 GB RAM available, spare card idle
  (45 MB), display card ~1.3 GB, no llama GPU process.
- The documented GPU guard/run pair and ROCm 7.2.4 tree are missing. The old
  wrappers were inspected but **not adopted**; the current engine links to
  system `/opt/rocm` and `llama-perplexity --help` loads. GPU launch method is
  pending user guidance because the system-rules doc is older than the engine.
- E5 exporter smoke: 1 layer F16, 5.5 s, 3.75 GB out, 5.8 GB peak RSS.
- E5 full F16 export: 71.75 GB in 145 s, peak RSS 14.6 GB, SHA256
  `4e8a3016…b43d013d`; log `work/e5-2026-12-12/logs/export-f16.log`.
- E5 eval freeze: `work/e5-2026-12-12/eval-freeze/` with 30-item file, SHA256SUMS.
- E5 tensor map: `work/e5-2026-12-12/iq3-all-exps.txt` (120 expert tensors).
- E5 IQ3 quantization done: **15.28 GB, 3.41 BPW** (19.8 min, CPU), SHA256
  `bdcebd6d…f817226bb4`.
- E5 PLE splice done: 15.33 GB.
- E5 short-chat gate passed for both codec-only and MoE-only branch: `2+2=4`,
  valid iterative Fibonacci, both stop. The both-branch adapter does **not**
  load in unified Loom (`attn_out` has no base-tensor anchor); the MoE-only
  adapter is the supported correction arm.
- **E5 AIME-30: codec-only 19/30 (12 caps, 18 stop); +MoE branch 16/30
  (10 caps, 20 stop).** S1 was 0/30 all capped; both E5 short chats are clean.
  The 3-item branch difference is inside the 30-item noise band: the codec is
  the reasoning lever; the branch is a PPL/HS add-on, not an AIME rescue.
  PPL/HS are still pending.
- Reviewed the TTF ternary lead (`oguzeldereli/ttf-ternary` + `ttf-conversion`).
  **E19 is negative:** on four real Qwen4 experts, conversion-only TTF is worse
  than Q2_0 — expert-out 0.649 (ALS) / 0.690 (GPTQ+r16 ternary) vs 0.609 Q2_0;
  IQ3 is 0.316. GPTQ matches the TTF reference bit-for-bit, so this is not an
  implementation artifact. E20 (full TTF conversion/recovery) is not justified
  without a real-activation probe or a funded recovery plan. Code is PolyForm
  Noncommercial.
- **Full-precision download complete and verified:** `Qwen/Qwen4-35B-A3B`
  (~113.7 GB, 33 BF16 shards) at `models-qwen4/qwen4-35b-bf16`. All 55 files
  match HF sizes; shard 1 SHA256 matches the HF LFS hash. Disk has ~273 GB free.
  Source decision PD-18. Spare card is on the S0 eval.
- **Layout check passed:** BF16 experts are stacked (`gate_up_proj
  [256,1024,2048]`, `down_proj [256,2048,512]`); first half = gate, second =
  up; down orientation matches. BF16→FP8 relative error ~2.66%, cos 0.9996.
  One layer ~1.6 GB BF16, ideal for layer-major training. The FP8 source uses
  per-expert tensors; do not mix layouts.
- **PLE decision:** Scion uses the **uncompressed BF16 PLE table** on SSD;
  gather only the rows needed; Q4 remains the compact deployment/Facet variant.
  The layer-1 smoke OOM was the constructor allocating the full 40.96 GB
  embedding; fixed by meta construction + BF16 row gather. Re-smoke running.
- **S0 complete — 100-item panel:** E5 IQ3 **41/100** (AIME 17, HMMT24 5,
  HMMT25 6, MATH500 13; 32 caps); Facet small **50/100** (16, 8, 14, 12; 31
  caps); Facet quality **55/100** (17, 7, 17, 14; 32 caps). The 2-bit/3-bit gap
  is only 5 items; E5 is 9 below Facet small. The AIME-30 tie hid this. The S0
  gate is now 50 (2-bit) / 55 (3-bit), not AIME-30.

## Next action

1. **LOCAL RESIDUAL-CORRECTION RUN TO PLATEAU (S1-075…082; local work).**
   Ported the Qwen3.8/FlashNext correction recipe to Qwen4 (rank-64
   residual-stream branches on attn out_proj + MoE block output; fp32
   router deltas; output-KD on mixed+hard2). Fast path (FastFoldExperts:
   chunked LUT unpack + padded bf16 bmm) cut expert layer 7.4x and
   end-to-end 2.1x; final continuation ran to global ~3432 steps in 8.3 h
   at 16.7 GB peak (expandable_segments, chunk 32).
   Likelihood: mixed KL 0.272->0.184 (e0)->0.155 (g3432); hard2 KL
   0.525->0.301->0.272 (best 0.262 at g2288) — diminishing returns after
   ~2.3k steps, matching the v1 plateau at 3-4k.
   Behavior: e0 Loom screens MATH500 3/6 stop 1/6 correct, hard 0/3;
   g3432 MATH500 2/6 stop 1/6 correct (algebra/1837 x=5; other stop
   wrong), hard 0/3 @8192; smoke 6/6; heldout chat 24/24. Best MATH500
   artifact remains mixed-a05 (2/6 correct). Corrections improved
   likelihood but not capability — local evidence does not justify pod
   spend for this recipe at rank 64.
   Next local options: rank-128/256 arm (capacity), more/better data,
   or native hybrid precision; otherwise reassess. Artifacts:
   s1/resid-corr-r64-e1plus/ (ckpt, ckpt-best, history, screens),
   s1/scion-native-40l-resid-r64-g3432.gguf, calib/train_resid_corr.py
   (+ build_hard2_seqs, convert_resid_ckpt, screen_pytorch_resid, diags).
2. **E19 is closed negative.** Do not start E20 without a real-activation probe
   or a funded recovery plan.
3. **Training plan:** `SCION-TRAINING-PLAN.md` proposes an own Apache-2.0
   layer-major trainer, local conversion/pilot/teacher cache, and a 24–48 GB
   spot only for the 10–30M-token recovery. Full-precision source is in place.
   No pod booked.
4. **E14 decision pending:** the EXL3 2.17 bpw reference needs a ~32 GB download
   (including the 20.8 GB n-gram table) and a local ROCm/pod runtime. Await
   user approval before downloading.
4. The old GPU guard/run wrappers are stale; GPU runs use the spare card
   directly with `HIP_VISIBLE_DEVICES=1` and `amd-smi` monitoring.

## Blockers

- User clarification on E5/E14 scope and the current GPU launch method.
- Rule-required approvals for any multi-GB conversion/download or pod.
- The documented GPU guard scripts and ROCm 7.2.4 tree are absent; do not run
  GPU work until the launch method is agreed.

## Running jobs

- None. No GPU inference process.
- No pods.

## Resource snapshot

- Work NVMe: 140 GB free (checked 2026-12-15; four ~31 GB `ternary*` trees).
- RAM: 30 GB total, 19 GB available, 28 GB swap free.
- Pod balance: $36.82; spend limit $80; no current spend.
