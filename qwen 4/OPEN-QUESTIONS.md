# Open questions — Qwen4-35B prep

**Status (2026-12-04): planning questions resolved; execution checks remain.**
The frozen decisions are in `DECISIONS.md`. Items below marked **resolved** are
settled for planning; items under "Execution checks" need a pod result, not a
new owner decision.

## Resolved

1. **Pod/budget.** `$60` all-in cap approved. Booking is deferred to
   pilot/dry-run readiness; primary is a RunPod Secure L40S 48 GB, fallback
   A100 80 GB, 96 GB RAM, 250 GB disk. The rate must satisfy
   `rate × hours + disk ≤ $60`; 40 h soft max, stop at $54/36 h for review.
2. **Baseline.** B0 is the FP8 source in vLLM/SGLang on the same pod. 32k if it
   fits; otherwise 16k for both arms, pre-registered. B1 BF16 is fallback only.
3. **Hard set.** Screen 90 (30/family from `items_r2`, 16k) and confirm 300
   (100/family `qwen4-hard-v1`, 32k). The confirm set is frozen before the
   sweep; official sets are conditional.
4. **Tolerance.** Confirm-set drop ≤3 pp with upper 95% CI ≤5 pp; PPL/KLD ≤5%
   relative; vision ≤3 pp/5 pp CI; MTP within 3 pp of the F16 arm. The earlier
   2 pp starting point is not resolvable with 300 items; a 2 pp claim needs
   ~1,000 paired items and a separate budget.
5. **Body sweep.** Q8_0 → Q6_K → Q5_K_M → Q4_K_M; screen each, confirm the
   smallest passing body, at most two confirm runs.
6. **PLE.** Q4_0 default; Q2 is an optional size experiment after Q4_0 passes,
   not a release requirement. Ship Q4_0 unless Q2 is measured within the same
   tolerance.
7. **MTP.** Converter `--mtp` draft; 100-prompt acceptance + 50-prompt identity.
   Fallback reference is F16 body + the same draft; no regression >3 pp.
8. **Vision.** F16 mmproj only; 150 frozen items (OCR/chart/real-image). Fallback
   reference is F16 body + the same mmproj in llama.cpp.
9. **Tokenizer/EOS.** Stage `tokenizer-compat/`; 100-prompt official parity must
   be 0 mismatches. Stop on `[248046, 248044]`; the PLE hash uses 248044.
10. **40-layer label.** Apply `qwen4-40-layer-label.patch`; display-only.
11. **Loop.** Separate written approval; not in the `$60`; PyTorch first; no
    loop training in this lane.
12. **Strata.** No Qwen4 port in this lane; not a body gate.
13. **Corrections.** Train only if the confirm set misses the text gate and a
    separate approval is given.
14. **Official sets.** LCB-40/AIME-30/GPQA-50 at 24k for B0 + final candidate
    only; run if budget remains, otherwise defer to a separate eval.

## Execution checks (pod results, not decisions)

- Which vLLM/SGLang build loads Qwen4 FP8; pin it.
- Does B0 fit 32k on the L40S, or is the 16k fallback needed?
- Does the 128-wide PLE table load at full size? (Not in the 6-shard slice.)
- Does the CUDA build pass the 4-layer text slice and the 4-layer server?
- Does `llama-server -md` accept the MTP-only draft? **Blocked locally**; plan
  the in-file fallback.
- Does `llama-mtmd-cli --jinja` handle the Qwen3-VL mmproj and image token
  248056? (Local pass; CUDA repeat.)
- Does the expert type survive as `TQ1_0_G128` after repack? (Local Q6_K pass;
  CUDA repeat.)
- Does the 40-layer label patch apply and display correctly?
- Do the official processor and the compat BPE agree on the pod, including
  EOS 248046/248044?
- What is the measured one-step loop fit on the local box? (Loop phase,
  separate approval.)
