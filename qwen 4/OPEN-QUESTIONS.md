# Open questions — Qwen4-35B prep

The 35B project must answer these before spending pod time. The prep lane has
recommendations, not decisions.

## Pod

1. Provider/GPU: 48 GB class (A6000/L40S/6000 Ada) vs 24 GB budget vs CPU export
   + short GPU eval.
2. Budget: expected $16–48 for 20–40 h; current lane has no pod budget.
3. Disk: 200 GB is comfortable; 150 GB minimum for source + outputs.

## Text/PLE

4. Body sweep order and stopping point: Q8_0 → Q6_K → Q5_K_M → Q4_K_M. Is Q4_K_M
   acceptable if the hard-set drop is within tolerance?
5. PLE precision: Q4_0 (default) vs Q2. The table is 20B; Q2 saves ~5 GB. What
   is the quality threshold for accepting Q2?
6. Does `iq_pack.py` need `--compat-bf16` for the Qwen4 body, or do the Scion
   native types carry through?
7. Is a separate hidden-2048 embedding bridge needed for Strata, or can the pack
   supply `token_embd` directly?

## MTP

8. Export route: converter `--mtp` full-file vs extending `qwen4exp_export.py`
   with the `mtp.*` block. The latter avoids a 40 GB PLE intermediate.
9. MTP quantisation: F16 vs Q8_0 vs ternary. Acceptance is the gate, not size.
10. `draft_vocab.bin`: can the Qwen4 tokenizer reuse the 3.8 subset, or does it
    need a fresh subset from the Qwen4 vocab?

## Vision

11. Keep the tower F16 (recommended). If the 35B project wants to shrink it,
    test Q8_0 only after text/vision parity is established.
12. Does `strata-vision` handle the Qwen3-VL mmproj and the Qwen4 image tokens
    (`image_token_id` 248056) without changes?

## Runtime / loop

13. Strata `qwen4exp` support for 40 layers / 256 experts / PLE 20B: audit before
    promising serving.
14. Loop core band: L8–24 vs L12–28 vs L16–32; T=2 vs T=3.
15. No public Qwen4-35B loop adapter is known; plan for training, not drop-in.
16. Training data: Qwen4 self-distilled T=1 traces + fresh verified tasks; how
    many, and at what seq/step budget?
17. One-step fit: compact experts ~7 GB, dense ~5.6 GB, PLE ~10 GB; does it fit
    the local 2×20 GB + 30 GB, and what is the step time?

## Quality / eval

18. Freeze the hard paired set and tolerance before the sweep (suggested: ≤2 pp
    hard-set drop, ≤5% relative PPL/KLD, vision within noise).
19. Include vision and MTP in the release gate, not just text scores.
20. Is a correction branch needed if the body sweep is within tolerance? Only
    train if the sweep loses too much.
