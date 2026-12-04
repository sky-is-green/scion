# Open questions — Qwen4-35B prep

The 35B project must answer these before spending pod time. The prep lane has
recommendations, not decisions. Items marked **resolved** are settled in code or
by the 2026-12-04 runtime decision; they still need a pod check.

## Pod (fill in later)

1. Provider/GPU: open. The technical envelope is in `POD.md`; 48 GB is
   comfortable, 24 GB only with PLE/vision offload.
2. Budget/rate/max hours: fill in by the 35B project. The current lane has no
   pod budget.
3. Disk: 250 GB is comfortable; 150 GB minimum for source + outputs.

## Text/PLE

4. Body sweep order and stopping point: Q8_0 → Q6_K → Q5_K_M → Q4_K_M. Is
   Q4_K_M acceptable if the hard-set drop is within tolerance?
5. PLE precision: Q4_0 (default) vs Q2. The table is 20B; Q2 saves ~5 GB. What
   is the quality threshold for accepting Q2? Pre-register it against Q4_0.
6. **Resolved locally:** `repack_body_kquant.sh` now uses `TQ1_0_G128`;
    `PTQ1_0` is only the legacy gguf-py enum name. Verify the copied type on
    the slice.
7. **Tolerance baseline:** compare against the FP8 source in a reference
   runtime (or a BF16 dequant), not a Scion variant. Also report the F16-body +
   ternary-expert ablation to separate body loss from expert loss.

## MTP

8. **Resolved in code:** use the converter's `--mtp` draft; the Scion text
   export is the target. `conversion/qwen4exp.py` has `supports_mtp_export =
   True` and the `_MTP_EXTRA` mappings; the Qwen4Moe patch aliases the
   architecture. Verify `llama-server -md` on the slice; fallback is the
   in-file MTP block.
9. MTP quantisation: F16 vs Q8_0 vs ternary. Acceptance is the gate, not size.
10. **Resolved for llama.cpp:** the draft tokenizer is in the GGUF; the 3.8
    `draft_vocab.bin` is not used. A later Strata port needs a fresh Qwen4
    subset.

## Vision

11. Keep the tower F16 (recommended). If the 35B project wants to shrink it,
    test Q8_0 only after text/vision parity is established.
12. Does `llama-mtmd-cli` handle the Qwen3-VL mmproj and the Qwen4 image tokens
    (`image_token_id` 248056) without changes? Verify on the slice.

## Runtime / loop

13. **Static audit, not a measured run:** Strata compiles QFN geometry (2560
    hidden, 48 layers, 48 GDN V-heads, 640 expert FF); its PLE reader is
    160-wide; the loader rejects Qwen4 at load. A Qwen4 Strata port is a
    separate engine project, not a body gate. The base model is
    llama.cpp-first.
14. Loop core band: L8–24 vs L12–28 vs L16–32; T=2 vs T=3. The current
    proposal is L12–28 (proportional to QFN [16,32)) and T=2 first.
15. No public Qwen4-35B loop adapter is known; plan for training, not drop-in.
16. Training data: the loop scope proposes 2–4k fresh prompts, 1–2k verified
    Qwen4 T=1 traces, 300–600 steps, seq 512/1024; confirm the data source and
    filter.
17. One-step fit: compact experts ~7 GB, dense ~5.6 GB, PLE Q4 ~11.5 GB; does
    it fit the local 2×20 GB + 30 GB, and what is the step time?
18. Loop runtime: train/evaluate in PyTorch first. Decide llama.cpp vs a Strata
    port only if the loop shows signal.

## Quality / eval

19. Freeze a Qwen4-appropriate paired set and tolerance before the sweep. The
    QFN 30-item screen cannot resolve a 2 pp effect; use a larger set or a
    pre-registered confidence interval. Suggested: ≤2 pp with a CI that
    excludes a larger loss, ≤5% relative PPL/KLD, vision within noise, MTP
    acceptance within 3–5 points.
20. Include vision and MTP in the release gate, not just text scores.
21. Is a correction branch needed if the body sweep is within tolerance? Only
    train if the sweep loses too much.
22. Tokenizer parity on the pod: the local 100-prompt check passed (compat BPE
    and reference `Qwen4Tokenizer` produced identical IDs); repeat with the
    official processor on a frozen prompt set. Verify EOS too:
    `generation_config.json` lists `[248046, 248044]`; the server must stop on
    both. The PLE hash uses 248044.
23. Apply `qwen4-40-layer-label.patch` (`case 40: LLM_TYPE_A3B`, display-only);
    verify on the slice and keep it separate from the converter patch.
24. **Resolved locally:** `_q4_text_config` falls back to `config.json` +
    `Qwen4ExpTextConfig` when `AutoConfig` rejects `qwen4_moe`; the tiny loop
    test covers it. Native `AutoModel` still needs transformers 5.26.0.dev0.
