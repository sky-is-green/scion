# 3.8 Qwen package

Frozen Scion Qwen3.8-Flash-Next work. **Released / closed / superseded.** The repository root is
`$WORK/scion`; this folder is `qwen 3.8/`.

- The Scion suite is this `qwen 3.8/` folder on branch `scion-test`. There is no
  nested `scion/` folder.
- `results/qfn/` — frozen QFN loop results; `docs/QFN-LOOP.md` is the report.
  The old `~/Desktop/scion-v3` lane and its symlink were published to GitHub,
  then deleted on 2026-12-04.
- `../qwen 4/` — separate prep folder for Qwen4-35B. It is not this repo and has
  no code checkout; the future 35B project will clone/copy the suite there.
- Shared at `$WORK`: `strata`, `scion-llama.cpp`, `models-p310`, `hivebench`.

Use `source env.sh` at the repo root before running 3.8 tools. Do not develop
Qwen4 work in this checkout; use `../qwen 4` and its own copy.

Closure: Q0 pass, Q1 neutral (subset-30 T1 15/30, T2 16/30, p=1.0), Q2 harness
built but the QFN compact step was aborted at 44/48. No QFN training. See
`docs/QFN-LOOP.md` and `results/qfn/`.
