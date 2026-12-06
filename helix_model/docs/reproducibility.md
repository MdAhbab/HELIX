# Reproducibility

See the [repository README](../../README.md) for installation and reproduction commands.
This page documents what the `helix` codebase guarantees for deterministic execution and provenance.

## Guarantees

- **Seeded determinism.** `seed_everything(seed)` seeds Python, NumPy, and Torch and
  requests deterministic algorithms (`warn_only=True`). `tiny` uses `device: cpu`.
- **Checkpointed RNG.** Python, NumPy, and Torch CPU+CUDA RNG states, the data-stream
  cursor, and all counters (step, tokens, best metric, early-stopping patience) are
  saved and restored.
- **Deterministic data.** Training order is a pure function of
  `(seed, epoch, position)`; each example's masking and augmentation is a pure
  function of `(seed, epoch, index)`.
- **Fixed splits across seeds.** `data.split_seed` (0 in `research_16gb` and
  `base_paper`) fixes the grouped split, so seeds 0, 1, 2 differ only in training
  randomness, not in which species are held out.
- **Verified.** `tests/test_checkpoint.py` trains to N, interrupts, resumes (also
  after a validation log), and asserts that the final weights hash matches an
  uninterrupted run bit for bit. This holds on CPU. On CUDA, atomic scatter-add in
  the tokenizer is not deterministic, so a resumed GPU run is equivalent but not
  bit-identical.
- **Safe resume.** A fresh start refuses a run that already has checkpoints;
  `--resume` refuses a missing checkpoint and a corpus whose hashes differ from the
  checkpoint.

## Per-run provenance

Each run writes `results/runs/<run_id>/`:

- `config.yaml` (fully resolved), `env.json`, `data_provenance.json`;
- `metrics.jsonl` and `metrics.csv` (train and validation rows, including per-term
  `_active`/`_skipped` flags);
- `canonical/<task>__<name>.json`: one file per evaluation and task (schema
  `helix.canonical-result.v1`; `validation.json` and `final_test.json` keep their names)
  with resolved config, seed, split, condition, checkpoint SHA-256, and data hashes;
- `predictions/*.jsonl`, `efficiency/*.jsonl`, `tables/*_per_seed.csv`;
- checkpoints in `checkpoints/<run_id>/` with dataset hashes embedded.

`helix validate` and `helix final-test` refuse a checkpoint without hashes or with
hashes that differ from `--data`. Seed summaries (mean, 95% t interval, and against a
baseline condition the paired two-sided t-test with `t_statistic`, `df` = seeds - 1,
and p-value; no multiplicity correction) are built only by `helix result-tables` or
`helix_model/scripts/build_paper_tables.py`; a missing run, seed, or experiment-matrix condition
is an error and nothing is filled in.

## Smoke workflow

```bash
python helix_model/scripts/smoke.py --steps 20
# prepare → train → interrupt@10 → resume → validate → final-test → motif-export → continual
```

## Checklist

- [x] Resolved config, environment, and data hashes stored per run.
- [x] RNG and data cursor checkpointed; bit-for-bit resume tested on CPU.
- [x] Correctness with no custom CUDA kernels (chunked portable SSM + SDPA).
- [x] Corpus and evaluation payloads are LF on every OS, so SHA-256 values match across machines.
- [x] Corpus sampling is seeded (`--sample-seed`) and independent of file order.
- [x] Validation-based selection separated from a one-shot final test.
- [x] `pytest`, `ruff`, and `mypy --config-file helix_model/pyproject.toml` pass.
