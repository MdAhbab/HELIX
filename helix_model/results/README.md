# Results

Per-run outputs under `results/runs/<run_id>/`:

- `config.yaml` — the resolved configuration (provenance).
- `canonical/*.json` — one evaluation record per seed and condition. This is the only
  input to paper tables.
- `predictions/*.jsonl` — raw per-example predictions.
- `efficiency/*.jsonl` — per-iteration timing. The canonical metrics include
  compression, bases per second, trainable parameters, and peak VRAM on CUDA.
- `metrics.jsonl` / `metrics.csv` — training + evaluation metrics.
- `plots/` — created empty for figures; no plot is written automatically.
- `motifs/` — exported PWMs/PFMs (MEME format) and seqlet clusters.
- `tables/` — per-result numeric rows.

`results/ablations/sweep_manifest.json` lists the matched-compute ablation configs.
`results/paper/` is written by `helix result-tables` or `helix_model/scripts/build_paper_tables.py`.
Those commands read canonical JSON only. They fail if a requested run, seed, or
experiment-matrix condition is absent or duplicated. `metrics.csv`/`metrics.tex` have
one row per (workflow, task, split, condition, metric) with `n_seeds`, `mean`,
`ci95_low`, `ci95_high`, `baseline`, `paired_test`, `t_statistic`, `df`, and
`paired_p_vs_baseline` (test columns are blank for the baseline row or when the test
is undefined). Per-seed tables hold single-seed values and no tests. Classical TF-IDF logistic/SVM
baselines use the same canonical/prediction layout. The commands do not insert
placeholder numbers.
