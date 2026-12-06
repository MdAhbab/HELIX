# Checkpoints

Run checkpoints written by the trainer (git-ignored).

Each run gets `checkpoints/<run_id>/` containing atomic `latest.pt`, periodic
`step_*.pt`, and metric-selected `best.pt`. Every checkpoint stores model weights,
optimizer/scheduler/scaler state, RNG states, the data sampler cursor, step/epoch/
tokens-seen counters, the resolved config, dataset-manifest hashes, and an env report
for exact, reproducible resume.
