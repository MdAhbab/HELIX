"""Command line for the external baselines: ``python -m helix.baselines``.

    python -m helix.baselines --model cnn|caduceus_ps|ntv2_50m|dnabert2|hyenadna_small|ldarnet_2m|
        rinalmo_micro|rnafm --data PATH.jsonl --run-name NAME [--mode full|lora|head]
        [--seeds 0 1 2] [--max-steps N] [--batch-size B] [--base-dir helix_model]

Canonical results go to ``<base-dir>/results/runs/<run-name>/canonical/`` as
``<task>__ext_<condition>_<split>_seed<k>.json`` (``split`` is ``test`` and ``test_dedup``),
with predictions, per-seed tables and the training trace next to them. This module is a
separate entry point so that ``helix.cli`` stays untouched.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from helix.baselines.registry import MODELS, MODES, get_spec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m helix.baselines",
        description="Fine-tune an external baseline on one prepared HELIX evaluation task.",
    )
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--data", required=True, help="prepared JSONL task (official source_split labels)")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--mode", default="full", choices=MODES,
                        help="full fine-tune, LoRA (falls back to head without peft), or linear head only")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-steps", type=int, default=None, help="optimizer steps (default: per model)")
    parser.add_argument("--batch-size", type=int, default=None, help="micro-batch size (default: per model)")
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--base-dir", default="helix_model", help="root for results/ (as in helix.cli)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--task", default=None, help="task name in the results (default: data file stem)")
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None, help="checks without gain before stopping")
    parser.add_argument("--lr", type=float, default=None, help="override the pretrained lr")
    parser.add_argument("--max-nt", type=int, default=None, help="centre-crop length in bases")
    parser.add_argument("--split-seed", type=int, default=0, help="seed of the validation carve")
    parser.add_argument("--val-max", type=int, default=None, help="cap on validation rows scored per check")
    parser.add_argument("--no-amp", action="store_true", help="fp32 forward even on CUDA")
    parser.add_argument("--grid-lr", type=float, nargs="+", default=None, help="CNN learning-rate grid")
    parser.add_argument("--grid-dropout", type=float, nargs="+", default=None, help="CNN dropout grid")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip a (task, model, mode, seed) already in the run directory")
    return parser


def _grid(args: argparse.Namespace):
    from helix.baselines.cnn import CNN_GRID

    if args.grid_lr is None and args.grid_dropout is None:
        return None
    lrs = args.grid_lr or sorted({point["lr"] for point in CNN_GRID}, reverse=True)
    dropouts = args.grid_dropout or sorted({point["dropout"] for point in CNN_GRID})
    return tuple({"lr": lr, "dropout": dropout} for lr in lrs for dropout in dropouts)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Heavy imports (torch, sklearn, the eval package) only after argument parsing.
    from helix.baselines.data import TaskSkippedError
    from helix.baselines.runner import Overrides, run_task

    spec = get_spec(args.model)
    over = Overrides(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        eval_every=args.eval_every,
        patience=args.patience,
        lr=args.lr,
        amp=False if args.no_amp else None,
        max_nt=args.max_nt,
        val_max=args.val_max,
        split_seed=args.split_seed,
        grid=_grid(args),
    )
    try:
        written = run_task(
            spec, args.data, run_name=args.run_name, base_dir=args.base_dir, seeds=args.seeds,
            mode=args.mode, over=over, device=args.device, task_name=args.task,
            skip_existing=args.skip_existing,
        )
    except TaskSkippedError as exc:
        print(f"SKIP {exc}")
        return 0
    print(f"Wrote {len(written)} canonical result file(s) to "
          f"{written[0].parent if written else '(none: all seeds already done)'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
