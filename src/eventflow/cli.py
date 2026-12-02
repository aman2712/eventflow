"""The project's command line: every experiment is a model config or a study.

    python -m eventflow run configs/models/gru.yaml [--seed 0] [--set KEY=VALUE ...] [--sample N]
    python -m eventflow study configs/studies/gru_inputs.yaml [--task I] [--sample N]
    python -m eventflow study configs/studies/gru_inputs.yaml --tasks      (how many tasks it has)
    python -m eventflow study configs/studies/tuning_gru.yaml --report     (tuning: write the trial table)

`run` cross-validates one model config. `study` runs a study (eventflow/study.py): all of it, or
one task of it (one Slurm array task; cluster/job.slurm passes the array index as --task). Runs
already done with identical settings are reused, never repeated.
--sample N uses only the first N training sequences, for quick checks; those runs are kept apart.
"""
import argparse

from .config import load_config, parse_overrides, with_overrides
from .experiment import Run, run
from .study import run_study, task_count


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "run":
        cfg = with_overrides(load_config(args.config), parse_overrides(args.set))
        if args.seed is not None:
            cfg = with_overrides(cfg, {"params.seed": args.seed})
        command = " ".join(["python -m eventflow run", args.config, *(f"--set {s}" for s in args.set),
                            *([f"--seed {args.seed}"] if args.seed is not None else [])])
        run(Run(_run_name(args.config), cfg, args.sample, command))
    elif args.tasks:
        print(task_count(args.study))
    else:
        run_study(args.study, args.task, args.sample, args.report)


def _run_name(config_path):
    """'models/gru' for configs/models/gru.yaml."""
    parts = config_path.replace("\\", "/").removesuffix(".yaml").split("/")
    return "/".join(parts[parts.index("configs") + 1:] if "configs" in parts else parts[-1:])


def _parser():
    parser = argparse.ArgumentParser(prog="python -m eventflow", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("run", help="cross-validate one model config")
    one.add_argument("config")
    one.add_argument("--seed", type=int, help="model seed (sets params.seed); folds never change")
    one.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value")
    one.add_argument("--sample", type=int, help="use only the first N training sequences")

    study = commands.add_parser("study", help="run a study, or one task of it")
    study.add_argument("study")
    study.add_argument("--task", type=int, help="run only this task (e.g. a Slurm array index)")
    study.add_argument("--tasks", action="store_true", help="print the study's number of tasks and exit")
    study.add_argument("--report", action="store_true", help="tuning studies: write the trial table and best setting")
    study.add_argument("--sample", type=int, help="use only the first N training sequences")
    return parser


if __name__ == "__main__":
    main()
