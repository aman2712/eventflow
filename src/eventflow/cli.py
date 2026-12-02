"""The project's command line. Every experiment is a model config or a study, named by its file in
configs/models/ or configs/studies/ without `.yaml`:

    eventflow list                          every model config and study, with what it is for
    eventflow run gru --seed 0              cross-validate one model config
    eventflow study gru_inputs              run a study: every run it needs, then its table
    eventflow study gru_inputs --task 3     only one of its runs (one Slurm array task)
    eventflow study gru_inputs --tasks      how many tasks it has
    eventflow study tuning_gru --report     tuning studies: write the trial table and best setting

Runs already done with identical settings are reused, never repeated. --sample N uses only the
first N training sequences, for quick checks; those runs are kept apart from the real ones.
`python -m eventflow` works the same as `eventflow`.
"""
import argparse

from .config import available, find_config, load_config, load_yaml, parse_overrides, with_overrides
from .experiment import Run, run
from .study import run_study, task_count


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "list":
        list_configs()
    elif args.command == "run":
        run_model(args)
    elif args.tasks:
        print(task_count(args.study))
    else:
        run_study(args.study, args.task, args.sample, args.report)


def list_configs():
    for folder, title in (("models", "Model configs (eventflow run <name>)"), ("studies", "Studies (eventflow study <name>)")):
        print(title)
        for name in available(folder):
            description = load_yaml(find_config(name, folder)).get("description", "")
            print(f"  {name:24s} {_first_sentence(description)}")
        print()


def _first_sentence(text):
    ends = [i for i in (text.find(". "), text.find("? ")) if i >= 0]
    return text[:min(ends) + 1] if ends else text


def run_model(args):
    cfg = with_overrides(load_config(args.config), parse_overrides(args.set))
    if args.seed is not None:
        cfg = with_overrides(cfg, {"params.seed": args.seed})
    command = " ".join(["eventflow run", args.config, *(f"--set {s}" for s in args.set),
                        *([f"--seed {args.seed}"] if args.seed is not None else [])])
    name = find_config(args.config, "models").stem
    run(Run(f"models/{name}", cfg, args.sample, command))


def _parser():
    parser = argparse.ArgumentParser(prog="eventflow", description="EventFlow: next-event prediction experiments.",
                                     epilog="Examples: eventflow list | eventflow run gru --seed 0 | eventflow study gru_inputs")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="list every model config and study")

    one = commands.add_parser("run", help="cross-validate one model config")
    one.add_argument("config", help="a model config name, e.g. gru or earlier/gru_128x2")
    one.add_argument("--seed", type=int, help="model seed (sets params.seed); folds never change")
    one.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value")
    one.add_argument("--sample", type=int, help="use only the first N training sequences")

    study = commands.add_parser("study", help="run a study, or one task of it")
    study.add_argument("study", help="a study name, e.g. gru_inputs")
    study.add_argument("--task", type=int, help="run only this task (e.g. a Slurm array index)")
    study.add_argument("--tasks", action="store_true", help="print the study's number of tasks and exit")
    study.add_argument("--report", action="store_true", help="tuning studies: write the trial table and best setting")
    study.add_argument("--sample", type=int, help="use only the first N training sequences")
    return parser


if __name__ == "__main__":
    main()
