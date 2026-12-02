"""A study is a YAML file in configs/studies/; its `kind` says what it does:

  compare            variants of a model config on identical rows (compare.py), the default
  selection          feature-group selection for the classical model (selection.py)
  tuning             hyperparameter search with Optuna (tuning.py)
  validation_design  which validation scheme to select models on (validation_design.py)
  generation         the GRU as a generator of event sequences (generation.py)
  error_analysis     where the final model loses, from saved predictions (error_analysis.py)
  submission         the final blend, refitted on all training data and scored once on the test set (submission.py)

Each kind provides run_study(name, spec, task, sample) and task_count(spec). A study's work splits
into task_count(spec) independent tasks; `task` runs one of them (one Slurm array task), and no
task runs all of them and then writes the study's tables.
"""
from pathlib import Path

from . import compare, error_analysis, generation, selection, submission, tuning, validation_design
from .config import find_config, load_yaml

KINDS = {"compare": compare, "selection": selection, "tuning": tuning, "validation_design": validation_design,
         "generation": generation, "error_analysis": error_analysis,
         "submission": submission}


def load_study(name):
    """(study name, spec, module of its kind) for a study named like `gru_inputs` (or a path to its file)."""
    path = find_config(name, "studies")
    spec = load_yaml(path)
    kind = spec.get("kind", "compare")
    if kind not in KINDS:
        raise ValueError(f"{path}: unknown kind {kind!r}; choose from {sorted(KINDS)}")
    return Path(path).stem, spec, KINDS[kind]


def run_study(study, task=None, sample=None, report=False):
    name, spec, kind = load_study(study)
    if report:
        if kind is not tuning:
            raise ValueError("--report is for tuning studies")
        return tuning.run_study(name, spec, report=True)
    count = kind.task_count(spec)
    if task is not None and not 0 <= task < count:
        raise ValueError(f"{name} has tasks 0-{count - 1}, not {task}")
    return kind.run_study(name, spec, task, sample)


def task_count(study):
    _, spec, kind = load_study(study)
    return kind.task_count(spec)
