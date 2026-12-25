"""Train / test split of step tasks (CONTRACT.md section 6).  Split by chemlab TASK, never by step.

  test     every step of the 10 acceptance tasks (robot_harness/acceptance/tasks_l4.txt, tasks_l5.txt): evaluation only
  train    steps of tasks whose chemlab split is a training split (chemlab_split in TRAIN_CHEMLAB_SPLITS)
  heldout  everything else (other chemlab test splits): not used this round
"""
from __future__ import annotations

from functools import lru_cache

from . import REPO

ACCEPTANCE = (REPO / "robot_harness" / "acceptance" / "tasks_l4.txt", REPO / "robot_harness" / "acceptance" / "tasks_l5.txt")
TRAIN_CHEMLAB_SPLITS = ("train",)
SPLITS = ("train", "test", "heldout")


class SplitViolation(RuntimeError):
    pass


@lru_cache(maxsize=1)
def test_tasks() -> frozenset:
    out = set()
    for p in ACCEPTANCE:
        out.update(x.strip() for x in p.read_text().split() if x.strip())
    return frozenset(out)


# the whole-task benchmark set v1 = 10 L4 tasks that were never used in development, pass the
# no-model preflight and are fully built in the scene.  They are evaluation only from now on; every task of their families (same id
# without the trailing _N) leaves the training pool.  test_tasks() (the 10 acceptance tasks, what the step index records as 'test') is
# unchanged; eval_tasks() is the union.
BENCHMARK = REPO / "rua" / "wholetask" / "benchmark_l4_v1.txt"
# 12-13 ("fixed -> run again", amendment SD): the first round on v1 (1212_1523) was spoiled by harness defects and the defects
# were then fixed against its records, so its 10 tasks are no longer a clean benchmark.  They are SHAKEDOWN tasks now: no-model infra
# checks (preflight / probes / replay) and paid whole-system runs may use them, a result on them is never a benchmark score, and their
# families stay out of every training / teacher-trace / evolution pool.  A new benchmark set is a new file with untouched tasks.
SHAKEDOWN = REPO / "rua" / "wholetask" / "shakedown_l4.txt"


def family_of(task_id: str) -> str:
    import re

    return re.sub(r"_\d+$", "", task_id)


def _listed(path) -> frozenset:
    return frozenset(x.strip() for x in path.read_text().split() if x.strip()) if path.exists() else frozenset()


@lru_cache(maxsize=1)
def shakedown_tasks() -> frozenset:
    return _listed(SHAKEDOWN)


@lru_cache(maxsize=1)
def benchmark_tasks() -> frozenset:
    """The clean benchmark tasks (a task moved to the shakedown list is no longer one)."""
    return _listed(BENCHMARK) - shakedown_tasks()


@lru_cache(maxsize=1)
def benchmark_families() -> frozenset:
    """Families closed to training: of the benchmark tasks and of the shakedown tasks."""
    return frozenset(family_of(t) for t in (_listed(BENCHMARK) | shakedown_tasks()))


def eval_tasks() -> frozenset:
    return test_tasks() | benchmark_tasks() | shakedown_tasks()


def task_of(step_task: str) -> str:
    """'<task>/<n>/<class>' -> '<task>'."""
    parts = step_task.split("/")
    if len(parts) != 3 or not parts[1].isdigit():
        raise ValueError(f"step task id must be <task>/<n>/<class>, got {step_task!r}")
    return parts[0]


def split_for(task_id: str, chemlab_split: str | None) -> str:
    if task_id in test_tasks():
        return "test"
    return "train" if chemlab_split in TRAIN_CHEMLAB_SPLITS else "heldout"


def assert_train(step_task: str, recorded_split: str, shakedown_ok: bool = False) -> None:
    """Every train-time script (write / evolve / gate) calls this before it touches a step task.  shakedown_ok: only the no-model infra
    checks (preflight, probe stand-in, diagnostics of such an episode) pass it; a shakedown task itself is then admitted."""
    if task_of(step_task) in test_tasks() or recorded_split != "train":
        raise SplitViolation(f"{step_task} is not a training step (split {recorded_split})")
    if shakedown_ok and task_of(step_task) in shakedown_tasks():
        return
    if family_of(task_of(step_task)) in benchmark_families():
        raise SplitViolation(f"{step_task}: its family is in the whole-task benchmark set (evaluation only since 12-12)")
