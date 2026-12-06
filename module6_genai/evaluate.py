"""Does the multi-agent layer help? Compares, on every scenario:

- base:     the planner/RL loop from main.py with no GenAI agents
- genai:    the full GenAI classroom (TA reports re-aim teaching, cold calls, hints)
- no_refine: GenAI classroom, but the teacher never re-aims an action at a reported misconception
- no_cold:   GenAI classroom without cold calls

    python -m module6_genai.evaluate                 # plan policy, 3 seeds (about 2 minutes)
    python -m module6_genai.evaluate --policy rl --seeds 5

Results are measured on the simulator's true state and saved to module6_genai/results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from main import run_episode
from module3_student_model.profiles import SCENARIOS
from module6_genai.classroom import GenAIClassroom

KEYS = ["known", "left_behind", "coverage", "misconceptions_left", "equity_gap"]
VARIANTS = {
    "base": None,
    "genai": {},
    "no_refine": {"teacher_refines": False},
    "no_cold": {"cold_calls": False},
}
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_variant(variant: str, scenario: str, seed: int, policy: str, n_students: int, time_budget: float) -> dict:
    opts = VARIANTS[variant]
    if opts is None:
        return run_episode(scenario, n_students, seed, policy, time_budget, verbose=False)
    lesson = GenAIClassroom(scenario=scenario, n_students=n_students, seed=seed, policy_name=policy,
                            time_budget=time_budget, **opts).run()
    m = dict(lesson.metrics)
    m["teaching_quality"] = lesson.report["teaching_quality"]
    m["unsupported"] = len(lesson.report["unsupported_students"])
    return m


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="plan", choices=["plan", "heuristic", "rl", "fixed", "threshold"])
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--students", type=int, default=24)
    parser.add_argument("--time-budget", type=float, default=80.0)
    args = parser.parse_args()

    table: dict[str, dict[str, dict[str, float]]] = {}
    print(f"policy {args.policy}, {args.seeds} seeds, {args.students} students, time budget {args.time_budget}")
    print(f"{'scenario':26}{'variant':11}" + "".join(f"{k:>21}" for k in KEYS))
    for scenario in SCENARIOS:
        table[scenario] = {}
        for variant in VARIANTS:
            runs = [run_variant(variant, scenario, s, args.policy, args.students, args.time_budget) for s in range(args.seeds)]
            table[scenario][variant] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            cells = [f"{np.mean([r[k] for r in runs]):.3f} ± {np.std([r[k] for r in runs]):.3f}" for k in KEYS]
            print(f"{scenario:26}{variant:11}" + "".join(f"{c:>21}" for c in cells))

    print("\nAverage over scenarios")
    for variant in VARIANTS:
        avg = {k: np.mean([table[s][variant][k] for s in SCENARIOS]) for k in KEYS}
        print(f"  {variant:11}" + "  ".join(f"{k} {v:.3f}" for k, v in avg.items()))

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"evaluation_{args.policy}.json"
    out.write_text(json.dumps({"args": vars(args), "results": table}, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
