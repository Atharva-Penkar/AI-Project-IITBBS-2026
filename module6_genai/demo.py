"""Short multi-agent lessons for the evaluation situations named in the brief.

    python -m module6_genai.demo                           # all five situations, short lessons
    python -m module6_genai.demo --scenario confident_wrong --time-budget 40
    python -m module6_genai.demo --llm claude              # Claude rephrases the agents' lines

Each lesson prints the classroom dialogue, why every action was chosen, the
evaluator's flags and its final report. The transcript is also saved as Markdown.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from module6_genai.classroom import GenAIClassroom
from module6_genai.llm import make_backend

SITUATIONS = {
    "widespread_misconception": "widespread misunderstanding of a concept",
    "small_group_behind": "a small group of students falling behind",
    "dominant_talkers": "highly active students dominating discussions",
    "confident_wrong": "incorrect but confident answers",
    "quiet_knowers": "students who understand a topic but rarely participate",
}
OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=[*SITUATIONS, "mixed"])
    parser.add_argument("--policy", default="plan", choices=["plan", "heuristic", "rl", "fixed", "threshold"])
    parser.add_argument("--time-budget", type=float, default=12.0)
    parser.add_argument("--students", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--llm", default="template", choices=["template", "claude", "auto"])
    args = parser.parse_args()

    backend = make_backend(args.llm)
    for scenario in [args.scenario] if args.scenario else list(SITUATIONS):
        print("\n" + "=" * 100)
        print(f"Situation: {SITUATIONS.get(scenario, 'a normal mixed class')}")
        print("=" * 100)
        lesson = GenAIClassroom(scenario=scenario, n_students=args.students, seed=args.seed, policy_name=args.policy,
                                time_budget=args.time_budget, backend=backend, verbose=True).run()
        path = lesson.save(OUT / f"transcript_{scenario}.md")
        print(f"\nTranscript saved to {path}")


if __name__ == "__main__":
    main()
