# Agentic Classroom Digital Twin

**Group 8 · Artificial Intelligence · IIT Bhubaneswar · 2026**

Presentation: https://canva.link/ekody479wsmwqwn

A digital twin of a classroom: a simulated class where teaching strategies can be tried out safely before they are used on real students. A teacher agent decides what to do next (lecture, quiz, worked example, peer discussion, TA help, revision or moving on) for a class of simulated students who know different things, hold different misconceptions and speak up to different degrees. A team of AI agents (teacher, teaching assistants, students and an evaluator) runs each lesson, and we measure what actually helped, including whether it helped the weaker students or only the strong ones.

The simulated course is a short unit on search: BFS, DFS, path cost, priority queues, heuristics, UCS, greedy search and A*, 11 concepts in all.

![Python](https://img.shields.io/badge/python-3.12%2B-blue) ![Tests](https://img.shields.io/badge/tests-218%20passing-brightgreen) ![Offline](https://img.shields.io/badge/runs-offline%2C%20no%20API%20keys-lightgrey)

## Highlights

- **All five modules of the brief**, connected in one lesson loop: search and constraint satisfaction, planning, reasoning under uncertainty, reinforcement learning with language understanding, and generative AI agents.
- **A multi-agent classroom.** A teacher personalises its explanation for each student, three TAs give hints to their groups and report recurring misconceptions, the teacher re-aims its next action at what the TAs report, and an evaluator scores every step and flags students who are not getting support.
- **Realistic, imperfect students.** Students answer wrongly, hesitate, guess, stay silent or dominate the discussion. Their behaviour comes from the simulator, so the agents cannot make them unrealistically good.
- **Grounded agents.** Everything the teacher and TAs say is built from the course knowledge graph and checked for false claims.
- **Interactive dashboard** to run a lesson, replay it step by step with the full dialogue, and compare teaching strategies.
- **Measured results.** With the agents, the class ends with 28% fewer misconceptions per student, fewer students left behind and more of the syllabus covered (see [Results](#results)).
- **Runs offline.** No internet or API keys are needed. Claude can optionally write the agents' lines (`--llm claude`).

## Quick start

From the project folder (the one with `main.py` and `app.py`), on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at http://localhost:8501. Press Ctrl + C in the terminal to stop it. On Windows, see [Setup](#setup) for the activate command.

Next time, only the `source .venv/bin/activate` and `streamlit run app.py` lines are needed.

## The five modules

| Module of the brief | What we built | Folder |
|---|---|---|
| 1. Search and constraint satisfaction | A knowledge graph of the course; search over it to find the root cause of a student's difficulty; classroom scheduling (groups, TAs, time slots) as a CSP | `module1_knowledge_graph/`, `module2_csp/` |
| 2. Planning | A planner that searches for the cheapest sequence of lecture, quiz, discussion, exercise and assessment for the class's current state, and replans after every step | `module4_planner/` |
| 3. Uncertainty | Bayesian knowledge tracing of every student's mastery and misconceptions, and a classroom simulator with different student types | `module3_student_model/` |
| 4. Reinforcement learning and language understanding | Q-learning and SARSA teaching policies trained on the simulator; analysis of student questions (intent, concept, misconception) | `module5_rl/`, `module5_nlu/` |
| 5. Generative AI | Teacher, TA, student and evaluator agents that run the lesson, grounded in the course material | `module6_genai/` |

## Results

All results are on our simulator, averaged over six classroom scenarios and three seeds (24 students, time budget 80).

**With and without the agent layer** (planner strategy, `python -m module6_genai.evaluate`):

| | Known | Left behind | Coverage | Misconceptions per student |
|---|---|---|---|---|
| Without agents | 0.562 | 26.4% | 56.6% | 1.88 |
| **With agents** | **0.581** | **23.1%** | **61.1%** | **1.35** |

Most of the gain comes from the TA-report loop: when the teacher's re-aiming at TA-reported misconceptions is turned off, the results fall back to the baseline. Full tables, including the RL policy, are in [`module6_genai/README.md`](module6_genai/README.md).

**Teaching strategies compared** (`python main.py --compare`): see [What we found](#what-we-found) below.

## Setup

You need Python 3.12 or newer. We developed on 3.13 and also ran everything on 3.12; we haven't tried older versions. Check with `python --version` (or `python3 --version` on macOS and Linux).

Open a terminal in the project folder, the one that contains `main.py` and `requirements.txt`. In VS Code, Terminal > New Terminal does this for you.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Windows (Command Prompt)**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

After activating, your prompt starts with `(.venv)`. You have to activate again each time you open a new terminal; the other two steps are one-off.

Check that everything works:

```bash
python example.py
```

It takes about 20 seconds and should end with `21/21 checks passed`.

## The dashboard

```bash
streamlit run app.py
```

This opens a web dashboard in your browser. Pick a class and a teaching strategy in the sidebar, and the lesson runs straight away. The tabs show:

- **Lesson replay**: step through the lesson. For each step you see the action, why it was chosen, the conversation between teacher, TAs and students, the evaluator's flags, and a heatmap of the class (what the model believes, or what students really know).
- **Learning progress**: knowledge, model estimate, misconceptions and engagement over the lesson, and a timeline of the teacher's actions.
- **Students**: every student's type, real knowledge against the model's estimate, gain, participation and the evaluator's verdict, with each student's own conversation.
- **Knowledge graph**: the concept graph coloured by mastery, for the class or one student.
- **Agents & evaluator**: the evaluator's report, TA reports, personalised explanations, gains by type of student, and who is not getting support.
- **Compare strategies**: run all five strategies on the same class, and see the saved with/without-agents evaluation.

## Running the simulation

Run all commands from the project folder.

```bash
python main.py                                   # one lesson, default settings
python main.py --scenario widespread_misconception
python main.py --policy rl --scenario small_group_behind
python main.py --compare                         # every policy on every scenario, about 2 minutes
python main.py --genai --scenario confident_wrong # the multi-agent classroom: dialogue, rationale, evaluator report
```

`main.py` prints each teaching step with the reason it was chosen, the student groups the scheduler formed, what the language analysis made of student questions, a diagnosis for a struggling student, and a final summary. Outcomes are measured from the simulator's true student state, not from the model's estimates.

| Option | Default | Meaning |
|---|---|---|
| `--scenario` | `mixed` | Which kind of class to simulate (see below) |
| `--policy` | `plan` | Who chooses the next action (see below) |
| `--students` | 24 | Class size |
| `--seed` | 0 | Random seed; the same seed gives the same class and the same run |
| `--time-budget` | 80 | Class time available. A lecture or example costs 1, a quiz 0.5, a discussion or exercise 1.5 |
| `--no-csp` | off | Skip the group scheduler |
| `--no-nlu` | off | Skip the question analysis |
| `--compare` | off | Compare all policies on all scenarios instead of one run |
| `--seeds` | 3 | Number of seeds used by `--compare` |
| `--genai` | off | Run the lesson as a multi-agent classroom (teacher, TAs, students, evaluator) |
| `--llm` | `template` | With `--genai`: who writes the agents' lines, `template` (offline) or `claude` (needs `pip install anthropic` and `ant auth login` or `ANTHROPIC_API_KEY`) |
| `--transcript` | none | With `--genai`: save the dialogue to a `.md` or `.json` file |

Scenarios:

- `mixed`: a normal spread of strong, average and struggling students.
- `widespread_misconception`: about 70% of the class holds the same misconception (treating path cost g(n) as the remaining cost).
- `small_group_behind`: roughly one student in six is struggling.
- `dominant_talkers`: a few very talkative students dominate discussions.
- `confident_wrong`: some students are confident but hold misconceptions.
- `quiet_knowers`: a quarter of the class understands the material but rarely speaks.

Policies:

- `plan`: our planner. It searches for the cheapest sequence of lecture, quiz, discussion, exercise and assessment that fits the class's current state, and replans after every step.
- `heuristic`: a transparent set of if-then rules.
- `rl`: a Q-learning policy trained on the simulator.
- `fixed`: the same lecture, example, exercise, discussion, quiz routine for every concept.
- `threshold`: lecture and quiz, and repeat the lecture while the class average is below 0.6.

## What we found

Averages over all six scenarios and three seeds (24 students, time budget 80, `python main.py --compare`). "Known" is the share of student-concept pairs truly mastered across all 11 concepts. "Left behind" is the share of students who mastered less than 40% of the course. "Coverage" is the share of concepts the class got through.

| Policy | Known | Left behind | Coverage |
|---|---|---|---|
| rl | 0.611 | 0.204 | 0.717 |
| plan | 0.563 | 0.264 | 0.566 |
| fixed | 0.511 | 0.405 | 1.000 |
| heuristic | 0.464 | 0.465 | 0.409 |
| threshold | 0.459 | 0.475 | 1.000 |

The adaptive policies leave fewer students behind and end with more knowledge, but they spend time on weak spots and so don't finish the syllabus in the time available. The fixed plan covers everything and leaves 41% of students behind. The benefit is not uniform: in `dominant_talkers` the planner's lead over the fixed plan is small, and with seed 0 alone (the run in `example.py`) the fixed plan is slightly ahead on knowledge.

These are results on a simulator we built, not on real students. The RL README has a further caveat: a policy that simply gives seven worked examples per concept does about as well as the learned one, because worked examples are very effective in our simulator.

## How the pieces fit together

Each step of `main.py`:

1. The planner picks the next teaching action from the student model's estimates, using the chosen policy.
2. For peer-learning and TA actions, the classroom scheduler splits students into groups, TAs and time slots.
3. The simulator applies the action and returns events: quiz answers, questions, discussion contributions.
4. Student questions are re-labelled by the language-understanding pipeline.
5. The student model updates its estimates from the events.
6. For a struggling student, knowledge-graph search ranks the likely root causes and suggests resources.

With `--genai`, the same loop runs inside the agent classroom. The teacher turns each decision into explanations, chosen per student. Student agents voice the simulator's outcomes. TAs give hints to their groups and report recurring misconceptions, which the teacher then targets. The evaluator scores every step and flags students who are not getting support. See [`module6_genai/README.md`](module6_genai/README.md).

## Where things are

The folder numbers follow our team split, not the module numbers in the brief.

| Brief | Folder | What it holds |
|---|---|---|
| Module 1: search | [`module1_knowledge_graph/`](module1_knowledge_graph/README.md) | Concept graph, diagnostic search, student-knowledge graph, the course catalog every module uses |
| Module 1: constraint satisfaction | [`module2_csp/`](module2_csp/README.md) | Classroom scheduling as a CSP, with explanations when it is infeasible |
| Module 2: planning | [`module4_planner/`](module4_planner/README.md) | Teaching actions, the planner, and the loop that runs a lesson |
| Module 3: uncertainty | [`module3_student_model/`](module3_student_model/README.md) | Bayesian knowledge tracing, misconception beliefs, and the classroom simulator |
| Module 4: reinforcement learning | [`module5_rl/`](module5_rl/README.md) | Q-learning and SARSA teaching policies, baselines, evaluation |
| Module 4: language understanding | [`module5_nlu/`](module5_nlu/README.md) | Question intent, concept and misconception detection |
| Module 5: generative AI | [`module6_genai/`](module6_genai/README.md) | Teacher, TA, student and evaluator agents; grounding checks; optional Claude backend |
| Shared data formats | `shared/schema.py` | Events, estimates and summaries passed between modules |

`example.py` is a quick end-to-end check of every module. `test_main.py` and the tests inside each folder are run together by `python -m pytest`.

## Tests

```bash
python -m pytest
```

All tests should pass (218 at the time of writing, in about 5 seconds).

## If something goes wrong

- **`ModuleNotFoundError: No module named 'shared'` (or `module1_knowledge_graph`, etc.)**: you are not in the project folder. `cd` into the folder with `main.py`. Run modules as `python -m folder.script`, not `python folder/script.py`.
- **`ModuleNotFoundError: No module named 'numpy'` (or `pydantic`, `pytest`)**: the virtual environment isn't active. Activate it again; the prompt should show `(.venv)`.
- **`error: externally-managed-environment`** on macOS (Homebrew Python): you ran `pip` outside the virtual environment. Create and activate it first (`python3 -m venv .venv`, then `source .venv/bin/activate`), then install again.
- **`streamlit: command not found`**: activate the virtual environment, or run `python -m streamlit run app.py`.
- **`python: command not found`** on macOS or Linux: use `python3` for the `venv` step. After activating, `python` works. On Windows, try `py` instead of `python`.
- **PowerShell says "running scripts is disabled on this system"**: run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. Or use Command Prompt.
- **`FileNotFoundError` mentioning `module5_rl/results`**: run the command from the project folder.
