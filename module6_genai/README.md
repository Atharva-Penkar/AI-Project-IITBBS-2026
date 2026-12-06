# Module 5 of the brief: Generative AI (multi-agent classroom)

A classroom of agents that talk: a **teacher**, three **teaching assistants**, one **student agent per simulated student** and an **evaluator**. The agents run on top of the other modules: the planning and RL modules choose each teaching action, the CSP forms the groups, the NLU pipeline reads students' questions and the student model tracks what everyone knows.

Run it from the project folder:

```bash
python main.py --genai --scenario confident_wrong --time-budget 40
python -m module6_genai.demo                      # the five situations from the brief, short lessons
python -m module6_genai.evaluate                  # does the agent layer help? about 3 minutes
```

`--transcript lesson.md` (or `.json`) saves the dialogue. `--policy rl` lets the Q-learning policy drive the teacher.

## The agents

| Agent | What it does | Where its decisions come from |
|---|---|---|
| Teacher (`TeacherAgent`) | Presents concepts, asks multiple-choice questions, runs group work, answers questions, calls on quiet students, stops one student from dominating | The action comes from the planner or RL policy. The teacher chooses the wording and an explanation style for each targeted student |
| Teaching assistants (`TAAgent`) | Each looks after a third of the class (TA1 the weakest students). They give hints to their CSP groups (each hint reaches the student model as a `HINT` event) and report recurring difficulties to the teacher | Student-model estimates, and the misconceptions and confusion they see in their students' answers and questions |
| Students (`StudentAgent`) | Answer questions, ask questions, join discussions, answer when called on | The simulator's true state: what the student knows and believes, how confident they are, whether they respond at all |
| Evaluator (`EvaluatorAgent`) | Scores each step, flags problems, tracks who is not getting support, writes the final report | The transcript, the student model and the simulator's true state |

### Students are not ideal

The brief points out that a language model asked to play a student tends to answer too well (Wu et al. 2025). Here a student agent never decides *what* to answer. The simulator decides whether the student answers, whether the answer is right and which misconception it shows. The agent only puts that into words that fit the profile:

```
s11 -> Teacher   (B), definitely. An AI problem is only a list of possible answers.   # confident and wrong
s03 -> Teacher   Um, maybe (A)? I'm not sure.                                         # hesitant
s08 -> Teacher   I'll guess (C).                                                      # right by luck
s05 -> Teacher   (no answer)                                                          # disengaged
```

With the Claude backend, a rephrased answer is kept only if it still picks the same option, or for a question, still states the same misconception. Otherwise the template line is used.

### Personalised explanations

For each teaching action the teacher groups the targeted students by what the student model says about them, and gives the largest group the main explanation and the others a short follow-up:

| Style | Chosen when | Example |
|---|---|---|
| `refutation` | P(misconception) >= 0.5, or the action targets a misconception | "A common mistake is to think that the heuristic is the cost already paid... That is not right: ..." |
| `bridge` | Low mastery and knowledge-graph search ranks a prerequisite as the likely cause | "First a quick recap of Path Cost g(n): ... With that in place, UCS means: ..." |
| `activity` | Engagement below 0.4 | "Quick challenge: Exercise: weighted route-finding. Remember, ..." |
| `worked_example` | Mastery below 0.45 | "Let's work through 'UCS frontier trace' step by step..." |
| `direct` | Otherwise | "Uniform-Cost Search (UCS): Expands the frontier node with the lowest..." |

The teacher answers questions the same way. A misconception gets a refutation, a request for an example gets a worked example, and an incomplete question ("What should I do here?") gets a question back about which part is unclear.

### TAs report, and the teacher reacts

When at least two of a TA's students show the same misconception (in a wrong answer they picked or in what they said), the TA reports it. Its next teaching action on that concept is then aimed at that misconception (`target_misconception`), and its explanation becomes a refutation. The rationale says so:

```
why: Plan for 'Path_Cost': example -> ... Teacher: aiming this example at misconception
     'g_is_remaining_cost' (5 signals among the targeted students, reported by TAs).
```

Students a TA reports as confused or silent go to the front of the queue for the teacher's next cold call.

### Grounding

Everything the teacher and TAs say is built from the knowledge graph (`grounding.py`): concept definitions, prerequisites, misconceptions and the resources listed for each concept. Quiz items use the definition as the right answer and the concept's misconceptions as the wrong options, the same options the simulator's answer model uses. Two checks run on every line:

- **grounding score**: the share of content words that come from the course material or a short list of ordinary classroom words;
- **false claims**: whether the line states a known misconception without any sign that it is being corrected.

A line from Claude that fails either check is replaced by the template line. The evaluator runs the same checks on the final transcript.

### The evaluator

At every step it scores:

- whether the talk was grounded;
- whether the action fits the class state (a misconception held by 15% or more of the class but not targeted, a lecture while engagement is low, a quiz on a concept the model is already sure about);
- how evenly the students who spoke shared the talking.

At the end it reports learning measured on the simulator's true state, gains by student type, how well the student model's estimates match the truth (Brier score), and students who are **not getting appropriate support**:

- they know under half of what was taught and got no targeted help for 8 steps;
- they hold a misconception the model has not detected;
- they know concepts the model thinks they don't;
- they never spoke and were never called on.

## Language backends

| `--llm` | What writes the lines | Needs |
|---|---|---|
| `template` (default) | Grounded templates. Deterministic, offline, used by the tests | Nothing |
| `claude` | Claude (`claude-opus-5-5`, low effort) rephrases each template line in the agent's voice, with role-specific system prompts (`prompts.py`) | `python -m pip install anthropic`, then `ant auth login` or `ANTHROPIC_API_KEY` |
| `auto` | Claude if a key is set, otherwise templates | |

In both modes the agents' decisions are identical, because Claude only changes the wording. Each Claude reply is checked before use (grounding, no false claims, the same option letter or student ids) and the template line is used if a check fails, the request fails or the model declines. The backend makes at most 200 requests per lesson by default (`ClaudeBackend(max_calls=...)`). After that it uses templates, so a long simulation has a known maximum cost. The report counts how many lines were generated, rejected and failed.

## Does the agent layer help?

`python -m module6_genai.evaluate` runs every scenario with three seeds (24 students, time budget 80) in four variants. `base` is the plain loop from `main.py`. `genai` is the full agent classroom. `no_refine` turns off the teacher re-aiming actions at TA-reported misconceptions, and `no_cold` turns off cold calls. Averages over the six scenarios:

Policy `plan`:

| Variant | Known | Left behind | Coverage | Misconceptions left per student | Equity gap |
|---|---|---|---|---|---|
| base | 0.562 | 0.264 | 0.566 | 1.88 | 0.050 |
| genai | 0.581 | **0.231** | **0.611** | **1.35** | 0.062 |
| no_refine | 0.556 | 0.266 | 0.566 | 1.81 | 0.051 |
| no_cold | **0.584** | **0.231** | 0.576 | 1.45 | **0.098** |

"Equity gap" is the gain of the third of students who started weakest minus the gain of the strongest third. Positive means the weaker students gained more. Per-scenario numbers with standard deviations are printed by the script and saved to `results/evaluation_plan.json`.

What we read from it:

- **With the planner, the agent classroom is better on every average.** It ends with 28% fewer misconceptions per student (1.35 vs 1.88), more knowledge (0.581 vs 0.562), fewer students left behind (23% vs 26%) and more of the syllabus covered (61% vs 57%).
- **The TA-report loop is what drives it.** Turning off only the re-aiming (`no_refine`) brings every number back to the baseline. The gain comes from TAs reporting misconceptions and the teacher targeting them, not from the extra dialogue.
- **Cold calls trade coverage for equity.** Without them, knowledge and left-behind are the same, coverage is lower (58% vs 61%), but the weaker students gain more (equity gap 0.098 vs 0.062). Cold calls give the student model evidence about quiet students, so the planner moves on sooner; they do not teach anyone.
- **With the RL policy the trade-off is different** (`python -m module6_genai.evaluate --policy rl`, saved to `results/evaluation_rl.json`):

  | Variant | Known | Left behind | Coverage | Misconceptions left | Equity gap |
  |---|---|---|---|---|---|
  | base | 0.611 | 0.204 | 0.717 | 1.82 | 0.073 |
  | genai | 0.603 | 0.225 | 0.884 | 1.44 | 0.032 |
  | no_refine | 0.594 | 0.243 | 0.869 | 1.81 | 0.022 |
  | no_cold | 0.612 | 0.213 | 0.793 | 1.52 | 0.064 |

  Re-aiming still cuts misconceptions (1.82 to 1.44). But the RL policy was trained without the agent layer, and the extra evidence from agents makes it confident sooner, so it moves on: coverage rises from 72% to 88%, while slightly more students are left behind and the weaker students' advantage shrinks. Retraining the RL policy inside the agent classroom would be the natural next step.
- The gains are not uniform across seeds: in individual lessons the agent classroom is sometimes slightly behind on knowledge, even though it almost always leaves fewer misconceptions.

These are simulator results. Re-aiming an action at a misconception works because in our simulator a targeted action removes a misconception far more often than an untargeted one (`UNLEARN_TARGETED = 0.5` vs `0.06`), so the size of the gain follows from that assumption.

## Files

| File | Contents |
|---|---|
| `classroom.py` | `GenAIClassroom`: the lesson loop that connects the agents to the planner, simulator, CSP, NLU and student model |
| `agents.py` | Teacher, TA, student and evaluator agents |
| `grounding.py` | Course facts, quiz items, grounding and false-claim checks |
| `llm.py` | Template and Claude backends |
| `prompts.py` | System prompts for the Claude backend |
| `demo.py` | Short lessons for the five evaluation situations |
| `evaluate.py` | The comparison above; results go to `results/` |
| `tests/test_genai.py` | Tests (offline; the Claude backend is tested with a fake client) |
