"""The multi-agent GenAI classroom: one lesson with teacher, TA, student and evaluator agents.

Each step:
  1. The planner (with the plan, heuristic or RL policy) chooses a teaching action.
  2. The teacher may aim it at a misconception the TAs reported, then explains,
     asks or organises group work, personalising the explanation per student.
  3. The simulator applies the action; student agents put the outcomes into
     words; the NLU pipeline reads the students' questions; the student model
     updates its estimates.
  4. TAs give hints to their CSP groups and report recurring difficulties.
  5. The teacher answers questions, calls on quiet students and stops anyone
     from dominating the discussion.
  6. The evaluator scores the step and tracks who is not getting support.

    from module6_genai.classroom import GenAIClassroom
    result = GenAIClassroom(scenario="confident_wrong").run()
    print(result.report["narrative"])
"""

from __future__ import annotations

import dataclasses
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from module1_knowledge_graph.catalog import load_course_catalog
from module2_csp.adapter import GroupScheduler
from module3_student_model import ClassroomSimulator, StudentModelEngine, make_classroom
from module3_student_model.engine import EngineConfig
from module4_planner.executor import AdaptiveExecutor
from module4_planner.planner import AdaptivePlanner
from module5_rl.actions import time_cost
from module5_rl.metrics import compute_metrics, known_matrix
from module6_genai.agents import (
    ANSWER_ACTIONS,
    EvaluatorAgent,
    StudentAgent,
    TAAgent,
    TeacherAgent,
    Turn,
)
from module6_genai.grounding import CourseContext, QuizItem
from module6_genai.llm import LLMBackend, make_backend
from shared.schema import ActionType, Event, EventType


@dataclass
class LessonResult:
    metrics: dict[str, float]
    report: dict
    transcript: list[Turn] = field(default_factory=list)
    backend: str = "template"
    history: list[dict] = field(default_factory=list)
    """One snapshot of the class per step (see GenAIClassroom.snapshot), for replay and charts."""
    students: list[dict] = field(default_factory=list)
    concepts: list[dict] = field(default_factory=list)

    def transcript_markdown(self) -> str:
        lines, step = [], None
        for t in self.transcript:
            if t.step != step:
                step = t.step
                lines.append(f"\n### Step {step}\n")
            who = f"**{t.speaker}** -> {t.audience}"
            lines.append(f"- {who}: {t.text}")
            if t.role == "teacher" and t.meta.get("rationale"):
                lines.append(f"  - *why*: {t.meta['rationale']}")
        return "\n".join(lines).lstrip()

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            payload = {
                "metrics": self.metrics,
                "report": self.report,
                "backend": self.backend,
                "transcript": [dataclasses.asdict(t) for t in self.transcript],
                "history": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in h.items()} for h in self.history],
            }
            path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
        else:
            path.write_text(f"# Classroom transcript\n\n{self.transcript_markdown()}\n\n## Evaluator\n\n{self.report['narrative']}\n", encoding="utf-8")
        return path


class GenAIClassroom:
    def __init__(
        self,
        scenario: str = "mixed",
        n_students: int = 24,
        seed: int = 0,
        policy_name: str = "plan",
        time_budget: float = 80.0,
        backend: LLMBackend | str = "template",
        use_csp: bool = True,
        use_nlu: bool = True,
        teacher_refines: bool = True,
        cold_calls: bool = True,
        verbose: bool = False,
        max_student_lines: int = 6,
    ) -> None:
        from main import WIDESPREAD_MISCONCEPTION, make_nlu_hook, make_policy  # avoid an import cycle

        self.catalog = load_course_catalog()
        self.ctx = CourseContext(self.catalog)
        self.backend = make_backend(backend) if isinstance(backend, str) else backend
        self.scenario, self.seed, self.time_budget = scenario, seed, time_budget
        self.verbose, self.max_student_lines = verbose, max_student_lines
        self.cold_calls = cold_calls

        profiles = make_classroom(self.catalog, scenario, n_students, seed=seed, widespread_misconception=WIDESPREAD_MISCONCEPTION)
        self.sim = ClassroomSimulator(self.catalog, profiles, seed=seed)
        self.engine = StudentModelEngine(self.catalog, self.sim.student_ids(), dataclasses.replace(EngineConfig(), seed=seed))
        self.policy = make_policy(policy_name, self.catalog, time_budget)
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        self.planner = AdaptivePlanner(self.catalog, policy=self.policy)
        self.policy_name = policy_name

        rng = np.random.default_rng(10_000 + seed)  # agents never draw from the simulator's generator
        self.students = {p.student_id: StudentAgent(p, self.ctx, self.backend, rng) for p in profiles}
        self.scheduler = GroupScheduler(self.catalog, self.sim.student_ids(), seed=seed) if use_csp else None
        ta_names = [t.tid for t in self.scheduler.tas] if self.scheduler else ["TA1", "TA2", "TA3"]
        self.tas = {name: TAAgent(name, self.ctx, self.backend) for name in ta_names}
        self.teacher = TeacherAgent(self.ctx, self.backend, refine_targets=teacher_refines)
        self.evaluator = EvaluatorAgent(self.ctx, self.backend, self.sim)

        self._nlu = make_nlu_hook(self.catalog, None) if use_nlu else None
        self._quiz: QuizItem | None = None
        self.executor = AdaptiveExecutor(group_scheduler=self.scheduler, event_hook=self._event_hook)
        self.transcript: list[Turn] = []

    # --------------------------------------------------------------- helpers
    def _event_hook(self, event: Event) -> Event:
        """Student agents put each simulator outcome into words, then NLU reads questions."""
        agent = self.students[event.student_id]
        if event.type in (EventType.QUIZ_ANSWER, EventType.EXERCISE, EventType.NO_RESPONSE) and self._quiz is not None:
            text = agent.answer_text(event, self._quiz, self.sim.true_mastery(event.student_id, event.concept_id))
            event = event.model_copy(update={"text": text})
        elif event.type in (EventType.QUESTION, EventType.DISCUSSION):
            event = event.model_copy(update={"text": agent.question_text(event)})
        return self._nlu(event) if self._nlu is not None else event

    def _assign_support_groups(self, concept_id: str) -> None:
        """Each TA looks after a slice of the class, weakest students first (TA1 gets the weakest)."""
        scope = [concept_id, *[p for p, _ in self.ctx.facts(concept_id).prerequisites]]
        ids = sorted(
            self.engine.student_ids(),
            key=lambda s: np.mean([self.engine.get_student(s).concepts[c].p_mastery for c in scope]),
        )
        names = list(self.tas)
        for ta, chunk in zip(names, np.array_split(np.array(ids), len(names))):
            self.tas[ta].students = [str(s) for s in chunk]

    def _student_turns(self, events: list[Event], step: int, audience: str) -> list[Turn]:
        turns = []
        for e in events:
            if e.type == EventType.INSTRUCTION or e.type == EventType.HINT or not e.text:
                continue
            kind = "question" if e.type in (EventType.QUESTION, EventType.DISCUSSION) else "answer"
            meta = {"correct": e.correct, "misconception": e.chosen_misconception,
                    "intent": e.intent.value if e.intent else None, "signals": e.misconception_signals}
            turns.append(Turn(step, e.student_id, "student", e.text, audience, kind, meta))
        return turns

    def _print_step(self, step: int, decision, turns: list[Turn], record) -> None:
        print(f"\n[{step:3d}] {decision.action.value} on {decision.concept_id}"
              f" -> {len(decision.target_student_ids) or 'all'} student(s)")
        print(f"      why: {decision.rationale}")
        answers = [t for t in turns if t.role == "student" and t.kind == "answer"]
        shown = 0
        for t in turns:
            if t.role == "student" and t.kind == "answer":
                if shown >= self.max_student_lines:
                    continue
                shown += 1
            print(f"      {t.render()}")
        if len(answers) > shown:
            n_ok = sum(1 for t in answers if t.meta.get("correct"))
            print(f"      ... {len(answers) - shown} more answers ({n_ok}/{len(answers)} correct overall)")
        for f in record.flags:
            print(f"      Evaluator flag: {f}")

    def snapshot(self, step: int, decision=None, time_left: float = 0.0, quality: float | None = None) -> dict:
        """Estimated and true state of every student on every concept at this point of the lesson."""
        sids, cids = self.sim.student_ids(), self.catalog.concept_ids()
        ests = [self.engine.get_student(s) for s in sids]
        return {
            "step": step,
            "action": decision.action.value if decision is not None else "start",
            "concept": decision.concept_id if decision is not None else None,
            "n_targets": len(decision.target_student_ids) if decision is not None else 0,
            "time_left": time_left,
            "quality": quality,
            "est": np.array([[e.concepts[c].p_mastery for c in cids] for e in ests]).round(3),
            "known": np.array([[float(self.sim.true_mastery(s, c)) for c in cids] for s in sids]),
            "misc_true": np.array([len(self.sim.true_misconceptions(s)) for s in sids]),
            "misc_est": np.array([sum(p >= 0.5 for c in cids for p in e.concepts[c].misconceptions.values()) for e in ests]),
            "engagement": np.array([self.sim.true_engagement(s) for s in sids]).round(3),
            "participation": np.array([e.participation for e in ests]).round(3),
            "completed": sorted(self.planner.completed_concepts),
        }

    # ------------------------------------------------------------------ run
    def run(self) -> LessonResult:
        known0 = known_matrix(self.sim, self.catalog)
        if self.verbose:
            print(f"GenAI classroom: scenario {self.scenario}, {len(self.students)} students, policy {self.policy_name}, "
                  f"time budget {self.time_budget}, language backend {self.backend.name}")
        time_left, steps, step_no = self.time_budget, 0, 0
        taught: list[str] = []
        history = [self.snapshot(0, None, time_left)]
        while time_left > 1e-9:
            if hasattr(self.policy, "set_time_left"):
                self.policy.set_time_left(time_left)
            decision = self.planner.plan_next(self.engine)
            if decision is None:
                break
            step_no += 1
            cid = decision.concept_id
            if decision.action == ActionType.NEXT_CONCEPT:
                if cid not in taught:
                    taught.append(cid)
                self._assign_support_groups(cid)
            decision = self.teacher.refine(decision, self.engine)

            self._quiz = None
            if decision.action in ANSWER_ACTIONS:
                ms = [m.id for m in self.catalog.misconceptions_for(cid)][: self.sim.n_distractors]
                self._quiz = self.ctx.quiz_item(cid, ms, self.sim.n_distractors, step=step_no)
            turns, reached = self.teacher.present(decision, self.engine, step_no, self._quiz)
            self.evaluator.note_support(reached, step_no)

            result = self.executor.execute(decision, self.sim, self.engine, self.planner)
            events = list(result.events)
            audience = "Teacher"
            turns += self._student_turns(events, step_no, audience)

            # TA hints for each CSP group.
            if result.group_plan is not None:
                for g in result.group_plan.groups:
                    ta = self.tas.get(g.ta)
                    if ta is None:
                        continue
                    t_turns, hint_events = ta.support_group(g, self.engine, step_no, decision.target_misconception)
                    self.engine.update_many(hint_events)
                    self.evaluator.note_support(g.student_ids, step_no)
                    turns += t_turns
                for line in result.group_plan.explanation[:2]:
                    turns.append(Turn(step_no, "CSP", "system", line, "Teacher", "say"))

            # Teacher answers questions and manages participation.
            turns += self.teacher.respond(events, self.engine, step_no)
            contributions = Counter(e.student_id for e in events if e.voluntary)
            dom = self.teacher.dominance_turn(contributions, step_no, cid)
            if dom is not None:
                turns.append(dom)
            if self.cold_calls and decision.action != ActionType.NEXT_CONCEPT:
                for sid in self.teacher.pick_cold_calls(decision, self.engine, contributions):
                    q = self.teacher._say(f"{sid}, in your own words: what is {self.ctx.name(cid)}?", cid, "Cold call", keep=[sid])
                    turns.append(Turn(step_no, "Teacher", "teacher", q, sid, "cold_call"))
                    ev, text = self.students[sid].oral_answer(cid, self.sim, step_no)
                    ev = self._nlu(ev) if self._nlu is not None else ev
                    self.engine.update(ev)
                    events.append(ev)
                    turns.append(Turn(step_no, sid, "student", text, "Teacher", "answer",
                                      {"correct": ev.correct, "misconception": ev.chosen_misconception, "cold_call": True}))
                    self.teacher.cold_called[sid] += 1
                    self.evaluator.cold_called[sid] += 1
                    self.evaluator.note_support([sid], step_no)

            # TAs watch their students and report recurring difficulties.
            if decision.action != ActionType.NEXT_CONCEPT:
                for ta in self.tas.values():
                    ta.observe(events)
                    for rep in ta.report(cid, step_no):
                        self.teacher.receive_report(rep)
                        turns.append(Turn(step_no, ta.name, "ta", ta.report_text(rep), "Teacher", "report",
                                          {"kind": rep.kind, "misconception": rep.misconception_id, "students": rep.student_ids}))

            record = self.evaluator.observe_step(step_no, decision, turns, events, self.engine)
            self.transcript += turns
            time_left -= time_cost(decision.action)
            history.append(self.snapshot(step_no, decision, max(time_left, 0.0), record.quality))
            if decision.action != ActionType.NEXT_CONCEPT:
                steps += 1
            if self.verbose:
                self._print_step(step_no, decision, turns, record)

        metrics = compute_metrics(
            self.sim, self.engine, self.catalog, len(self.planner.completed_concepts), known0,
            self.time_budget - max(time_left, 0.0), steps,
        )
        report = self.evaluator.final_report(self.engine, metrics, known0, step_no, taught)
        report["teacher"] = {
            "refinements": len(self.teacher.refinements),
            "personalised_explanations": dict(self.teacher.personalised),
            "cold_calls": int(sum(self.teacher.cold_called.values())),
        }
        report["tas"] = {name: {"students": len(ta.students), "hints": ta.hints_given, "reports": len(ta.reports)}
                         for name, ta in self.tas.items()}
        stats = getattr(self.backend, "stats", None)
        if stats is not None:
            report["backend"] = dataclasses.asdict(stats)
        self.transcript.append(Turn(step_no, "Evaluator", "evaluator", report["narrative"], "Teacher", "report"))
        if self.verbose:
            print_report(report)
        students = [
            {"student_id": sid, "archetype": p.archetype, "confidence": p.confidence,
             "participation_tendency": p.participation_tendency, "engagement": p.engagement,
             "learning_speed": p.learning_speed, "misconceptions_at_start": list(p.misconceptions)}
            for sid, p in self.sim.profiles.items()
        ]
        concepts = [{"id": c.id, "name": c.name, "prerequisites": list(c.prerequisites)} for c in self.catalog.concepts]
        return LessonResult(metrics, report, self.transcript, self.backend.name, history, students, concepts)


def print_report(report: dict) -> None:
    m = report["metrics"]
    print("\n=== Evaluator report ===")
    print(report["narrative"])
    print("\nOutcome (simulator truth): " + ", ".join(f"{k} {v:.3f}" for k, v in m.items()))
    print("Gain by student type: " + ", ".join(f"{k} {v:+.2f}" for k, v in report["gain_by_archetype"].items()))
    t = report["teacher"]
    print(f"Teacher: {t['refinements']} actions re-aimed at reported misconceptions, "
          f"{t['cold_calls']} cold calls, personalised explanations {t['personalised_explanations']}")
    for name, ta in report["tas"].items():
        print(f"{name}: looks after {ta['students']} students, {ta['hints']} hints, {ta['reports']} reports to the teacher")
    if report["unsupported_students"]:
        print("Students not getting appropriate support:")
        for u in report["unsupported_students"][:10]:
            print(f"  {u['student_id']} ({u['archetype']}): " + "; ".join(u["reasons"]))
    if "backend" in report:
        b = report["backend"]
        print(f"Language backend: {b['calls']} utterances, {b['generated']} generated, "
              f"{b['rejected']} rejected by the grounding check, {b['errors']} errors {b['last_error']}")


def run_genai_episode(**kwargs) -> LessonResult:
    return GenAIClassroom(**kwargs).run()
