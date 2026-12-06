"""Teacher, teaching-assistant, student and evaluator agents.

Who decides what:

- The **teacher** receives each decision from the planning / RL module and turns
  it into classroom talk. It picks a personalised explanation style for each
  targeted student from the student model (refute a misconception, bridge a
  missing prerequisite, worked example, activity for disengaged students, or a
  direct explanation), answers student questions, calls on quiet students and
  stops one student from dominating. When a TA reports a recurring
  misconception it points the next teaching action at that misconception.
- **TA** agents each look after a group of students. They give hints during
  group work and report recurring difficulties to the teacher.
- **Student** agents speak for the simulator's students. What a student knows,
  believes and whether they answer at all comes from the simulator's true
  state; the agent only puts it into words, so answers are imperfect in the
  ways the profile says (guesses, confident wrong answers, silence).
- The **evaluator** watches every step: whether the talk stays grounded in the
  course material, whether the action fits the class state, how much students
  really learn, and which students are not getting appropriate support.
"""

from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from module1_knowledge_graph.catalog import match_misconceptions
from module1_knowledge_graph.student_graph import diagnose_student
from module3_student_model.aggregate import gini
from module3_student_model.profiles import StudentProfile
from module4_planner.models import ActionDecision
from module6_genai import prompts
from module6_genai.grounding import CourseContext, QuizItem
from module6_genai.llm import LLMBackend
from shared.schema import ActionType, Event, EventType, Intent, StudentEstimate

TEACHING_ACTIONS = {
    ActionType.LECTURE,
    ActionType.EXAMPLE,
    ActionType.REVISION,
    ActionType.TA_INTERVENTION,
    ActionType.PEER_DISCUSSION,
    ActionType.PEER_LEARNING,
}
ANSWER_ACTIONS = {ActionType.DIAGNOSTIC_QUIZ, ActionType.ASSESSMENT, ActionType.EXERCISE}
COLD_CALL_ACTIONS = {ActionType.LECTURE, ActionType.EXAMPLE, ActionType.PEER_DISCUSSION, ActionType.REVISION}
MISCONCEPTION_BELIEF = 0.5
LOW_MASTERY = 0.45
LOW_ENGAGEMENT = 0.4


@dataclass(frozen=True)
class Turn:
    """One line of the classroom transcript."""

    step: int
    speaker: str
    role: str  # teacher, ta, student, evaluator
    text: str
    audience: str = "class"
    kind: str = "say"  # say, explain, ask, answer, question, hint, report, cold_call, flag
    meta: dict = field(default_factory=dict)

    def render(self) -> str:
        return f"{self.speaker:>9} -> {self.audience:<14} {self.text}"


# ======================================================================= students
class StudentAgent:
    """Voice of one simulated student."""

    def __init__(self, profile: StudentProfile, ctx: CourseContext, backend: LLMBackend, rng: np.random.Generator):
        self.profile = profile
        self.ctx = ctx
        self.backend = backend
        self.rng = rng

    @property
    def sid(self) -> str:
        return self.profile.student_id

    def persona(self) -> str:
        p = self.profile
        conf = "very confident" if p.confidence >= 0.7 else "unsure of themselves" if p.confidence < 0.45 else "fairly confident"
        talk = "talks a lot" if p.participation_tendency >= 0.7 else "rarely speaks" if p.participation_tendency < 0.15 else "speaks sometimes"
        return f"{p.archetype} student, {conf}, {talk}, engagement {p.engagement:.1f}"

    def _say(self, draft: str, situation: str, validate=None) -> str:
        return self.backend.generate(
            "student", prompts.STUDENT_SYSTEM, prompts.student_prompt(self.persona(), draft, situation), draft, validate
        )

    def answer_text(self, event: Event, item: QuizItem, truly_known: bool) -> str:
        """Words for a quiz or exercise answer the simulator already decided."""
        if event.type == EventType.NO_RESPONSE:
            return "(no answer)"
        option = item.option_for(event.correct, event.chosen_misconception)
        conf = event.stated_confidence if event.stated_confidence is not None else self.profile.confidence
        body = option.text.rstrip(".")
        letter = f"({option.letter})"
        if event.correct and not truly_known:
            draft = f"I'll guess {letter}."
        elif event.hint_used:
            draft = f"With the hint, I think it's {letter}: {body[:1].lower()}{body[1:]}."
        elif conf >= 0.7:
            draft = f"{letter}, definitely. {body}."
        elif conf >= 0.45:
            draft = f"I'd go with {letter}: {body[:1].lower()}{body[1:]}."
        else:
            draft = f"Um, maybe {letter}? I'm not sure."

        def keeps_choice(text: str) -> bool:
            return letter in text and all(f"({o.letter})" not in text for o in item.options if o.letter != option.letter)

        return self._say(draft, f"Answering: {item.render()}", keeps_choice)

    def question_text(self, event: Event) -> str:
        """Words for a question or discussion contribution (NLU reads these words)."""
        draft = event.text or "I'm not sure about this part."
        if self.profile.archetype == "struggling" and not draft.startswith("Sorry"):
            draft = "Sorry, " + draft[:1].lower() + draft[1:]
        signals = list(event.misconception_signals)

        def keeps_meaning(text: str) -> bool:
            if not signals:
                return True
            found = {m for m, _ in match_misconceptions(text, [event.concept_id])}
            return signals[0] in found

        return self._say(draft, f"Talking about {self.ctx.name(event.concept_id)}", keeps_meaning)

    def oral_answer(self, concept_id: str, sim, step: int) -> tuple[Event, str]:
        """Answer to a cold call. Uses the simulator's true state and the profile's guess/slip rates."""
        st = sim.state[self.sid]
        p = self.profile
        if self.rng.random() < (1.0 - st.engagement) * 0.5:
            ev = Event(student_id=self.sid, concept_id=concept_id, type=EventType.NO_RESPONSE, step=step)
            return ev, "(stays silent)"
        held = sorted(st.misconceptions & set(self.ctx.facts(concept_id).misconceptions))
        known = st.known[concept_id]
        chosen = None
        if held and self.rng.random() < 0.7:
            correct, chosen = False, held[0]
        elif known:
            correct = bool(self.rng.random() > p.slip)
        else:
            correct = bool(self.rng.random() < p.guess)
        conf = float(np.clip(p.confidence + (0.1 if known else -0.05) + self.rng.normal(0, 0.08), 0, 1))
        facts = self.ctx.facts(concept_id)
        if chosen:
            draft = f"I think {self.ctx.misconception_text(chosen)}."
        elif correct and known:
            draft = f"{facts.description}" if conf >= 0.5 else f"Is it that {facts.description[:1].lower()}{facts.description[1:].rstrip('.')}?"
        elif correct:
            draft = f"Maybe it has to do with {facts.name}? I'm guessing."
        else:
            draft = "I don't know, sorry."
        ev = Event(
            student_id=self.sid,
            concept_id=concept_id,
            type=EventType.QUIZ_ANSWER,
            step=step,
            correct=correct,
            chosen_misconception=chosen,
            available_misconceptions=list(facts.misconceptions),
            n_distractors=max(1, len(facts.misconceptions)),
            stated_confidence=conf,
            text=draft,
        )

        def keeps_belief(text: str) -> bool:
            if chosen is None:
                return True
            return chosen in {m for m, _ in match_misconceptions(text, [concept_id])}

        return ev, self._say(draft, f"The teacher called on you about {facts.name}", keeps_belief)


# ========================================================================== TAs
@dataclass
class TAReport:
    ta: str
    concept_id: str
    step: int
    misconception_id: str | None
    student_ids: list[str]
    kind: str  # misconception, confusion, silent

    def describe(self, ctx: CourseContext) -> str:
        who = ", ".join(self.student_ids)
        if self.kind == "misconception":
            return (
                f"{len(self.student_ids)} of my students ({who}) keep showing the misconception "
                f"'{ctx.misconception_text(self.misconception_id)}'."
            )
        if self.kind == "confusion":
            return f"{len(self.student_ids)} of my students ({who}) say they are confused about {ctx.name(self.concept_id)}."
        return f"{who} did not answer at all on {ctx.name(self.concept_id)}; they may be falling behind."


class TAAgent:
    def __init__(self, name: str, ctx: CourseContext, backend: LLMBackend, min_students: int = 2) -> None:
        self.name = name
        self.ctx = ctx
        self.backend = backend
        self.min_students = min_students
        self.students: list[str] = []
        self._evidence: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self._reported: dict[tuple[str, str], int] = {}
        self.hints_given = 0
        self.reports: list[TAReport] = []

    def _say(self, draft: str, concept_id: str, situation: str) -> str:
        return self.backend.generate(
            "ta",
            prompts.TA_SYSTEM,
            prompts.teacher_prompt(self.ctx.facts(concept_id).as_prompt(), draft, situation),
            draft,
            lambda t: self.ctx.is_grounded(t, concept_id),
        )

    def hint_for(self, student: StudentEstimate, concept_id: str, focus: str | None = None) -> tuple[str, str | None]:
        """The hint text and the misconception it corrects (None if it corrects none)."""
        facts = self.ctx.facts(concept_id)
        beliefs = student.concepts[concept_id].misconceptions
        ms = {m: p for m, p in beliefs.items() if p >= MISCONCEPTION_BELIEF}
        if focus is not None and beliefs.get(focus, 0.0) >= 0.25:
            ms[focus] = 1.0
        if ms:
            m = max(ms, key=ms.get)
            return (f"Careful: it is not true that {self.ctx.misconception_text(m)}. "
                    f"Check the definition again: {facts.description}", m)
        weak = [n for p, n in facts.prerequisites if student.concepts[p].p_mastery < 0.5]
        if weak:
            return f"Start from {weak[0]} first, then remember: {facts.description}", None
        return (f"Hint: try '{self.ctx.example(concept_id)}' step by step, keeping in mind that "
                f"{facts.description[:1].lower()}{facts.description[1:]}", None)

    def support_group(self, group, engine, step: int, focus: str | None = None) -> tuple[list[Turn], list[Event]]:
        """Hints for the students of one CSP group led by this TA."""
        turns, events = [], []
        estimates = {sid: engine.get_student(sid) for sid in group.student_ids}
        focus_concept = self.ctx.catalog.misconception(focus).concept_id if focus else None
        by_hint: dict[tuple[str, str | None], list[str]] = defaultdict(list)
        for sid, est in estimates.items():
            by_hint[self.hint_for(est, group.concept_id, focus if group.concept_id == focus_concept else None)].append(sid)
        for (draft, refuted), sids in by_hint.items():
            text = self._say(draft, group.concept_id, f"Group {group.name} ({group.kind}) in {group.slot}")
            turns.append(Turn(step, self.name, "ta", text, ", ".join(sids), "hint",
                              {"group": group.name, "misconception": refuted}))
            for sid in sids:
                events.append(Event(student_id=sid, concept_id=group.concept_id, type=EventType.HINT, step=step,
                                    hint_used=True, target_misconception=refuted))
            self.hints_given += len(sids)
        return turns, events

    def observe(self, events: list[Event]) -> None:
        mine = set(self.students)
        for e in events:
            if e.student_id not in mine:
                continue
            ev = self._evidence[e.concept_id]
            if e.chosen_misconception:
                ev[f"m:{e.chosen_misconception}"].add(e.student_id)
            for m in e.misconception_signals:
                ev[f"m:{m}"].add(e.student_id)
            if e.intent == Intent.CONFUSION:
                ev["confusion"].add(e.student_id)
            if e.type == EventType.NO_RESPONSE:
                ev["silent"].add(e.student_id)

    def report(self, concept_id: str, step: int, cooldown: int = 4) -> list[TAReport]:
        """Recurring difficulties seen in at least `min_students` of this TA's students."""
        out = []
        for key, sids in sorted(self._evidence[concept_id].items(), key=lambda kv: -len(kv[1])):
            if len(sids) < self.min_students:
                continue
            last = self._reported.get((concept_id, key))
            if last is not None and step - last < cooldown:
                continue
            kind = "misconception" if key.startswith("m:") else key
            if kind == "silent" and len(sids) < 3:
                continue
            out.append(TAReport(self.name, concept_id, step, key[2:] if kind == "misconception" else None, sorted(sids), kind))
            self._reported[(concept_id, key)] = step
        self.reports += out
        return out

    def report_text(self, report: TAReport) -> str:
        draft = report.describe(self.ctx)
        return self.backend.generate(
            "ta",
            prompts.TA_SYSTEM,
            prompts.teacher_prompt(self.ctx.facts(report.concept_id).as_prompt(), draft, "Reporting to the teacher"),
            draft,
            lambda t: all(s in t for s in report.student_ids),
        )


# ====================================================================== teacher
@dataclass
class StylePlan:
    style: str  # refutation, bridge, worked_example, activity, direct
    student_ids: list[str]
    misconception_id: str | None = None
    prerequisite_id: str | None = None
    reason: str = ""


class TeacherAgent:
    def __init__(self, ctx: CourseContext, backend: LLMBackend, refine_targets: bool = True, max_variants: int = 3):
        self.ctx = ctx
        self.backend = backend
        self.refine_targets = refine_targets
        self.max_variants = max_variants
        # concept -> misconception -> {students reported, last step}
        self.ta_reports: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.cold_called: Counter[str] = Counter()
        self.personalised: Counter[str] = Counter()
        self.refinements: list[str] = []
        self.watch: set[str] = set()  # students TAs reported as confused or silent
        self._recent: list[Counter] = []
        self._last_dominance: dict[str, int] = {}

    # ------------------------------------------------------------------ speech
    def _say(self, draft: str, concept_id: str, situation: str, keep: list[str] | None = None,
             options_text: bool = False) -> str:
        """`options_text`: the text lists wrong answer options on purpose (a quiz), so stating a
        misconception there is not a false claim."""

        def ok(text: str) -> bool:
            if options_text:
                grounded = self.ctx.grounding_score(text) >= 0.6
            else:
                grounded = self.ctx.is_grounded(text, concept_id)
            return grounded and all(k in text for k in (keep or []))

        return self.backend.generate(
            "teacher",
            prompts.TEACHER_SYSTEM,
            prompts.teacher_prompt(self.ctx.facts(concept_id).as_prompt(), draft, situation),
            draft,
            ok,
        )

    # ------------------------------------------------------- TA reports -> plan
    def receive_report(self, report: TAReport) -> None:
        if report.kind == "misconception" and report.misconception_id:
            self.ta_reports[report.concept_id][report.misconception_id] |= set(report.student_ids)
        else:
            self.watch |= set(report.student_ids)

    def refine(self, decision: ActionDecision, engine) -> ActionDecision:
        """Point a teaching action at a misconception the TAs keep seeing (if the planner did not)."""
        if (
            not self.refine_targets
            or decision.action not in TEACHING_ACTIONS
            or decision.target_misconception is not None
        ):
            return decision
        cid = decision.concept_id
        targets = list(decision.target_student_ids) or engine.student_ids()
        held: Counter[str] = Counter()
        for sid in targets:
            for m, p in engine.get_student(sid).concepts[cid].misconceptions.items():
                if p >= MISCONCEPTION_BELIEF:
                    held[m] += 1
        reported = self.ta_reports.get(cid, {})
        candidates = {m: len(set(targets) & sids) + held[m] for m, sids in reported.items()}
        source = "reported by TAs"
        if not any(candidates.values()):
            candidates = {m: n for m, n in held.items() if n >= max(2, 0.15 * len(targets))}
            source = "estimated by the student model"
        if not candidates or max(candidates.values()) == 0:
            return decision
        m = max(candidates, key=candidates.get)
        note = (
            f" Teacher: aiming this {decision.action.value} at misconception '{m}' "
            f"({candidates[m]} signals among the targeted students, {source})."
        )
        self.refinements.append(note.strip())
        return dataclasses.replace(
            decision,
            target_misconception=m,
            rationale=decision.rationale + note,
            metadata={**decision.metadata, "genai_refined": m},
        )

    # --------------------------------------------------- personalised styles
    def style_for(self, est: StudentEstimate, concept_id: str) -> StylePlan:
        ce = est.concepts[concept_id]
        ms = {m: p for m, p in ce.misconceptions.items() if p >= MISCONCEPTION_BELIEF}
        if ms:
            m = max(ms, key=ms.get)
            return StylePlan("refutation", [est.student_id], misconception_id=m, reason=f"P({m}) = {ms[m]:.2f}")
        prereqs = self.ctx.facts(concept_id).prerequisites
        if prereqs and ce.p_mastery < LOW_MASTERY:
            diag = diagnose_student(est, concept_id, top_k=1)["ranked_causes"][0]
            if diag["concept_id"] != concept_id and est.concepts[diag["concept_id"]].p_mastery < 0.6:
                return StylePlan(
                    "bridge", [est.student_id], prerequisite_id=diag["concept_id"],
                    reason=f"likely root cause {diag['name']} ({'; '.join(diag['reasons'])})",
                )
        if est.engagement < LOW_ENGAGEMENT:
            return StylePlan("activity", [est.student_id], reason=f"engagement {est.engagement:.2f}")
        if ce.p_mastery < LOW_MASTERY:
            return StylePlan("worked_example", [est.student_id], reason=f"mastery {ce.p_mastery:.2f}")
        return StylePlan("direct", [est.student_id], reason=f"mastery {ce.p_mastery:.2f}")

    def plan_styles(self, decision: ActionDecision, engine) -> list[StylePlan]:
        cid = decision.concept_id
        targets = list(decision.target_student_ids) or engine.student_ids()
        groups: dict[tuple, StylePlan] = {}
        for sid in targets:
            sp = self.style_for(engine.get_student(sid), cid)
            key = (sp.style, sp.misconception_id, sp.prerequisite_id)
            if key in groups:
                groups[key].student_ids.append(sid)
            else:
                groups[key] = sp
        return sorted(groups.values(), key=lambda g: -len(g.student_ids))

    def explanation(self, sp: StylePlan, concept_id: str, action: ActionType) -> str:
        f = self.ctx.facts(concept_id)
        if sp.style == "refutation":
            return (
                f"A common mistake is to think that {self.ctx.misconception_text(sp.misconception_id)}. "
                f"That is not right: {f.description} Let's check it on '{self.ctx.example(concept_id)}'."
            )
        if sp.style == "bridge":
            p = self.ctx.facts(sp.prerequisite_id)
            return f"First a quick recap of {p.name}: {p.description} With that in place, {f.name} means: {f.description}"
        if sp.style == "activity":
            return f"Quick challenge: {self.ctx.exercise(concept_id)}. Remember, {f.description[:1].lower()}{f.description[1:]}"
        if sp.style == "worked_example" or action == ActionType.EXAMPLE:
            return f"Let's work through '{self.ctx.example(concept_id)}' step by step. The key idea: {f.description}"
        builds = f" It builds on {', '.join(n for _, n in f.prerequisites)}." if f.prerequisites else ""
        return f"{f.name}: {f.description}{builds}"

    # ------------------------------------------------------------ the action
    def present(
        self, decision: ActionDecision, engine, step: int, quiz: QuizItem | None = None
    ) -> tuple[list[Turn], set[str]]:
        """What the teacher says for one decision. Returns turns and students who got a personalised explanation."""
        cid, a = decision.concept_id, decision.action
        f = self.ctx.facts(cid)
        audience = f"{len(decision.target_student_ids)} students" if decision.target_student_ids else "class"
        why = {"rationale": decision.rationale, "action": a.value}
        turns: list[Turn] = []
        reached: set[str] = set()

        if a == ActionType.NEXT_CONCEPT:
            builds = f" It builds on {', '.join(n for _, n in f.prerequisites)}." if f.prerequisites else ""
            text = self._say(f"Now we move on to {f.name}.{builds}", cid, "Starting a new concept")
            return [Turn(step, "Teacher", "teacher", text, "class", "say", why)], reached

        if a in ANSWER_ACTIONS:
            assert quiz is not None
            lead = {
                ActionType.DIAGNOSTIC_QUIZ: "Quick check, everyone answer on your own:",
                ActionType.ASSESSMENT: "Assessment question:",
                ActionType.EXERCISE: f"Exercise ({self.ctx.exercise(cid)}). When you are done:",
            }[a]
            draft = f"{lead} {quiz.render()}"
            keep = [f"({o.letter})" for o in quiz.options]
            text = self._say(draft, cid, "Asking a multiple-choice question", keep, options_text=True)
            return [Turn(step, "Teacher", "teacher", text, audience, "ask", why)], reached

        styles = self.plan_styles(decision, engine)
        if decision.target_misconception is not None:
            # The action is aimed at one misconception, so the main explanation refutes it.
            focus = StylePlan("refutation", [], misconception_id=decision.target_misconception,
                              reason="the action targets this misconception")
            styles = [focus] + [s for s in styles if s.misconception_id != decision.target_misconception]
        if a in (ActionType.PEER_DISCUSSION, ActionType.PEER_LEARNING):
            ms = [s for s in styles if s.style == "refutation"]
            if ms:
                draft = (
                    f"In your groups, discuss: why is it wrong to say that "
                    f"{self.ctx.misconception_text(ms[0].misconception_id)}? Use '{self.ctx.example(cid)}'."
                )
            else:
                draft = f"In your groups, explain {f.name} to each other using '{self.ctx.example(cid)}'. Everyone speaks once."
            text = self._say(draft, cid, "Starting group work")
            return [Turn(step, "Teacher", "teacher", text, audience, "say", why)], reached

        if a == ActionType.TA_INTERVENTION:
            text = self._say(
                f"TAs, please take the students who need help with {f.name} in small groups.", cid, "Handing over to TAs"
            )
            turns.append(Turn(step, "Teacher", "teacher", text, audience, "say", why))

        # Main explanation for the largest style group, then short personalised variants.
        main = styles[0]
        main_text = self._say(self.explanation(main, cid, a), cid, f"{a.value} for the {audience}")
        if a != ActionType.TA_INTERVENTION:
            turns.append(Turn(step, "Teacher", "teacher", main_text, audience, "explain",
                              {**why, "style": main.style, "style_reason": main.reason}))
        for sp in styles[1 : self.max_variants]:
            if sp.style == main.style and sp.style in ("direct", "worked_example", "activity"):
                continue
            ids = ", ".join(sp.student_ids[:6]) + (" ..." if len(sp.student_ids) > 6 else "")
            draft = f"{ids}: {self.explanation(sp, cid, a)}"
            text = self._say(draft, cid, "Personalised follow-up", keep=sp.student_ids[:1])
            turns.append(Turn(step, "Teacher", "teacher", text, ids, "explain",
                              {"style": sp.style, "style_reason": sp.reason, "students": sp.student_ids}))
            reached |= set(sp.student_ids)
            self.personalised[sp.style] += len(sp.student_ids)
        return turns, reached

    # -------------------------------------------------- answering questions
    def respond(self, events: list[Event], engine, step: int, max_answers: int = 2) -> list[Turn]:
        qs = [e for e in events if e.type in (EventType.QUESTION, EventType.DISCUSSION) and e.text]
        order = {Intent.MISCONCEPTION_SIGNAL: 0, Intent.CONFUSION: 1, Intent.EXAMPLE_REQUEST: 2,
                 Intent.CLARIFICATION: 3, Intent.UNCLEAR: 4, None: 5}
        qs.sort(key=lambda e: order.get(e.intent, 5))
        turns, seen = [], set()
        for e in qs:
            key = (e.intent, tuple(e.misconception_signals))
            if key in seen:
                continue
            seen.add(key)
            cid = e.concept_id
            if e.misconception_signals:
                sp = StylePlan("refutation", [e.student_id], misconception_id=e.misconception_signals[0])
                draft = f"Good question, {e.student_id}. " + self.explanation(sp, cid, ActionType.EXAMPLE)
            elif e.intent == Intent.EXAMPLE_REQUEST:
                draft = f"{e.student_id}, here is one: '{self.ctx.example(cid)}'. {self.ctx.facts(cid).description}"
            elif e.intent in (Intent.CONFUSION, Intent.CLARIFICATION):
                sp = self.style_for(engine.get_student(e.student_id), cid)
                body = self.explanation(sp, cid, ActionType.LECTURE)
                draft = f"{e.student_id}, " + body[:1].lower() + body[1:]
            else:
                # An incomplete question: ask what exactly is unclear instead of guessing.
                draft = (
                    f"{e.student_id}, which part is unclear: the definition of {self.ctx.name(cid)}, "
                    f"or how to use it on '{self.ctx.example(cid)}'?"
                )
            text = self._say(draft, cid, "Answering a student question", keep=[e.student_id])
            turns.append(Turn(step, "Teacher", "teacher", text, e.student_id, "answer", {"intent": e.intent.value if e.intent else None}))
            if len(turns) >= max_answers:
                break
        return turns

    # ------------------------------------------------- managing participation
    def pick_cold_calls(self, decision: ActionDecision, engine, contributions: Counter, k: int = 2) -> list[str]:
        """Students who have spoken least (by the model's participation estimate) and were not called recently."""
        if decision.action not in COLD_CALL_ACTIONS:
            return []
        pool = list(decision.target_student_ids) or engine.student_ids()
        pool = [s for s in pool if contributions[s] == 0]
        scored = sorted(pool, key=lambda s: (self.cold_called[s], s not in self.watch, engine.get_student(s).participation, s))
        chosen = scored[:k]
        self.watch -= set(chosen)
        return chosen

    def dominance_turn(self, contributions: Counter, step: int, concept_id: str, window: int = 5) -> Turn | None:
        """Steps in when one student has done much of the talking over the last `window` steps."""
        self._recent.append(Counter(contributions))
        self._recent = self._recent[-window:]
        recent = sum(self._recent, Counter())
        total = sum(recent.values())
        if total < 4 or not contributions:
            return None
        sid, n = recent.most_common(1)[0]
        if sid not in contributions or n < 3 or n / total < 0.2:
            return None
        if step - self._last_dominance.get(sid, -window) < window:
            return None
        self._last_dominance[sid] = step
        text = self._say(
            f"Thanks {sid}, good points. Let's hear from someone who hasn't spoken yet.",
            concept_id,
            "Balancing participation",
            keep=[sid],
        )
        return Turn(step, "Teacher", "teacher", text, "class", "say", {"dominant": sid, "share": n / total})


# ===================================================================== evaluator
@dataclass
class StepRecord:
    step: int
    action: str
    concept_id: str
    quality: float
    components: dict[str, float]
    flags: list[str]
    true_known_active: float
    est_mastery_active: float


class EvaluatorAgent:
    """Monitors teaching quality, learning progress and who is not getting support.

    It may read the simulator's true state: in a digital twin the evaluator is
    the experimenter's instrument, not part of the teaching loop.
    """

    def __init__(self, ctx: CourseContext, backend: LLMBackend, sim, support_window: int = 8):
        self.ctx = ctx
        self.backend = backend
        self.sim = sim
        self.support_window = support_window
        self.records: list[StepRecord] = []
        self.last_support: dict[str, int] = {sid: 0 for sid in sim.student_ids()}
        self.contributions: Counter[str] = Counter()
        self.cold_called: Counter[str] = Counter()
        self.grounding: list[float] = []
        self.ungrounded: list[str] = []

    def note_support(self, student_ids, step: int) -> None:
        for sid in student_ids:
            self.last_support[sid] = step

    def observe_step(self, step: int, decision: ActionDecision, turns: list[Turn], events: list[Event], engine) -> StepRecord:
        cid, a = decision.concept_id, decision.action
        flags: list[str] = []
        comps: dict[str, float] = {}

        # 1. Grounding of what the teacher and TAs said.
        spoken = [t for t in turns if t.role in ("teacher", "ta")]
        if spoken:
            scores = []
            for t in spoken:
                g = self.ctx.grounding_score(t.text)
                bad = t.kind != "ask" and bool(self.ctx.asserts_misconception(t.text, [cid]))
                scores.append(0.0 if bad else g)
                if bad or g < 0.6:
                    self.ungrounded.append(f"step {step} {t.speaker}: {t.text[:80]}")
                    flags.append(f"{t.speaker} said something not grounded in the course material")
            comps["grounding"] = float(np.mean(scores))
            self.grounding += scores

        summary = engine.get_class_summary()
        cs = summary.concepts[cid]
        targets = list(decision.target_student_ids) or engine.student_ids()

        # 2. Does the action fit the estimated class state?
        if a in TEACHING_ACTIONS:
            prevalent = {m: p for m, p in cs.misconception_prevalence.items() if p >= 0.15}
            if prevalent:
                ok = decision.target_misconception in prevalent
                comps["targets_misconception"] = 1.0 if ok else 0.3
                if not ok:
                    m = max(prevalent, key=prevalent.get)
                    flags.append(f"'{m}' is held by {prevalent[m]:.0%} of the class but this action does not target it")
            if a == ActionType.LECTURE and summary.mean_engagement < LOW_ENGAGEMENT:
                comps["engagement_fit"] = 0.3
                flags.append(f"lecture while class engagement is low ({summary.mean_engagement:.2f})")
            elif a in (ActionType.PEER_DISCUSSION, ActionType.PEER_LEARNING, ActionType.EXAMPLE):
                comps["engagement_fit"] = 1.0
        if a in ANSWER_ACTIONS and cs.mean_uncertainty < 0.05 and cs.mean_mastery > 0.85:
            comps["assessment_value"] = 0.5
            flags.append("quiz on a concept the model is already sure about")

        # 3. Participation balance among the voluntary contributions this step.
        step_contrib = Counter(e.student_id for e in events if e.voluntary)
        self.contributions.update(step_contrib)
        if sum(step_contrib.values()) >= 3:
            g = gini([step_contrib.get(s, 0) for s in targets])
            comps["participation_balance"] = 1.0 - g

        # 4. Support: targeted actions, group work and personalised talk count as support.
        if decision.target_student_ids:
            self.note_support(decision.target_student_ids, step)

        known_active = float(np.mean([self.sim.true_mastery(s, cid) for s in self.sim.student_ids()]))
        quality = float(np.mean(list(comps.values()))) if comps else 1.0
        rec = StepRecord(step, a.value, cid, quality, comps, flags, known_active, cs.mean_mastery)
        self.records.append(rec)
        return rec

    # ----------------------------------------------------------------- final
    def unsupported_students(self, engine, step: int, active_concepts: list[str]) -> list[dict]:
        out = []
        for sid in self.sim.student_ids():
            prof = self.sim.profiles[sid]
            true_known = np.mean([self.sim.true_mastery(sid, c) for c in active_concepts]) if active_concepts else 1.0
            est = engine.get_student(sid)
            reasons = []
            if true_known < 0.5 and step - self.last_support[sid] > self.support_window:
                reasons.append(
                    f"truly knows {true_known:.0%} of the concepts taught so far but got no targeted support "
                    f"in the last {step - self.last_support[sid]} steps"
                )
            hidden = [
                m for m in self.sim.true_misconceptions(sid)
                if self.ctx.catalog.misconception(m).concept_id in active_concepts
                and est.concepts[self.ctx.catalog.misconception(m).concept_id].misconceptions.get(m, 0) < 0.3
            ]
            if hidden:
                reasons.append(f"holds misconception(s) the model has not detected: {', '.join(hidden)}")
            under = [
                c for c in active_concepts
                if self.sim.true_mastery(sid, c) and est.concepts[c].p_mastery < 0.4
            ]
            if len(under) >= 2:
                reasons.append(f"knows {', '.join(under)} but the model estimates < 40% (needs a chance to show it)")
            if prof.participation_tendency < 0.15 and self.contributions[sid] == 0 and self.cold_called[sid] == 0:
                reasons.append("never spoke and was never called on")
            if reasons:
                out.append({"student_id": sid, "archetype": prof.archetype, "reasons": reasons})
        return out

    def calibration(self, engine, concepts: list[str]) -> float:
        """Brier score of the model's mastery estimates against the true state (lower is better)."""
        if not concepts:
            return float("nan")
        errs = [
            (engine.get_student(s).concepts[c].p_mastery - float(self.sim.true_mastery(s, c))) ** 2
            for s in self.sim.student_ids()
            for c in concepts
        ]
        return float(np.mean(errs))

    def gains_by_archetype(self, known0: np.ndarray) -> dict[str, float]:
        cids = self.ctx.catalog.concept_ids()
        ids = self.sim.student_ids()
        out: dict[str, list[float]] = defaultdict(list)
        for i, sid in enumerate(ids):
            now = np.mean([self.sim.true_mastery(sid, c) for c in cids])
            out[self.sim.profiles[sid].archetype].append(float(now - known0[i].mean()))
        return {k: float(np.mean(v)) for k, v in sorted(out.items())}

    def final_report(self, engine, metrics: dict[str, float], known0: np.ndarray, step: int, active_concepts: list[str]) -> dict:
        flags = Counter(f for r in self.records for f in r.flags)
        report = {
            "teaching_quality": float(np.mean([r.quality for r in self.records])) if self.records else float("nan"),
            "grounding": float(np.mean(self.grounding)) if self.grounding else float("nan"),
            "ungrounded_utterances": len(self.ungrounded),
            "model_calibration_brier": self.calibration(engine, active_concepts),
            "gain_by_archetype": self.gains_by_archetype(known0),
            "unsupported_students": self.unsupported_students(engine, step, active_concepts),
            "top_flags": flags.most_common(5),
            "step_records": [dataclasses.asdict(r) for r in self.records],
            "metrics": metrics,
        }
        report["narrative"] = self.narrative(report)
        return report

    def narrative(self, report: dict) -> str:
        m = report["metrics"]
        gains = report["gain_by_archetype"]
        best = max(gains, key=gains.get)
        worst = min(gains, key=gains.get)
        n_uns = len(report["unsupported_students"])
        lines = [
            f"Students truly know {m['known']:.0%} of student-concept pairs (gain {m['gain']:+.0%}); "
            f"{m['left_behind']:.0%} are left behind and the class covered {m['coverage']:.0%} of the concepts.",
            f"Gains were largest for {best} students ({gains[best]:+.0%}) and smallest for {worst} students ({gains[worst]:+.0%}).",
            f"Mean teaching quality {report['teaching_quality']:.2f}; {report['grounding']:.0%} of teacher and TA talk was grounded in the course material.",
            f"The student model's mastery estimates have Brier score {report['model_calibration_brier']:.3f} against the true state.",
        ]
        if n_uns:
            names = ", ".join(u["student_id"] for u in report["unsupported_students"][:6])
            lines.append(f"{n_uns} student(s) are not getting appropriate support, e.g. {names}.")
        if report["top_flags"]:
            lines.append(f"Most frequent issue: {report['top_flags'][0][0]} ({report['top_flags'][0][1]} steps).")
        draft = " ".join(lines)
        facts = "\n".join(lines)
        return self.backend.generate(
            "evaluator", prompts.EVALUATOR_SYSTEM, f"Measured results:\n{facts}\n\nDraft report:\n{draft}", draft,
            lambda t: len(t) < 2000,
        )
